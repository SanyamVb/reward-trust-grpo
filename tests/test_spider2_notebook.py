"""Offline checks for notebook generation, dispatch, and failure handling."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import queue
import runpy
import shutil
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks" / "spider2_lite"
BASE_TAG = "base_3b_published_prompt"
BASE_FOLDER = f"spider2_{BASE_TAG}"
RETRY_TAG = "arctic_7b_published_bind_retry"
RETRY_FOLDER = f"spider2_{RETRY_TAG}"


def _sources():
    notebook = json.loads((NOTEBOOK_DIR / "spider2-lite-eval.ipynb").read_text())
    return ["".join(cell["source"]) for cell in notebook["cells"]]


def test_notebook_regeneration_and_python39_compilation(tmp_path):
    builder = tmp_path / "build_notebook.py"
    shutil.copyfile(NOTEBOOK_DIR / builder.name, builder)
    runpy.run_path(str(builder))
    generated = json.loads((tmp_path / "spider2-lite-eval.ipynb").read_text())
    checked_in = json.loads((NOTEBOOK_DIR / "spider2-lite-eval.ipynb").read_text())
    assert generated == checked_in
    for index, cell in enumerate(checked_in["cells"]):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source, feature_version=(3, 9))
            compile(source, f"cell{index}", "exec")


def test_notebook_arm16_wiring_and_arms14_15_preserved():
    source = _sources()[6]
    tree = ast.parse(source)
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)]
    arms_node = next(node for node in assignments if ast.unparse(node.targets[0]) == "ARMS")
    namespace = {"ADAPTERS": {"rl_unsloth": "rl", "sft_matched": "sft"}, "OUT": "out",
                 "SEED_PREDICTIONS": "seed.jsonl"}
    exec(compile(ast.Module(body=[arms_node], type_ignores=[]), "arms", "exec"), namespace)
    arms = namespace["ARMS"]
    assert len(arms) == 16
    assert arms[-1] == (RETRY_TAG, RETRY_FOLDER, RETRY_TAG,
                        ["--skip-rl", "--arctic-published", "--retry", "--feedback", "bind",
                         "--max-turns", "3", "--seed-predictions", "seed.jsonl"])
    assert arms[-2] == (BASE_TAG, BASE_FOLDER, BASE_TAG,
                        ["--skip-rl", "--arctic-published", "--published-base-3b"])
    assert arms[-3] == ("arctic_7b_published_prompt", "spider2_arctic_7b_published_prompt",
                        "arctic_7b_published_prompt", ["--skip-rl", "--arctic-published"])
    selection = next(node for node in assignments if ast.unparse(node.targets[0]) == "RUN_ONLY")
    assert ast.literal_eval(selection.value) == [RETRY_TAG]
    assert "selects only arm 16" in _sources()[0]


@pytest.mark.parametrize('selection', [[RETRY_TAG], [BASE_TAG], None])
@pytest.mark.parametrize('candidates', [[], ['/kaggle/input/other/seed.jsonl',
                                         '/kaggle/input/kernel/outputs/spider2_arctic_7b_published_prompt/seed.jsonl']])
def test_notebook_seed_discovery(selection, candidates, capsys):
    tree = ast.parse(_sources()[6])
    prefix = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'ARMS':
            break
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'RUN_ONLY':
            continue
        prefix.append(node)
    finder = Mock(return_value=candidates)
    namespace = dict(RUN_ONLY=selection, glob=SimpleNamespace(glob=finder))
    source = compile(ast.Module(body=prefix, type_ignores=[]), 'seed discovery', 'exec')
    selected = selection is None or RETRY_TAG in selection
    if selected and not candidates:
        with pytest.raises(FileNotFoundError, match='arm-14'):
            exec(source, namespace)
    else:
        exec(source, namespace)
        assert namespace['SEED_PREDICTIONS'] == (candidates[-1] if selected else None)
    assert finder.call_count == int(selected)
    if selected:
        assert finder.call_args.args == ('/kaggle/input/**/predictions_arctic_7b_published_prompt.jsonl',)
        assert finder.call_args.kwargs == dict(recursive=True)
        output = capsys.readouterr().out
        for path in candidates:
            assert path in output


def _runner(tmp_path, gpu_count):
    outputs, logs = tmp_path / "outputs", tmp_path / "logs"
    outputs.mkdir()
    logs.mkdir()
    subprocess = Mock()
    namespace = dict(
        torch=Mock(cuda=Mock(device_count=lambda: gpu_count)),
        subprocess=subprocess, os=SimpleNamespace(environ={}, path=os.path, remove=os.remove),
        queue=queue, threading=threading, sys=sys, time=time, shutil=shutil,
        ROOT=str(tmp_path), OUT=str(outputs), LOGS=str(logs), SPIDER2_DIR="synthetic",
    )
    exec(compile(_sources()[5], "runner", "exec"), namespace)
    assert namespace["SHARD_ARMS"] == {"spider2_arctic_7b_published_prompt", RETRY_FOLDER}
    assert namespace["DATA_PARALLEL_ARMS"] == {BASE_FOLDER}
    return namespace, subprocess


@pytest.mark.parametrize("failure", [None, "worker", "merge"])
def test_notebook_two_replicas_wait_then_merge(tmp_path, failure):
    namespace, subprocess = _runner(tmp_path, 2)
    events = []
    summary = tmp_path / "outputs" / BASE_FOLDER / "summary.json"
    summary.parent.mkdir()
    summary.write_text("stale")

    def spawn(command, **kwargs):
        assert not summary.exists()
        index = command[command.index("--shard-index") + 1]
        events.append(f"spawn{index}")
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == index
        assert command[command.index("--num-shards") + 1] == "2"
        assert "--published-base-3b" in command
        assert "--adapter" not in command
        returncode = 1 if failure == "worker" and index == "1" else 0

        def wait():
            events.append(f"wait{index}")
            return returncode

        return Mock(wait=wait, poll=lambda: returncode)

    def merge(command, **kwargs):
        events.append("merge")
        assert events[-3:-1] == ["wait0", "wait1"]
        assert command[command.index("--merge-shards") + 1] == "2"
        assert "--num-shards" not in command and "--shard-index" not in command
        if failure != "merge":
            summary.write_text("{}")
        return 1 if failure == "merge" else 0

    subprocess.Popen.side_effect = spawn
    subprocess.call.side_effect = merge
    namespace["_run_job"]("0,1", BASE_FOLDER, ["--skip-rl", "--arctic-published", "--published-base-3b"])
    assert events[:4] == ["spawn0", "spawn1", "wait0", "wait1"]
    state = namespace["status"][BASE_FOLDER]["state"]
    assert (state == "done") == (failure is None)
    assert subprocess.Popen.call_count == (2 if failure is None else 4)
    assert subprocess.call.call_count == (0 if failure == "worker" else 2 if failure == "merge" else 1)
    assert summary.exists() == (failure is None)


@pytest.mark.parametrize("arm,gpu_count,gpu", [(BASE_FOLDER, 1, 0),
                                               ("spider2_arctic_7b_published_prompt", 2, "0,1"),
                                               (RETRY_FOLDER, 2, "0,1")])
def test_notebook_single_gpu_fallback_and_arctic_model_sharding(tmp_path, arm, gpu_count, gpu):
    namespace, subprocess = _runner(tmp_path, gpu_count)

    def evaluate(command, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == str(gpu)
        assert not any(flag in command for flag in ("--num-shards", "--shard-index", "--merge-shards"))
        folder = tmp_path / "outputs" / arm
        folder.mkdir()
        (folder / "summary.json").write_text("{}")
        return 0

    subprocess.call.side_effect = evaluate
    namespace["_run_job"](gpu, arm, ["--skip-rl", "--arctic-published"])
    subprocess.Popen.assert_not_called()
    assert namespace["status"][arm]["state"] == "done"


def test_notebook_no_gpu_fails_clearly(tmp_path):
    with pytest.raises(AssertionError, match="visible CUDA GPU"):
        _runner(tmp_path, 0)


def test_notebook_stale_summary_cannot_produce_pass(tmp_path, capsys):
    outputs = tmp_path / "outputs"
    folder = outputs / BASE_FOLDER
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({"arms": {BASE_TAG: {"n": 135}}}))
    (folder / f"predictions_{BASE_TAG}.jsonl").write_text("{}\n" * 135)
    shutil_mock = Mock(make_archive=Mock(return_value="archive"))
    namespace = dict(
        ARMS=[(BASE_TAG, BASE_FOLDER, BASE_TAG, [])], OUT=str(outputs),
        status={BASE_FOLDER: {"state": "FAILED"}}, os=Mock(path=Mock(isfile=os.path.isfile, getsize=lambda _: 0)),
        json=json, shutil=shutil_mock,
    )
    with pytest.raises(RuntimeError, match="batch incomplete"):
        exec(compile(_sources()[8], "summary", "exec"), namespace)
    output = capsys.readouterr().out
    assert "SPIDER2_BATCH_RESULT PARTIAL" in output and "SPIDER2_BATCH_RESULT PASS" not in output
