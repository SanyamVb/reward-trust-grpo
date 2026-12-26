#!/usr/bin/env python3
"""Single entrypoint for local, Kaggle and Colab (`python run.py <cmd>`).

Each subcommand calls one module under rl/ops/.

Usage:
  python run.py setup --gpu
  python run.py test
  python run.py c4 --smoke
  python run.py paths
  python run.py profile --dataset spider2-lite
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LAWSON_SRC = ROOT / "vendor" / "Text-to-SQL-Finetune" / "src"
if LAWSON_SRC.is_dir() and str(LAWSON_SRC) not in sys.path:
    sys.path.insert(0, str(LAWSON_SRC))


def _paths():
    from rl.paths import load_config, resolve_paths

    return resolve_paths(load_config())


def cmd_paths(_args: argparse.Namespace) -> None:
    from rl.paths import on_kaggle

    p = _paths()
    print(f"on_kaggle={on_kaggle()}")
    print(f"repo={p.repo}")
    print(f"spider_data={p.spider_data}")
    print(f"spider_eval={p.spider_eval}")
    print(f"slice={p.slice_file} exists={p.slice_file.is_file()}")
    print(f"outputs={p.outputs}")
    print(f"vendor_lawson={p.vendor_lawson} exists={p.vendor_lawson.is_dir()}")


def cmd_setup(args: argparse.Namespace) -> None:
    from rl.ops.setup_data import run_setup

    run_setup(
        _paths(),
        gpu=args.gpu,
        skip_deps=args.skip_deps,
        refresh_slice=args.refresh_slice,
        with_evaluator=not args.no_evaluator,
        unsloth=args.unsloth,
    )


def cmd_test(args: argparse.Namespace) -> None:
    target = args.target or "tests"
    cmd = [sys.executable, "-m", "pytest", target, "-q"]
    print("+", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


def cmd_c4(args: argparse.Namespace) -> None:
    from rl.ops.c4_infer import run_c4

    run_c4(_paths(), smoke=not args.main, max_new_tokens=args.max_new_tokens)


def cmd_c5(args: argparse.Namespace) -> None:
    from rl.ops.c5_grpo import run_c5

    run_c5(
        _paths(),
        smoke=not args.main,
        max_steps=args.max_steps,
        num_generations=args.num_generations,
        limit=args.limit,
    )


def cmd_train(args: argparse.Namespace) -> None:
    # Callers: CLI `python run.py train --mode short|main|ablation`.
    from rl.ops.c5_grpo import run_c6_short, run_c8_ablation, run_grpo

    smoke = not args.main
    if args.mode in ("sft-matched", "sft-alltrain"):
        # C13: LoRA SFT baseline on gold SQL. Always Unsloth; --stack is not consulted.
        from rl.ops.sft import run_sft

        print("SFT modes always use the Unsloth stack (LoRA only)")
        run_sft(
            _paths(),
            arm=args.mode.removeprefix("sft-"),
            smoke=smoke,
            max_steps=args.max_steps,
        )
        return
    stack = args.stack
    if stack != "trl" and args.mode != "main":
        print(f"--stack {stack} is only wired for --mode main")
        raise SystemExit(2)
    if args.mode == "short":
        run_c6_short(
            _paths(),
            smoke=smoke,
            max_steps=args.max_steps,
            num_generations=args.num_generations,
            limit=args.limit,
        )
        return
    if args.mode == "main":
        # Second stack gets its own output folder so it never overwrites c7_main.
        if stack == "unsloth":
            run_name = "c10_unsloth_smoke" if smoke else "c10_unsloth_main"
            chunk = "C10"
        else:
            run_name = "c7_main_smoke" if smoke else "c7_main"
            chunk = "C7"
        run_grpo(
            _paths(),
            smoke=smoke,
            max_steps=args.max_steps or 200,
            num_generations=args.num_generations,
            limit=args.limit,
            run_name=run_name,
            chunk=chunk,
            save_adapter=True,
            stack=stack,
        )
        return
    if args.mode == "ablation":
        # C8: ladder vs binary+format, matched completion budget (default 0.5B).
        run_c8_ablation(
            _paths(),
            smoke=smoke,
            max_steps=args.max_steps,
            num_generations=args.num_generations,
            limit=args.limit,
        )
        return
    print(f"unknown train mode: {args.mode}")
    raise SystemExit(2)


def cmd_eval(args: argparse.Namespace) -> None:
    # Callers: CLI `python run.py eval [--main] [--retry]`.
    from pathlib import Path

    adapter = Path(args.adapter) if args.adapter else None
    retry = getattr(args, "retry", False)
    dataset = getattr(args, "dataset", "spider")
    if args.seed_predictions and not (args.arctic_published and retry and not args.published_base_3b):
        print("--seed-predictions requires --arctic-published --retry (not --published-base-3b)")
        raise SystemExit(2)
    if args.published_base_3b and not args.arctic_published:
        print("--published-base-3b requires --arctic-published")
        raise SystemExit(2)
    if (args.num_shards != 1 or args.shard_index != 0 or args.merge_shards is not None) and dataset != "spider2-lite":
        print("Shard options require --dataset spider2-lite")
        raise SystemExit(2)
    if args.arctic_published and (
        dataset != "spider2-lite" or (retry and args.published_base_3b) or args.plan or args.retrieve != "off"
        or adapter is not None or args.skip_base or args.join_keys or args.schema_style != "keys"
        or args.values not in (0, 2) or args.batch_size != 1
    ):
        print("--arctic-published requires --dataset spider2-lite, batch size 1 and fixed schema "
              "(2 values); incompatible with --published-base-3b --retry, --plan, --retrieve lexical, --adapter, "
              "--skip-base, --join-keys or --schema-style columns")
        raise SystemExit(2)
    if args.plan and (dataset != "spider2-lite" or not retry):
        print("--plan requires --dataset spider2-lite --retry")
        raise SystemExit(2)
    if args.plan_max_new_tokens < 1:
        print("--plan-max-new-tokens must be at least 1")
        raise SystemExit(2)
    if args.feedback != "error" and not retry:
        print("--feedback only applies with --retry")
        raise SystemExit(2)
    if dataset != "spider2-lite" and (args.schema_style != "keys" or args.join_keys):
        print("--schema-style and --join-keys only apply with --dataset spider2-lite")
        raise SystemExit(2)
    if dataset != "spider2-lite" and args.retrieve != "off":
        print("--retrieve only applies with --dataset spider2-lite")
        raise SystemExit(2)
    if args.retrieve_k < 1:
        print("--retrieve-k must be at least 1")
        raise SystemExit(2)
    if dataset == "spider2-lite":
        if retry and args.batch_size != 1:
            print("--batch-size is not supported with --retry")
            raise SystemExit(2)
        from rl.ops.spider2_eval import run_spider2_eval

        run_spider2_eval(
            _paths(),
            spider2_dir=args.spider2_dir,
            arctic_published=args.arctic_published,
            published_base_3b=args.published_base_3b,
            seed_predictions=args.seed_predictions,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
            merge_shards=args.merge_shards,
            smoke=not args.main,
            limit=args.limit,
            adapter=adapter,
            skip_base=args.skip_base,
            skip_rl=args.skip_rl,
            out_name=args.name,
            tag=args.tag,
            batch_size=args.batch_size,
            value_samples=args.values,
            retry=retry,
            plan=args.plan,
            plan_max_new_tokens=args.plan_max_new_tokens,
            max_turns=args.max_turns,
            feedback=args.feedback,
            schema_style=args.schema_style,
            join_keys=args.join_keys,
            retrieve_mode=args.retrieve,
            retrieve_k=args.retrieve_k,
            profile_dir=Path(args.profile_dir) if args.profile_dir else None,
        )
        return
    if retry:
        if args.full_dev or args.batch_size != 1:
            print("--full-dev and --batch-size are not supported with --retry")
            raise SystemExit(2)
        from rl.ops.retry_eval import run_retry_eval

        run_retry_eval(
            _paths(),
            smoke=not args.main,
            limit=args.limit,
            adapter=adapter,
            max_turns=args.max_turns,
            skip_base=args.skip_base,
            skip_rl=args.skip_rl,
            out_name=args.name,
            tag=args.tag,
            value_samples=args.values,
            feedback=args.feedback,
        )
        return

    from rl.ops.c9_eval import run_c9

    run_c9(
        _paths(),
        smoke=not args.main,
        limit=args.limit,
        adapter=adapter,
        skip_base=args.skip_base,
        skip_rl=args.skip_rl,
        out_name=args.name,
        tag=args.tag,
        full_dev=args.full_dev,
        batch_size=args.batch_size,
        value_samples=args.values,
    )


def cmd_compare(args: argparse.Namespace) -> None:
    # Callers: CLI `python run.py compare --arm NAME=FILE ...` (local, no GPU).
    from rl.ops.compare import run_compare

    run_compare(_paths(), args.arm, out_name=args.name, train_specs=args.train)


def cmd_profile(args: argparse.Namespace) -> None:
    # Callers: CLI `python run.py profile --dataset spider2-lite` (local, no GPU).
    from rl.ops.db_profiles import PROFILE_SUBDIR, run_profiles

    profile_dir = Path(args.profile_dir) if args.profile_dir else _paths().outputs / PROFILE_SUBDIR
    run_profiles(profile_dir, dataset=args.dataset, spider2_dir=args.spider2_dir)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Reward-Trust GRPO — one command for Kaggle/local",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("paths", help="Print resolved paths")
    sp.set_defaults(func=cmd_paths)

    sp = sub.add_parser("setup", help="Install deps + download Spider")
    sp.add_argument("--gpu", action="store_true", help="Also pip install requirements-kaggle.txt")
    sp.add_argument("--unsloth", action="store_true", help="Also install Unsloth (second training stack)")
    sp.add_argument("--skip-deps", action="store_true")
    sp.add_argument("--refresh-slice", action="store_true", help="Rebuild slice_300 + empty-gold")
    sp.add_argument("--no-evaluator", action="store_true")
    sp.set_defaults(func=cmd_setup)

    sp = sub.add_parser("test", help="Run pytest (C2/C3)")
    sp.add_argument("target", nargs="?", default="tests")
    sp.set_defaults(func=cmd_test)

    sp = sub.add_parser("c4", help="Load model + one greedy completion")
    g4 = sp.add_mutually_exclusive_group()
    g4.add_argument("--smoke", action="store_true", help="0.5B (default if neither flag)")
    g4.add_argument("--main", action="store_true", help="3B 4-bit instead of smoke")
    sp.add_argument("--max-new-tokens", type=int, default=None)
    sp.set_defaults(func=cmd_c4)

    sp = sub.add_parser("c5", help="One GRPO optimizer step")
    g5 = sp.add_mutually_exclusive_group()
    g5.add_argument("--smoke", action="store_true", help="0.5B (default if neither flag)")
    g5.add_argument("--main", action="store_true", help="3B instead of smoke")
    sp.add_argument("--max-steps", type=int, default=1)
    sp.add_argument("--num-generations", type=int, default=None, help="Group size G (default 4 smoke / 8 main)")
    sp.add_argument("--limit", type=int, default=16, help="Max train prompts to load")
    sp.set_defaults(func=cmd_c5)

    sp = sub.add_parser("train", help="Short/main RL, ablation, or LoRA SFT baseline")
    sp.add_argument(
        "--mode",
        choices=["short", "main", "ablation", "sft-matched", "sft-alltrain"],
        default="short",
        help="sft-matched: SFT on the 128 RL questions; sft-alltrain: SFT on all train questions",
    )
    gt = sp.add_mutually_exclusive_group()
    gt.add_argument("--smoke", action="store_true", help="0.5B (default if neither flag)")
    gt.add_argument("--main", action="store_true", help="3B instead of 0.5B smoke")
    sp.add_argument("--max-steps", type=int, default=None, help="Override steps (short default 30)")
    sp.add_argument("--num-generations", type=int, default=None)
    sp.add_argument("--limit", type=int, default=128, help="Max train prompts to load")
    sp.add_argument(
        "--stack",
        choices=["trl", "unsloth"],
        default="trl",
        help="Training stack for --mode main (same reward, rows, seed, steps, G)",
    )
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("eval", help="Held-out slice eval (+ optional DB-error retry)")
    ge = sp.add_mutually_exclusive_group()
    ge.add_argument("--smoke", action="store_true", help="0.5B (default if neither flag)")
    ge.add_argument("--main", action="store_true", help="3B (+ C7 adapter) instead of smoke")
    sp.add_argument("--limit", type=int, default=None, help="Only first N slice rows (smoke-friendly)")
    sp.add_argument(
        "--adapter",
        default=None,
        help="LoRA adapter dir (default: outputs/c7_main/adapter if present)",
    )
    sp.add_argument("--skip-base", action="store_true", help="Only eval RL adapter arm")
    sp.add_argument("--skip-rl", action="store_true", help="Only eval base model arm")
    sp.add_argument("--arctic-published", action="store_true",
                    help="Spider2-lite: published Arctic prompt, default Arctic-Text2SQL-R1-7B (implies --skip-rl)")
    sp.add_argument("--published-base-3b", action="store_true",
                    help="With --arctic-published: use Qwen2.5-Coder-3B-Instruct without an adapter")
    sp.add_argument("--seed-predictions", default=None,
                    help="Arctic published retry only: reuse validated turn-1 predictions JSONL")
    sp.add_argument("--num-shards", type=int, default=1, help="Spider2-lite: strided task shard count")
    sp.add_argument("--shard-index", type=int, default=0, help="Spider2-lite: zero-based shard index")
    sp.add_argument("--merge-shards", type=int, default=None,
                    help="Spider2-lite: validate and merge N completed shards without loading a model")
    sp.add_argument(
        "--retry",
        action="store_true",
        help="Self-correction: retry on parse/DB error (up to --max-turns), base vs RL",
    )
    sp.add_argument("--max-turns", type=int, default=3, help="Max attempts when --retry")
    sp.add_argument("--plan", action="store_true", help="Plan once before Spider2 SQL retries")
    sp.add_argument("--plan-max-new-tokens", type=int, default=128, help="Token limit for --plan")
    sp.add_argument(
        "--feedback",
        choices=["error", "hints", "hints_empty", "bind"],
        default="error",
        help="What --retry sends back: error = the SQLite error (default, the published "
        "runs); hints = the error plus a schema hint such as which table holds a missing "
        "column; hints_empty = hints, and a query that returns no rows is also retried; "
        "bind = hints_empty, and every unresolved column is listed at once with its "
        "owning table, alias, or join",
    )
    sp.add_argument(
        "--schema-style",
        choices=["keys", "columns"],
        default="keys",
        help="spider2-lite prompt schema: keys = one line per table (default, the published "
        "prompt); columns = one line per column with its join key and --values examples of "
        "every type",
    )
    sp.add_argument(
        "--join-keys",
        action="store_true",
        help="spider2-lite: add join keys inferred from column names and values to the prompt",
    )
    sp.add_argument(
        "--retrieve",
        choices=["off", "lexical"],
        default="off",
        help="spider2-lite: lexical = lead the prompt with the columns and joins retrieved for "
        "the question and the whole external document, then the schema; bind feedback also "
        "suggests the retrieved columns (default off, the published prompt)",
    )
    sp.add_argument(
        "--retrieve-k", type=int, default=12, metavar="K", help="Columns retrieved per question (default 12)"
    )
    sp.add_argument(
        "--profile-dir",
        default=None,
        help="--retrieve: cache folder for <db>.json profiles, built on first use (default outputs/profiles)",
    )
    sp.add_argument(
        "--name",
        default=None,
        help="Output folder under outputs/ (default c9_eval, or retry_eval with --retry)",
    )
    sp.add_argument(
        "--tag",
        default="rl",
        help="Name of the adapter arm in file names, e.g. sft_matched (default rl)",
    )
    sp.add_argument(
        "--full-dev",
        action="store_true",
        help="Score all of Spider dev (1,034) instead of the 300 slice",
    )
    sp.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Prompts per generate call (default 1, as the published runs; larger is faster "
        "but padding can change a few completions)",
    )
    sp.add_argument(
        "--values",
        type=int,
        default=0,
        metavar="K",
        help="Training-free grounding: show up to K stored values per text column in the "
        "prompt (default 0, the published prompt)",
    )
    sp.add_argument(
        "--dataset",
        choices=["spider", "spider2-lite"],
        default="spider",
        help="Evaluation benchmark: spider (default) or spider2-lite (135 SQLite local* tasks)",
    )
    sp.add_argument(
        "--spider2-dir",
        default=None,
        help="Path to Spider 2.0-Lite SQLite dataset root (auto-detects Kaggle input or $SPIDER2_HOME)",
    )
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("compare", help="Compare arms from prediction files (local, no GPU)")
    sp.add_argument(
        "--arm",
        action="append",
        required=True,
        metavar="NAME=FILE",
        help="Arm name and predictions file relative to outputs/; repeat per arm, first is the reference",
    )
    sp.add_argument(
        "--train",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Training run folder under outputs/ for an arm (reads its metadata.json for time and memory)",
    )
    sp.add_argument("--name", default="c13_compare", help="Output folder under outputs/")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("profile", help="Build cached per-database profiles (local, no GPU)")
    sp.add_argument("--dataset", choices=["spider2-lite"], default="spider2-lite")
    sp.add_argument(
        "--spider2-dir",
        default=None,
        help="Path to Spider 2.0-Lite SQLite dataset root (auto-detects Kaggle input or $SPIDER2_HOME)",
    )
    sp.add_argument(
        "--profile-dir",
        default=None,
        help="Cache folder for <db>.json profiles (default outputs/profiles)",
    )
    sp.set_defaults(func=cmd_profile)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
