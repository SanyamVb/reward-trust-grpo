"""SFT tokenisation, label masking and padding (CPU only, stub tokenizer)."""

from __future__ import annotations

import pytest

from rl.ops.c5_grpo import _prompt_token_count, assert_rows_match_holdout, usable_action
from rl.ops.sft import IGNORE_INDEX, SFT_ARMS, build_sft_examples, normalize_arm, pad_batch, to_sft_example

PROMPT = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "q"},
]
END = "</s>"


class StubTokenizer:
    """One token per character; ChatML-like template with an end marker per turn."""

    gen_marker = "<assistant>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}{END}" for m in messages)
        if add_generation_prompt:
            text += self.gen_marker
        if tokenize:
            return [ord(ch) for ch in text]
        return text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}


class UnstableTokenizer(StubTokenizer):
    """Generation prompt differs from how a finished assistant turn is rendered."""

    gen_marker = "<gen>"


class DictTokenizer(StubTokenizer):
    """Mimics transformers versions whose template call returns a BatchEncoding."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        out = super().apply_chat_template(messages, tokenize, add_generation_prompt)
        if tokenize:
            return {"input_ids": out, "attention_mask": [1] * len(out)}
        return out


def _text(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids)


def test_labels_cover_only_sql_and_end_token() -> None:
    ex = to_sft_example(StubTokenizer(), PROMPT, "SELECT 1", max_length=500)
    assert ex is not None
    prompt_text = f"<system>sys{END}<user>q{END}<assistant>"
    n_prompt = len(prompt_text)
    assert _text(ex["input_ids"]) == prompt_text + "SELECT 1" + END
    assert ex["labels"][:n_prompt] == [IGNORE_INDEX] * n_prompt
    assert _text(ex["labels"][n_prompt:]) == "SELECT 1" + END
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])


def test_too_long_example_is_dropped_not_truncated() -> None:
    assert to_sft_example(StubTokenizer(), PROMPT, "SELECT 1", max_length=10) is None
    rows = [
        {"prompt": PROMPT, "gold_sql": "SELECT 1"},
        {"prompt": PROMPT, "gold_sql": "SELECT " + "x" * 200},
    ]
    examples, dropped = build_sft_examples(StubTokenizer(), rows, max_length=80)
    assert len(examples) == 1
    assert dropped == 1


def test_unstable_template_raises() -> None:
    with pytest.raises(ValueError, match="prefix-stable"):
        to_sft_example(UnstableTokenizer(), PROMPT, "SELECT 1", max_length=500)


def test_pad_batch_masks_padding() -> None:
    feats = [
        {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [IGNORE_INDEX, 6, 7]},
        {"input_ids": [5], "attention_mask": [1], "labels": [5]},
    ]
    batch = pad_batch(feats, pad_token_id=0)
    assert batch["input_ids"] == [[5, 6, 7], [5, 0, 0]]
    assert batch["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"] == [[IGNORE_INDEX, 6, 7], [5, IGNORE_INDEX, IGNORE_INDEX]]


def test_arm_presets() -> None:
    matched = SFT_ARMS["matched"]
    assert (matched["limit"], matched["max_steps"], matched["batch_size"], matched["grad_accum"]) == (128, 200, 1, 1)
    assert matched["skip"] == 0
    alltrain = SFT_ARMS["alltrain"]
    assert alltrain["limit"] is None and alltrain["max_steps"] is None and alltrain["epochs"] == 1.0
    heldout = SFT_ARMS["heldout"]
    assert heldout["skip"] == 128 and heldout["limit"] is None and heldout["epochs"] == 1.0
    assert (heldout["batch_size"], heldout["grad_accum"]) == (1, 16)
    assert normalize_arm(" Matched ") == "matched"
    assert normalize_arm("heldout") == "heldout"
    with pytest.raises(ValueError):
        normalize_arm("full")


def test_usable_action_holds_out_then_keeps() -> None:
    actions = []
    kept = 0
    for i in range(10):
        action = usable_action(i, skip=3, kept=kept, limit=4)
        actions.append(action)
        if action == "keep":
            kept += 1
        if action == "stop":
            break
    assert actions == ["holdout"] * 3 + ["keep"] * 4 + ["stop"]


def test_holdout_match_requires_same_order() -> None:
    rows = [
        {"db_id": "farm", "question": "q1", "gold_sql": "SELECT 1"},
        {"db_id": "farm", "question": "q2", "gold_sql": "SELECT 2"},
    ]
    assert_rows_match_holdout(rows, rows)
    with pytest.raises(RuntimeError, match="held out"):
        assert_rows_match_holdout(list(reversed(rows)), rows)


def test_prompt_token_count_handles_list_and_dict() -> None:
    expected = len(f"<system>sys{END}<user>q{END}<assistant>")
    assert _prompt_token_count(StubTokenizer(), PROMPT) == expected
    assert _prompt_token_count(DictTokenizer(), PROMPT) == expected
