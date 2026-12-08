"""Split Spider dev into two slice-format files and merge two half-runs back (stdlib only)."""
import json, os, re


def dev_rows(dev):
    return [{"index": i, "db_id": r["db_id"], "question": r["question"], "query": r["query"]}
            for i, r in enumerate(dev)]


def split_halves(ids, n_parts=2):
    """Deterministic contiguous split by dev index: first ceil(n/2) rows, then the rest."""
    half = -(-len(ids) // n_parts)
    return [ids[k * half:(k + 1) * half] for k in range(n_parts)]


def slice_obj(rows, source):
    return {"source": source, "t2s_data": None, "seed": None, "n": len(rows),
            "stratification": "none", "indices": [e["index"] for e in rows], "ids": rows}


def point_config_at(root, rel_path):
    p = f"{root}/configs/default.yaml"
    txt = open(p).read()
    new, n = re.subn(r"(?m)^(\s*slice_file:\s*)\S+\s*$", lambda m: m.group(1) + rel_path, txt)
    assert n == 1, f"expected one slice_file line, replaced {n}"
    open(p, "w").write(new)


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def merge_arm(half_dirs, tag, out_dir, expected_indices):
    """Merge predictions_<tag>.jsonl from the half dirs into out_dir, in dev order.

    Raises if any index is missing or duplicated. Returns the merged summary dict.
    """
    rows = []
    for d in half_dirs:
        rows += read_jsonl(f"{d}/predictions_{tag}.jsonl")
    got = [r["index"] for r in rows]
    assert len(got) == len(set(got)), "duplicate indices across halves"
    missing = sorted(set(expected_indices) - set(got))
    extra = sorted(set(got) - set(expected_indices))
    assert not missing and not extra, f"missing {missing[:5]}.. ({len(missing)}), extra {extra[:5]}"
    rows.sort(key=lambda r: r["index"])
    assert [r["index"] for r in rows] == list(expected_indices), "not in dev order"
    for r in rows:
        r["i"] = r["index"]          # same convention as the c13 full-dev files: i == dev index
    n = len(rows)
    sums = [json.load(open(f"{d}/summary.json"))["arms"][tag] for d in half_dirs
            if os.path.isfile(f"{d}/summary.json")]
    arm = {
        "tag": tag,
        "model": sums[0]["model"] if sums else None,
        "adapter": [s.get("adapter") for s in sums],
        "n": n,
        "correct": sum(bool(r["rows_match"]) for r in rows),
        "execution_accuracy": sum(bool(r["rows_match"]) for r in rows) / n,
        "exec_ok_rate": sum(bool(r["exec_ok"]) for r in rows) / n,
        "format_rate": sum(r["format"] > 0 for r in rows) / n,
        "valid_wrong_rate": sum(bool(r["exec_ok"]) and not r["rows_match"] for r in rows) / n,
        "mean_ladder": sum(r["ladder"] for r in rows) / n,
        "half_seconds": [s.get("seconds") for s in sums],
        "half_n": [s.get("n") for s in sums],
        "half_accuracy": [s.get("execution_accuracy") for s in sums],
        "versions": sums[0].get("versions") if sums else None,
        "gpu": [s.get("gpu") for s in sums],
        "predictions": f"{out_dir}/predictions_{tag}.jsonl",
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/predictions_{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    report = {"chunk": "C13", "rows": "full_dev", "n": n, "split": "2 halves by dev index (GPU0 first half, GPU1 second half)",
              "arms": {tag: arm}}
    json.dump(report, open(f"{out_dir}/summary.json", "w"), indent=2)
    return arm
