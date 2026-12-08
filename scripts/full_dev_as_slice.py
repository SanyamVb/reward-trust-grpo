"""Write every Spider dev row as a slice-format file (same keys/order as data/slice_300.json).

The retry eval (run.py eval --retry) only reads paths.slice_file and rejects --full-dev,
so pointing configs/default.yaml data.slice_file at this file runs the retry on full dev.
"""
import json, sys
dev_json, slice_300, out = sys.argv[1:4]
dev = json.load(open(dev_json))
s = json.load(open(slice_300))
ids = [{"index": i, "db_id": r["db_id"], "question": r["question"], "query": r["query"]} for i, r in enumerate(dev)]
by_idx = {e["index"]: e for e in ids}
bad = [e["index"] for e in s["ids"] if by_idx.get(e["index"]) != e]
assert not bad, f"slice_300 rows differ from dev.json at {bad[:5]}"
obj = {"source": "Spider dev (official order in T2S_DATA/dev.json), ALL rows = full dev",
       "t2s_data": s.get("t2s_data"), "seed": None, "n": len(ids),
       "stratification": "none (full dev)", "indices": [e["index"] for e in ids], "ids": ids}
json.dump(obj, open(out, "w"), indent=1)
print(f"wrote {out}: {len(ids)} rows; all {len(s['ids'])} slice_300 rows identical to dev.json")
