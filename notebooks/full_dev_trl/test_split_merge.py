import json, os, random, shutil, tempfile, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trl_split_merge as m
dev = [{"db_id": "d%d" % (i % 7), "question": "q%d" % i, "query": "select %d" % i} for i in range(1034)]
ids = m.dev_rows(dev)
a, b = m.split_halves(ids)
assert len(a) == 517 and len(b) == 517 and a[-1]["index"] == 516 and b[0]["index"] == 517 and b[-1]["index"] == 1033
assert [e["index"] for e in a + b] == list(range(1034))
odd = m.split_halves(ids[:11]); assert [len(x) for x in odd] == [6, 5]
tmp = tempfile.mkdtemp()
random.seed(1)
def fake(rows, tag, d):
    os.makedirs(d)
    with open(f"{d}/predictions_{tag}.jsonl", "w") as f:
        for i, e in enumerate(rows):
            ok = random.random() < .65; ex = ok or random.random() < .5
            f.write(json.dumps({"tag": tag, "i": i, "index": e["index"], "rows_match": ok, "exec_ok": ex, "format": 1.0, "ladder": 5.0 if ok else 3.0}) + "\n")
    json.dump({"arms": {tag: {"model": "m", "adapter": "x", "n": len(rows), "seconds": 1.0, "execution_accuracy": 0.5}}}, open(f"{d}/summary.json", "w"))
fake(a, "t", f"{tmp}/h0"); fake(b, "t", f"{tmp}/h1")
arm = m.merge_arm([f"{tmp}/h0", f"{tmp}/h1"], "t", f"{tmp}/out", list(range(1034)))
rows = m.read_jsonl(f"{tmp}/out/predictions_t.jsonl")
assert len(rows) == 1034 and [r["i"] for r in rows] == list(range(1034))
assert arm["correct"] == sum(r["rows_match"] for r in rows)
print("merge ok", arm["n"], arm["correct"], round(arm["execution_accuracy"], 4))
# missing row must fail
lines = open(f"{tmp}/h1/predictions_t.jsonl").read().splitlines()
open(f"{tmp}/h1/predictions_t.jsonl", "w").write("\n".join(lines[:-1]) + "\n")
try:
    m.merge_arm([f"{tmp}/h0", f"{tmp}/h1"], "t", f"{tmp}/out2", list(range(1034))); raise SystemExit("FAIL: missing not caught")
except AssertionError as e:
    print("missing row caught:", str(e)[:60])
# config patch
os.makedirs(f"{tmp}/r/configs"); open(f"{tmp}/r/configs/default.yaml", "w").write("data:\n  slice_file: data/slice_300.json\n  x: 1\n")
m.point_config_at(f"{tmp}/r", "data/h0.json"); print(open(f"{tmp}/r/configs/default.yaml").read())
shutil.rmtree(tmp); print("ALL OK")
