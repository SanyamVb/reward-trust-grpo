#!/usr/bin/env bash
# Compact status for sanyamverma03/notebook042b1f05ab (reward-trust GRPO).
# Uses the venv kaggle binary (avoids hanging on `source activate` if macOS
# file-access prompts are pending). Loads KAGGLE_* from the project .env
# without printing secret values. API calls are bounded by TIMEOUT seconds.
set -euo pipefail

KERNEL="${KERNEL:-sanyamverma03/notebook042b1f05ab}"
RL_DIR="${RL_DIR:-/Users/sanyamv/Desktop/RL}"
ENV_FILE="${ENV_FILE:-/Users/sanyamv/orca/workspaces/kaggle.gemma.coding.agent/Kaggle-Hackathon/.env}"
KAGGLE="${KAGGLE:-$RL_DIR/.venv-kaggle/bin/kaggle}"
TIMEOUT_BIN="${TIMEOUT_BIN:-/opt/homebrew/bin/timeout}"
TIMEOUT="${TIMEOUT:-60}"
OUT_DIR="${OUT_DIR:-/tmp/kgl}"

if [[ ! -x "$KAGGLE" ]]; then
  echo "ERROR: kaggle CLI not found at $KAGGLE" >&2
  exit 1
fi
if [[ ! -x "$TIMEOUT_BIN" ]]; then
  echo "ERROR: timeout not found at $TIMEOUT_BIN" >&2
  exit 1
fi

# Load env vars from the dotenv file into this shell without echoing values.
if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
  if [[ -n "${KAGGLE_API_TOKEN:-}" ]]; then
    export KAGGLE_API_TOKEN
  fi
fi

echo "=== kaggle status $(date '+%Y-%m-%d %H:%M:%S %Z') ==="
echo "kernel: $KERNEL"
echo "cli: $($KAGGLE --version 2>/dev/null || echo unknown)"

echo
echo "=== kernels list -m (matching row) ==="
if ! LIST_OUT="$($TIMEOUT_BIN -v "$TIMEOUT" "$KAGGLE" kernels list -m --page-size 20)"; then
  echo "ERROR: kernels list failed or timed out after ${TIMEOUT}s"
  echo "$LIST_OUT"
else
  echo "$LIST_OUT" | awk 'NR==1 || NR==2 || $0 ~ kernel' kernel="${KERNEL##*/}"
fi

echo
echo "=== kernels status ==="
if ! $TIMEOUT_BIN -v "$TIMEOUT" "$KAGGLE" kernels status "$KERNEL"; then
  echo "(status command failed; interactive sessions often 404 here)"
fi

echo
echo "=== kernels pull ==="
mkdir -p "$OUT_DIR"
if ! $TIMEOUT_BIN -v "$TIMEOUT" "$KAGGLE" kernels pull "$KERNEL" -p "$OUT_DIR" -m; then
  echo "ERROR: kernels pull failed or timed out after ${TIMEOUT}s"
  exit 1
fi

# Parse the downloaded notebook. Never prints env/token values.
python3 - "$OUT_DIR" "$KERNEL" << 'PY'
import json, os, re, sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

out_dir = Path(sys.argv[1])
kernel = sys.argv[2]
IST = timezone(timedelta(hours=5, minutes=30))
now = datetime.now(IST)

nb_path = next(out_dir.glob("*.ipynb"), None)
meta_path = out_dir / "kernel-metadata.json"
if not nb_path:
    print("ERROR: no .ipynb in", out_dir)
    sys.exit(1)

def src_of(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s

def strip_ansi(s):
    return re.sub(r"\x1b\[[0-9;]*[mK]", "", s)

def outs_of(c):
    parts, errs = [], []
    for o in c.get("outputs") or []:
        ot = o.get("output_type")
        if ot == "stream":
            t = o.get("text", "")
            parts.append("".join(t) if isinstance(t, list) else str(t))
        elif ot in ("execute_result", "display_data"):
            t = (o.get("data") or {}).get("text/plain", "")
            parts.append("".join(t) if isinstance(t, list) else str(t))
        elif ot == "error":
            en, em = o.get("ename", ""), o.get("evalue", "")
            tb = o.get("traceback") or []
            tb_s = "\n".join(tb) if isinstance(tb, list) else str(tb)
            errs.append(f"{en}: {em}")
            parts.append(tb_s)
    return strip_ansi("\n".join(parts)), errs

nb = json.loads(nb_path.read_text())
cells = nb.get("cells") or []
print(f"\n=== notebook {nb_path.name}  cells={len(cells)}  bytes={nb_path.stat().st_size} ===")
print(f"pulled at: {now.strftime('%Y-%m-%d %H:%M:%S IST')}")
print("note: API pull is the last saved draft, not a live kernel RAM snapshot.")

if meta_path.exists():
    meta = json.loads(meta_path.read_text())
    print("metadata:", {k: meta.get(k) for k in ("id", "title", "enable_gpu", "enable_internet", "machine_shape")})

# timestamps inside outputs (e.g. nvidia-smi header)
ts_hits = []
for i, c in enumerate(cells):
    out, _ = outs_of(c)
    for m in re.finditer(r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+\w+\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+\d{4}", out):
        ts_hits.append((i, m.group(0)))
if ts_hits:
    print("timestamps found in cell outputs:")
    for i, t in ts_hits:
        print(f"  cell {i}: {t}  (Kaggle VMs are typically UTC)")

print("\n=== last 8 cells ===")
n = len(cells)
for i, c in enumerate(cells[-8:], start=max(0, n - 8)):
    src = " | ".join(line.rstrip() for line in src_of(c).strip().splitlines()[:6])
    if len(src) > 220:
        src = src[:220] + "..."
    out, errs = outs_of(c)
    tail = out[-400:].replace("\n", " | ") if out else "<none>"
    err = f"  ERRORS={errs}" if errs else ""
    print(f"cell {i} type={c.get('cell_type')} exec={c.get('execution_count')}")
    print(f"  SRC: {src or '<empty>'}")
    print(f"  OUT tail: {tail}{err}")

print("\n=== (a) stack_compare zip ===")
zip_hits = []
for i, c in enumerate(cells):
    blob = src_of(c) + "\n" + outs_of(c)[0]
    if "stack_compare" in blob or re.search(r"make_archive|\.zip", blob):
        zips = re.findall(r"/kaggle/working/[^\s'\"\\]+\.zip", blob)
        if "stack_compare" in blob or zips:
            zip_hits.append((i, c.get("execution_count"), zips, "stack_compare" in blob))
if any(h[3] for h in zip_hits):
    for i, ex, zips, _ in zip_hits:
        if "stack_compare" in str(zips) or True:
            pass
    sc = [h for h in zip_hits if h[3]]
    print("stack_compare mentioned in cells:", [(h[0], h[1], h[2]) for h in sc])
else:
    print("stack_compare.zip: NOT found in any cell source or output.")
    printed = [h for h in zip_hits if h[2]]
    if printed:
        print("other /kaggle/working zips referenced:")
        for i, ex, zips, _ in printed:
            print(f"  cell {i} exec={ex}: {zips}")

print("\n=== (b) c7_trl_rerun_eval ===")
found = False
for i, c in enumerate(cells):
    src, (out, errs) = src_of(c), outs_of(c)
    if "c7_trl_rerun_eval" in src or "c7_trl_rerun_eval" in out:
        found = True
        acc = re.findall(r'"execution_accuracy":\s*([0-9.]+)', out)
        prog = re.findall(r"\[rl\]\s*(\d+)/(\d+)\s+ex=([0-9.]+)", out)
        last = prog[-1] if prog else None
        done = "execution_accuracy" in out or "summary.json" in out
        print(f"cell {i} exec={c.get('execution_count')} (None usually means still running or not finished at last save)")
        print(f"  finished_in_saved_output={done}  errors={errs or 'none'}")
        if acc:
            print(f"  execution_accuracy={acc}")
        if last:
            print(f"  last progress: {last[0]}/{last[1]} ex={last[2]}  (progress lines={len(prog)})")
        if not done and last:
            print("  no final execution_accuracy in the saved draft")
if not found:
    print("c7_trl_rerun_eval cell not found in the saved draft")

print("\n=== (c) error outputs ===")
any_err = False
for i, c in enumerate(cells):
    out, errs = outs_of(c)
    traces = "Traceback" in out or "ImportError" in out or "Error:" in out
    if errs or (traces and c.get("execution_count") is not None):
        # skip mere progress that doesn't look like a crash
        if errs or "Traceback" in out or "ImportError" in out:
            any_err = True
            snippet = ""
            if errs:
                snippet = "; ".join(errs)
            else:
                m = re.search(r"(ImportError|Error|Exception):[^\n]+", out)
                snippet = m.group(0) if m else "Traceback present"
            print(f"  cell {i} exec={c.get('execution_count')}: {snippet}")
if not any_err:
    print("  no error/traceback outputs found")

print("\n=== (d) freshness ===")
print("kernels list lastRunTime is typically UTC and is the last *kernel run*,")
print("not necessarily the last interactive save. This file is only as fresh")
print("as the last notebook save Kaggle has. Live unsaved output is not here.")
PY
