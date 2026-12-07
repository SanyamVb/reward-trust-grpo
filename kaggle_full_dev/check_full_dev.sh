#!/usr/bin/env bash
# Check the NEW batch kernel sanyamverma03/full-dev-eval (full Spider dev eval).
# Loads KAGGLE_* from the project .env without printing secret values.
# Prints kernels status. If complete: downloads outputs (unless full_dev_results.zip
# is already in the download folder) and prints the compare / per-arm accuracies.
# If error: prints the tail of the kernel log.
set -uo pipefail

KERNEL="sanyamverma03/full-dev-eval"
RL_DIR="/Users/sanyamv/Desktop/RL"
ENV_FILE="/Users/sanyamv/orca/workspaces/kaggle.gemma.coding.agent/Kaggle-Hackathon/.env"
KAGGLE="$RL_DIR/.venv-kaggle/bin/kaggle"
TIMEOUT_BIN="/opt/homebrew/bin/timeout"
DL="$RL_DIR/outputs/full_dev_download"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE" >/dev/null 2>&1
  set +a
  [[ -n "${KAGGLE_API_TOKEN:-}" ]] && export KAGGLE_API_TOKEN
fi

echo "=== $KERNEL  $(date '+%Y-%m-%d %H:%M:%S %Z') ==="
STATUS="$($TIMEOUT_BIN 60 "$KAGGLE" kernels status "$KERNEL" 2>&1)"
echo "$STATUS"

low="$(echo "$STATUS" | tr '[:upper:]' '[:lower:]')"

if [[ "$low" == *complete* ]]; then
  if [[ -f "$DL/full_dev_results.zip" ]]; then
    echo "full_dev_results.zip already in $DL, skipping download"
  else
    mkdir -p "$DL"
    echo "=== downloading outputs to $DL ==="
    $TIMEOUT_BIN 120 "$KAGGLE" kernels output "$KERNEL" -p "$DL" 2>&1
  fi
  python3 - "$DL" <<'PY'
import glob, json, os, sys
dl = sys.argv[1]
def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        print("  (could not read", p, e, ")"); return None

print("\n=== per-arm eval summaries ===")
found = False
for p in sorted(glob.glob(f"{dl}/**/c13_full_*/summary.json", recursive=True)):
    if "compare" in os.path.basename(os.path.dirname(p)):
        continue
    d = load(p)
    if not d or "arms" not in d:
        continue
    found = True
    folder = os.path.basename(os.path.dirname(p))
    for arm, a in d["arms"].items():
        if not isinstance(a, dict) or "execution_accuracy" not in a:
            continue
        print(f"  {folder:30s} arm={arm:12s} n={a.get('n')} exec_acc={a['execution_accuracy']:.4f} "
              f"exec_ok={a.get('exec_ok_rate')} valid_wrong={a.get('valid_wrong_rate')} rows={d.get('rows')}")
if not found:
    print("  (no per-arm summary.json found)")

print("\n=== compare summaries ===")
found = False
for p in sorted(glob.glob(f"{dl}/**/c13_full_compare*/summary.json", recursive=True)):
    d = load(p)
    if not d:
        continue
    found = True
    print(f"-- {os.path.relpath(p, dl)}")
    for scope, s in (d.get("scopes") or {}).items():
        print(f"  scope: {scope}")
        for arm, a in (s.get("arms") or {}).items():
            ci = a.get("ci95") or [None, None]
            ci_s = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else ""
            print(f"    {arm:20s} {a.get('correct')}/{a.get('n')} = {a.get('execution_accuracy', 0):.4f}{ci_s}"
                  f"  valid_wrong={a.get('valid_wrong_rate')}")
        for pr in s.get("pairs") or []:
            print(f"    {pr.get('a')} vs {pr.get('b')}: fixed {pr.get('fixed')} / regressed {pr.get('regressed')}"
                  f", McNemar p={pr.get('mcnemar_p'):.4g}" if pr.get('mcnemar_p') is not None else "")
if not found:
    print("  (no compare summary found)")
PY
  echo
  echo "=== files ==="
  find "$DL" -type f | sed "s|$DL/||" | sort
elif [[ "$low" == *error* || "$low" == *cancel* ]]; then
  echo "=== kernel log (tail) ==="
  $TIMEOUT_BIN 60 "$KAGGLE" kernels logs "$KERNEL" 2>&1 | tail -60
fi
