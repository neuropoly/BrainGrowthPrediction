#!/bin/bash
# Choose the starting noise level on VALIDATION pairs (latent metrics only, no decoding, no SIAM).
# strength 1.0 = current sampling from pure noise; lower = start from the child's own latent noised
# to that level. Selection: the strength with the lowest latent MSE to the true follow-up for the
# posterior mean of the samples (rows *_mean), compared with the copy baseline.
# Run from this folder:  bash 10_sweep_strength.sh   then, when all finished:  bash 10_sweep_strength.sh summary
set -euo pipefail
source "${CONFIG:-config.sh}"
mkdir -p logs
LEVELS=${LEVELS:-"1.0 0.7 0.5 0.35 0.2 0.1"}
if [ "${1:-}" = summary ]; then
  source $BGP_VENV/bin/activate
  python - "$L" $LEVELS <<'PY'
import sys, os, pandas as pd
L, levels = sys.argv[1], sys.argv[2:]
rows = []
for s in levels:
    f = os.path.join(L, f"val_s{s}", "latent_metrics.csv")
    if not os.path.exists(f):
        print(f"[missing] {f}"); continue
    m = pd.read_csv(f)
    m = m.groupby(["cond", "subject_key"]).mse.mean().groupby("cond").mean()   # per child, then children
    for c, v in m.items():
        rows.append({"strength": float(s), "cond": c, "mse": v})
t = pd.DataFrame(rows)
copy = t[t.cond == "copy"].mse.mean()
t = t[t.cond != "copy"].pivot_table(index="cond", columns="strength", values="mse")
print(f"validation latent MSE to the true follow-up (per child); copy baseline = {copy:.4f}")
print((t / copy).round(3).to_string(), "\n(values = MSE / copy MSE; < 1 means better than predicting no change)")
PY
  exit 0
fi
for s in $LEVELS; do
  j=$(EVAL_NAME=val_s$s ROLES=val NO_DECODE=1 NSAMP=5 STRENGTH=$s CONDS="edit nohist hist" \
      sbatch --parsable 07_predict.sh)
  echo "strength $s: $j"
done
