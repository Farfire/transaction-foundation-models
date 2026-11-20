#!/bin/zsh
# Second GPU queue for the tail of the plan (P6 GRU, P2 CoLES), same budget; the main queue skips models already trained.
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=3 PYTHONPATH=scripts
for v in gru coles; do
  [ -f data/r3_fm/$v.pt ] || python scripts/r3_fm.py pretrain $v --steps 1200 --batch 64 2>&1 | grep -vi warn
  python scripts/r3_fm.py extract $v --cohort pilot 2>&1 | grep -vi warn
  echo "TAIL $v done"
done
echo TAIL_DONE
