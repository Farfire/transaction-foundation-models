#!/bin/zsh
# Pretrain the small-model variants with an identical budget, then embed the pilot cohorts.
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
for v in causal mlm_field mlm_event typed pragma_mask pragma_time pragma_hier gru gemma_local lfm_conv; do
  [ -f data/r3_fm/$v.pt ] || python scripts/r3_fm.py pretrain $v --steps 1200 --batch 64 2>&1 | grep -vi warn
  python scripts/r3_fm.py extract $v --cohort pilot 2>&1 | grep -vi warn
done
echo FM_DONE
