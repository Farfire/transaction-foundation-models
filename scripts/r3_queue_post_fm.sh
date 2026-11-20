#!/bin/zsh
# After pretraining: adaptation methods (P1) and transfer-task embeddings.
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
until grep -q FM_DONE results/r3/fm.log; do sleep 60; done
x() { python "$@" 2>&1 | grep -vi warn; }
x scripts/r3_adapt.py causal --methods lora full
x scripts/r3_adapt.py pragma_mask --methods frozen lora full
for m in causal mlm_field pragma_mask; do
  x scripts/r3_fm.py extract $m --contexts user --drop 2 3 --suffix _nomcc
  x scripts/r3_fm.py extract $m --contexts user --drop 0 1 2 3 4 5 6 7 8 9 10 11 --suffix _next
done
for m in mlm_field pragma_mask; do x scripts/r3_fm.py extract $m --contexts user --drop 1 2 3 --suffix _nomcc_nomerch; done
x scripts/r3_extract.py --context user --length 16 --nomcc
x scripts/r3_tasks.py
echo POST_FM_DONE
