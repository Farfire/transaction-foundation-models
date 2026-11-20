#!/bin/zsh
# After the pilot sweep: same-run merchant16 for the pilot, then the 2.34M extension for the validated config (L=16).
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
until grep -q SWEEP_DONE results/r3/sweep.log; do sleep 60; done
x() { python scripts/r3_extract.py "$@" 2>&1 | grep -vi warn; }
x --context merchant --length 16
x --context user --length 16 --cohort full
x --context merchant --length 16 --cohort full
echo FULL_DONE
