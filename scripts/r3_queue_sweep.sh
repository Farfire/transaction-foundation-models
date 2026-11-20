#!/bin/zsh
# P4 sweep on pilot cohorts (sequential, one MPS job at a time).
set -e
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
while pgrep -f "r3_extract.py --context user --length 16 --cohort pilot" >/dev/null; do sleep 20; done
x() { python scripts/r3_extract.py "$@" 2>&1 | grep -vi warn; }
x --context user --length 0
for L in 4 8; do x --context user --length $L; x --context merchant --length $L; done
x --context card --length 16
x --context user --length 16 --mode history
x --context merchant --length 16 --mode history
for L in 32; do x --context user --length $L --batch 64; x --context merchant --length $L --batch 64; done
for w in 1440 10080 43200; do x --context user --length 16 --window $w; x --context merchant --length 16 --window $w; done
echo SWEEP_DONE
