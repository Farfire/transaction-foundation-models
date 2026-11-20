#!/bin/zsh
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=4 POLARS_MAX_THREADS=2 PYTHONPATH=scripts
while pgrep -f "r3_trees.py F" >/dev/null; do sleep 30; done
python scripts/r3_trees.py G > results/r3/trees_g.log 2>&1
echo G_DONE >> results/r3/trees_g.log
