#!/bin/zsh
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=6 POLARS_MAX_THREADS=4 PYTHONPATH=scripts
for st in A B D E C; do python scripts/r3_trees.py $st --budget 8; done > results/r3/trees.log 2>&1
python scripts/r3_catboost_hypotheses.py > results/r3/catboost_hypotheses.log 2>&1
echo TREES_ALL_DONE >> results/r3/trees.log
