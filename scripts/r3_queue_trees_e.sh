#!/bin/zsh
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=8 POLARS_MAX_THREADS=4 PYTHONPATH=scripts
until grep -q TREES_DONE results/r3/trees.log; do sleep 60; done
python scripts/r3_trees.py E --budget 16 > results/r3/trees_e.log 2>&1
python scripts/r3_catboost_hypotheses.py > results/r3/catboost_hypotheses.log 2>&1
echo TREES_E_DONE >> results/r3/trees_e.log
