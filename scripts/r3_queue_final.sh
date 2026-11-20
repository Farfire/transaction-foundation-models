#!/bin/zsh
# Reduced plan with a deadline: one GPU queue in priority order; an item that would start after DEADLINE is skipped.
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=4 PYTHONPATH=scripts
DEADLINE=$(date -j -f "%H:%M" "20:40" +%s)
go() { if [ $(date +%s) -lt $DEADLINE ]; then echo "START $*"; python "$@" 2>&1 | grep -vi warn; else echo "SKIPPED (deadline) $*"; fi; }
fm() { [ -f data/r3_fm/$1.pt ] || go scripts/r3_fm.py pretrain $1 --steps 1200 --batch 64; [ -f data/r3_fm/$1.pt ] && go scripts/r3_fm.py extract $1 --cohort pilot; }
while pgrep -f "r3_fm.py extract mlm_field|r3_extract.py --context user --length 16 --mode history" >/dev/null; do sleep 20; done
go scripts/r3_extract.py --context merchant --length 16 --mode history
fm mlm_event
fm pragma_mask
go scripts/r3_extract.py --context user --length 16 --nomcc
go scripts/r3_fm.py extract causal --contexts user --drop 2 3 --suffix _nomcc
go scripts/r3_fm.py extract pragma_mask --contexts user --drop 2 3 --suffix _nomcc
go scripts/r3_fm.py extract pragma_mask --contexts user --drop 1 2 3 --suffix _nomcc_nomerch
go scripts/r3_fm.py extract pragma_mask --contexts user --drop 0 1 2 3 4 5 6 7 8 9 10 11 --suffix _next
(python scripts/r3_tasks.py > results/r3/tasks.log 2>&1 &)
go scripts/r3_adapt.py causal --methods lora full
go scripts/r3_adapt.py pragma_mask --methods frozen lora
for v in typed pragma_time pragma_hier gemma_local lfm_conv gru coles; do fm $v; done
echo FINAL_QUEUE_DONE
