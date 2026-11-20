#!/bin/zsh
# P4 history sweep with the GRU encoder on pilot and full cohorts, then heads on both tests.
cd "${0:A:h}/.."
source .venv/bin/activate
export OMP_NUM_THREADS=3 PYTHONPATH=scripts
while pgrep -f "r3_fm.py (pretrain|extract) gru_s1" >/dev/null; do sleep 20; done
e() { for c in pilot full; do python scripts/r3_fm.py extract gru --cohort $c "$@" 2>&1 | grep -vi warn; done; }
for L in 0 4 8 32; do e --length $L; done
e --contexts card
e --mode history
for w in 1440 10080 43200; do e --length 32 --window $w; done
python scripts/r3_seq_eval.py --full --only gru_user0_merchant0 gru_user4_merchant4 gru_user8_merchant8 gru_user32_merchant32 \
  gru_card16 gru_user16 gru_merchant16 gru_card16_merchant16 gru_card16_user16_merchant16 gru_two_concat gru_two_cosine gru_two_diff \
  gru_user16_merchant16_explicit gru_user32w24h_merchant32w24h gru_user32w7d_merchant32w7d gru_user32w30d_merchant32w30d 2>&1 | grep -E "RESULT|skip|Error"
echo GRU_P4_DONE
