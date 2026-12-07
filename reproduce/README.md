# Reproduce the December 3 benchmark

Run these commands from this directory on a Linux machine with a CUDA GPU, 32 GB or more of host RAM, and at least 20 GB of free storage. The full evaluation scores 2.44 million examples per checkpoint. Allow several hours for training and evaluation. Use fresh output directories for new runs.

## 1. Download IBM TabFormer and rebuild the inputs

The input is IBM's synthetic credit card transaction archive. The script checks the archive's SHA-256 before extraction. If automatic download fails, download the archive from IBM Box, save it as data/transactions.tgz, and rerun the command. [IBM repository](https://github.com/IBM/TabFormer/tree/main/data/credit_card) · [IBM Box](https://ibm.box.com/v/tabformer-data)

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/download.sh
mkdir -p results
python scripts/tabformer.py prepare
python scripts/tabformer.py extension
python scripts/r3_valx.py --data-only
python scripts/r3_colab_export.py
~~~

The [tokenizer](scripts/nvidia_port.py) generates the fixed token IDs from its field tables and merchant hashing rule. The exporter checks the 24,386,900 source rows and the ordered test row ID digests 6f4c13c9765df4b3 (100k) and aaa9fb34a6a63301 (2,442,795). The full test has 2,724 positive labels. Keep the CSV row order. The evaluator rebuilds customer and merchant histories from strictly earlier transactions.

## 2. Evaluate the published weights

Download the eight checkpoint files from the [checkpoint release](https://github.com/Farfire/transaction-foundation-models/releases/tag/sia-status-2026-12-03). Extract the archive from this directory so the paths match the checksum manifest.

~~~bash
unzip tabformer-checkpoints.zip
shasum -a 256 -c reference/checkpoints.sha256
python scripts/evaluate_checkpoints.py --checkpoints checkpoints/finetuned --work out/evaluation
~~~

To score one run, add **--model gru --seed 42** or **--model causal_transformer --seed 42**. Lower **--batch** if inference exhausts GPU memory. The script saves per-run JSON metrics and test logits. Expected full-test AP is 0.885984 to 0.891557 for the GRU and 0.945978 to 0.949481 for the transformer. Small numerical differences or changes in near-tied ranks can occur across GPU architectures and software versions. [Original run records](reference/)

## 3. Pretrain and fine-tune

Each architecture used one pretrained initialization for the three fine-tuning seeds. The run records give the actual step count, batch size, learning rate, and validation loss. The CLI uses the original maximum of eight fine-tuning epochs and validation-based early stopping. To rerun both stages from scratch for seed 42, then reuse the resulting initialization for seeds 1 and 2, run this loop.

~~~bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for family in gru causal_transformer; do
  case "$family" in
    gru) tag=h512r; plan=h512r:512:40000 ;;
    causal_transformer) tag=tcausal; plan=tcausal:0:20000:4:256:causal ;;
  esac
  for seed in 42 1 2; do
    work="out/${family}_${seed}"
    mkdir -p "$work"
    if [ "$seed" != 42 ]; then
      cp "out/${family}_42/pre_${tag}_best.pt" "out/${family}_42/pre_${tag}_done.json" "$work/"
    fi
    python scripts/r3_colab_train.py --data data/colab/ibm_events.npz \
      --no-baseline --no-probe --split recent --old-frac 0.05 --seed "$seed" \
      --batch 384 --work "$work" --plans "$plan" || exit 1
  done
done
~~~

To repeat **fine-tuning from the exact published initialization**, copy the matching weight and completion record to a fresh work directory first.

~~~bash
mkdir -p out/transformer_from_published
cp checkpoints/pretrained/causal_transformer_pretrained.pt out/transformer_from_published/pre_tcausal_best.pt
cp reference/causal_transformer_pretraining.json out/transformer_from_published/pre_tcausal_done.json
python scripts/r3_colab_train.py --data data/colab/ibm_events.npz \
  --no-baseline --no-probe --split recent --old-frac 0.05 --batch 384 --seed 42 \
  --work out/transformer_from_published --plans tcausal:0:20000:4:256:causal
~~~

For the GRU, use **gru_pretrained.pt**, **gru_pretraining.json**, the file stem **pre_h512r**, and **--plans h512r:512:40000**.

## Baselines and historical analyses

The [experiment index](../status_2026-12-03/experiments.md) records the historical comparisons. The NVIDIA baseline has its own cohort and downloads. For the selected CatBoost baseline, build the original features, copy the saved selection records, and refit with the original configuration.

~~~bash
python scripts/fraud_signals.py
python scripts/r3_cat_features.py
mkdir -p results/r3/catboost
cp reference/select_*.json results/r3/catboost/
python scripts/r3_cat_finals.py best_on_validation best_fields_reference
~~~

The [fraud-variable audit](reference/fraud-audit/metrics.json) contains aggregate results. Its [historical script](scripts/r4_fraud_variables.py) also expects earlier GRU runs and the archived audit scores and cache layout. Separate pilots and the historical audit have different prerequisites.

The CPU environment is pinned in [requirements.txt](requirements.txt). The original GPU jobs used Google Colab. The exact GPU software image and interruption sequence were not archived, so new training runs may differ numerically. The scripts preserve the 5% historical sampling setting, which was retained after looking at headline test results.

Package validation covered the IBM archive checksum, both test cohort ID digests, exact tokenizer output on the first 128 CSV rows, and strict loading of all eight weight files. Across eight archived test histories per model, the maximum absolute difference from the original CUDA logits was 0.0047. A new full GPU run was not part of this verification.
