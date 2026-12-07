# Model checkpoints

The [checkpoint release](https://github.com/Farfire/transaction-foundation-models/releases/tag/sia-status-2026-12-03) contains the six final task-specific checkpoints used for the reported three-run GRU and causal-transformer results. Each file is a PyTorch state dictionary. It contains the pretrained encoder, its next-event prediction head, and the fraud-classification head after supervised fine-tuning. The files do not contain raw transaction data or optimizer state.

## Checkpoint files

| Model | Run seed | Test AP | Fraud alerts in top 2,442 | Checkpoint |
|---|---:|---:|---:|---|
| GRU, 40k pretraining steps | 42 | 0.888262 | 2,133 | `gru/seed_42.pt` |
| GRU, 40k pretraining steps | 1 | 0.885984 | 2,098 | `gru/seed_1.pt` |
| GRU, 40k pretraining steps | 2 | 0.891557 | 2,120 | `gru/seed_2.pt` |
| Causal transformer, 20k pretraining steps | 42 | 0.945978 | 2,288 | `causal_transformer/seed_42.pt` |
| Causal transformer, 20k pretraining steps | 1 | 0.947199 | 2,256 | `causal_transformer/seed_1.pt` |
| Causal transformer, 20k pretraining steps | 2 | 0.949481 | 2,286 | `causal_transformer/seed_2.pt` |

The three transformer runs start from the same pretrained encoder and differ in supervised fine-tuning initialization and batch order. The three GRU checkpoints are separate runs of the 40k-step configuration. The mean test AP is 0.889 for the GRU runs and 0.948 ± 0.002 for the transformer runs.

## Architecture and input format

The model definitions in [`model_architectures.py`](model_architectures.py) strictly load these state dictionaries. They expect each batch to provide two left-aligned integer-token event sequences: a customer history and a merchant history. Each sequence contains up to eight earlier events followed by the current transaction. An event contains 12 token IDs in this order:

`amount, merchant_hash, industry, mcc, hour, weekday, month, card_index, channel, zip3, state, customer_id`

The fixed token vocabulary has 6,252 IDs; each token embedding has width 256. Token ID 0 is padding. A field tokenizer and raw data are not included here.

The GRU pretraining model has 6,094,080 parameters, including its next-event prediction head. Its fine-tuned checkpoint has 6,356,737 parameter values because it also includes the fraud classifier. The causal-transformer pretraining model has 6,152,448 parameters, including its next-field prediction head. Its fine-tuned checkpoint has 6,284,033 parameter values after adding the fraud classifier. The 6.09M and 6.15M figures in the results tables refer to the pretrained sequence model before adding the fraud classifier.

## Loading a checkpoint

Extract the release archive and run from its checkpoints/finetuned directory. Install PyTorch, add this model source directory to `PYTHONPATH`, then:

```python
import torch
from model_architectures import load_model

model = load_model("gru", "gru/seed_42.pt")
# Or: model = load_model("causal_transformer", "causal_transformer/seed_42.pt")

# user_events and merchant_events: LongTensors [batch, events, 12]
# user_lengths and merchant_lengths: LongTensors [batch], including the current event
logits = model(user_events, user_lengths, merchant_events, merchant_lengths)
ranking_scores = logits.sigmoid()
```

The returned sigmoid values are ranking scores; they have not been calibrated as probabilities. Inputs must use the original 12-field vocabulary and index mapping. The model code does not transform raw transactions into those tokens.

## File integrity

Verify a downloaded checkpoint with `shasum -a 256 <checkpoint>` or `sha256sum <checkpoint>`:

| Checkpoint | Size (bytes) | SHA-256 |
|---|---:|---|
| `gru/seed_42.pt` | 25,432,149 | `9192d2dab3728e947f7823fd44ab72dacfd566dd38402c722e75552b153a266d` |
| `gru/seed_1.pt` | 25,432,149 | `4a7a96eb50f77bc39c6f5264be9fe9b5c8eadfbf4a72eecfc49b623aa843e40f` |
| `gru/seed_2.pt` | 25,432,149 | `2c9a24dc21770b469e697409c00121e4b24f302aee725e78eb9580904c6312e2` |
| `causal_transformer/seed_42.pt` | 25,153,213 | `78493bdb6c0f007ab4ce8f2e4f8328a294c8fd354c04d9fa06d7e5e44356d2fd` |
| `causal_transformer/seed_1.pt` | 25,153,213 | `d25f91e5cd0ab77214651b7d7a6b96af88086874eeb26cce595cc5fc41033faf` |
| `causal_transformer/seed_2.pt` | 25,153,213 | `75bc06c0802a2864bb5d425c969660a6ccdaacd2179d3b229e61a539cd4606ce` |

The exact pretrained initializations shared by the GRU and transformer fine-tuning runs are also available. See the [reproduction guide](../../reproduce/README.md) for their files, checksums, and training commands.
