"""Compare IBM-pretrained and fraud-fine-tuned encoders on Berka A/B loans.

Run on the DGX with the published checkpoint release. The customer/account
history is limited to the eight latest transactions before loan origination.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import r3_berka_foundation as berka
import r3_colab_train as train


def load_encoder(arch, path, finetuned, device):
    spec = {"arch": arch, "d": 256, "hid": 512, "layers": 4 if arch == "causal" else 2}
    model = train.build(spec)
    if finetuned:
        model = train.FraudNet(model)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    encoder = model.enc if finetuned else model
    return encoder.to(device).eval()


@torch.inference_mode()
def embed_histories(encoder, ev, valid, device, batch_size=64):
    rows = []
    for start in range(0, len(ev), batch_size):
        batch, masks = ev[start:start + batch_size], valid[start:start + batch_size]
        seqs = [x[m][-8:] for x, m in zip(batch, masks)]
        lengths = torch.tensor([len(x) for x in seqs], dtype=torch.long)
        padded = np.zeros((len(seqs), 8, 12), dtype=np.int64)
        for i, x in enumerate(seqs):
            padded[i, :len(x)] = x
        z = encoder.embed(torch.as_tensor(padded, device=device), lengths)
        rows.append(z.float().cpu().numpy())
    return np.concatenate(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained-transformer", type=Path, required=True)
    p.add_argument("--finetuned-transformer", type=Path, nargs="+", required=True)
    p.add_argument("--pretrained-gru", type=Path, required=True)
    p.add_argument("--finetuned-gru", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, default=Path("results/r3/berka/fraud_finetuned_transfer.json"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA is required; run on the DGX A100"

    t, loans, accounts = berka.read_data()
    ev, _, valid, aggregates, matched, y = berka.histories_and_aggregates(t, loans, accounts)
    assert len(y) == 234 and int(y.sum()) == 31
    device = torch.device(args.device)
    result = {"cohort": {"loans": len(y), "defaults": int(y.sum()), "positive": "B (not fully repaid)",
                         "negative": "A (fully repaid)"},
              "protocol": {"history": "up to 8 latest pre-origination account transactions",
                           "Berka fields mapped": ["amount rank", "weekday", "month"],
                           "other token fields": "padding token; no learned Berka adaptation",
                           "head": "standardized logistic regression; C selected by inner 3-fold AP",
                           "outer split": "same repeated 5-fold stratified CV as foundation_eval.json",
                           "limitation": "234 loans and 31 defaults; overlapping CV folds, not a future-period estimate"},
              "methods": {"matched_amount_calendar_logistic": berka.evaluate(matched, y),
                          "aggregates_logistic": berka.evaluate(aggregates, y)}}
    summaries = {}
    for arch, base_path, tuned_paths in (
            ("causal", args.pretrained_transformer, args.finetuned_transformer),
            ("gru", args.pretrained_gru, args.finetuned_gru)):
        runs = [("pretrained", base_path, False)]
        runs.extend(("fraud_finetuned", path, True) for path in tuned_paths)
        tuned_aps, combined_aps = [], []
        for stage, path, is_tuned in runs:
            encoder = load_encoder(arch, path, is_tuned, device)
            emb = embed_histories(encoder, ev, valid, device)
            key = f"{arch}_{stage}" if stage == "pretrained" else f"{arch}_{stage}_{path.stem}"
            embedding_metrics = berka.evaluate(emb, y)
            result["methods"][f"{key}_embedding_logistic"] = embedding_metrics
            combined_metrics = berka.evaluate(np.column_stack([aggregates, emb]), y)
            result["methods"][f"aggregates_plus_{key}_logistic"] = combined_metrics
            if is_tuned:
                tuned_aps.append(embedding_metrics["ap_mean"])
                combined_aps.append(combined_metrics["ap_mean"])
            result.setdefault("checkpoints", {})[key] = str(path)
            del encoder, emb
        summaries[arch] = {"fraud_finetuned_embedding_ap_mean_over_seeds": float(np.mean(tuned_aps)),
                           "fraud_finetuned_embedding_ap_seed_sd": float(np.std(tuned_aps)),
                           "aggregates_plus_fraud_finetuned_embedding_ap_mean_over_seeds": float(np.mean(combined_aps)),
                           "aggregates_plus_fraud_finetuned_embedding_ap_seed_sd": float(np.std(combined_aps)),
                           "fine_tuning_seeds": len(tuned_aps)}
    result["seed_summary"] = summaries
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
