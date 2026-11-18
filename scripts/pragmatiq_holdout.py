"""Audit stricter Dynamiq credit experiment with pretraining-user separation."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
import torch

from pragmatiq import api
from pragmatiq.data.dataset import ShardDataset
from pragmatiq.models.pragmatiq import PragmaModel
from pragmatiq.training.probe import RawCountBaseline, build_probe_classifier, embed_users


def cutoff_copy(raw, labels, out):
    out.mkdir(parents=True, exist_ok=True)
    profiles = pq.read_table(raw / "profiles.parquet")
    indices = pc.index_in(profiles["user_id"], value_set=labels["user_id"].combine_chunks())
    profiles = profiles.filter(pc.is_valid(indices))
    cutoffs = pc.take(labels["eval_ts"], pc.drop_null(indices))
    clean = []
    for profile, cutoff in zip(profiles.to_pylist(), cutoffs.to_pylist()):
        # The generated snapshot is later than the prediction point.
        clean.append({"user_id": profile["user_id"], "as_of": cutoff, "attributes": [],
                      "lifelong": [event for event in profile["lifelong"] if event["ts"] < cutoff]})
    pq.write_table(pa.Table.from_pylist(clean, schema=profiles.schema), out / "profiles.parquet")
    events = pq.ParquetFile(raw / "events.parquet")
    count = 0
    with pq.ParquetWriter(out / "events.parquet", events.schema_arrow, compression="zstd") as writer:
        for batch in events.iter_batches(batch_size=65_536):
            idx = pc.index_in(batch["user_id"], value_set=labels["user_id"].combine_chunks())
            cutoff = pc.take(labels["eval_ts"], idx)
            keep = pc.fill_null(pc.less(batch["ts"], cutoff), False)
            selected = batch.filter(keep)
            if len(selected):
                writer.write_batch(selected)
                count += len(selected)
    return count


def main(n_users, steps, seed):
    start = perf_counter()
    torch.set_num_threads(4)
    root = Path(f"results/pragmatiq_holdout_{n_users}_{steps}_{seed}")
    raw = root / "raw"
    run = root / "runs" / "credit"
    if not (raw / "manifest.json").is_file():
        api.synthesize({"n_users": n_users, "seed": seed}, out=raw, write_report=False)
    labels = pq.read_table(raw / "labels/default_12m.parquet")
    y = labels["label"].to_numpy()
    train, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=seed, stratify=y)
    subsets = [labels.take(ids) for ids in (train, test)]
    train_ids, test_ids = [part["user_id"].to_pylist() for part in subsets]
    assert set(train_ids).isdisjoint(test_ids)
    sizes = {part: cutoff_copy(raw, subset, root / part) for part, subset in zip(("train", "test"), subsets)}
    tok = root / "tokenized_train"
    test_tok = root / "tokenized_test"
    api.tokenize(root / "train", tok, config={"target_vocab": 28000, "n_buckets": 64})
    api.tokenize(root / "test", test_tok, tokenizer_dir=tok / "tokenizer")
    if not (run / "checkpoints/last.pt").is_file():
        api.pretrain(tok, "credit", model_size="nano", runs_root=root / "runs",
                     config={"max_steps": steps, "token_budget": 8192, "devices": 1,
                             "seed": seed, "warmup_steps": max(10, steps // 10)})
    model = PragmaModel.from_pretrained(run, device="cpu")
    params = sum(param.numel() for param in model.parameters())
    features = []
    for directory, users, ids in [(tok, train_ids, train), (test_tok, test_ids, test)]:
        data = ShardDataset(directory)
        known = set(data.index.order)
        keep = [(user, row) for user, row in zip(users, ids) if user in known]
        users = [user for user, _ in keep]
        embed = embed_users(model, data, device="cpu", user_ids=users)
        features.append((RawCountBaseline(seed=seed).features(data, users),
                         np.stack([embed[user] for user in users]), y[[row for _, row in keep]]))
        data.close()
    train_y, test_y = [row[-1] for row in features]
    result = {"generated_users": n_users, "seed": seed, "steps": steps, "parameters": params,
              "train_users": len(train_y), "train_positive": int(train_y.sum()),
              "test_users": len(test_y), "test_positive": int(test_y.sum()),
              "train_events": sizes["train"], "test_events": sizes["test"]}
    predictions = {"test_y": test_y}
    for tag, col in [("counts", 0), ("frozen_embeddings", 1)]:
        xtr, xte = [row[col] for row in features]
        clf, _ = build_probe_classifier("gbdt", seed, 1000, 1.)
        clf.fit(xtr, train_y)
        prob = clf.predict_proba(xte)[:, 1]
        result[tag] = {"ap": average_precision_score(test_y, prob), "roc_auc": roc_auc_score(test_y, prob)}
        predictions[tag] = prob
    result["runtime_s"] = round(perf_counter() - start, 2)
    (root / "scores.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(root / "predictions.npz", **predictions)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=10000)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.users, args.steps, args.seed)
