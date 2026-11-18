"""Score the other rows in the IBM test period using the unchanged reference recipes."""
import argparse
import json
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from nvidia_port import raw_tokens
from tabformer import (COMBINED_PARAMS, DATA, RAW_PARAMS, RESULTS, SEED,
                       frames, measure, raw_encoder, raw_features, train_xgb)


def vector_features(prefix, x):
    train, val, test = [np.load(DATA / f"{prefix}_{split}_embeddings.npy", mmap_mode="r")
                        for split in ("train", "val", "extension")]
    pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
    features = [np.hstack([x[0], pca.fit_transform(train)]), np.hstack([x[1], pca.transform(val)])]
    return features, pca, test


def main(local):
    start = perf_counter()
    train, val, sample = frames()
    target = [frame.fraud.to_numpy() for frame in (train, val)]
    x_train, x_val = [raw_features(frame) for frame in (train, val)]
    enc = raw_encoder(x_train)
    x = [enc.transform(frame) for frame in (x_train, x_val)]
    if local:
        models = {}
        pcas = {}
        test_arrays = {}
        for name, prefix in [("causal_combined", "scratch3000"), ("masked_combined", "masked3000")]:
            features, pcas[name], test_arrays[name] = vector_features(prefix, x)
            models[name] = train_xgb(features, target, COMBINED_PARAMS)
        destination = "supplemental_local_29m"
    else:
        combined, pca, test = vector_features("ibm", x)
        shared = [raw_tokens(frame)[:, 1:-1] for frame in (train, val)]
        shared_combine = [np.hstack([tokens, mix[:, -64:]]) for tokens, mix in zip(shared, combined)]
        models = {"raw": train_xgb(x, target, RAW_PARAMS),
                  "combined": train_xgb(combined, target, COMBINED_PARAMS),
                  "shared_fields": train_xgb(shared, target, RAW_PARAMS),
                  "shared_fields_combined": train_xgb(shared_combine, target, RAW_PARAMS)}
        pcas = {"combined": pca, "shared_fields_combined": pca}
        test_arrays = {"combined": test, "shared_fields_combined": test}
        destination = "supplemental_holdout"
    print(f"{len(models)} recipes fitted on unmodified train and validation rows", flush=True)
    y, row_ids, quarter = [], [], []
    predictions = {name: [] for name in models}
    pos = 0
    for batch in pq.ParquetFile(DATA / "ibm_extension.parquet").iter_batches(batch_size=64_000):
        frame = batch.to_pandas()
        x_batch = enc.transform(raw_features(frame))
        if not local:
            same_batch = raw_tokens(frame)[:, 1:-1]
        for name, model in models.items():
            values = same_batch if name.startswith("shared_fields") else x_batch
            if name in pcas:
                vector = pcas[name].transform(test_arrays[name][pos:pos + len(batch)])
                values = np.hstack([values, vector])
            predictions[name].append(model.predict_proba(values)[:, 1])
        y.append(frame.fraud.to_numpy())
        row_ids.append(frame.row_id.to_numpy())
        quarter.append((frame.Year.astype(int) * 10 + (frame.Month.astype(int) - 1) // 3 + 1).to_numpy())
        pos += len(batch)
    row_ids = np.concatenate(row_ids)
    y = np.concatenate(y)
    assert all(len(vectors) == pos for vectors in test_arrays.values())
    assert not np.isin(row_ids, sample.row_id).any()
    out = {"rows": pos, "fraud": int(y.sum()),
           "trees": {name: model.best_iteration + 1 for name, model in models.items()},
           "runtime_s": round(perf_counter() - start, 2)}
    preds = {"test_y": y, "test_id": row_ids}
    for name, blocks in predictions.items():
        scores = np.concatenate(blocks)
        out[name] = measure(y, scores)
        preds[name] = scores
    (RESULTS / f"{destination}.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(RESULTS / f"{destination}.npz", **preds)
    periods = np.concatenate(quarter)
    report = {}
    for tag in np.unique(periods):
        match = periods == tag
        labels = y[match]
        result = {"rows": int(match.sum()), "fraud": int(labels.sum()), "ap": {}}
        if labels.any():
            result["ap"] = {name: average_precision_score(labels, preds[name][match]) for name in models}
        report[f"{tag // 10}-Q{tag % 10}"] = result
    name = "supplemental_local_quarters" if local else "supplemental_quarters"
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-29m", action="store_true")
    main(parser.parse_args().local_29m)
