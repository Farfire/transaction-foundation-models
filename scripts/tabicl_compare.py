"""An equal-context comparison of a recent tabular foundation model with XGBoost."""
import argparse
import json
from time import perf_counter

import numpy as np
from tabformer import (RESULTS, SEED, encode_raw, frames, measure, raw_features)


def evaluate(device, context_size, name):
    if name == "xgb":
        from xgboost import XGBClassifier

        model = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=.06,
                              tree_method="hist", n_jobs=4, random_state=SEED)
    else:
        import torch
        from tabicl import TabICLClassifier

        torch.set_num_threads(4)
        model = TabICLClassifier(n_estimators=2, kv_cache="repr", device=device, n_jobs=4,
                                 random_state=SEED, use_amp=False, use_fa3=False)
    parts = frames()
    y = [part.fraud.to_numpy() for part in parts]
    raw = encode_raw([raw_features(part) for part in parts])
    rng = np.random.default_rng(SEED)
    context = rng.choice(len(y[0]), context_size, replace=False)
    n_positive = int(y[0][context].sum())
    assert n_positive > 0
    result = {"context_size": context_size, "context_fraud": n_positive,
              "seed": SEED, "device": device if name == "tabicl" else "cpu"}
    start = perf_counter()
    model.fit(raw[0][context], y[0][context])
    prediction = []
    for split, x in zip(("val", "test"), raw[1:]):
        blocks = []
        for i in range(0, len(x), 4096):
            blocks.append(model.predict_proba(x[i:i + 4096])[:, 1])
            if not i % 16_384:
                print(name, split, i, flush=True)
        prediction.append(np.concatenate(blocks))
    val, test = prediction
    result.update(runtime_s=round(perf_counter() - start, 2),
                  val=measure(y[1], val), test=measure(y[2], test))
    print(json.dumps(result), flush=True)
    (RESULTS / f"recent_{name}.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(RESULTS / f"recent_{name}.npz", val_y=y[1], test_y=y[2],
                        val_id=parts[1].row_id.to_numpy(), test_id=parts[2].row_id.to_numpy(),
                        val_score=val, test_score=test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("learner", choices=["xgb", "tabicl"])
    args = parser.parse_args()
    evaluate(args.device, args.context_size, args.learner)
