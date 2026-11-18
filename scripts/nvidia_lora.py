"""Fit a supervised LoRA adapter for NVIDIA transaction embeddings and benchmark it."""
import argparse
import hashlib
import json
from time import perf_counter

import numpy as np

from nvidia_port import MODEL, WEIGHTS, WEIGHTS_SHA256, raw_tokens
from tabformer import DATA, RAW_PARAMS, RESULTS, SEED, SPLITS, fit_xgb, frames, measure, save_scores

RUN = RESULTS / "nvidia_lora"
RANK = 8
PROJECTIONS = ("q_proj", "v_proj", "o_proj")


def inputs():
    parts = frames()
    y = [p.fraud.to_numpy() for p in parts]
    ids = [p.row_id.to_numpy() for p in parts]
    x = [raw_tokens(p) for p in parts]
    assert [len(a) for a in y] == [1_000_000, 100_000, 100_000]
    assert [int(a.sum()) for a in y] == [24_924, 87, 112]
    with np.load(RESULTS / "ibm_shared_fields_combined.npz") as baseline:
        for i, split in enumerate(SPLITS[1:], start=1):
            assert np.array_equal(baseline[f"{split}_id"], ids[i])
            assert np.array_equal(baseline[f"{split}_y"], y[i])
    return x, y, ids


def adapt(steps, rank=RANK, learning_rate=3e-4, train_rows=None, prefix="ibm_lora"):
    alpha = 2 * rank
    import torch
    from safetensors.torch import load_file, save_file
    from sklearn.metrics import average_precision_score
    from torch import nn
    from torch.nn import functional as F
    from transformers import LlamaConfig, LlamaForCausalLM

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
            self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
            nn.init.kaiming_uniform_(self.a, a=5**.5)

        def forward(self, x):
            return self.base(x) + (F.linear(F.linear(x.float(), self.a), self.b) * (alpha/rank)).to(x.dtype)

        def merge(self):
            with torch.no_grad():
                update = (self.b @ self.a) * (alpha/rank)
                self.base.weight.copy_((self.base.weight.float() + update).to(self.base.weight.dtype))
            return self.base

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device.type == "mps" else torch.float32
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == WEIGHTS_SHA256
    base = LlamaForCausalLM(LlamaConfig.from_pretrained(MODEL))
    base.load_state_dict(load_file(WEIGHTS))
    model = base.model.requires_grad_(False).to(device=device, dtype=dtype).eval()
    del base
    x, y, ids = inputs()
    probe = torch.from_numpy(x[0][:8]).to(device)

    def embedding(tokens):
        return model(input_ids=tokens, use_cache=False).last_hidden_state[:, -1, :]

    with torch.no_grad():
        frozen = embedding(probe)
    projections = {}
    original_weights = {}
    for i, layer in enumerate(model.layers):
        for key in PROJECTIONS:
            name = f"layers.{i}.self_attn.{key}"
            original = getattr(layer.self_attn, key)
            original_weights[name] = original.weight.detach().cpu().clone()
            module = LoRALinear(original)
            setattr(layer.self_attn, key, module)
            projections[name] = module
    with torch.no_grad():
        assert torch.equal(frozen, embedding(probe))
    head = nn.Linear(model.config.hidden_size, 1, device=device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_adapters = sum(p.numel() for p in trainable)
    assert len(trainable) == len(projections)*2
    print("Training", n_adapters, "LoRA parameters on", device, flush=True)
    optimizer = torch.optim.AdamW([*trainable, *head.parameters()], lr=learning_rate)
    rng = np.random.default_rng(SEED)
    good, bad = np.flatnonzero(~y[0]), np.flatnonzero(y[0])
    positive_seen, negative_seen = set(), set()

    def predictions(part, adapted):
        scores = []
        with torch.inference_mode():
            for tokens in np.array_split(part, (len(part)+511)//512):
                z = embedding(torch.from_numpy(tokens).to(device)).float()
                logits = head(z) if adapted else z
                scores.append(logits.cpu().numpy())
        return np.concatenate(scores)

    snapshots = [steps] if train_rows is not None else sorted({max(1, steps//4), max(1, steps//2), steps})
    best_ap = -1
    learning_curve = []
    for step in range(1, steps+1):
        pos, neg = rng.choice(bad, 16, replace=False), rng.choice(good, 112, replace=False)
        positive_seen.update(pos.tolist())
        negative_seen.update(neg.tolist())
        take = np.r_[pos, neg]
        tokens = torch.from_numpy(x[0][take]).to(device)
        target = torch.from_numpy(y[0][take].astype("float32")).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(embedding(tokens).float()).ravel(), target)
        loss.backward()
        if step == 1:
            assert any(torch.count_nonzero(m.b.grad).item() > 0 for m in projections.values())
        torch.nn.utils.clip_grad_norm_([*trainable, *head.parameters()], 1.)
        optimizer.step()
        if step % 50 == 0:
            print("step", step, "loss", round(loss.item(), 5), flush=True)
        if step in snapshots:
            if train_rows is None:
                val = predictions(x[1], True).ravel()
                assert np.isfinite(val).all()
                ap = average_precision_score(y[1], val)
                learning_curve.append({"step": step, "val_ap": ap})
                print("checkpoint", step, "validation AP", round(ap, 6), flush=True)
            else:
                ap = 0.0  # Fixed training budget. Downstream validation ranks adapters after extraction.
            if ap > best_ap:
                best_step, best_ap = step, ap
                state = {f"{name}.{key}": getattr(m, key).detach().cpu().clone()
                         for name, m in projections.items() for key in ("a", "b")}
                state.update({f"head.{k}": v.detach().cpu().clone() for k, v in head.state_dict().items()})
                save_file(state, RUN / "adapter.safetensors")
    state = load_file(RUN / "adapter.safetensors")
    with torch.no_grad():
        for name, m in projections.items():
            assert torch.equal(m.base.weight.cpu(), original_weights[name])
            for key in ("a", "b"):
                getattr(m, key).copy_(state[f"{name}.{key}"])
        head.load_state_dict({k: state[f"head.{k}"] for k in ("weight", "bias")})
        unchanged = frozen
        before_merge = embedding(probe)
        assert not torch.equal(unchanged, before_merge)
        for name, m in projections.items():
            i = int(name.split(".")[1])
            setattr(model.layers[i].self_attn, name.split(".")[-1], m.merge())
        after_merge = embedding(probe)
        assert torch.allclose(before_merge.float(), after_merge.float(), atol=.08, rtol=.05)
    info = {"base_sha256": WEIGHTS_SHA256, "seed": SEED, "rank": rank, "alpha": alpha, "learning_rate": learning_rate,
            "projections": PROJECTIONS, "adapter_parameters": n_adapters, "steps": steps,
            "checkpoint_step": best_step, "learning_curve": learning_curve, "device": device.type,
            "dtype": str(dtype), "unique_train_fraud": len(positive_seen), "unique_train_legit": len(negative_seen)}
    (RUN / "training.json").write_text(json.dumps(info, indent=2))
    if train_rows is not None:
        x[0], ids[0] = x[0][train_rows], ids[0][train_rows]
    all_scores = []
    with torch.inference_mode():
        for split, part in zip(SPLITS, x):
            path = DATA / f"{prefix}_{split}_embeddings.npy"
            scratch = path.with_suffix(".part")
            out = np.lib.format.open_memmap(scratch, mode="w+", dtype="float32",
                                           shape=(len(part), model.config.hidden_size))
            scores = []
            for start in range(0, len(part), 512):
                tokens = torch.from_numpy(part[start:start+512]).to(device)
                z = embedding(tokens).float()
                assert torch.isfinite(z).all().item()
                out[start:start+len(z)] = z.cpu().numpy()
                if split != "train":
                    scores.append(head(z).sigmoid().cpu().numpy().ravel())
                if start and start % (512*400) == 0:
                    print("Embedded", split, start, flush=True)
            out.flush()
            del out
            scratch.replace(path)
            if scores:
                all_scores.append(np.concatenate(scores))
            print("Embedded", split, len(part), flush=True)
    np.savez_compressed(RUN / "supervised_predictions.npz", val_y=y[1], test_y=y[2], val_id=ids[1], test_id=ids[2],
                        val_score=all_scores[0], test_score=all_scores[1])
    np.savez_compressed(RUN / "embedding_rows.npz", **dict(zip(SPLITS, ids)))


def benchmark():
    from catboost import CatBoostClassifier
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression

    x, y, ids = inputs()
    with np.load(RUN / "embedding_rows.npz") as artifact:
        assert all(np.array_equal(artifact[key], i) for key, i in zip(SPLITS, ids))
    summary = {}
    with np.load(RUN / "supervised_predictions.npz") as fitted:
        summary["supervised_lora"] = {s: measure(y[i], fitted[f"{s}_score"]) for i, s in enumerate(SPLITS[1:], 1)}
    for name, prefix in (("frozen", "ibm"), ("lora", "ibm_lora")):
        arrays = [np.load(DATA / f"{prefix}_{s}_embeddings.npy", mmap_mode="r") for s in SPLITS]
        assert all(len(a) == len(b) for a, b in zip(arrays, y))
        pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
        z = [pca.fit_transform(arrays[0]), *(pca.transform(a) for a in arrays[1:])]
        clf = LogisticRegression(max_iter=300, C=.1).fit(z[0], y[0])
        pq = [clf.predict_proba(v)[:,1] for v in z[1:]]
        summary[f"{name}_linear"] = {s: measure(y[i], p) for i, (s,p) in enumerate(zip(SPLITS[1:],pq),1)}
        np.savez_compressed(RUN / f"{name}_linear_predictions.npz", val_id=ids[1], test_id=ids[2],
                            val_y=y[1], test_y=y[2], val_score=pq[0], test_score=pq[1])
        summary[f"{name}_xgb_embeddings"] = fit_xgb(f"{name}_xgb_embeddings", z, y, RAW_PARAMS, ids, "nvidia_lora/benchmark")
        combined = [np.column_stack((tokens[:, 1:-1], a)) for tokens,a in zip(x,z)]
        summary[f"{name}_xgb_combined"] = fit_xgb(f"{name}_xgb_combined", combined, y, RAW_PARAMS, ids, "nvidia_lora/benchmark")
        start = perf_counter()
        cat = CatBoostClassifier(iterations=350, depth=5, learning_rate=.05, eval_metric="PRAUC",
                                 thread_count=5, random_seed=SEED, allow_writing_files=False)
        cat.fit(combined[0], y[0], eval_set=(combined[1], y[1]), early_stopping_rounds=50, verbose=False)
        summary[f"{name}_catboost_combined"] = save_scores(
            f"{name}_catboost_combined", cat, combined, y, ids, start, cat.tree_count_, "nvidia_lora/benchmark"
        )
        if name == "frozen":
            frozen_z = z
        else:
            del combined
            both = [np.column_stack((tokens[:, 1:-1], original, adapted))
                    for tokens, original, adapted in zip(x, frozen_z, z)]
            summary["both_xgb_combined"] = fit_xgb("both_xgb_combined", both, y, RAW_PARAMS, ids,
                                                   "nvidia_lora/benchmark")
            del both
        del z, arrays
    (RUN / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k:{s:round(v[s]["ap"],6) for s in ("val","test")} for k,v in summary.items()}), flush=True)


def supplement():
    """Check fixed tree count and score blending without changing the end-to-end baselines."""
    from scipy.special import logit
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier

    x, y, ids = inputs()
    names = ("benchmark_frozen_xgb_combined", "supervised_predictions", "lora_linear_predictions")
    values = []
    for name in names:
        with np.load(RUN / f"{name}.npz") as saved:
            for i, split in enumerate(SPLITS[1:], 1):
                assert np.array_equal(saved[f"{split}_id"], ids[i])
                assert np.array_equal(saved[f"{split}_y"], y[i])
            values.append([saved["val_score"], saved["test_score"]])
    reports = {}
    for name, i in (("frozen_xgb_plus_supervised_lora", 1), ("frozen_xgb_plus_linear_lora", 2)):
        a = [logit(np.clip(np.column_stack((q, r)), 1e-7, 1-1e-7)) for q,r in zip(values[0], values[i])]
        head = LogisticRegression(C=.1, max_iter=500).fit(a[0], y[1])
        reports[name] = save_scores(name, head, [None, *a], [y[1], *y[1:]], ids, perf_counter(),
                                   output_prefix="nvidia_lora/supplement")
    existing = json.loads((RUN / "benchmark_frozen_xgb_combined.json").read_text())
    tree_count = existing["best_trees"]
    assert tree_count == 32
    # The frozen result already used exactly these 32 trees and the same parameters.
    reports["fixed32_frozen_xgb_combined"] = existing
    arrays = [np.load(DATA / f"ibm_lora_{s}_embeddings.npy", mmap_mode="r") for s in SPLITS]
    pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
    z = [pca.fit_transform(arrays[0]), *(pca.transform(a) for a in arrays[1:])]
    combined = [np.column_stack((tokens[:, 1:-1], a)) for tokens,a in zip(x,z)]
    model = XGBClassifier(**(RAW_PARAMS | {"n_estimators": tree_count}), random_state=SEED,
                          n_jobs=4, scale_pos_weight=1., tree_method="hist", device="cpu")
    start = perf_counter()
    model.fit(combined[0], y[0], verbose=False)
    reports["fixed32_lora_xgb_combined"] = save_scores(
        "fixed32_lora_xgb_combined", model, combined, y, ids, start, tree_count,
        output_prefix="nvidia_lora/supplement"
    )
    (RUN / "supplement.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("adapt", "benchmark", "supplement"))
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    RUN.mkdir(exist_ok=True)
    if args.stage == "adapt":
        adapt(args.steps)
    elif args.stage == "benchmark":
        benchmark()
    else:
        supplement()
