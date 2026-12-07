"""Audit frozen checkpoints and archived predictions on IBM TabFormer.

Run from the repo with --source pointing to the checkout holding the data
and --drive pointing to the synced sia_colab directory. No model fitting.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import r3_colab_train as train
from nvidia_port import ALL_STATES, KNOWN_MCCS

FIELDS = ("amount", "merchant_hash", "industry", "mcc", "hour", "weekday",
          "month", "card_index", "channel", "zip3", "state", "customer_id")
GEOGRAPHIES = ("Italy", "Other XX", "Known state")
# This reproduces the state vocabulary in raw_tokens(), including the shared fallback.
ZIP_MISSING = 5 + sum((7, 2000, 14, len(KNOWN_MCCS), 24, 7, 12, 10, 4))
STATE_XX = ZIP_MISSING + 1000 + sorted(ALL_STATES).index("XX")
MODELS = {
    "transformer_seed42": ("out4a/tf", "tcausal", "causal"),
    "transformer_seed1": ("out4b/tc_s1", "tcausal", "causal"),
    "transformer_seed2": ("out4b/tc_s2", "tcausal", "causal"),
    "gru_seed42": ("out/recent", "h512r", "gru"),
    "gru_seed1": ("out/recent_r512_o05_s1", "h512r", "gru"),
    "gru_seed2": ("out/recent_r512_o05_s2", "h512r", "gru"),
    "gru_classic_seed1": ("out/recent_c512_o05_s1", "h512", "gru"),
    "gru_classic_seed2": ("out/recent_c512_o05_s2", "h512", "gru"),
    "gru_classic_seed3": ("out/recent_c512_o05_s3", "h512", "gru"),
}


PERTURBED = ("transformer_seed42", "gru_seed42", "gru_classic_seed1")


def metrics(y, s, w=None):
    return {"ap": float(average_precision_score(y, s, sample_weight=w)),
            "roc_auc": float(roc_auc_score(y, s, sample_weight=w))}


def digest(row):
    return hashlib.sha256(row.astype("<i8").tobytes()).hexdigest()[:16]


def archive_metrics(y, s, geo, repeat):
    out = {"all": metrics(y, s)}
    for name, mask in {
        "Italy_only": geo == 0, "outside_Italy": geo != 0,
        "XX_only": geo <= 1, "known_state_only": geo == 2,
        "first_or_no_prior_24h_vs_all_negatives": ~repeat,
        "repeat_24h_vs_all_negatives": repeat | ~y,
    }.items():
        if np.unique(y[mask]).size == 2:
            out[name] = {**metrics(y[mask], s[mask]), "rows": int(mask.sum()),
                         "frauds": int(y[mask].sum())}
    top = np.argsort(-s, kind="stable")[:len(y) // 1000]
    for name, mask in {"prior_24h": repeat, "no_prior_24h": y & ~repeat,
                       "Italy": y & (geo == 0), "outside_Italy": y & (geo != 0)}.items():
        out[name + "_recall_at_budget"] = {"caught": int(mask[top].sum()), "frauds": int(mask.sum())}
    return out


def burst_flags(y, times, card):
    # Strictly earlier positive in the recorded test cohort, among positives only.
    ix = np.flatnonzero(y)
    order = ix[np.lexsort((times[ix], card[ix]))]
    flags = np.zeros(len(y), bool)
    for group in np.split(order, np.flatnonzero(np.diff(card[order])) + 1):
        previous = None
        for now in np.unique(times[group]):
            if previous is not None and now - previous <= 1440:
                flags[group[times[group] == now]] = True
            previous = now
    return flags


def sample(y, geo, size, rng):
    picks, weights = [], []
    for g in range(len(GEOGRAPHIES)):
        for label in (False, True):
            ix = np.flatnonzero((geo == g) & (y == label))
            n = min(len(ix), size * (2 if g == 2 and not label else 1))
            if n:
                picks.extend(rng.choice(ix, n, replace=False))
                weights.extend([len(ix) / n] * n)
    return np.array(picks), np.array(weights)


def get_streams(source, ids, picks, tokens, minute, user, merchant):
    runs = source / "results/r3/overnight"
    assert np.array_equal(np.load(runs / "ids_test.npy", mmap_mode="r"), ids)
    streams = []
    for name, group in (("user", user), ("merchant", merchant)):
        rows = np.load(runs / f"seq_test_{name}.npy", mmap_mode="r")[picks]
        valid = rows >= 0
        lengths = valid.sum(1)
        assert np.all(rows[np.arange(len(picks)), lengths - 1] == ids[picks])
        prior = valid & (np.arange(rows.shape[1]) < lengths[:, None] - 1)
        row_targets = np.broadcast_to(ids[picks, None], rows.shape)[prior]
        assert np.all(group[rows[prior]] == group[row_targets])
        assert np.all(minute[rows[prior]] < minute[row_targets])
        events = tokens[np.maximum(rows, 0)].copy()
        events[~valid] = 0
        streams.append((torch.from_numpy(events.astype(np.int64)), torch.from_numpy(lengths)))
    return streams


def variants(streams, donors, conditional, rng):
    n = len(donors)
    ix = torch.arange(n)
    target = streams[0][0][ix, streams[0][1] - 1]
    assert torch.equal(target, streams[1][0][ix, streams[1][1] - 1])
    groups = {name: [i] for i, name in enumerate(FIELDS)}
    groups.update(mcc_and_industry=[2, 3], state_and_zip=[9, 10],
                  geography_and_channel=[8, 9, 10], customer_and_card=[7, 11],
                  calendar=[4, 5, 6], merchant_profile=[1, 2, 3, 8, 9, 10])
    for name, cols in groups.items():
        for label, src in (("marginal", donors), ("within_geography", conditional)):
            updated = []
            for ev, lengths in streams:
                ev = ev.clone()
                ev[ix[:, None], (lengths - 1)[:, None], cols] = target[src][:, cols]
                updated.extend((ev, lengths))
            yield f"{label}/{name}", updated
    for label, selected in (("customer", (0,)), ("merchant", (1,)), ("both", (0, 1))):
        updated = []
        for g, (ev, lengths) in enumerate(streams):
            updated.extend((target[:, None], torch.ones_like(lengths)) if g in selected else (ev, lengths))
        yield f"remove_history/{label}", updated
    updated = []
    for ev, lengths in streams:
        ev = ev.clone()
        for i, length in enumerate(lengths.tolist()):
            ev[i, :length - 1] = ev[i, rng.permutation(length - 1)]
        updated.extend((ev, lengths))
    yield "shuffle_history/both", updated


def grad_and_attention(net, streams, y, w, attention):
    tok = net.enc.net.tok if attention else net.enc.tok
    results = []
    for start in range(0, len(y), 16):
        batch = [(ev[start:start + 16], lengths[start:start + 16]) for ev, lengths in streams]
        embeddings, matrices = [], []

        def capture_embedding(_module, _ids, output):
            embeddings.append(output.requires_grad_())

        sdpa = torch.nn.functional.scaled_dot_product_attention

        def capture_attention(q, k, v, *, attn_mask):
            with torch.no_grad():
                logits = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
                matrices.append(logits.masked_fill(~attn_mask, -torch.inf).softmax(-1).mean(1))
            return sdpa(q, k, v, attn_mask=attn_mask)

        hook = tok.register_forward_hook(capture_embedding)
        try:
            if attention:
                with patch.object(torch.nn.functional, "scaled_dot_product_attention", capture_attention):
                    score = net(*(item for pair in batch for item in pair))
            else:
                score = net(*(item for pair in batch for item in pair))
        finally:
            hook.remove()
        gradients = torch.autograd.grad(score.sum(), embeddings)
        per_row = {}
        for side, (name, (_, lengths)) in enumerate(zip(("customer", "merchant"), batch)):
            contrib = (embeddings[side] * gradients[side]).sum(-1).abs().detach()
            if attention:
                contrib = contrib[:, 1:-1].reshape(len(lengths), -1, 13)[:, :, :12]
                per_row[name + "/target_grad"] = contrib[:, -1]
                per_row[name + "/history_grad"] = contrib[:, :-1].sum(1)
                layers = len(net.enc.net.blocks)
                selected = matrices[side * layers:(side + 1) * layers]
                assert len(matrices) == 2 * layers
                roll = selected[-1][:, -1].clone()
                eye = torch.eye(roll.shape[-1])
                roll = (roll + eye[-1]) / 2
                for m in selected[-2::-1]:
                    roll = (torch.bmm(roll[:, None], m).squeeze(1) + roll) / 2
                if not torch.allclose(roll.sum(1), torch.ones(len(roll)), atol=1e-5):
                    raise ValueError("Attention rollout mass does not sum to one")
                for label, row in (("rollout", roll), ("last_attention", selected[-1][:, -1])):
                    body = row[:, 1:-1].reshape(len(lengths), -1, 13)[:, :, :12]
                    per_row[name + "/target_" + label] = body[:, -1]
                    per_row[name + "/history_" + label] = body[:, :-1].sum(1)
                    per_row[name + "/special_" + label] = 1 - body.sum((1, 2))[:, None]
            else:
                j = torch.arange(contrib.shape[1])[None, :]
                per_row[name + "/target_grad"] = contrib[torch.arange(len(lengths)), lengths - 1]
                per_row[name + "/history_grad"] = (contrib * (j < lengths[:, None] - 1)[..., None]).sum(1)
        results.append(per_row)
    out = {}
    for key in results[0]:
        rows = torch.cat([r[key] for r in results]).numpy()
        names = FIELDS if rows.shape[1] == 12 else ("mass",)
        out[key] = {label: dict(zip(names, np.average(rows[mask], axis=0, weights=w[mask]).tolist()))
                    for label, mask in (("fraud", y), ("legitimate", ~y))}
    return out


def gate_projection(net, events, y, w):
    # First-layer input-term contribution relative to the legitimate embedding mean.
    # Gate bias, recurrent contribution and nonlinear activation are excluded.
    with torch.inference_mode():
        x = net.enc.tok(events)
        mean = torch.from_numpy(np.average(x[~y].numpy(), axis=0, weights=w[~y])).to(x)
        delta = (x - mean) @ net.enc.rnn.weight_ih_l0.T
        rms = delta.reshape(len(x), len(FIELDS), 3, -1).square().mean(-1).sqrt().numpy()
    return {gate: dict(zip(FIELDS, np.average(rms[y, :, i], axis=0, weights=w[y]).tolist()))
            for i, gate in enumerate(("reset", "update", "new"))}


def pca_summary(events, y, w):
    # Descriptive PCA with equal total weight per class and inverse sampling weights
    # within each class. All 12 fields are nominal indicators (no ordinal token IDs).
    w = np.where(y, w / w[y].sum(), w / w[~y].sum()) / 2
    blocks, columns = [], []
    for j, field in enumerate(FIELDS):
        values = np.unique(events[:, j])
        blocks.append((events[:, j, None] == values).astype(float))
        columns.extend((field, int(token)) for token in values)
    x = np.concatenate(blocks, axis=1)
    x -= np.average(x, axis=0, weights=w)
    _, singular, loadings = np.linalg.svd(x * np.sqrt(w[:, None]), full_matrices=False)
    score = x @ loadings.T
    gap = np.abs(np.average(score[y], axis=0, weights=w[y]) -
                 np.average(score[~y], axis=0, weights=w[~y]))
    out = {}
    for j in np.union1d(np.arange(5), np.argsort(-gap)[:5]):
        v = loadings[j]
        out[f"PC{j + 1}"] = {"variance_share": float(singular[j] ** 2 / (singular ** 2).sum()),
                            "class_mean_gap": float(gap[j]),
                            "top_token_loadings": [{"field": columns[k][0], "token": columns[k][1], "loading": float(v[k])}
                                                   for k in np.argsort(-np.abs(v))[:8]],
                            "field_squared_loadings": {field: float(sum(value ** 2 for value, (f, _) in zip(v, columns) if f == field))
                                                       for field in FIELDS}}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-stratum", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--checkpoint", action="append", choices=PERTURBED,
                        help="run a subset of the frozen checkpoints (archived scores are always audited)")
    args = parser.parse_args()
    torch.set_num_threads(2)
    raw = pl.concat([pl.read_parquet(args.source / f"data/ibm_{name}.parquet",
                                   columns=["row_id", "Merchant State", "fraud"])
                     for name in ("test", "extension")])
    ids = raw["row_id"].to_numpy()
    y = raw["fraud"].to_numpy().astype(bool)
    state = raw["Merchant State"].fill_null("XX").str.to_uppercase().str.strip_chars()
    geo = np.where(state == "ITALY", 0, np.where(state.is_in([s for s in ALL_STATES if s != "XX"]), 2, 1))
    assert digest(ids) == "aaa9fb34a6a63301" and digest(ids[:100000]) == "6f4c13c9765df4b3"
    rng = np.random.default_rng(20261202)
    picks, w = sample(y, geo, args.per_stratum, rng)
    targets = np.arange(len(picks))
    yy, gg = y[picks], geo[picks]
    with tempfile.TemporaryDirectory(prefix="sia-fraud-audit-") as temp:
        # Stream the compressed arrays to disk once. Only small row slices become tensors.
        arrays = {}
        with ZipFile(args.source / "data/colab/ibm_events.npz") as archive:
            for name in ("tokens", "minute", "user", "merchant", "card"):
                path = Path(temp) / (name + ".npy")
                with archive.open(path.name) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                arrays[name] = np.load(path, mmap_mode="r")
        card = arrays["user"][ids] * 16 + arrays["card"][ids]
        repeat = burst_flags(y, arrays["minute"][ids], card)
        # Verify the full-cohort raw-to-token state distinction.
        assert np.array_equal(arrays["tokens"][ids, 10] == STATE_XX, geo <= 1)
        streams = get_streams(args.source, ids, picks, **{k: arrays[k] for k in ("tokens", "minute", "user", "merchant")})
        target = streams[0][0][torch.arange(len(picks)), streams[0][1] - 1]
        missing_zip = arrays["tokens"][ids, 9] == ZIP_MISSING
        universe = {}
        for label, rule in (("Italy", geo == 0), ("XX", geo <= 1), ("zip000", missing_zip),
                            ("XX_and_zip000", (geo <= 1) & missing_zip)):
            universe["rule_" + label] = {**metrics(y, rule), "flagged": int(rule.sum()),
                                         "flagged_fraud": int((rule & y).sum())}
        for name, (directory, tag, _) in MODELS.items():
            run = args.drive / directory
            if (run / "ids_test.npy").exists():
                assert np.array_equal(np.load(run / "ids_test.npy", mmap_mode="r"), ids)
            path = run / f"scores_ft2_pre_{tag}_test.npy"
            universe[name] = archive_metrics(y, np.load(path, mmap_mode="r"), geo, repeat)
            recorded_ap = json.loads((run / f"result_ft2_pre_{tag}.json").read_text())["test_full"]["ap"]
            assert np.isclose(universe[name]["all"]["ap"], recorded_ap, atol=1e-10, rtol=0)
            print("archive", name, universe[name]["all"], flush=True)
        for tag in ("best_on_validation", "best_fields_reference"):
            with np.load(args.source / f"results/r3/catboost/final_{tag}.npz") as r:
                assert np.array_equal(r["test_id"], ids) and np.array_equal(r["test_y"], y)
                universe["catboost_" + tag] = archive_metrics(y, r["test_score"], geo, repeat)

        print("sample", len(picks), int(yy.sum()), flush=True)
        result = {"source_test_id_digest": digest(ids), "state_XX_token": STATE_XX,
                  "sampling_seed": 20261202, "repeats": args.repeats,
                  "strata": {name: {"cohort": int((geo == i).sum()), "cohort_fraud": int((y & (geo == i)).sum()),
                                    "sample": int((gg == i).sum()), "sample_fraud": int((yy & (gg == i)).sum())}
                             for i, name in enumerate(GEOGRAPHIES)},
                  "full_test": universe, "pca": pca_summary(target.numpy(), yy, w), "checkpoints": {}}
        perturbations = []
        for _ in range(args.repeats):
            # Draw complete donor targets from the same weighted sample. Within-
            # geography donors preserve the raw-state stratum, not all correlates.
            marginal = rng.choice(targets, len(targets), p=w / w.sum())
            conditional = np.empty(len(targets), int)
            for i in range(len(GEOGRAPHIES)):
                pool = targets[gg == i]
                conditional[pool] = rng.choice(pool, len(pool), p=w[pool] / w[pool].sum())
            perturbations.append((marginal, conditional, int(rng.integers(2**32))))

        def save():
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

        save()
        for name in args.checkpoint or PERTURBED:
            directory, tag, architecture = MODELS[name]
            transformer = architecture == "causal"
            model = train.FraudNet(train.build({"arch": architecture, "d": 256, "hid": 512,
                                                "layers": 4 if transformer else 2})).eval()
            path = args.drive / directory / f"ft_ft2_pre_{tag}.pt"
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.requires_grad_(False)

            @torch.inference_mode()
            def predict(parts):
                return np.concatenate([model(parts[0][i:i + 32], parts[1][i:i + 32],
                                             parts[2][i:i + 32], parts[3][i:i + 32]).numpy()
                                       for i in range(0, len(yy), 32)])

            baseline = predict([item for pair in streams for item in pair])
            archived = np.load(path.with_name(f"scores_ft2_pre_{tag}_test.npy"), mmap_mode="r")[picks]
            diff = np.abs(baseline - archived)
            corr = np.corrcoef(baseline, archived)[0, 1]
            print(name, "match archived", float(diff.max()), float(corr), flush=True)
            assert np.isfinite(baseline).all() and corr > 0.999
            entry = {"checkpoint": str(path.relative_to(args.drive)), "match_archived_max_abs_logit": float(diff.max()),
                     "match_archived_logit_correlation": float(corr), "baseline": metrics(yy, baseline, w),
                     "baseline_Italy": metrics(yy[gg == 0], baseline[gg == 0], w[gg == 0]), "perturbations": {}}
            for repeat_index, (marginal, conditional, seed) in enumerate(perturbations):
                for label, rows in variants(streams, marginal, conditional, np.random.default_rng(seed)):
                    if repeat_index and label.startswith("remove_history"):
                        continue
                    s = predict(rows)
                    entry["perturbations"].setdefault(label, []).append({
                        **metrics(yy, s, w), "Italy": metrics(yy[gg == 0], s[gg == 0], w[gg == 0]),
                        "mean_abs_logit_change": float(np.average(np.abs(s - baseline), weights=w))})
                print(name, "perturbation repeat", repeat_index + 1, flush=True)
            entry["input_attribution"] = grad_and_attention(model, streams, yy, w, transformer)
            if not transformer:
                entry["input_gate_projection"] = gate_projection(model, target, yy, w)
            result["checkpoints"][name] = entry
            save()


if __name__ == "__main__":
    main()
