# SPDX-License-Identifier: Apache-2.0
# Token constants and field rules adapted from NVIDIA, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""CPU port of the fixed-vocabulary NVIDIA TabFormer tokenizer and NB04/05."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.utils import murmurhash3_32
from tqdm import tqdm

from tabformer import (COMBINED_PARAMS, DATA, EMBED_PARAMS, RAW_PARAMS, RESULTS, SEED, SPLITS,
                       encode_raw, fit_xgb, frames, raw_features)

KNOWN_MCCS = [
    -1, 1711, 3000, 3001, 3005, 3006, 3007, 3008, 3009, 3058, 3066,
    3075, 3132, 3144, 3174, 3256, 3260, 3359, 3387, 3389, 3390, 3393,
    3395, 3405, 3504, 3509, 3596, 3640, 3684, 3722, 3730, 3771, 3775,
    3780, 4111, 4112, 4121, 4131, 4214, 4411, 4511, 4722, 4784, 4814,
    4829, 4899, 4900, 5045, 5094, 5192, 5193, 5211, 5251, 5261, 5300,
    5310, 5311, 5411, 5499, 5533, 5541, 5621, 5651, 5655, 5661, 5712,
    5719, 5722, 5732, 5733, 5812, 5813, 5814, 5815, 5816, 5912, 5921,
    5932, 5941, 5942, 5947, 5970, 5977, 6300, 7011, 7210, 7230, 7276,
    7349, 7393, 7531, 7538, 7542, 7549, 7801, 7802, 7832, 7922, 7995,
    7996, 8011, 8021, 8041, 8043, 8049, 8062, 8099, 8111, 8931, 9402,
]

INDUSTRY_RANGES = [
    (0, 1499, "AGRICULTURAL"),
    (1500, 2999, "CONTRACTED"),
    (3000, 3299, "AIRLINES"),
    (3300, 3499, "CAR_RENTAL"),
    (3500, 3999, "LODGING"),
    (4000, 4799, "TRANSPORTATION"),
    (4800, 4999, "UTILITIES"),
    (5000, 5599, "RETAIL"),
    (5600, 5699, "CLOTHING"),
    (5700, 7299, "MISC_STORES"),
    (7300, 7999, "BUSINESS"),
    (8000, 8999, "PROFESSIONAL"),
    (9000, 9999, "GOVERNMENT"),
]

CHIP_MAPPING = {
    "SWIPE TRANSACTION": "SWIPE",
    "CHIP TRANSACTION": "CHIP",
    "ONLINE TRANSACTION": "ONLINE",
}

ALL_STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    "DC", "PR", "VI", "GU", "AS", "MP", "XX", "ONLINE",
]

AMOUNT_THRESHOLDS = [0, 10, 50, 100, 500, 1000, 5000]

MODEL = Path("vendor/nvidia/models/decoder-foundation-model")
WEIGHTS = DATA / "nvidia.safetensors"
WEIGHTS_SHA256 = "71c5899c2ab0146c209207d67efc65dda882f4966ae09877b2580c14bcb62cbe"


def raw_tokens(frame):
    """Returns BOS, the notebook's 12 fixed fields, and EOS, without trailing padding."""
    columns = []
    offset = 5

    def emit(values, n):
        nonlocal offset
        value = np.asarray(values, dtype=np.int64)
        assert value.min() >= 0 and value.max() < n
        columns.append(value + offset)
        offset += n

    def encode(values, labels, default):
        vocabulary = list(dict.fromkeys([*sorted(set(labels)), default]))
        code = {label: index for index, label in enumerate(vocabulary)}
        emit(values.map(code).fillna(code[default]), len(vocabulary))

    stamps = pd.to_datetime(
        frame.Year + "-" + frame.Month.str.zfill(2) + "-" + frame.Day.str.zfill(2)
        + " " + frame.Time.fillna("00:00"), format="%Y-%m-%d %H:%M"
    )
    amounts = frame.Amount.str.replace("$", "", regex=False).astype(float)
    emit(np.searchsorted(AMOUNT_THRESHOLDS[1:], amounts, side="right"), 7)

    merchants = frame["Merchant Name"].str.upper().str.replace(r"[^A-Z0-9\s\-]", "", regex=True)
    buckets = {merchant: murmurhash3_32(merchant, seed=0, positive=True) % 2000
               for merchant in merchants.unique()}
    emit(merchants.map(buckets), 2000)

    mcc = frame.MCC.fillna("-1").astype(int)
    industries = pd.Series("GENERAL", index=frame.index)
    for lo, hi, label in INDUSTRY_RANGES:
        industries.loc[mcc.between(lo, hi)] = label
    encode(industries, [label for _, _, label in INDUSTRY_RANGES], "GENERAL")
    encode(mcc.astype(str), [str(code) for code in KNOWN_MCCS], "-1")
    emit(stamps.dt.hour, 24)
    emit(stamps.dt.dayofweek, 7)
    emit(stamps.dt.month - 1, 12)
    emit(frame.Card.astype(int).clip(0, 9), 10)
    encode(frame["Use Chip"].str.upper().map(CHIP_MAPPING), CHIP_MAPPING.values(), "UNK")
    emit(frame.Zip.fillna("00000").str.replace(".0", "", regex=False).str[:3].str.zfill(3).astype(int), 1000)
    encode(frame["Merchant State"].fillna("XX").str.upper().str.strip(), ALL_STATES, "XX")
    emit(frame.User.astype(int).clip(0, 2999), 3000)
    assert offset == 6251
    return np.column_stack([np.ones(len(frame), dtype=np.int64), *columns,
                            np.full(len(frame), 2, dtype=np.int64)])


def extract(batch_size, scratch_steps=None, extension=False, masked=False):
    import torch
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM

    start = perf_counter()
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = LlamaForCausalLM(LlamaConfig.from_pretrained(MODEL))
    if scratch_steps:
        weight_path = DATA / f"nvidia_{'masked' if masked else 'demo'}_{scratch_steps}.pt"
        expected = hashlib.sha256(weight_path.read_bytes()).hexdigest()
        model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    else:
        expected = WEIGHTS_SHA256
        assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == expected
        model.load_state_dict(load_file(WEIGHTS))
    count = sum(parameter.numel() for parameter in model.parameters())
    dtype = torch.float16 if device == "mps" else torch.float32
    model = model.model.to(device=device, dtype=dtype).eval()
    # Causality and the key-padding mask make the 114 trailing PADs redundant at EOS.
    prefix = f"{'masked' if masked else 'scratch'}{scratch_steps}" if scratch_steps else "ibm"
    bidirectional = torch.zeros((1, 1, 14, 14), device=device, dtype=dtype) if masked else None
    for name in (("extension",) if extension else SPLITS):
        source = pq.ParquetFile(DATA / f"ibm_{name}.parquet")
        destination = DATA / f"{prefix}_{name}_embeddings.npy"
        temporary = destination.with_suffix(".part")
        out = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                       shape=(source.metadata.num_rows, model.config.hidden_size))
        pos = 0
        with tqdm(total=len(out), desc=name, mininterval=8) as progress, torch.inference_mode():
            for part in source.iter_batches(batch_size=192 * batch_size):
                ids = raw_tokens(part.to_pandas())
                for offset in range(0, len(ids), batch_size):
                    batch = torch.from_numpy(ids[offset:offset + batch_size]).to(device)
                    states = model(input_ids=batch, attention_mask=bidirectional,
                                   use_cache=False).last_hidden_state[:, -1, :]
                    x = states.float().cpu().numpy()
                    assert np.isfinite(x).all()
                    out[pos:pos + len(batch)] = x
                    pos += len(batch)
                    progress.update(len(batch))
        assert pos == len(out)
        out.flush()
        del out
        temporary.replace(destination)
    meta = {"device": device, "dtype": str(dtype), "parameters": count,
            "runtime_s": round(perf_counter() - start, 2), "checkpoint_sha256": expected}
    meta_name = f"{prefix}{'_extension' if extension else ''}_embeddings_meta.json"
    (RESULTS / meta_name).write_text(json.dumps(meta, indent=2))


def fit_heads(controls=False, scratch_steps=None, masked=False):
    start = perf_counter()
    prefix = f"{'masked' if masked else 'scratch'}{scratch_steps}" if scratch_steps else "ibm"
    matrices = [np.load(DATA / f"{prefix}_{name}_embeddings.npy", mmap_mode="r") for name in SPLITS]
    # shortcut: randomized PCA is deterministic here and keeps full-size PCA practical on 16 GiB.
    pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
    # MPS extraction writes full precision but inference itself uses FP16.
    embeddings = [pca.fit_transform(matrices[0]), *(pca.transform(emb) for emb in matrices[1:])]
    (RESULTS / f"{prefix}_pca.json").write_text(json.dumps(
        {"components": 64, "explained_variance": float(pca.explained_variance_ratio_.sum()),
         "runtime_s": round(perf_counter() - start, 2)}, indent=2))
    parts = frames()
    raw = encode_raw([raw_features(part) for part in parts])
    y = [part.fraud.to_numpy() for part in parts]
    row_ids = [part.row_id.to_numpy() for part in parts]
    combined = [np.hstack(pair) for pair in zip(raw, embeddings)]
    if controls:
        fit_xgb("combined_fixed_head", combined, y, RAW_PARAMS, row_ids)
        fit_xgb("raw_combined_head", raw, y, COMBINED_PARAMS, row_ids)
        shared = [raw_tokens(part)[:, 1:-1] for part in parts]
        fit_xgb("shared_fields", shared, y, RAW_PARAMS, row_ids)
        fit_xgb("shared_fields_combined", [np.hstack(pair) for pair in zip(shared, embeddings)],
                y, RAW_PARAMS, row_ids)
    else:
        fit_xgb("checkpoint", embeddings, y, EMBED_PARAMS, row_ids, output_prefix=prefix)
        fit_xgb("combined", combined, y, COMBINED_PARAMS, row_ids, output_prefix=prefix)


def fit_ablation(seed):
    parts = frames()
    raw = encode_raw([raw_features(part) for part in parts])
    y = [part.fraud.to_numpy() for part in parts]
    row_ids = [part.row_id.to_numpy() for part in parts]
    for objective in ("causal", "masked"):
        name = f"{objective}_seed{seed}"
        with np.load(DATA / f"ablation_{name}.npz") as embeds:
            combined = [np.hstack([x, embeds[f"arr_{i}"]]) for i, x in enumerate(raw)]
        fit_xgb(name, combined, y, RAW_PARAMS, row_ids, output_prefix="ablation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["encode", "extract", "fit", "controls", "ablation"])
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extension", action="store_true")
    parser.add_argument("--scratch-steps", type=int)
    parser.add_argument("--masked", action="store_true")
    args = parser.parse_args()
    if args.masked and args.scratch_steps is None:
        parser.error("--masked requires --scratch-steps")
    if args.operation == "encode":
        print(raw_tokens(pd.read_parquet(DATA / "ibm_test.parquet").head(5)))
    elif args.operation == "extract":
        extract(args.batch_size, args.scratch_steps, args.extension, args.masked)
    elif args.operation == "ablation":
        fit_ablation(args.seed)
    else:
        fit_heads(controls=args.operation == "controls", scratch_steps=args.scratch_steps, masked=args.masked)
