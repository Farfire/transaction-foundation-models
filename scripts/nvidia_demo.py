"""Train the original NVIDIA architecture from scratch on a small IBM corpus."""
import argparse
import json
import math
from time import perf_counter

import numpy as np
import polars as pl

from nvidia_port import MODEL, raw_tokens
from tabformer import DATA, RESULTS, SEED

TXNS = 19  # 247 tokens plus BOS/EOS, small enough for the local GPU.
SEQ = 1 + TXNS * 13


def corpus(users):
    protocol = json.loads((RESULTS / "tabformer_protocol.json").read_text())
    train_end, test_start = [int(protocol[key].replace("-", "")) for key in ("train_val_cutoff", "val_test_cutoff")]
    source = (
        pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0)
        .filter(pl.col("User").cast(pl.Int16).is_in(users))
        .drop("Is Fraud?", "Errors?")
        .with_columns(
            (pl.col("Year").cast(pl.Int32) * 10_000 + pl.col("Month").cast(pl.Int32) * 100
             + pl.col("Day").cast(pl.Int32)).alias("yyyymmdd")
        )
        .filter(pl.col("yyyymmdd") < test_start)
        .sort("User", "Card", "yyyymmdd", "Time")
        .collect(engine="streaming")
    )
    results = []
    for subset in (source.filter(pl.col("yyyymmdd") < train_end),
                   source.filter(pl.col("yyyymmdd") >= train_end)):
        fields = raw_tokens(subset.to_pandas())[:, 1:-1]
        assert fields.shape == (len(subset), 12)
        groups = subset.select("User", "Card").with_row_index()
        starts = groups.group_by("User", "Card", maintain_order=True).agg(
            pl.col("index").first(), pl.len()
        )
        sequences = []
        for start, length in starts.select("index", "len").iter_rows():
            chunks = length // TXNS
            if not chunks:
                continue
            blocks = fields[start:start + TXNS * chunks].reshape(chunks, TXNS, 12)
            full = np.full((chunks, SEQ), 3, dtype=np.int64)
            full[:, 0] = 1
            full[:, 1:].reshape(chunks, TXNS, 13)[:, :, :12] = blocks
            full[:, -1] = 2
            sequences.append(full)
        assert sequences
        results.append(np.concatenate(sequences))
    return results


def run(steps, n_users, masked=False):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    start = perf_counter()
    rng = np.random.default_rng(SEED)
    users = rng.choice(2000, n_users, replace=False).tolist()
    train, valid = corpus(users)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    config = LlamaConfig.from_pretrained(MODEL)
    model = LlamaForCausalLM(config).to(device)
    count = sum(param.numel() for param in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=.0002, betas=(.9, .95), weight_decay=.077)

    allowed = torch.zeros((1, 1, SEQ, SEQ), device=device)
    generator = torch.Generator().manual_seed(SEED)

    def loss(selection, rng=generator):
        x = torch.from_numpy(selection).to(device)
        if not masked:
            return model(input_ids=x, labels=x, use_cache=False).loss
        shape = (len(x), TXNS, 12)
        values = torch.rand(shape, generator=rng) < .15
        events = torch.rand((len(x), TXNS, 1), generator=rng) < .10
        keys = torch.rand((len(x), 1, 12), generator=rng) < .10
        selected = torch.zeros(len(x), SEQ, dtype=torch.bool)
        selected[:, 1:].reshape(len(x), TXNS, 13)[..., :12] = values | events | keys
        selected = selected.to(device)
        corrupt = x.masked_fill(selected, 4)
        hidden = model.model(input_ids=corrupt, attention_mask=allowed, use_cache=False).last_hidden_state
        return torch.nn.functional.cross_entropy(model.lm_head(hidden[selected]), x[selected])

    if masked:
        with torch.inference_mode():
            before = torch.from_numpy(train[:1]).to(device)
            after = before.clone()
            after[:, -2] = 4
            embeddings = [model.model(input_ids=ids, attention_mask=allowed, use_cache=False)
                          .last_hidden_state[:, 0] for ids in (before, after)]
            assert not torch.allclose(*embeddings), "The masked encoder must see both sides of a field"

    def validate():
        model.eval()
        with torch.inference_mode():
            validation_rng = torch.Generator().manual_seed(SEED + 1)
            values = [float(loss(valid[idx], validation_rng)) for idx in np.array_split(fold, 8)]
        model.train()
        return float(np.mean(values))

    fold = rng.choice(len(valid), min(32, len(valid)), replace=False)
    start_loss = validate()
    print("initial validation loss", start_loss, flush=True)
    for step in range(1, steps + 1):
        if step <= 10:
            lr = .0002 * step / 10
        else:
            progress = (step - 10) / (steps - 10)
            lr = .0000065 + (.0002 - .0000065) * (1 + math.cos(math.pi * progress)) / 2
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        batch_total = 0.
        for _ in range(4):
            objective = loss(train[rng.integers(len(train), size=4)]) / 4
            objective.backward()
            batch_total += float(objective.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % max(5, steps // 30) == 0:
            print(step, batch_total, flush=True)
    final = validate()
    result = {"seed": SEED, "device": device, "parameters": count, "steps": steps, "batch": 16,
              "objective": "masked" if masked else "causal",
              "tokens_per_sequence": SEQ, "users_sampled": n_users, "train_sequences": len(train), "val_sequences": len(valid),
              "val_sequences_scored": len(fold), "initial_val_token_loss": start_loss,
              "final_val_token_loss": final, "runtime_s": round(perf_counter() - start, 2)}
    tag = f"nvidia_masked_{steps}" if masked else f"nvidia_demo_{steps}"
    torch.save(model.state_dict(), DATA / f"{tag}.pt")
    result_path = RESULTS / ("nvidia_demo.json" if steps == 30 and not masked else f"{tag}.json")
    result_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--users", type=int, default=48)
    parser.add_argument("--masked", action="store_true")
    args = parser.parse_args()
    run(args.steps, args.users, args.masked)
