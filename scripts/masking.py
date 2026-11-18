"""Matched causal vs masked pretraining on IBM TabFormer."""
import argparse
import json
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
import torch
from torch import nn
from torch.nn import functional as F

from nvidia_port import raw_tokens
from tabformer import DATA, RESULTS, SEED, frames

VOCAB = 6252
MASK = 6251
WIDTH = 96
BATCH = 192


class TransactionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB, WIDTH)
        self.positions = nn.Embedding(14, WIDTH)
        block = nn.TransformerEncoderLayer(WIDTH, 4, WIDTH * 3, batch_first=True,
                                           norm_first=True, dropout=0, activation="gelu")
        self.layers = nn.TransformerEncoder(block, 2, norm=nn.LayerNorm(WIDTH),
                                            enable_nested_tensor=False)
        self.register_buffer("causal_mask", torch.ones(14, 14, dtype=torch.bool).triu(1))

    def forward(self, ids, causal):
        h = self.tokens(ids) + self.positions.weight
        return self.layers(h, mask=self.causal_mask if causal else None)


def train(model, clean, heldout, objective, steps, seed):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.0008)
    causal = objective == "causal"

    def task(rows):
        chosen = torch.rand(rows.shape[0], 12, device=rows.device).topk(k=2, dim=1).indices + 1
        batch = torch.arange(rows.shape[0], device=rows.device)[:, None]
        target = rows[batch, chosen]
        if causal:
            hidden = model(rows, causal=True)[batch, chosen - 1]
        else:
            corrupted = rows.clone()
            corrupted[batch, chosen] = MASK
            hidden = model(corrupted, causal=False)[batch, chosen]
        logits = F.linear(hidden, model.tokens.weight)
        return logits.flatten(0, 1), target.flatten()

    for step in range(1, steps + 1):
        batch = clean[torch.randint(len(clean), (BATCH,), device=clean.device)]
        opt.zero_grad(set_to_none=True)
        logits, target = task(batch)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(objective, step, round(float(loss.detach()), 4), flush=True)

    with torch.inference_mode():
        model.eval()
        torch.manual_seed(seed)
        scored = 0
        correct = 0
        nll = 0.0
        for batch in heldout.split(BATCH):
            logits, targets = task(batch)
            nll += float(F.cross_entropy(logits, targets, reduction="sum"))
            correct += int((logits.argmax(dim=1) == targets).sum())
            scored += len(targets)
        return {"valid_token_loss": nll / scored, "valid_token_accuracy": correct / scored,
                "valid_tokens_scored": scored}


@torch.inference_mode()
def encode(model, parts, causal, device):
    model.eval()
    return [
        np.concatenate([
            model(batch.to(device), causal=causal)[:, -1, :].cpu().numpy()
            for batch in torch.from_numpy(part).split(1024)
        ])
        for part in parts
    ]


def run(steps, seed):
    torch.set_num_threads(3)
    device = "cpu"
    parts = frames()
    rows = [raw_tokens(part) for part in parts]
    # Neither objective sees the fraud label in its input or loss.
    clean, heldout = [torch.from_numpy(part).to(device) for part in (rows[0], rows[1][:10_000])]
    for objective in ("causal", "masked"):
        start = perf_counter()
        torch.manual_seed(seed)
        model = TransactionEncoder().to(device)
        valid = train(model, clean, heldout, objective, steps, seed)
        embeds = encode(model, rows, objective == "causal", device)
        pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
        compressed = [pca.fit_transform(embeds[0]), *(pca.transform(part) for part in embeds[1:])]
        name = f"{objective}_seed{seed}"
        np.savez(DATA / f"ablation_{name}.npz", *compressed)
        (RESULTS / f"ablation_{name}_meta.json").write_text(json.dumps({
            "device": device, "architecture": "2x96 pre-norm Transformer", "seed": seed,
            "steps": steps, "batch": BATCH, "eligible_train_rows": len(clean),
            "parameters": sum(param.numel() for param in model.parameters()),
            "pca_components": 64, "runtime_s": round(perf_counter() - start, 2), **valid,
        }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.steps, args.seed)
