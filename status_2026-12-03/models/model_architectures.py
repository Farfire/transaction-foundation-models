"""Inference architectures for the December 3 GRU and causal-transformer weights."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


VOCAB_SIZE = 6_252
PADDING = 0
BOS = 1
EOS = 2
SEPARATOR = 3
EVENT_FIELDS = 12
MODEL_WIDTH = 256


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w


def rotary_position_embedding(x: torch.Tensor, theta: float) -> torch.Tensor:
    length = x.shape[-2]
    half_width = x.shape[-1] // 2
    frequencies = theta ** (
        -torch.arange(half_width, device=x.device, dtype=torch.float32) / half_width
    )
    angles = torch.arange(length, device=x.device, dtype=torch.float32)[:, None] * frequencies[None]
    cosine, sine = angles.cos(), angles.sin()
    first, second = x[..., :half_width], x[..., half_width:]
    return torch.cat((first * cosine - second * sine, first * sine + second * cosine), dim=-1)


class GroupedQueryAttention(nn.Module):
    def __init__(self, width: int = 256, heads: int = 4, key_value_heads: int = 2):
        super().__init__()
        self.h = heads
        self.kv = key_value_heads
        head_width = width // heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, key_value_heads * head_width, bias=False)
        self.v = nn.Linear(width, key_value_heads * head_width, bias=False)
        self.o = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        head_width = width // self.h
        q = self.q(x).view(batch, length, self.h, head_width).transpose(1, 2)
        k = self.k(x).view(batch, length, self.kv, head_width).transpose(1, 2)
        v = self.v(x).view(batch, length, self.kv, head_width).transpose(1, 2)
        q = rotary_position_embedding(q, 5e5)
        k = rotary_position_embedding(k, 5e5)
        k = k.repeat_interleave(self.h // self.kv, dim=1)
        v = v.repeat_interleave(self.h // self.kv, dim=1)

        position = torch.arange(length, device=x.device)
        allowed = position[None, :] <= position[:, None]
        allowed = allowed[None, None] & ~padding[:, None, None, :]
        allowed |= torch.eye(length, dtype=torch.bool, device=x.device)[None, None]
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.o(output.transpose(1, 2).reshape(batch, length, width))


class DecoderBlock(nn.Module):
    def __init__(self, width: int = 256, feedforward_width: int = 704):
        super().__init__()
        self.n1 = RMSNorm(width)
        self.n2 = RMSNorm(width)
        self.mix = GroupedQueryAttention(width, heads=4, key_value_heads=2)
        self.gate = nn.Linear(width, feedforward_width, bias=False)
        self.up = nn.Linear(width, feedforward_width, bias=False)
        self.down = nn.Linear(feedforward_width, width, bias=False)

    def forward(self, x: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        x = x + self.mix(self.n1(x), padding)
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class CausalTransformerEncoder(nn.Module):
    """Four-block causal decoder that returns the current event's EOS embedding."""

    def __init__(self):
        super().__init__()
        self.out_dim = MODEL_WIDTH
        self.net = CausalDecoder()

    def embed(self, events: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch, max_events, _ = events.shape
        lengths = lengths.to(events.device)[:, None]
        position = torch.arange(max_events, device=events.device)[None, :]
        valid = position >= max_events - lengths
        order = (position - (max_events - lengths)) % max_events
        events = events.gather(1, order[..., None].expand(-1, -1, EVENT_FIELDS))
        minutes = torch.zeros(batch, max_events, dtype=torch.long, device=events.device)
        return self.net.embed(events, minutes, valid)


class CausalDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = {"d": MODEL_WIDTH, "objective": "causal"}
        self.tok = nn.Embedding(VOCAB_SIZE, MODEL_WIDTH)
        self.blocks = nn.ModuleList(DecoderBlock() for _ in range(4))
        self.norm = RMSNorm(MODEL_WIDTH)
        self.head = nn.Linear(MODEL_WIDTH, VOCAB_SIZE, bias=False)

    def layout(self, events: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, count, _ = events.shape
        separators = torch.full(
            (batch, count, 1), SEPARATOR, dtype=events.dtype, device=events.device
        )
        body = torch.cat((events, separators), dim=-1)
        body = torch.where(valid[..., None], body, torch.zeros_like(body))
        bos = torch.full((batch, 1), BOS, dtype=events.dtype, device=events.device)
        eos = torch.full((batch, 1), EOS, dtype=events.dtype, device=events.device)
        return torch.cat((bos, body.reshape(batch, -1), eos), dim=1)

    def forward(
        self, events: torch.Tensor, minutes: torch.Tensor, valid: torch.Tensor, hidden: bool = False
    ) -> torch.Tensor:
        del minutes  # The trained causal checkpoint does not use continuous time features.
        ids = self.layout(events.long(), valid)
        x = self.tok(ids)
        padding = ids == PADDING
        for block in self.blocks:
            x = block(x, padding)
        x = self.norm(x)
        return x if hidden else self.head(x)

    def embed(self, events: torch.Tensor, minutes: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.forward(events, minutes, valid, hidden=True)[:, -1]


class GRUEncoder(nn.Module):
    """Two-layer GRU that returns the final event state for a stream."""

    def __init__(self):
        super().__init__()
        self.out_dim = 512
        self.tok = nn.Embedding(VOCAB_SIZE, MODEL_WIDTH)
        self.rnn = nn.GRU(MODEL_WIDTH, self.out_dim, num_layers=2, batch_first=True)
        self.proj = nn.Linear(self.out_dim, MODEL_WIDTH)
        self.field = nn.Embedding(EVENT_FIELDS, MODEL_WIDTH)
        self.head = nn.Linear(MODEL_WIDTH, VOCAB_SIZE, bias=False)

    def embed(self, events: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        token_embeddings = self.tok(events.long()).sum(2)
        packed = nn.utils.rnn.pack_padded_sequence(
            token_embeddings, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        return self.rnn(packed)[1][-1]


class FraudScoringModel(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.enc = encoder
        self.cls = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(2 * encoder.out_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(
        self,
        customer_events: torch.Tensor,
        customer_lengths: torch.Tensor,
        merchant_events: torch.Tensor,
        merchant_lengths: torch.Tensor,
    ) -> torch.Tensor:
        customer = self.enc.embed(customer_events, customer_lengths)
        merchant = self.enc.embed(merchant_events, merchant_lengths)
        return self.cls(torch.cat((customer, merchant), dim=1)).squeeze(1)


def build_model(model_type: str) -> FraudScoringModel:
    if model_type == "gru":
        return FraudScoringModel(GRUEncoder())
    if model_type == "causal_transformer":
        return FraudScoringModel(CausalTransformerEncoder())
    raise ValueError(f"Unsupported model type: {model_type}")


def load_model(model_type: str, checkpoint: str | Path) -> FraudScoringModel:
    """Load a state-dictionary checkpoint with PyTorch's restricted unpickler."""
    model = build_model(model_type)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
