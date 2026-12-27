"""A decoder with two paths: recompute the prefix or append into a static KV cache."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 256
    width: int = 128
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    context: int = 1024

    def __post_init__(self):
        if (
            min(self.vocab, self.width, self.layers, self.heads, self.kv_heads, self.context)
            < 1
        ):
            raise ValueError("all dimensions must be positive")
        if self.width % self.heads or self.heads % self.kv_heads:
            raise ValueError("width must divide into heads, and heads into KV groups")

    @property
    def head_dim(self):
        return self.width // self.heads


class KVCache:
    """One request, one model, one shared cursor across all layers and batch rows."""

    def __init__(self, model: "Decoder", batch: int, capacity: int):
        cfg = model.cfg
        if batch < 1 or not 1 <= capacity <= cfg.context:
            raise ValueError("invalid batch size or cache capacity")
        self.model = model
        self.length = 0
        self.capacity = capacity
        self.batch = batch
        # Allocate only the KV heads. Expansion for attention is transient.
        shape = (cfg.layers, 2, batch, cfg.kv_heads, capacity, cfg.head_dim)
        self.data = model.token.weight.new_empty(shape)

    @property
    def allocated_bytes(self):
        return self.data.numel() * self.data.element_size()

    @property
    def used_bytes(self):
        return self.allocated_bytes // self.capacity * self.length

    def reset(self):
        # Old entries are unreachable, not zeroed. Use a new cache across trust boundaries.
        self.length = 0


def causal_mask(start: int, count: int, device: torch.device) -> Tensor:
    """Rows are new queries. Column j is visible iff j <= the absolute query position."""
    query = torch.arange(start, start + count, device=device)
    key = torch.arange(start + count, device=device)
    return key[None, :] <= query[:, None]


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.pre = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, cfg.width + 2 * cfg.kv_heads * cfg.head_dim, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(cfg.width),
            nn.Linear(cfg.width, 4 * cfg.width),
            nn.GELU(),
            nn.Linear(4 * cfg.width, cfg.width),
        )

    def forward(self, x, layer_cache, start, mask):
        batch, count, width = x.shape
        cfg = self.cfg
        kv_width = cfg.kv_heads * cfg.head_dim
        q, k, v = self.qkv(self.pre(x)).split([width, kv_width, kv_width], dim=-1)

        def split_heads(t):
            return t.reshape(batch, count, -1, cfg.head_dim).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))
        if layer_cache is not None:
            end = start + count
            keys, values = layer_cache.unbind(0)
            keys[:, :, start:end].copy_(k)
            values[:, :, start:end].copy_(v)
            k, v = keys[:, :, :end], values[:, :, :end]

        groups = cfg.heads // cfg.kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        # The uncached path uses PyTorch's square causal mask as an independent reference.
        z = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=layer_cache is None
        )
        x = x + self.out(z.transpose(1, 2).reshape(batch, count, width))
        return x + self.ff(x)


class Decoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)

    @torch.inference_mode()
    def forward(
        self, tokens: Tensor, cache: Optional[KVCache] = None, *, last_only: bool = False
    ) -> Tensor:
        if tokens.ndim != 2 or min(tokens.shape) < 1:
            raise ValueError("expected nonempty [batch, tokens]")
        batch, count = tokens.shape
        start = 0
        mask = None
        if cache is not None:
            if cache.model is not self or cache.batch != batch:
                raise ValueError("cache belongs to a different model or batch")
            if (
                cache.data.device != self.token.weight.device
                or cache.data.dtype != self.token.weight.dtype
            ):
                raise ValueError("model dtype or device changed, create a new cache")
            start = cache.length
            if start + count > cache.capacity:
                raise ValueError("cache capacity exceeded")
            # A single new query can see the entire written prefix.
            if count > 1:
                mask = causal_mask(start, count, tokens.device)
        elif count > self.cfg.context:
            raise ValueError("context exceeded")

        pos = torch.arange(start, start + count, device=tokens.device)
        x = self.token(tokens) + self.position(pos)
        for i, block in enumerate(self.blocks):
            layer_cache = cache.data[i] if cache is not None else None
            x = block(x, layer_cache, start, mask)
        if last_only:
            x = x[:, -1:]
        logits = self.head(self.norm(x))
        # Only publish the cursor after every layer has written successfully.
        if cache is not None:
            cache.length += count
        return logits
