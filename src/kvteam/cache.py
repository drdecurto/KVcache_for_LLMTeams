"""Explicit KV-cache tensors.

A cache is held as a plain list ``[(K_l, V_l)]`` with one pair per layer and
shape ``[1, H_kv, T, d_head]``.  Nothing here depends on a serving backend:
eviction is an ``index_select`` over the token axis.

Note on positions (RoPE models such as Qwen3): the rotary phase is applied to
the keys *before* they are cached, so a surviving key keeps the position it was
computed at.  After eviction the caller must therefore pass explicit
``position_ids`` for new tokens (continuing from the ORIGINAL length), not the
shortened cache length.  ``Engine.step`` does this.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
from transformers import DynamicCache

Layers = List[Tuple[torch.Tensor, torch.Tensor]]


def to_layers(cache) -> Layers:
    """HF cache object -> list of (K, V) tensors (no copy)."""
    if hasattr(cache, "key_cache"):  # transformers <= 4.53
        return [(k, v) for k, v in zip(cache.key_cache, cache.value_cache)]
    if hasattr(cache, "layers"):  # transformers >= 4.54
        return [(l.keys, l.values) for l in cache.layers]
    return [(k, v) for k, v in cache]  # legacy tuple


def make_cache(layers: Layers) -> DynamicCache:
    """list of (K, V) -> a fresh DynamicCache the model may append to."""
    legacy = tuple((k, v) for k, v in layers)
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(legacy)
    return DynamicCache(legacy)  # pragma: no cover (newer API)


def select(layers: Layers, keep_idx: torch.Tensor) -> Layers:
    """Keep only the token positions in ``keep_idx`` (sorted LongTensor). Copies."""
    return [(k.index_select(2, keep_idx), v.index_select(2, keep_idx)) for k, v in layers]


def seq_len(layers: Layers) -> int:
    return int(layers[0][0].shape[2])


def kv_bytes(layers: Layers, n_tokens: int | None = None) -> int:
    """Resident bytes of the KV state (for ``n_tokens`` tokens if given)."""
    total = 0
    for k, v in layers:
        per_tok = (k[0, :, 0].numel() * k.element_size()) + (v[0, :, 0].numel() * v.element_size())
        total += per_tok * (k.shape[2] if n_tokens is None else n_tokens)
    return int(total)


def bytes_per_token(layers: Layers) -> int:
    return kv_bytes(layers, 1)


def spans_to_index(spans: Sequence[Tuple[int, int]], device=None) -> torch.Tensor:
    """Union of half-open [s, e) spans -> sorted LongTensor of positions."""
    idx: list[int] = []
    for s, e in spans:
        idx.extend(range(s, e))
    idx = sorted(set(idx))
    return torch.tensor(idx, dtype=torch.long, device=device)
