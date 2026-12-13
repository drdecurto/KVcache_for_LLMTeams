"""Model wrapper with explicit, block-addressable KV state.

``encode``  : run a context made of token *segments* once and return its KV
              tensors, the [start, end) span of every segment, and optional
              per-position statistics used by retention policies.
``step``    : continue from a (possibly pruned) KV state with new tokens,
              keeping original positions for surviving keys.
``generate``: greedy decoding on top of ``step``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch

from . import cache as C

SENTINEL = "⟪KVTEAM-SPLIT⟫"


@dataclass
class Encoded:
    ids: List[int]
    spans: List[Tuple[int, int]]          # one per input segment
    layers: C.Layers
    attn_recv: Optional[torch.Tensor] = None   # [T] accumulated attention received (H2O-style)
    hidden: Optional[torch.Tensor] = None      # [T, d] last-layer hidden states
    seconds: float = 0.0
    hid_layers: Optional[dict] = None          # {layer index: [T, d] float32 on device}

    @property
    def n_tokens(self) -> int:
        return len(self.ids)


class Engine:
    def __init__(self, model, tokenizer, device=None):
        self.model = model.eval()
        self.tok = tokenizer
        self.device = device or next(model.parameters()).device

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: str, dtype: str = "bf16", attn: str = "eager", device: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        td = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=td, attn_implementation=attn)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        return cls(model, tok, torch.device(device))

    # --------------------------------------------------------------- tokenising
    def ids(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def chat_frame(self, system: str) -> Tuple[str, str]:
        """Render the chat template around a user turn and split it.

        Returns (head, tail): ``head`` ends where the user content starts and
        ``tail`` closes the user turn and opens the assistant turn (thinking
        disabled where the template supports it).
        """
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": SENTINEL}]
        try:
            text = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:  # template without extra kwargs support
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        head, tail = text.split(SENTINEL)
        return head, tail

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def encode(self, segments: Sequence[Sequence[int]], want_attn: bool = False,
               want_hidden: bool = False, positions: Optional[Sequence[int]] = None,
               hidden_layers: Optional[Sequence[int]] = None) -> Encoded:
        """``positions``: explicit position id per token (default 0..T-1); lets a context be
        encoded with position holes.  ``hidden_layers``: hidden-state indices to return
        (0 = embeddings, L = output of layer L)."""
        ids: List[int] = []
        spans: List[Tuple[int, int]] = []
        for seg in segments:
            spans.append((len(ids), len(ids) + len(seg)))
            ids.extend(seg)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        t0 = time.perf_counter()
        kw = {}
        if positions is not None:
            assert len(positions) == len(ids)
            kw["position_ids"] = torch.tensor([list(positions)], dtype=torch.long, device=self.device)
        out = self.model(input_ids=x, use_cache=True, output_attentions=want_attn,
                         output_hidden_states=want_hidden or bool(hidden_layers), **kw)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        layers = [(k.detach(), v.detach()) for k, v in C.to_layers(out.past_key_values)]
        attn_recv = None
        if want_attn:
            if out.attentions is None or out.attentions[0] is None:
                raise RuntimeError("attentions unavailable: load the model with attn='eager'")
            acc = torch.zeros(len(ids), dtype=torch.float32, device=self.device)
            for a in out.attentions:           # [1, H, T, T]; column j = attention received by j
                acc += a[0].float().sum(dim=(0, 1))
            attn_recv = (acc / (len(out.attentions) * out.attentions[0].shape[1])).cpu()
        hidden = out.hidden_states[-1][0].float().cpu() if want_hidden else None
        hl = None
        if hidden_layers:
            n = len(out.hidden_states) - 1
            hl = {L: out.hidden_states[L][0].float() for L in hidden_layers if 0 <= L <= n}
        del out
        return Encoded(ids=ids, spans=spans, layers=layers, attn_recv=attn_recv, hidden=hidden,
                       seconds=dt, hid_layers=hl)

    # ------------------------------------------------------------ RoPE re-rotation
    def _inv_freq(self) -> torch.Tensor:
        base = getattr(self.model, "model", self.model)
        return base.rotary_emb.inv_freq.float()

    @torch.no_grad()
    def rerotate(self, layers: C.Layers, old_pos: torch.Tensor, new_pos: torch.Tensor) -> C.Layers:
        """Move cached keys from positions ``old_pos`` to ``new_pos`` without recomputation.

        In a RoPE model the cached key at position p is R(p)·k, and rotations compose, so the
        key the model would have stored at position p' is R(p' - p) applied to the cached one.
        Values carry no position.  Used to close the position holes left by eviction
        ("position compaction").  Computed in float32, stored back in the cache dtype.
        """
        delta = (new_pos.to(self.device) - old_pos.to(self.device)).float()
        ang = delta[:, None] * self._inv_freq().to(self.device)[None, :]       # [T, d/2]
        emb = torch.cat([ang, ang], dim=-1)                                     # [T, d]
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        out = []
        for k, v in layers:
            kf = k.float()
            h = kf.shape[-1] // 2
            rot = torch.cat([-kf[..., h:], kf[..., :h]], dim=-1)
            out.append(((kf * cos + rot * sin).to(k.dtype), v))
        return out

    @torch.no_grad()
    def step(self, layers: C.Layers, keep_idx: Optional[torch.Tensor], orig_len: int,
             new_ids: Sequence[int], want_attn: bool = False):
        """Continue with ``new_ids`` from the KV state restricted to ``keep_idx``.

        ``orig_len`` is the number of positions already consumed (the length of
        the context the KV state was computed from, *before* any eviction).
        Returns (logits [n, V], new full layers incl. the new tokens, kept
        positions of the returned state, attention-to-context or None).
        """
        if keep_idx is None:
            keep_idx = torch.arange(C.seq_len(layers), device=self.device)
        keep_idx = keep_idx.to(self.device)
        pruned = C.select(layers, keep_idx)          # copies -> base state is never mutated
        n = len(new_ids)
        x = torch.tensor([list(new_ids)], dtype=torch.long, device=self.device)
        pos = torch.arange(orig_len, orig_len + n, device=self.device)[None]
        mask = torch.ones(1, keep_idx.numel() + n, dtype=torch.long, device=self.device)
        out = self.model(input_ids=x, past_key_values=C.make_cache(pruned), position_ids=pos,
                         attention_mask=mask, use_cache=True, output_attentions=want_attn)
        attn_ctx = None
        if want_attn:
            acc = torch.zeros(keep_idx.numel(), dtype=torch.float32, device=self.device)
            for a in out.attentions:           # [1, H, n, kept + n]
                acc += a[0, :, :, : keep_idx.numel()].float().sum(dim=(0, 1))
            attn_ctx = (acc / (len(out.attentions) * out.attentions[0].shape[1] * n)).cpu()
        new_layers = [(k.detach(), v.detach()) for k, v in C.to_layers(out.past_key_values)]
        new_keep = torch.cat([keep_idx, pos[0]])
        return out.logits[0].float(), new_layers, new_keep, attn_ctx

    @torch.no_grad()
    def extend(self, layers: C.Layers, new_ids: Sequence[int], positions: Sequence[int]) -> C.Layers:
        """Append ``new_ids`` at explicit ``positions`` to an (already pruned) KV state and return the
        extended state (no logits needed).  Used to re-encode selected blocks at their original
        positions on top of surviving cached blocks (per-block refresh)."""
        n = len(new_ids)
        x = torch.tensor([list(new_ids)], dtype=torch.long, device=self.device)
        pos = torch.tensor([list(positions)], dtype=torch.long, device=self.device)
        mask = torch.ones(1, C.seq_len(layers) + n, dtype=torch.long, device=self.device)
        out = self.model(input_ids=x, past_key_values=C.make_cache(C.select(layers, torch.arange(C.seq_len(layers), device=self.device))),
                         position_ids=pos, attention_mask=mask, use_cache=True)
        return [(k.detach(), v.detach()) for k, v in C.to_layers(out.past_key_values)]

    @torch.no_grad()
    def generate(self, layers: C.Layers, keep_idx: Optional[torch.Tensor], orig_len: int,
                 new_ids: Sequence[int], max_new_tokens: int = 32,
                 stop_ids: Sequence[int] = ()) -> List[int]:
        """Greedy decoding from a (possibly pruned) KV state."""
        logits, st, keep, _ = self.step(layers, keep_idx, orig_len, new_ids)
        pos = orig_len + len(new_ids)
        out: List[int] = []
        stop = set(stop_ids)
        if self.tok.eos_token_id is not None:
            stop.add(self.tok.eos_token_id)
        nxt = int(logits[-1].argmax())
        while len(out) < max_new_tokens and nxt not in stop:
            out.append(nxt)
            x = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            p = torch.tensor([[pos]], dtype=torch.long, device=self.device)
            m = torch.ones(1, C.seq_len(st) + 1, dtype=torch.long, device=self.device)
            o = self.model(input_ids=x, past_key_values=C.make_cache(st), position_ids=p,
                           attention_mask=m, use_cache=True)
            st = C.to_layers(o.past_key_values)
            pos += 1
            nxt = int(o.logits[0, -1].argmax())
        return out

    # ------------------------------------------------------------ option scoring
    def option_ids(self, options: Sequence[str]) -> List[int]:
        """First token id of each option string (used for constrained scoring)."""
        firsts = [self.ids(o)[0] for o in options]
        if len(set(firsts)) != len(firsts):
            raise ValueError(f"options {options} do not have distinct first tokens: {firsts}")
        return firsts

    @staticmethod
    def choose(last_logits: torch.Tensor, opt_ids: Sequence[int]):
        """-> (index of best option, margin to runner-up in nats, whether the
        unconstrained argmax is one of the options, log-prob of every option)."""
        lp = torch.log_softmax(last_logits, dim=-1)
        vals = lp[list(opt_ids)]
        order = torch.argsort(vals, descending=True)
        best = int(order[0])
        margin = float(vals[order[0]] - vals[order[1]]) if len(opt_ids) > 1 else float("inf")
        onformat = int(last_logits.argmax()) in set(opt_ids)
        return best, margin, onformat, [round(float(x), 4) for x in vals]
