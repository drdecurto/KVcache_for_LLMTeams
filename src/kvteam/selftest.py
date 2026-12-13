"""Correctness checks of the KV harness (run on the real model before any experiment).

A  cached continuation == full forward                      (exact prefix reuse)
B  evicting the LAST block == full forward with that block masked out
   (validates the eviction + explicit-position path against an independent computation)
C  keep-everything selection == untouched cache
D  resident bytes per token == 2 * L * H_kv * d_head * bytes
E  our greedy decode == HF generate (greedy)
F  the base KV state is never mutated by a continuation
G  RoPE re-rotation of cached keys == encoding the same text at shifted positions
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from . import cache as C
from .engine import Engine
from .tasks import make_episode


def run_checks(eng: Engine, tol: float = 5e-2, verbose: bool = True, min_agree: float = 1.0) -> dict:
    res = {}
    ep = make_episode("joinparity", 0, 123, 1, 4, 1, 2)
    v = ep.agents[0]
    head, tail = eng.chat_frame(v.system)
    segs = [eng.ids(head + v.intro)] + [eng.ids(b) for b in v.blocks]
    suffix = eng.ids(v.query + tail)
    enc = eng.encode(segs)
    T = enc.n_tokens
    dev = eng.device

    def full_logits(ids, mask=None):
        x = torch.tensor([ids], device=dev)
        pos = torch.arange(len(ids), device=dev)[None]
        kw = {} if mask is None else {"attention_mask": mask}
        with torch.no_grad():
            return eng.model(input_ids=x, position_ids=pos, use_cache=False, **kw).logits[0].float()

    # A
    ref = full_logits(enc.ids + suffix)[T:]
    got, _, _, _ = eng.step(enc.layers, None, T, suffix)
    res["A_cached_vs_full_maxdiff"] = float((ref - got).abs().max())
    res["A_argmax_agree"] = float((ref.argmax(-1) == got.argmax(-1)).float().mean())
    # B
    s, e = enc.spans[-1]
    mask = torch.ones(1, T + len(suffix), dtype=torch.long, device=dev)
    mask[0, s:e] = 0
    ref_b = full_logits(enc.ids + suffix, mask)[T:]
    keep = C.spans_to_index(enc.spans[:-1], device=dev)
    got_b, _, _, _ = eng.step(enc.layers, keep, T, suffix)
    res["B_evict_last_vs_masked_maxdiff"] = float((ref_b - got_b).abs().max())
    res["B_argmax_agree"] = float((ref_b.argmax(-1) == got_b.argmax(-1)).float().mean())
    res["B_differs_from_full"] = float((ref - got_b).abs().max())   # eviction must change something
    # C
    got_c, _, _, _ = eng.step(enc.layers, torch.arange(T, device=dev), T, suffix)
    res["C_keepall_maxdiff"] = float((got - got_c).abs().max())
    # D
    cfg = eng.model.config
    hkv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    expect = 2 * cfg.num_hidden_layers * hkv * d * enc.layers[0][0].element_size()
    res["D_bytes_per_token"] = C.bytes_per_token(enc.layers)
    res["D_expected"] = expect
    # E
    ours = eng.generate(enc.layers, None, T, suffix, max_new_tokens=8)
    x = torch.tensor([enc.ids + suffix], device=dev)
    with torch.no_grad():
        hf = eng.model.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=8,
                                pad_token_id=eng.tok.eos_token_id or 0)[0, x.shape[1]:].tolist()
    stop = {eng.tok.eos_token_id}
    stop |= set(getattr(eng.model.generation_config, "eos_token_id", None) or []) if isinstance(
        getattr(eng.model.generation_config, "eos_token_id", None), list) else {getattr(eng.model.generation_config, "eos_token_id", None)}
    hf_cut = []
    for t in hf:
        if t in stop:
            break
        hf_cut.append(t)
    res["E_generate_match"] = float(ours[: len(hf_cut)] == hf_cut[: len(ours)])
    res["E_text"] = eng.tok.decode(ours)
    # F
    res["F_base_len_unchanged"] = float(C.seq_len(enc.layers) == T)
    # G  RoPE re-rotation: keys moved by +64 positions == keys of the same text encoded 64 positions later
    shift = 64
    enc_s = eng.encode(segs, positions=range(shift, shift + T))
    rer = eng.rerotate(enc.layers, torch.arange(T), torch.arange(T) + shift)
    res["G_rerot_keys_maxdiff"] = max(float((a[0].float() - b[0].float()).abs().max()) for a, b in zip(rer, enc_s.layers))
    res["G_unrotated_keys_diff"] = max(float((a[0].float() - b[0].float()).abs().max()) for a, b in zip(enc.layers, enc_s.layers))
    got_g, _, _, _ = eng.step(rer, None, T + shift, suffix)
    res["G_rerot_logits_maxdiff"] = float((got - got_g).abs().max())
    res["G_argmax_agree"] = float((got.argmax(-1) == got_g.argmax(-1)).float().mean())
    ok = (res["A_cached_vs_full_maxdiff"] < tol and res["A_argmax_agree"] >= min_agree
          and res["B_evict_last_vs_masked_maxdiff"] < tol and res["B_argmax_agree"] >= min_agree
          and res["B_differs_from_full"] > 0 and res["C_keepall_maxdiff"] == 0.0
          and res["D_bytes_per_token"] == res["D_expected"] and res["F_base_len_unchanged"] == 1.0
          and res["G_rerot_logits_maxdiff"] < tol and res["G_argmax_agree"] >= min_agree)
    res["PASS"] = bool(ok)
    if verbose:
        for k, val in res.items():
            print(f"{k:34s} {val}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--tol", type=float, default=0.75,
                    help="max |logit diff| allowed (bf16 kernels differ between cached/full paths)")
    ap.add_argument("--min-agree", type=float, default=0.95,
                    help="min fraction of positions whose argmax agrees between the two paths")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    eng = Engine.load(a.model, dtype=a.dtype, attn=a.attn)
    print(f"loaded {a.model} in {time.time() - t0:.0f}s on {eng.device}; attn={a.attn} dtype={a.dtype}")
    res = run_checks(eng, tol=a.tol, min_agree=a.min_agree)
    # throughput: tokens/s for a ~1.5k-token context, with and without attention outputs
    ep = make_episode("joinparity", 1, 7, 1, 24, 1, 2)
    v = ep.agents[0]
    head, _ = eng.chat_frame(v.system)
    segs = [eng.ids(head + v.intro)] + [eng.ids(b) for b in v.blocks]
    for want in ((False, True) if a.attn == "eager" else (False,)):
        eng.encode(segs, want_attn=want)
        enc = eng.encode(segs, want_attn=want)
        res[f"encode_tok_per_s_attn{int(want)}"] = round(enc.n_tokens / enc.seconds, 1)
        res["throughput_ctx_tokens"] = enc.n_tokens
    if eng.device.type == "cuda":
        res["gpu_max_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print({k: res[k] for k in res if k.startswith(("encode", "gpu", "throughput"))})
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
    print("SELFTEST", "PASS" if res["PASS"] else "FAIL")
    raise SystemExit(0 if res["PASS"] else 1)


if __name__ == "__main__":
    main()
