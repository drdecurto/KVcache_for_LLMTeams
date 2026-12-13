"""Why does a kept block become harder to read when the rest of the log is evicted?

Single agent, every block is a record, the queried record sits in block ``slot``.
Two candidate causes are separated by a 2 x 2 design on the minimal state (prefix + record):

                         positions with holes        positions compacted
  KV computed in the     only_rec                    only_rec_rerot
  ORIGINAL context       (plain eviction)            (eviction + key re-rotation)
  KV computed in a       only_rec_clean_holes        only_rec_clean
  CLEAN context          (re-encode at orig. pos.)   (re-encode, contiguous)

Further states: keep_before (record + everything before it: its own context intact),
keep_after (record + everything after it), rec_plus_q (record + a random quarter of the
other blocks) and its compacted version.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

from . import __version__
from .engine import Engine
from .tasks import make_episode
from . import cache as C
from .team import (answer, answer_compacted, answer_recompute_holes, answer_state, kept_index,
                   prepare_agent)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-blocks", type=int, default=32)
    ap.add_argument("--n-fill", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--suites", default="basic", help="comma list of: basic, dose, patch")
    ap.add_argument("--slot-min-frac", type=float, default=0.0,
                    help="only episodes whose record sits at slot >= frac * n_blocks (deep in the log)")
    a = ap.parse_args(argv)
    suites = a.suites.split(",")
    si, sn = map(int, a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"rows.shard{si}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            done = {json.loads(l)["eid"] for l in fh if l.strip()}
    with open(os.path.join(a.out, f"config.shard{si}.json"), "w") as fh:
        json.dump(vars(a) | {"torch": torch.__version__, "kvteam": __version__}, fh, indent=1)
    eng = Engine.load(a.model, dtype=a.dtype, attn=a.attn)
    t0 = time.time()
    keys = ("report", "correct", "margin", "onformat", "resident_tokens", "lp")
    with open(path, "a") as fh:
        eid, accepted = -1, 0
        while accepted < a.episodes:
            eid += 1
            ep = make_episode("joinparity", eid, a.seed, 1, a.n_blocks, 1, a.n_fill)
            if ep.agents[0].relevant[0] < a.slot_min_frac * a.n_blocks:
                continue
            accepted += 1
            if (accepted - 1) % sn != si or eid in done:
                continue
            st = prepare_agent(eng, ep.agents[0], want_attn=False, want_hidden=False, query_attn=False)
            slot = st.view.relevant[0]
            allb = list(range(a.n_blocks))
            rng = random.Random(f"holes/{a.seed}/{eid}")
            others = [b for b in allb if b != slot]
            quarter = sorted([slot] + rng.sample(others, max(1, a.n_blocks // 4)))
            res, extra = {}, {}
            if "dose" in suites or "patch" in suites:
                res["full"] = answer(eng, st, allb, "evict")
                res["only_rec"] = answer(eng, st, [slot], "evict")
                res["only_rec_clean"] = answer(eng, st, [slot], "recompute")
            if "dose" in suites:   # how much of the record's left context has to stay resident?
                earlier = list(range(slot))
                for m in (1, 2, 4, 8, 16, 32, 64):
                    if m <= len(earlier):
                        res[f"prev_{m}"] = answer(eng, st, earlier[-m:] + [slot], "evict")
                        res[f"first_{m}"] = answer(eng, st, earlier[:m] + [slot], "evict")
                        res[f"rand_{m}"] = answer(eng, st, rng.sample(earlier, m) + [slot], "evict")
                res["keep_before"] = answer(eng, st, earlier + [slot], "evict")
            if "patch" in suites:  # which layers carry the damage?  mix original and clean KV by layer
                idx = kept_index(st, [slot], eng.device)
                orig = C.select(st.enc.layers, idx)
                clean = eng.encode([st.segments[0], st.segments[1 + slot]], positions=idx.tolist()).layers
                nL = len(orig)
                p0 = st.prefix_span[1]
                extra["kv_cos"] = {
                    "k": [round(float(torch.nn.functional.cosine_similarity(
                        o[0][0, :, p0:].float().flatten(1), c[0][0, :, p0:].float().flatten(1), dim=1).mean()), 4)
                        for o, c in zip(orig, clean)],
                    "v": [round(float(torch.nn.functional.cosine_similarity(
                        o[1][0, :, p0:].float().flatten(1), c[1][0, :, p0:].float().flatten(1), dim=1).mean()), 4)
                        for o, c in zip(orig, clean)]}
                res["only_rec_clean_holes"] = answer_state(eng, st, clean, st.enc.n_tokens)
                for L in sorted({nL // 6, nL // 3, nL // 2, 2 * nL // 3, 5 * nL // 6} - {0, nL}):
                    res[f"clean_lo{L}"] = answer_state(eng, st, clean[:L] + orig[L:], st.enc.n_tokens)
                    res[f"clean_hi{L}"] = answer_state(eng, st, orig[:L] + clean[L:], st.enc.n_tokens)
                # exact bands (clean only inside [lo,hi)) and matched-size control bands
                for lo, hi in ((12, 18), (18, 24), (12, 24), (0, 6), (6, 12), (24, 30), (30, 36), (0, 12), (24, 36)):
                    if hi <= nL:
                        mix = [c if lo <= L < hi else o for L, (o, c) in enumerate(zip(orig, clean))]
                        res[f"clean_band{lo}-{hi}"] = answer_state(eng, st, mix, st.enc.n_tokens)
                res["clean_keys_only"] = answer_state(eng, st, [(c[0], o[1]) for o, c in zip(orig, clean)], st.enc.n_tokens)
                res["clean_values_only"] = answer_state(eng, st, [(o[0], c[1]) for o, c in zip(orig, clean)], st.enc.n_tokens)
                del orig, clean
            if "basic" in suites:
              res.update({
                "full": answer(eng, st, allb, "evict"),
                "only_rec": answer(eng, st, [slot], "evict"),
                "only_rec_rerot": answer_compacted(eng, st, [slot]),
                "only_rec_clean_holes": answer_recompute_holes(eng, st, [slot]),
                "only_rec_clean": answer(eng, st, [slot], "recompute"),
                "keep_before": answer(eng, st, [b for b in allb if b <= slot], "evict"),
                "keep_after": answer(eng, st, [b for b in allb if b >= slot], "evict"),
                "keep_after_rerot": answer_compacted(eng, st, [b for b in allb if b >= slot]),
                "rec_plus_q": answer(eng, st, quarter, "evict"),
                "rec_plus_q_rerot": answer_compacted(eng, st, quarter),
                "rec_plus_q_clean": answer(eng, st, quarter, "recompute"),
              })
            row = {"eid": eid, "slot": slot, "n_blocks": a.n_blocks, "gold": st.view.gold,
                   "ctx_tokens": st.enc.n_tokens, "encode_seconds": round(st.enc.seconds, 4),
                   "cells": {k: {x: v[x] for x in keys} for k, v in res.items()}, **extra}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            del st
    print(f"[holes shard {si}] done in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
