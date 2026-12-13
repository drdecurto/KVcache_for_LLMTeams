"""Stage-0 leakage probe (single agent).

Removing a KV block is an intervention on computational state, not on the
source fact: later tokens were computed while attending to the block and may
carry its content.  This probe measures how much of a one-bit record survives
the eviction of its own block.

Conditions (the record sits in block ``slot`` of ``n_blocks``):
  full              nothing evicted                         (reference)
  only_rec          every other block evicted               (retention works alone?)
  evict_rec         the record's block evicted, rest kept   (leak = accuracy above chance)
  evict_rec_after   the record's block and all later ones evicted (causally clean -> no leak possible)
  recompute_wo_rec  context re-encoded without the record   (clean reference for evict_rec)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from . import __version__

from .engine import Engine
from .tasks import make_episode
from .team import answer, prepare_agent

CONDITIONS = ["full", "only_rec", "evict_rec", "evict_rec_after", "recompute_wo_rec"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-blocks", type=int, default=12)
    ap.add_argument("--n-fill", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="eager")
    a = ap.parse_args(argv)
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
    with open(path, "a") as fh:
        for eid in range(a.episodes):
            if eid % sn != si or eid in done:
                continue
            ep = make_episode("leak", eid, a.seed, 1, a.n_blocks, 1, a.n_fill)
            st = prepare_agent(eng, ep.agents[0], want_attn=False, want_hidden=False, query_attn=False)
            slot = st.view.relevant[0]
            allb = list(range(a.n_blocks))
            kept = {
                "full": (allb, "evict"),
                "only_rec": ([slot], "evict"),
                "evict_rec": ([b for b in allb if b != slot], "evict"),
                "evict_rec_after": ([b for b in allb if b < slot], "evict"),
                "recompute_wo_rec": ([b for b in allb if b != slot], "recompute"),
            }
            cells = {}
            for name, (kb, mode) in kept.items():
                r = answer(eng, st, kb, mode)
                cells[name] = {k: r[k] for k in ("report", "correct", "margin", "onformat", "resident_tokens", "lp")}
            row = {"eid": eid, "slot": slot, "n_blocks": a.n_blocks, "gold": st.view.gold,
                   "ctx_tokens": st.enc.n_tokens,
                   "tokens_after": st.enc.n_tokens - st.block_spans[slot][1], "cells": cells}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    print(f"[leak shard {si}] done in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
