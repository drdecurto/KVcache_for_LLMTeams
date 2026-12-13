"""Does the failure mode under eviction (abstain vs fabricate) depend on the report protocol?

Single agent, every block is a record.  States: full · evict_rec (the queried record's block
evicted, other records resident) · none (all blocks evicted, empty log).
Protocols (same question, different answer contract):
  opt        one constrained character 0/1/X, read from the next-token distribution
  gen        same prompt, free greedy generation
  json_omit  JSON object; omit the unit if unknown ("do not fabricate")
  json_null  JSON object with an explicit null for "no record"
Outcome per cell: the parsed report ('0', '1', 'X' = abstain, '?' = invalid) and the raw text.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from . import __version__
from .engine import Engine
from .tasks import OPTIONS, PROTOCOLS, make_episode, parse_protocol
from .team import kept_index, prepare_agent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-blocks", type=int, default=8)
    ap.add_argument("--n-fill", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="sdpa")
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
    opt_ids = eng.option_ids(OPTIONS)
    t0 = time.time()
    with open(path, "a") as fh:
        for eid in range(a.episodes):
            if eid % sn != si or eid in done:
                continue
            ep = make_episode("joinparity", eid, a.seed, 1, a.n_blocks, 1, a.n_fill)
            st = prepare_agent(eng, ep.agents[0], want_attn=False, want_hidden=False, query_attn=False)
            v = st.view
            slot = v.relevant[0]
            allb = list(range(a.n_blocks))
            states = {"full": allb, "evict_rec": [b for b in allb if b != slot], "none": []}
            cells = {}
            for sname, kept in states.items():
                idx = kept_index(st, kept, eng.device)
                for proto, tmpl in PROTOCOLS.items():
                    suffix = eng.ids(tmpl.format(attr=v.attr, uid=ep.query_unit) + st.tail)
                    if proto == "opt":
                        logits, _, _, _ = eng.step(st.enc.layers, idx, st.enc.n_tokens, suffix)
                        best, margin, onformat, _ = Engine.choose(logits[-1], opt_ids)
                        text, rep, ntok = OPTIONS[best], OPTIONS[best], 1
                    else:
                        out = eng.generate(st.enc.layers, idx, st.enc.n_tokens, suffix, a.max_new_tokens)
                        text = eng.tok.decode(out)
                        rep, ntok = parse_protocol(proto, text, ep.query_unit), len(out)
                    cells[f"{sname}|{proto}"] = {"report": rep, "text": text[:160], "gen_tokens": ntok}
            fh.write(json.dumps({"eid": eid, "gold": v.gold, "slot": slot, "unit": ep.query_unit,
                                 "cells": cells}) + "\n")
            fh.flush()
            del st
    print(f"[protocol shard {si}] done in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
