"""Does an intact early block capture the lookup that a damaged late block should get?

Single agent, record in the last quarter.  States: (a) prefix + record; (b) prefix + first block +
record.  For each: the report, and the attention of the query tokens (last 8 positions of the
suffix) to the record block vs to the first block, per layer (summed over heads), plus the
log-odds of the gold bit vs X.  Eager attention required.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from . import __version__
from . import cache as C
from .engine import Engine
from .tasks import OPTIONS, make_episode
from .team import kept_index, prepare_agent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-blocks", type=int, default=128)
    ap.add_argument("--n-fill", type=int, default=2)
    ap.add_argument("--slot-min-frac", type=float, default=0.75)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dtype", default="bf16")
    a = ap.parse_args(argv)
    si, sn = map(int, a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"rows.shard{si}.jsonl")
    with open(os.path.join(a.out, f"config.shard{si}.json"), "w") as fh:
        json.dump(vars(a) | {"torch": torch.__version__, "kvteam": __version__}, fh, indent=1)
    eng = Engine.load(a.model, dtype=a.dtype, attn="eager")
    opt_ids = eng.option_ids(OPTIONS)
    t0 = time.time()
    eid, acc = -1, 0
    with open(path, "a") as fh:
        while acc < a.episodes:
            eid += 1
            ep = make_episode("joinparity", eid, a.seed, 1, a.n_blocks, 1, a.n_fill)
            if ep.agents[0].relevant[0] < a.slot_min_frac * a.n_blocks:
                continue
            acc += 1
            if (acc - 1) % sn != si:
                continue
            st = prepare_agent(eng, ep.agents[0], want_attn=False, want_hidden=False, query_attn=False)
            slot = st.view.relevant[0]
            cells = {}
            for name, kept in (("only_rec", [slot]), ("first_plus_rec", [0, slot]), ("prev_plus_rec", [slot - 1, slot])):
                idx = kept_index(st, kept, eng.device)
                pruned = C.select(st.enc.layers, idx)
                n = len(st.suffix_ids)
                x = torch.tensor([st.suffix_ids], device=eng.device)
                pos = torch.arange(st.enc.n_tokens, st.enc.n_tokens + n, device=eng.device)[None]
                mask = torch.ones(1, idx.numel() + n, dtype=torch.long, device=eng.device)
                with torch.no_grad():
                    out = eng.model(input_ids=x, past_key_values=C.make_cache(pruned), position_ids=pos,
                                    attention_mask=mask, use_cache=True, output_attentions=True)
                best, margin, onformat, lps = Engine.choose(out.logits[0, -1].float(), opt_ids)
                # attention from the last 8 query tokens to each kept block, per layer
                idx_l = idx.tolist()
                spans = {}
                for b in kept:
                    s, e = st.block_spans[b]
                    spans[b] = [i for i, p in enumerate(idx_l) if s <= p < e]
                per_layer = {str(b): [] for b in kept}
                for A in out.attentions:                      # [1, H, n, kept+n]
                    q = A[0, :, -8:, :].float().sum(dim=0).mean(dim=0)   # [kept+n] summed over heads, mean over query tokens
                    for b in kept:
                        per_layer[str(b)].append(round(float(q[spans[b]].sum()), 4))
                del out
                cells[name] = {"report": OPTIONS[best], "correct": OPTIONS[best] == str(st.view.gold), "lp": lps,
                               "attn_to_block": per_layer, "kept": kept}
            fh.write(json.dumps({"eid": eid, "slot": slot, "gold": st.view.gold, "cells": cells}) + "\n")
            fh.flush()
            del st
    print(f"[compete shard {si}] done in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
