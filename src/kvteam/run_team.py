"""Team retention experiment: isolated per-agent KV caches, code aggregator.

Each agent answers its own query from its (pruned) cache with a constrained
single-character report; the team action is the XOR of the reports and is
checked against independently generated ground truth.  If any agent reports
"X" the team abstains (counted separately from a wrong action).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

from . import __version__

from . import cache as C
from . import policies as P
from .engine import Engine
from .tasks import make_episode
from .probe import load as load_probe, probe_scores
from .tasks import normalize_units, record_units
from .team import (Background, evicted_before, norm_scores, unit_groups, answer_partial, ask_groups, answer_recompute_holes, prepare_central, answer_central, answer, ask_scores, background_stats, canon_scores, canonical_digest,
                   prepare_agent, semantic_scores)


REFRESH_RULE_THETA = 0.5     # refresh an agent whose last kept block lost >= this fraction of its left context
REFRESH_CONF_TAU = 8.0       # refresh an agent whose top-vs-runner-up margin (nats) is below this


def parse_mode(mode: str):
    """evict | recompute | refresh_rule[@theta] | refresh_conf[@tau] | refresh_pos[@P]"""
    name, _, arg = mode.partition("@")
    default = {"refresh_rule": REFRESH_RULE_THETA, "refresh_conf": REFRESH_CONF_TAU, "refresh_pos": 6000.0,
               "refresh_block": 2000.0, "refresh_both": (2000.0, 16.0)}
    if name in ("evict", "recompute", "recompute_holes", "central_evict", "central_recompute",
                "central_gen_evict", "central_gen_recompute"):
        return name, None
    if name not in default:
        raise ValueError(mode)
    if name == "refresh_both":   # P:tau
        return name, tuple(float(x) for x in arg.split(":")) if arg else default[name]
    return name, float(arg) if arg else default[name]


def team_rule(task: str, reports):
    """joinparity/parity: every agent holds a record -> any X abstains.
    overlap: X is a legitimate 'no record'; the team acts on the flags it gets and abstains only if
    nobody reports one (the holder set is unknown to the team)."""
    flags = [int(r) for r in reports if r in ("0", "1")]
    if task in ("overlap", "revision", "late"):
        abstain = not flags
    else:
        abstain = any(r == "X" for r in reports)
    return abstain, (None if abstain else sum(flags) % 2)


def run_cell(engine, states, feats, policy, k, mode, rng, task="joinparity", central=None):
    """mode: see parse_mode.  refresh_* decide per agent, without gold.
    central_*: same selection, but the kept blocks live in ONE concatenated cache (centralised baseline)."""
    kept = P.select_blocks(policy, feats, k if k is not None else 0, rng)
    mname, marg = parse_mode(mode)
    res, refreshed = [], []
    if mname.startswith("central_"):
        res = answer_central(engine, central, kept, mname.split("_", 1)[1])
        refreshed = [mname.endswith("recompute")] * len(states)
    for a, st in enumerate(states):
        if mname.startswith("central_"):
            break
        if mname in ("evict", "recompute"):
            r = answer(engine, st, kept[a], mname)
            refreshed.append(mname == "recompute")
        elif mname == "recompute_holes":   # clean re-encode of the kept text AT ITS ORIGINAL POSITIONS
            r = answer_recompute_holes(engine, st, kept[a])
            refreshed.append(True)
        elif mname == "refresh_rule":
            do = evicted_before(st, kept[a]) >= marg
            r = answer(engine, st, kept[a], "recompute" if do else "evict")
            refreshed.append(do)
        elif mname == "refresh_pos":     # any kept block computed deeper than P tokens into the log
            do = any(st.block_spans[i][0] >= marg for i in kept[a])
            r = answer(engine, st, kept[a], "recompute" if do else "evict")
            refreshed.append(do)
        elif mname == "refresh_conf":
            r = answer(engine, st, kept[a], "evict")
            do = r["margin"] < marg
            if do:
                r2 = answer(engine, st, kept[a], "recompute")
                r2["seconds"] += r["seconds"]
                r = r2
            refreshed.append(do)
        elif mname == "refresh_both":    # deep block present AND low margin -> whole-agent re-encode
            depth, tau = marg
            r = answer(engine, st, kept[a], "evict")
            do = r["margin"] < tau and any(st.block_spans[i][0] >= depth for i in kept[a])
            if do:
                r2 = answer(engine, st, kept[a], "recompute")
                r2["seconds"] += r["seconds"]
                r = r2
            refreshed.append(do)
        elif mname == "refresh_block":   # per-block: re-encode only the kept blocks deeper than P
            deep = [i for i in kept[a] if st.block_spans[i][0] >= marg]
            r = answer_partial(engine, st, kept[a], deep)
            refreshed.append(bool(deep))
            r["partial"] = True
        else:
            raise ValueError(mode)
        res.append(r)
    if mname.startswith("central_"):
        refresh_tokens = (len(central.segments[0]) + sum(len(central.segments[1 + central.offset[a] + i])
                                                        for a in range(len(states)) for i in kept[a])) if refreshed[0] else 0
    else:
        refresh_tokens = sum(r.get("refresh_tokens", len(st.segments[0]) + sum(len(st.segments[1 + i]) for i in kept[a]))
                             for a, (st, r) in enumerate(zip(states, res)) if refreshed[a])
    reports = [r["report"] for r in res]
    abstain, action = team_rule(task, reports)
    bpt = C.bytes_per_token(states[0].enc.layers)
    resident = sum(r["resident_tokens"] for r in res)
    return {
        "policy": policy, "k": k, "mode": mode, "kept": kept, "reports": reports,
        "agent_correct": [r["correct"] for r in res], "margins": [r["margin"] for r in res],
        "lp": [r["lp"] for r in res],
        "onformat": all(r["onformat"] for r in res), "abstain": abstain, "action": action,
        "hit": all(set(st.view.relevant) <= set(kept[a]) for a, st in enumerate(states)),
        # revision task: a superseded record kept while the correction was evicted (stale evidence only)
        "stale_only": any(set(st.view.stale) & set(kept[a]) and not set(st.view.relevant) <= set(kept[a])
                          for a, st in enumerate(states)),
        "resident_tokens": resident, "kv_bytes": resident * bpt, "refresh_tokens": refresh_tokens,
        "refreshed": refreshed,
        # coordinated policies ship a digest of every block to the controller (upper bound: the text)
        "comm_bytes": (sum(len(b.encode()) for st in states for b in st.view.blocks)
                       if policy in P.COORDINATED and policy != "oracle" else 0),
        "seconds": round(sum(r["seconds"] for r in res), 5),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="joinparity", choices=["parity", "joinparity", "overlap", "revision", "late"])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-agents", type=int, default=2)
    ap.add_argument("--n-blocks", type=int, default=8)
    ap.add_argument("--n-shared", type=int, default=1)
    ap.add_argument("--n-fill", type=int, default=2)
    ap.add_argument("--k-team", default="2,4,8", help="team budgets in blocks (comma list)")
    ap.add_argument("--policies", default="random,recency,h2o,snapkv,coord_lex,coord_hid,oracle")
    ap.add_argument("--modes", default="evict")
    ap.add_argument("--bg-episodes", type=int, default=50)
    ap.add_argument("--alias", default="none", choices=["none", "fmt", "spelled", "words", "each"],
                    help="how agents 1, 3, ... write unit tags in their logs")
    ap.add_argument("--sem-layers", default="", help="hidden-state layers for coord_hid/li/liw (comma list)")
    ap.add_argument("--sem-bg-episodes", type=int, default=24)
    ap.add_argument("--canon", action="store_true", help="add coord_canon (agent-written canonical digests)")
    ap.add_argument("--ask", action="store_true", help="add coord_ask (agent 0 sends unit names, the others locate them)")
    ap.add_argument("--ask-groups", action="store_true", help="add coord_unit_ask (model-resolved unit groups)")
    ap.add_argument("--ask-multi", action="store_true", help="duplicate-aware asking (all entries per unit)")
    ap.add_argument("--probe", default=None, help="path of a trained same-unit probe -> policy coord_probe")
    ap.add_argument("--contract", default="opt", choices=["opt", "record"],
                    help="answer contract: opt = 0/1/X; record = 0/1/X where only a record line counts")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="eager")
    a = ap.parse_args(argv)

    si, sn = map(int, a.shard.split("/"))
    ks = [int(x) for x in a.k_team.split(",")]
    pols = a.policies.split(",")
    modes = a.modes.split(",")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"rows.shard{si}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            done = {json.loads(l)["eid"] for l in fh if l.strip()}
    cfg = vars(a) | {"torch": torch.__version__, "kvteam": __version__}
    with open(os.path.join(a.out, f"config.shard{si}.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)

    eng = Engine.load(a.model, dtype=a.dtype, attn=a.attn)
    sem_layers = [int(x) for x in a.sem_layers.split(",") if x]
    probe = probe_meta = None
    if a.probe:
        probe, probe_meta = load_probe(a.probe, eng.device)
        if probe_meta["train_seed"] == a.seed:
            raise SystemExit("probe was trained on the evaluation seed")
        sem_layers = sorted(set(sem_layers) | set(probe_meta["layers"]))
    sem_bg = None
    if sem_layers:
        sem_bg = background_stats(eng, [make_episode(a.task, e, a.seed + 2_000_003, a.n_agents, a.n_blocks,
                                                     a.n_shared, a.n_fill, a.alias).agents
                                        for e in range(a.sem_bg_episodes)], sem_layers)
    bg = None
    if "coord_idf" in pols:   # background corpus from a disjoint seed (never the evaluated episodes)
        bg_blocks = [b for e in range(a.bg_episodes)
                     for v in make_episode(a.task, e, a.seed + 1_000_003, a.n_agents, a.n_blocks,
                                           a.n_shared, a.n_fill, a.alias).agents for b in v.blocks]
        bg = Background(eng, bg_blocks)
    t_start = time.time()
    n_done = 0
    with open(path, "a") as fh:
        for eid in range(a.episodes):
            if eid % sn != si or eid in done:
                continue
            ep = make_episode(a.task, eid, a.seed, a.n_agents, a.n_blocks, a.n_shared, a.n_fill, a.alias)
            if a.contract == "record":
                from .tasks import QUERY_RECORD
                for v in ep.agents:
                    v.query = QUERY_RECORD.format(attr=v.attr, uid=ep.query_unit)
            # attention maps only when a policy needs them (all-layer maps are O(T^2) per layer: ~33 GiB at 4k
            # tokens, ~130 GiB at 8k); the query-attention step is small but also needs eager attention
            need_attn = bool({"h2o", "h2o_norm"} & set(pols))
            need_qattn = "snapkv" in pols
            if (need_attn or need_qattn) and a.attn != "eager":
                raise SystemExit("h2o/h2o_norm/snapkv need --attn eager (and fit only up to ~4k tokens)")
            states = [prepare_agent(eng, v, want_attn=need_attn, want_hidden="coord_hid" in pols, query_attn=need_qattn,
                                    hidden_layers=sem_layers or None) for v in ep.agents]
            central = prepare_central(eng, ep.agents) if any(m.startswith("central_") for m in modes) else None
            feats = [s.features(bg) for s in states]
            extra_pols, comm, digest_info = [], {}, None
            for f in feats:
                f["sc"] = {}
            sc_n = norm_scores(states)
            for f, x in zip(feats, sc_n):
                f["sc"]["coord_norm"] = x
            extra_pols.append("coord_norm")
            comm["coord_norm"] = sum(len(t.encode()) for st in states for b in st.view.blocks for t in record_units(b))
            groups = unit_groups(states)
            for f in feats:
                f["groups"] = groups
            if ep.meta.get("announced"):   # late task: which blocks mention the announced unit (deployable: text)
                for f, st in zip(feats, states):
                    f["focus"] = [ep.meta["announced"] in record_units(b) for b in st.view.blocks]
                comm["coord_unit_focus"] = comm["coord_norm"]
            comm["coord_unit"] = comm["coord_norm"]   # same digests: canonical tags per block
            if probe is not None:
                sc, cb = probe_scores(probe, states, probe_meta["layers"], eng.device)
                for f, x in zip(feats, sc):
                    f["sc"]["coord_probe"] = x
                extra_pols.append("coord_probe")
                comm["coord_probe"] = cb
            if a.sem_layers:
                d = states[0].enc.hid_layers[sem_layers[0]].shape[-1]
                for name, sc in semantic_scores(states, sem_bg).items():
                    for f, x in zip(feats, sc):
                        f["sc"][name] = x
                    extra_pols.append(name)
                    # what would have to be shipped: one vector per block, or one per block token (bf16)
                    comm[name] = sum((len(s.block_spans) if name.startswith("coord_hid")
                                      else s.block_spans[-1][1] - s.block_spans[0][0]) * d * 2 for s in states)
            for s_ in states:
                s_.enc.hid_layers = None
            if a.canon:
                digs = [canonical_digest(eng, s_) for s_ in states]
                for f, x in zip(feats, canon_scores(digs)):
                    f["sc"]["coord_canon"] = x
                extra_pols.append("coord_canon")
                comm["coord_canon"] = sum(len(d_["text"].encode()) for d_ in digs)
                digest_info = {"text": [d_["text"][:400] for d_ in digs],
                               "gen_tokens": [d_["gen_tokens"] for d_ in digs],
                               "seconds": [round(d_["seconds"], 3) for d_ in digs],
                               "tags_right": [sum(t == u for t, u in zip(d_["tags"], v.block_unit))
                                              for d_, v in zip(digs, ep.agents)]}
            ask_info = None
            askg_info = None
            if a.ask_groups:
                g_ask, g_sym, askg_info = ask_groups(eng, states, multi=a.ask_multi)
                for f in feats:
                    f["groups_ask"] = g_ask
                    f["groups_asksym"] = g_sym
                comm["coord_unit_ask"] = comm["coord_unit_asksym"] = comm["coord_unit_asksym_latest"] = askg_info["comm_bytes"]
                # audit against the generator: a group is pure if all its members record the same unit
                askg_info["n_groups"] = len(g_ask)
                askg_info["pure_groups"] = sum(len({ep.agents[x].block_unit[i] for x, i in m}) == 1 for _, m in g_ask)
                askg_info["n_groups_sym"] = len(g_sym)
                askg_info["pure_groups_sym"] = sum(len({ep.agents[x].block_unit[i] for x, i in m}) == 1 for _, m in g_sym)
                askg_info["true_groups"] = len({u for v in ep.agents for u in v.block_unit
                                                if sum(u in w.block_unit for w in ep.agents) >= 2})
            if a.ask:
                sc, ask_info = ask_scores(eng, states)
                for f, x in zip(feats, sc):
                    f["sc"]["coord_ask"] = x
                extra_pols.append("coord_ask")
                comm["coord_ask"] = ask_info["comm_bytes"]
                shared = ep.shared_units
                ask_info["shared_located_right"] = [
                    [loc[ep.agents[0].block_unit.index(u)] == v.block_unit.index(u) for u in shared]
                    for loc, v in zip(ask_info["located"], ep.agents[1:])]
                ask_info["false_located"] = [
                    sum(j is not None and ep.agents[0].block_unit[i] not in shared for i, j in enumerate(loc))
                    for loc in ask_info["located"]]
            cells = []
            for mode in modes:
                for pol in ("full", "none", "anti_oracle"):
                    cells.append(run_cell(eng, states, feats, pol, None, mode, random.Random(0), a.task, central))
                for k in ks:
                    for pol in pols + extra_pols + (["coord_unit_ask", "coord_unit_asksym", "coord_unit_asksym_latest"] if a.ask_groups else []):
                        rng = random.Random(f"{a.seed}/{eid}/{pol}/{k}")
                        cells.append(run_cell(eng, states, feats, pol, k, mode, rng, a.task, central))
                        if pol in comm:
                            cells[-1]["comm_bytes"] = comm[pol]
            for c in cells:
                c["correct"] = (c["action"] == ep.action_gold)
            row = {"eid": eid, "task": ep.task, "action_gold": ep.action_gold, "q_holders": ep.meta.get("q_holders"),
                   "changed": ep.meta.get("changed"),
                   "golds": [v.gold for v in ep.agents], "relevant": [v.relevant for v in ep.agents],
                   "ctx_tokens": [s.enc.n_tokens for s in states],
                   "central_tokens": central.enc.n_tokens if central else None,
                   "prefix_tokens": [s.prefix_span[1] for s in states],
                   "encode_seconds": [round(s.enc.seconds, 5) for s in states], "cells": cells}
            if digest_info:
                row["digest"] = digest_info
            if ask_info:
                row["ask"] = ask_info
            if askg_info:
                row["ask_groups"] = askg_info
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n_done += 1
            if n_done % 10 == 0:
                print(f"[shard {si}] {n_done} episodes, {time.time() - t_start:.0f}s", flush=True)
            del states, feats, central
    print(f"[shard {si}] finished {n_done} new episodes in {time.time() - t_start:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
