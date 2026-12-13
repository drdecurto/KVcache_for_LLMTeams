"""B1: published KV-compression methods (NVIDIA KVpress) applied INDEPENDENTLY per agent, on the same
episodes, prompt framing and 0/1/X contract as kvteam.run_team.

Runs in its own environment (kvpress needs transformers >= 4.56); imports only kvteam.tasks (pure Python).

Budget matching.  A coordinated kvteam policy at team budget k keeps every agent's prefix plus k blocks in
total.  The independent baseline gets the same total, split equally: agent a keeps
    target_a = prefix_a + (k / n_agents) * mean_block_len_a      tokens,
i.e. compression_ratio_a = 1 - target_a / ctx_a, applied by the press to the whole context (prefix included).
Head-wise methods (Ada-KV, KVzip) keep the same NUMBER of KV entries on average but distribute them over
heads; they mask instead of evicting, so resident bytes are reported analytically (kept entries x bytes).

Decoding.  After prefill+compression the question is fed with explicit position ids continuing the ORIGINAL
context length (as in kvteam: evicted positions stay holes), and the answer is the constrained choice among
the first tokens of "0", "1", "X".
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import replace
from typing import Dict, List

import torch

from .tasks import OPTIONS, make_episode

SENTINEL = "⁣<<USER_CONTENT>>⁣"


def chat_frame(tok, system: str):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": SENTINEL}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text.split(SENTINEL)


def make_press(name: str, ratio: float):
    import kvpress as K
    if name == "full" or ratio <= 0:
        return None
    if name == "snapkv":
        return K.SnapKVPress(compression_ratio=ratio)
    if name == "adakv_snapkv":
        return K.AdaKVPress(K.SnapKVPress(compression_ratio=ratio))
    if name == "kvzip":
        return K.KVzipPress(compression_ratio=ratio)
    if name == "knorm":
        return K.KnormPress(compression_ratio=ratio)
    if name == "expected_attention":
        return K.ExpectedAttentionPress(compression_ratio=ratio)
    if name == "streaming":
        return K.StreamingLLMPress(compression_ratio=ratio)
    if name == "random":
        return K.RandomPress(compression_ratio=ratio)
    raise ValueError(name)


def load_episodes_file(path: str):
    """Pre-built episodes (e.g. kvteam.tasks_hdfs) -> Episode objects; per-block ids/scores go to meta."""
    from dataclasses import fields
    from .tasks import AgentView, Episode
    names = {f.name for f in fields(AgentView)}
    out = []
    for e in json.load(open(path)):
        agents = [AgentView(**{k: v for k, v in a.items() if k in names}) for a in e["agents"]]
        meta = dict(e.get("meta", {}))
        meta["block_ids"] = [a.get("block_ids") for a in e["agents"]]
        meta["block_score"] = [a.get("block_score") for a in e["agents"]]
        if any(a.get("queries") for a in e["agents"]):
            meta["queries"] = [a.get("queries") for a in e["agents"]]
        out.append(Episode(eid=e["eid"], task=e["task"], agents=agents, query_unit=e["query_unit"],
                           action_gold=e["action_gold"], shared_units=e["shared_units"], meta=meta))
    return out


def rare_select(ep, k_sel: int):
    """Question-agnostic joint selection for log triage: rank evictable blocks by the rarest event they contain
    (unsupervised template rarity, computed from the text); every block id appearing in a selected block on EITHER
    side pulls in the blocks mentioning it on the OTHER side too (whole cross-agent groups), until k_sel blocks."""
    ids, score = ep.meta["block_ids"], ep.meta["block_score"]
    order = sorted(((score[a][i], a, i) for a in range(len(ids)) for i in range(len(ids[a]))), key=lambda t: -t[0])
    keep = [set() for _ in ids]
    total = 0
    for sc, a, i in order:
        if total >= k_sel:
            break
        group = {(a, i)}
        for b in ids[a][i]:
            for a2 in range(len(ids)):
                group |= {(a2, j) for j, bl in enumerate(ids[a2]) if b in bl}
        for a2, j in [(a, i)] + sorted(group - {(a, i)}):   # the triggering block first
            if j not in keep[a2] and total < k_sel:
                keep[a2].add(j); total += 1
    return [sorted(k) for k in keep]


def coord_select(views, k_sel: int, seed: int):
    """Coordinated block selection without the model: whole cross-agent unit groups first (the deployable
    `coord_unit` policy over the deterministic record normaliser), private blocks to fill. -> kept per agent."""
    import random
    from .policies import select_blocks
    from .tasks import record_units
    where = {}
    for a, v in enumerate(views):
        for i, b in enumerate(v.blocks):
            for t in record_units(b):
                where.setdefault(t, []).append((a, i))
    groups = [(t, m) for t, m in where.items() if len({a for a, _ in m}) >= 2]
    team = [{"block_len": [1] * len(v.blocks), "relevant": [], "groups": groups} for v in views]
    return select_blocks("coord_unit", team, k_sel, random.Random(seed))


def team_rule(task: str, reports):
    if task == "hdfs":   # anomalous if any agent reports a problem, normal if all report normal, else abstain
        if "1" in reports:
            return False, 1
        return (False, 0) if all(r == "0" for r in reports) else (True, None)
    flags = [int(r) for r in reports if r in ("0", "1")]
    abstain = (not flags) if task in ("overlap", "revision", "late") else any(r == "X" for r in reports)
    return abstain, (None if abstain else sum(flags) % 2)


def compose_verdict(done, bad):
    """Agent verdict from the two presence answers: 1 = problem, 0 = normal, X = no record.
    v0.5.3: if a completion line exists (done = 1), bad = X ("no line about the block") can only mean "no problem line"."""
    if done == "1" and bad == "X":
        bad = "0"
    if bad == "1" or done == "0":
        return "1"
    if done == "1" and bad == "0":
        return "0"
    return "X"


@torch.no_grad()
def answer_agent(model, tok, view, press, ratio, opt_ids, dev, queries=None):
    head, tail = chat_frame(tok, view.system)
    ctx_ids = tok(head + view.intro + "".join(view.blocks), add_special_tokens=False)["input_ids"]
    q_ids = tok(view.query + tail, add_special_tokens=False)["input_ids"]
    from transformers import DynamicCache
    cache = DynamicCache()
    x = torch.tensor([ctx_ids], device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if press is None:
        model(input_ids=x, past_key_values=cache, use_cache=True)
    else:
        with press(model):
            model(input_ids=x, past_key_values=cache, use_cache=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0
    n = len(ctx_ids)
    L0 = int(cache.get_seq_length())
    stepwise = False

    def ask(ids):
        nonlocal stepwise
        cache.crop(L0)
        pos = torch.arange(n, n + len(ids), device=dev)[None]
        try:   # same as kvpress' own pipeline: whole question in one pass at original positions
            return model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, position_ids=pos, use_cache=True)
        except ValueError:
            # head-wise (masked) presses need one "fake key" direction valid for every query in a GQA group;
            # when the search fails for the whole question, feed it token by token (same result, more steps)
            stepwise = True
            cache.crop(L0)
            for j, t in enumerate(ids):
                o = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache,
                          position_ids=torch.tensor([[n + j]], device=dev), use_cache=True)
            return o

    def choose(out):
        lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        vals = lp[list(opt_ids)]
        srt = vals.sort(descending=True).values
        return OPTIONS[int(vals.argmax())], float(srt[0] - srt[1]), int(lp.argmax()) in opt_ids

    q_reports = {}
    if queries:   # several presence questions on the same (compressed) cache; the verdict composes them
        for q in queries:
            rep_q, _, _ = choose(ask(tok(q["text"] + tail, add_special_tokens=False)["input_ids"]))
            q_reports[q["name"]] = rep_q
        out = None
    else:
        out = ask(q_ids)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_all = time.perf_counter() - t0
    if queries:
        rep = compose_verdict(q_reports.get("done"), q_reports.get("bad"))
        margin, onformat = 0.0, all(v in OPTIONS for v in q_reports.values())
    else:
        rep, margin, onformat = choose(out)
    gold = view.gold
    kept = round(n * (1 - ratio)) if press is not None else n
    return {"report": rep, "correct": rep == ("X" if gold is None else str(gold)), "q_reports": q_reports,
            "margin": round(margin, 4), "onformat": onformat,
            "ctx_tokens": n, "kept_tokens": kept, "stepwise": stepwise, "physical_tokens": L0,
            "prefill_s": round(t_prefill, 4), "total_s": round(t_all, 4),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if dev.type == "cuda" else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="joinparity")
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--n-agents", type=int, default=2)
    ap.add_argument("--n-blocks", type=int, default=32)
    ap.add_argument("--n-shared", type=int, default=1)
    ap.add_argument("--n-fill", type=int, default=2)
    ap.add_argument("--k-team", default="2,8,16")
    ap.add_argument("--methods", default="full,streaming,knorm,snapkv,adakv_snapkv,expected_attention,kvzip")
    ap.add_argument("--episodes-file", default=None, help="pre-built episodes (JSON), e.g. from kvteam.tasks_hdfs")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--dtype", default="bf16")
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import kvpress  # noqa: F401  (patches attention functions for head-wise methods)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt, attn_implementation=a.attn).to(dev).eval()
    opt_ids = [tok(o, add_special_tokens=False)["input_ids"][0] for o in OPTIONS]
    cfg = vars(a) | {"torch": torch.__version__, "kvpress": getattr(kvpress, "__version__", "?")}
    import transformers
    cfg["transformers"] = transformers.__version__
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    ks = [int(x) for x in a.k_team.split(",")]
    methods = a.methods.split(",")
    path = os.path.join(a.out, "rows.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["eid"] for l in open(path) if l.strip()}
    t0 = time.time()
    file_eps = load_episodes_file(a.episodes_file)[: a.episodes] if a.episodes_file else None
    with open(path, "a") as fh:
        for eid in range(len(file_eps) if file_eps else a.episodes):
            if eid in done:
                continue
            ep = file_eps[eid] if file_eps else make_episode(a.task, eid, a.seed, a.n_agents, a.n_blocks, a.n_shared, a.n_fill)
            head_lens, blk_means, ctx_lens = [], [], []
            for v in ep.agents:
                head, _ = chat_frame(tok, v.system)
                head_lens.append(len(tok(head + v.intro, add_special_tokens=False)["input_ids"]))
                bl = [len(tok(b, add_special_tokens=False)["input_ids"]) for b in v.blocks]
                blk_means.append(sum(bl) / len(bl) if bl else 0.0)
                ctx_lens.append(head_lens[-1] + sum(bl))
            cells = []
            for m in methods:
                for k in ([None] if m == "full" else ks):
                    res = []
                    if m in ("coordtext", "hybrid_kvzip", "rare_text", "hybrid_rare", "oracle_text"):
                        # coordtext: k blocks chosen jointly, re-encoded (coordination + refresh);
                        # hybrid: ~4k blocks chosen jointly, re-encoded, then KVzip down to the same team budget
                        total = sum(head_lens[ai] + (k / a.n_agents) * blk_means[ai] for ai in range(a.n_agents))
                        k_sel = k if m in ("coordtext", "rare_text", "oracle_text") else min(sum(len(v.blocks) for v in ep.agents), 4 * k)
                        sel = ([list(v.relevant) for v in ep.agents] if m == "oracle_text"
                               else rare_select(ep, k_sel) if m in ("rare_text", "hybrid_rare")
                               else coord_select(ep.agents, k_sel, 1000 * eid + k))
                        subs = [replace(v, blocks=[v.blocks[i] for i in s_]) for v, s_ in zip(ep.agents, sel)]
                        sub_len = [head_lens[ai] + sum(len(tok(b, add_special_tokens=False)["input_ids"]) for b in sv.blocks)
                                   for ai, sv in enumerate(subs)]
                        for ai, sv in enumerate(subs):
                            share = total * sub_len[ai] / sum(sub_len)
                            ratio = 0.0 if m in ("coordtext", "rare_text", "oracle_text") else max(0.0, min(0.999, 1.0 - share / max(1, sub_len[ai])))
                            r = answer_agent(model, tok, sv, make_press("kvzip", ratio) if ratio > 0 else None, ratio, opt_ids, dev,
                                             queries=(ep.meta.get("queries") or [None] * len(ep.agents))[ai])
                            r["ctx_tokens"] = ctx_lens[ai]
                            res.append(r)
                    for ai, v in enumerate(ep.agents if m not in ("coordtext", "hybrid_kvzip", "rare_text", "hybrid_rare", "oracle_text") else []):
                        if k is None:
                            ratio = 0.0
                        else:
                            target = head_lens[ai] + (k / a.n_agents) * blk_means[ai]
                            ratio = max(0.0, min(0.999, 1.0 - target / ctx_lens[ai]))
                        res.append(answer_agent(model, tok, v, make_press(m, ratio), ratio, opt_ids, dev,
                                                queries=(ep.meta.get("queries") or [None] * len(ep.agents))[ai]))
                    reports = [r["report"] for r in res]
                    abstain, action = team_rule(ep.task, reports)
                    cells.append({"method": m, "k": k, "reports": reports, "agent_correct": [r["correct"] for r in res], "q_reports": [r.get("q_reports") for r in res],
                                  "abstain": abstain, "action": action, "correct": action == ep.action_gold,
                                  "kept_tokens": sum(r["kept_tokens"] for r in res),
                                  "physical_tokens": sum(r["physical_tokens"] for r in res),
                                  "ctx_tokens": sum(r["ctx_tokens"] for r in res),
                                  "seconds": round(sum(r["total_s"] for r in res), 4),
                                  "peak_gib": max((r["peak_gib"] or 0) for r in res),
                                  "margins": [r["margin"] for r in res], "onformat": all(r["onformat"] for r in res),
                                  "stepwise": sum(r["stepwise"] for r in res)})
            fh.write(json.dumps({"eid": eid, "task": ep.task, "action_gold": ep.action_gold, "cells": cells}) + "\n")
            fh.flush()
            if (eid + 1) % 10 == 0:
                print(f"{eid + 1} episodes, {time.time() - t0:.0f}s", flush=True)
    summarize(a.out)


def wilson(x, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def summarize(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "rows.jsonl"))]
    agg: Dict = {}
    for r in rows:
        for c in r["cells"]:
            agg.setdefault((c["method"], c["k"]), []).append(c)
    lines = ["| method | k | n | acc | lo | hi | abstain | wrong_action | kept_frac | ms | peak_GiB |", "|" + "---|" * 11]
    summ = []
    for (m, k), cs in sorted(agg.items(), key=lambda t: (t[0][1] or 0, t[0][0])):
        n = len(cs)
        acc = sum(c["correct"] for c in cs)
        wrong = sum((not c["abstain"]) and (not c["correct"]) for c in cs)
        lo, hi = wilson(acc, n)
        s = {"method": m, "k": k, "n": n, "acc": round(acc / n, 4), "lo": lo, "hi": hi,
             "abstain": round(sum(c["abstain"] for c in cs) / n, 4), "wrong_action": round(wrong / n, 4),
             "kept_frac": round(sum(c["kept_tokens"] for c in cs) / sum(c["ctx_tokens"] for c in cs), 4),
             "ms": round(1000 * sum(c["seconds"] for c in cs) / n, 1),
             "peak_gib": round(max(c["peak_gib"] for c in cs), 2)}
        summ.append(s)
        lines.append("| " + " | ".join(str(s[x]) for x in ["method", "k", "n", "acc", "lo", "hi", "abstain", "wrong_action",
                                                         "kept_frac", "ms", "peak_gib"]) + " |")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
