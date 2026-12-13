"""B2b: LongBench multi-document QA as a DECLARED multi-agent adaptation (not the original protocol).

The passages of a sample are dealt to n agents by index (passage i -> agent i mod n; never by answer or
supporting-fact labels).  Every agent holds its own KV cache of "instruction + its passages".  Retention is
decided BEFORE the question is known (query-agnostic), under a TEAM budget f x (team context tokens).
Then the question arrives: every agent writes a short evidence note from its (compressed) cache, and a
coordinator answers from the question + notes (fresh short context).  Official LongBench qa-F1 on the answer.

Policies
  team_full         no compression (partition-only reference)
  kvzip, snapkv     KVpress, independently per agent, equal share of the budget (ratio = 1 - f per agent)
  coord_refresh     coordinated cross-agent passage selection, whole passages, re-encoded from text:
                    a passage scores by how strongly it BRIDGES to other agents' passages (IDF-weighted words
                    of its text that appear in the title line of another agent's passage, and vice versa)
                    — the multi-hop analogue of the cross-agent matching used on the synthetic tasks
  hybrid_kvzip      coordinated selection picks which passages survive (top passages by bridge score, at least
                    2 and about 4x the budget in tokens), every agent re-encodes its kept passages, then KVzip
                    compresses them so that the team keeps exactly f x team tokens (allocated in proportion to kept
                    text) — coordination decides WHICH passages, token-level scoring WHICH tokens
Communication = note bytes (all policies) + digest bytes for the coordinated ones (titles + word sets).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter
from typing import Dict, List

import torch

from .bench_kvpress import make_press
from .bench_longbench import (PROMPT_HEAD, score, split_passages, user_frame, words)

NOTE_Q = ("\n\nYou hold only some of the passages. Question: {q}\nFrom your passages, write the facts that help "
          "answer the question in at most two short sentences. If your passages contain nothing relevant, write NONE.")
COORD = ("Answer the question based on the notes from your team. Only give me the answer and do not output any "
         "other words.\n\nNotes:\n{notes}\n\nQuestion: {q}\nAnswer:")
NOTE_MAX, ANS_MAX = 48, 32
# S6 text-message baseline: a question-agnostic written summary of the agent's own passages, sent to every teammate
SUMMARY_Q = ("\n\nWrite a compact summary of the passages above for teammates who cannot see them. Keep names, "
             "titles, dates, places, numbers and the facts that link them; omit everything else. Summary:")


def text_share(f, team_ctx, n_agents, head_len):
    """S6: tokens of summary each agent may write so that the team's text memory matches the KV budget.
    Every agent holds all n summaries, so n * (head + n * s) = f * team_ctx  ->  s = (f * team_ctx / n - head) / n."""
    return max(8, int((f * team_ctx / n_agents - head_len) / n_agents))
# round 2 (--rounds 2): each agent sees the teammates' round-1 notes and adds, from its own cache, the facts
# about the entities they named (resolves cross-agent chains: who holds the object -> where that person went)
FOLLOWUP = ("\n\nYour teammates, who hold the other passages, reported:\n{notes}\nQuestion: {q}\nAdd, from your "
            "passages only, the facts about the people, objects or places named in their notes that help answer the "
            "question, in at most two short sentences. If there are none, write NONE.")
FOLLOWUP_STORY = ("\n\nYour teammates, who hold the other passages of the story, reported:\n{notes}\nQuestion: {q}\n"
                  "Now copy, verbatim and in story order, every sentence from YOUR passages that mentions any person, "
                  "object or place named in their notes or in the question, each prefixed with its passage number. "
                  "If there is none, write NONE.")
# BABILong: answers need chains of short facts (who took the object, where that person went, in which order), so
# the note copies the relevant fact sentences verbatim with passage numbers instead of summarising them.
NOTE_Q_STORY = ("\n\nYou hold only some of the passages of a story. Question: {q}\nThe passages contain a few short "
                "sentences about the people Mary, John, Daniel and Sandra and the objects milk, apple and football (who "
                "moved where, who took, got, grabbed, dropped, left or put down what). Copy ALL of those sentences from "
                "your passages, verbatim and in story order, one per line, each prefixed with its passage number like "
                "\"[P12] Mary went to the office.\" Ignore the rest of the story. If there are none, write NONE.")
NOTE_MAX_STORY = 400
COORD_STORY = ("Your teammates copied the relevant sentences of a story, each tagged with its passage number "
               "(higher numbers happen later in the story; within a passage the order is as written). The rooms are: "
               "bathroom, bedroom, garden, hallway, kitchen, office.\nReason in at most three short sentences "
               "(for an object: who last took it, then where that person went next before dropping it), then end with "
               "'Answer: <room>'.\n\nNotes:\n{notes}\n\nQuestion: {q}\n")
ANS_MAX_STORY = 96


def title_words(p: str) -> set:
    lines = p.split("\n")
    return set(words(lines[1] if len(lines) > 1 else lines[0]))


def make_owner(lens, support, mode, n_agents):
    """S5 placements. roundrobin: passage k to agent k mod n (as in v0.5.4).
    split: supporting passages alternate across agents; together: all supporting passages on agent 0.
    In split/together, the other passages go, in order, to the agent with the fewest tokens so far, so per-agent
    totals stay within about one passage of each other. Order within each agent's log is the original order."""
    if mode == "roundrobin":
        return [k % n_agents for k in range(len(lens))]
    owner = [None] * len(lens)
    tot = [0] * n_agents
    for j, k in enumerate(sorted(support)):
        a = j % n_agents if mode == "split" else 0
        owner[k] = a; tot[a] += lens[k]
    for k in range(len(lens)):
        if owner[k] is None:
            a = min(range(n_agents), key=lambda b: (tot[b], b))
            owner[k] = a; tot[a] += lens[k]
    return owner


def bridge_scores(passages: List[str], owner: List[int]) -> List[float]:
    n = len(passages)
    W = [set(words(p)) for p in passages]
    T = [title_words(p) for p in passages]
    df = Counter(w for s in W for w in s)
    idf = lambda w: math.log((n + 1) / (df[w] + 0.5))
    sc = []
    for i in range(n):
        best = 0.0
        for j in range(n):
            if owner[j] == owner[i]:
                continue
            s = sum(idf(w) for w in W[i] & T[j]) + sum(idf(w) for w in T[i] & W[j])
            best = max(best, s)
        sc.append(best)
    return sc


@torch.no_grad()
def greedy_from(model, tok, cache, ids, start_pos, dev, max_new):
    pos = torch.arange(start_pos, start_pos + len(ids), device=dev)[None]
    L0 = int(cache.get_seq_length())
    try:
        o = model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, position_ids=pos, use_cache=True)
    except ValueError:   # head-wise presses: fake-key search failed for the whole prompt -> token by token
        cache.crop(L0)
        for j, t in enumerate(ids):
            o = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache,
                      position_ids=torch.tensor([[start_pos + j]], device=dev), use_cache=True)
    out, p = [], start_pos + len(ids)
    eos = {tok.eos_token_id} | ({model.generation_config.eos_token_id} if isinstance(model.generation_config.eos_token_id, int)
                                else set(model.generation_config.eos_token_id or []))
    nxt = int(o.logits[0, -1].argmax())
    while len(out) < max_new and nxt not in eos:
        out.append(nxt)
        o = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache,
                  position_ids=torch.tensor([[p]], device=dev), use_cache=True)
        p += 1
        nxt = int(o.logits[0, -1].argmax())
    return tok.decode(out, skip_special_tokens=True).strip()


def _masks(model):
    """Head-wise presses (KVzip, Ada-KV) keep their mask as MODULE state, not cache state; with several agents'
    caches alive at once (round 2) each cache must carry its own copy."""
    return {m: getattr(m, "masked_key_indices", None) for m in model.modules() if hasattr(m, "masked_key_indices")}


def _restore_masks(masks):
    for m, v in masks.items():
        m.masked_key_indices = v


@torch.no_grad()
def agent_note(model, tok, head, tail, passages_text, question, press, dev):
    """Prefill the agent's context (optionally under a press), then write the note. -> (note, ctx_tokens, kept)."""
    from transformers import DynamicCache
    ctx_ids = tok(head + PROMPT_HEAD + passages_text, add_special_tokens=False)["input_ids"]
    cache = DynamicCache()
    x = torch.tensor([ctx_ids], device=dev)
    if press is None:
        model(input_ids=x, past_key_values=cache, use_cache=True)
    else:
        with press(model):
            model(input_ids=x, past_key_values=cache, use_cache=True)
    L0 = int(cache.get_seq_length())
    masks = _masks(model)
    q_ids = tok(NOTE_Q.format(q=question) + tail, add_special_tokens=False)["input_ids"]
    note = greedy_from(model, tok, cache, q_ids, len(ctx_ids), dev, NOTE_MAX)
    return note, len(ctx_ids), (cache, L0, masks)


@torch.no_grad()
def agent_summary(model, tok, head, tail, passages_text, max_new, dev):
    """S6: prefill the agent's full context and write a question-agnostic summary of at most max_new tokens."""
    from transformers import DynamicCache
    ctx_ids = tok(head + PROMPT_HEAD + passages_text, add_special_tokens=False)["input_ids"]
    cache = DynamicCache()
    model(input_ids=torch.tensor([ctx_ids], device=dev), past_key_values=cache, use_cache=True)
    q_ids = tok(SUMMARY_Q + tail, add_special_tokens=False)["input_ids"]
    out = greedy_from(model, tok, cache, q_ids, len(ctx_ids), dev, max_new)
    del cache
    return out


@torch.no_grad()
def agent_followup(model, tok, tail, state, ctx_len, others, question, dev):
    """Round 2: drop the round-1 query from the (compressed) cache and ask about the teammates' entities."""
    cache, L0, masks = state
    cache.crop(L0)
    _restore_masks(masks)
    q_ids = tok(FOLLOWUP.format(notes="\n".join(others), q=question) + tail, add_special_tokens=False)["input_ids"]
    return greedy_from(model, tok, cache, q_ids, ctx_len, dev, NOTE_MAX)


@torch.no_grad()
def coordinator(model, tok, head, tail, notes, question, dev):
    from transformers import DynamicCache
    text = head + COORD.format(notes="\n".join(f"Agent {i + 1}: {n}" for i, n in enumerate(notes)), q=question) + tail
    ids = tok(text, add_special_tokens=False)["input_ids"]
    cache = DynamicCache()
    o = model(input_ids=torch.tensor([ids[:-1]], device=dev), past_key_values=cache, use_cache=True)
    return greedy_from(model, tok, cache, ids[-1:], len(ids) - 1, dev, ANS_MAX)


def run_policy(model, tok, head, tail, passages, owner, n_agents, question, policy, f, dev, rounds=1):
    t0 = time.perf_counter()
    lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in passages]
    head_len = len(tok(head + PROMPT_HEAD, add_special_tokens=False)["input_ids"])
    team_ctx = n_agents * head_len + sum(lens)
    budget = f * team_ctx
    notes, kept_tokens, digest, states, ctx_lens = [], 0, 0, [], []
    if policy == "closed_book":      # no-evidence floor: every agent reports NONE, coordinator answers from priors
        notes = ["NONE"] * n_agents
    elif policy == "text_exchange":  # S6: agents exchange written summaries (same memory size as the KV budget)
        share = text_share(f, team_ctx, n_agents, head_len)
        sums = []
        for a in range(n_agents):
            txt = "".join(p for p, o in zip(passages, owner) if o == a)
            sums.append(agent_summary(model, tok, head, tail, txt, share, dev))
        digest = sum(len(x.encode()) for x in sums) * (n_agents - 1)          # bytes sent to teammates
        board = "".join(f"Summary from agent {b + 1}:\n{sums[b]}\n\n" for b in range(n_agents))
        for a in range(n_agents):
            note, ctx, st = agent_note(model, tok, head, tail, board, question, None, dev)
            notes.append(note); states.append(st); ctx_lens.append(ctx)
            kept_tokens += ctx
    elif policy in ("team_full", "kvzip", "snapkv"):
        for a in range(n_agents):
            txt = "".join(p for p, o in zip(passages, owner) if o == a)
            press = None if policy == "team_full" else make_press(policy, 1.0 - f)
            note, ctx, st = agent_note(model, tok, head, tail, txt, question, press, dev)
            notes.append(note); states.append(st); ctx_lens.append(ctx)
            kept_tokens += ctx if policy == "team_full" else round(ctx * f)
    else:
        sc = bridge_scores(passages, owner)
        digest = sum(len(" ".join(sorted(title_words(p))).encode()) + len(" ".join(sorted(set(words(p)))).encode())
                     for p in passages)
        order = sorted(range(len(passages)), key=lambda i: -sc[i])
        keep, used = [], 0
        if policy == "coord_refresh":   # whole passages within the budget (head of every agent always kept)
            room = budget - n_agents * head_len
            for i in order:
                if used + lens[i] <= room:
                    keep.append(i)
                    used += lens[i]
        else:                           # hybrid: select ~4x budget (>= 2 passages), then KVzip down to budget
            target = max(4 * budget, sum(lens[i] for i in order[:2]))
            for i in order:
                if used >= target:
                    break
                keep.append(i)
                used += lens[i]
        for a in range(n_agents):
            mine = [i for i in sorted(keep) if owner[i] == a]
            txt = "".join(passages[i] for i in mine)
            if policy == "coord_refresh" or not mine:
                note, ctx, st = agent_note(model, tok, head, tail, txt, question, None, dev)
                kept_tokens += ctx
            else:
                kept_a = head_len + sum(lens[i] for i in mine)
                share = budget * kept_a / (n_agents * head_len + used)       # proportional allocation
                ratio = max(0.0, min(0.99, 1.0 - share / kept_a))
                note, ctx, st = agent_note(model, tok, head, tail, txt, question, make_press("kvzip", ratio), dev)
                kept_tokens += round(ctx * (1.0 - ratio))
            notes.append(note); states.append(st); ctx_lens.append(ctx)
    notes2 = []
    if rounds >= 2 and states:
        for a in range(n_agents):
            others = [f"Agent {b + 1}: {notes[b]}" for b in range(n_agents) if b != a]
            notes2.append(agent_followup(model, tok, tail, states[a], ctx_lens[a], others, question, dev))
        merged = [n if n2.strip().upper().startswith("NONE") else (n2 if n.strip().upper().startswith("NONE") else n + " " + n2)
                  for n, n2 in zip(notes, notes2)]
    else:
        merged = notes
    del states
    ans = coordinator(model, tok, head, tail, merged, question, dev)
    raw = ans
    if "Answer:" in ans:   # story format: reasoning then 'Answer: <room>'
        ans = ans.rsplit("Answer:", 1)[1].strip()
    return {"answer": ans, "raw": raw, "notes": notes, "notes2": notes2, "kept_tokens": kept_tokens, "team_ctx": team_ctx,
            "note_bytes": sum(len(n.encode()) for n in notes) + sum(len(n.encode()) for n in notes2), "digest_bytes": digest,
            "none_notes": sum(n.strip().upper().startswith("NONE") for n in notes),
            "seconds": round(time.perf_counter() - t0, 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--budgets", default="0.125,0.0625,0.03125")
    ap.add_argument("--policies", default="team_full,kvzip,snapkv,coord_refresh,hybrid_kvzip")
    ap.add_argument("--max-ctx", type=int, default=30000)
    ap.add_argument("--rounds", type=int, default=1, help="2: agents see teammates' notes and add facts (second query on the same cache)")
    ap.add_argument("--format", default="longbench", choices=["longbench", "babilong"])
    ap.add_argument("--chunk-words", type=int, default=150, help="babilong: words per passage")
    ap.add_argument("--partition", default="roundrobin", choices=["roundrobin", "split", "together"],
                    help="S5: where the supporting passages go (split/together need --support)")
    ap.add_argument("--support", default=None, help="S5: support_<dataset>.jsonl from build_support.py")
    ap.add_argument("--start", type=int, default=0, help="first row (questions start..start+n-1)")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--dtype", default="bf16")
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import kvpress  # noqa: F401
    import transformers
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, attn_implementation=a.attn).to(dev).eval()
    json.dump(vars(a) | {"torch": torch.__version__, "transformers": transformers.__version__},
              open(os.path.join(a.out, "config.json"), "w"), indent=1)
    head, tail = user_frame(tok)
    if a.format == "babilong":
        global NOTE_Q, NOTE_MAX, COORD, FOLLOWUP, ANS_MAX
        NOTE_Q, NOTE_MAX, COORD, FOLLOWUP, ANS_MAX = NOTE_Q_STORY, NOTE_MAX_STORY, COORD_STORY, FOLLOWUP_STORY, ANS_MAX_STORY
        from . import babilong
        rows = babilong.load(a.data, a.chunk_words, a.n)
        scorer = lambda pred, row: babilong.score(pred, row["answers"], row["question_raw"])
    else:
        rows = [json.loads(l) for l in open(a.data)][a.start: a.start + a.n]
        scorer = lambda pred, row: score(pred, row["answers"])
    budgets = [float(x) for x in a.budgets.split(",")]
    pols = a.policies.split(",")
    path = os.path.join(a.out, "rows.jsonl")
    if a.partition != "roundrobin" and not a.support:
        ap.error("--partition split/together needs --support")
    sup = {r["_id"]: r for r in map(json.loads, open(a.support))} if a.support else None
    done = {json.loads(l)["_id"] for l in open(path)} if os.path.exists(path) else set()
    t0 = time.time()
    with open(path, "a") as fh:
        for i, row in enumerate(rows):
            if row["_id"] in done:
                continue
            ids = tok(row["context"], add_special_tokens=False)["input_ids"]
            ctx = row["context"]
            if len(ids) > a.max_ctx:
                half = a.max_ctx // 2
                ctx = tok.decode(ids[:half]) + tok.decode(ids[-half:])
            passages = split_passages(ctx)
            sup_idx = None
            if sup is not None:
                srec = sup.get(row["_id"])
                if not srec or not srec.get("eligible_pre_cut") or srec["n_passages"] != len(passages):
                    fh.write(json.dumps({"_id": row["_id"], "skipped": "not eligible or changed by the context cut"}) + "\n")
                    fh.flush(); continue
                sup_idx = srec["support_idx"]
            if a.partition == "roundrobin":
                owner = make_owner([0] * len(passages), [], "roundrobin", a.agents)
            else:
                lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in passages]
                owner = make_owner(lens, sup_idx, a.partition, a.agents)
            cells = []
            for p in pols:
                for f in ([1.0] if p == "team_full" else [0.0] if p == "closed_book" else budgets):
                    r = run_policy(model, tok, head, tail, passages, owner, a.agents, row["input"], p, f, dev, a.rounds)
                    r.update({"policy": p, "budget": f, "f1": round(scorer(r["answer"], row), 4)})
                    cells.append(r)
            fh.write(json.dumps({"_id": row["_id"], "answers": row["answers"], "n_passages": len(passages),
                                 "partition": a.partition, "support_idx": sup_idx, "owner": owner,
                                 "cells": cells}) + "\n")
            fh.flush()
            if (i + 1) % 10 == 0:
                print(f"{i + 1} samples, {time.time() - t0:.0f}s", flush=True)
    summarize(a.out)


def summarize(out):
    import random
    rows = [r for r in map(json.loads, open(os.path.join(out, "rows.jsonl"))) if "cells" in r]   # S5: skip ineligible rows
    agg: Dict = {}
    for r in rows:
        for c in r["cells"]:
            agg.setdefault((c["policy"], c["budget"]), []).append(c)
    lines = ["| policy | budget | n | F1 | lo | hi | kept_frac | none_notes | note_B | digest_B | s |", "|" + "---|" * 11]
    summ = []
    for (p, f), cs in sorted(agg.items(), key=lambda t: (-t[0][1], t[0][0])):
        n = len(cs)
        f1 = [c["f1"] for c in cs]
        rng = random.Random(0)
        bs = sorted(sum(rng.choice(f1) for _ in range(n)) / n for _ in range(1000))
        s = {"policy": p, "budget": f, "n": n, "f1": round(sum(f1) / n, 4), "lo": round(bs[25], 4), "hi": round(bs[974], 4),
             "kept_frac": round(sum(c["kept_tokens"] for c in cs) / sum(c["team_ctx"] for c in cs), 4),
             "none_notes": round(sum(c["none_notes"] for c in cs) / n, 2),
             "note_B": round(sum(c["note_bytes"] for c in cs) / n), "digest_B": round(sum(c["digest_bytes"] for c in cs) / n),
             "s": round(sum(c["seconds"] for c in cs) / n, 2)}
        summ.append(s)
        lines.append("| " + " | ".join(str(s[k]) for k in ["policy", "budget", "n", "f1", "lo", "hi", "kept_frac",
                                                          "none_notes", "note_B", "digest_B", "s"]) + " |")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
