"""B2a: LongBench (v1) multi-document QA — HotpotQA, 2WikiMQA, MuSiQue — single-context evaluation.

Official LongBench prompt and qa-F1 (normalize, token F1, max over gold answers), greedy decoding, 32 new tokens.
The prompt is split into a CONTEXT part (instruction + passages) and a QUESTION part (closing instruction +
question + "Answer:"), as KVpress does, so that query-agnostic methods compress the context without seeing
the question; the question is fed afterwards at the original positions.

Methods (budget = kept fraction of context tokens, e.g. 0.5 / 0.25 / 0.125):
  full                      no compression
  streaming, knorm, snapkv, adakv_snapkv, expected_attention, kvzip   KVpress, query-agnostic
  snapkv_q                  SnapKV with the question inside its observation window (query-aware;
                            what model.generate gives) — labelled as query-aware
  textsel_q                 passage-level text selection by question overlap (IDF-weighted words), passages
                            kept in original order up to the token budget, re-encoded from text (query-aware;
                            a retrieval baseline, the single-context analogue of our selection + refresh)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import string
import time
from collections import Counter
from typing import Dict, List

import torch

from .bench_kvpress import make_press

PROMPT_HEAD = ("Answer the question based on the given passages. Only give me the answer and do not output any "
               "other words.\n\nThe following are given passages.\n")
PROMPT_TAIL = ("\n\nAnswer the question based on the given passages. Only give me the answer and do not output any "
               "other words.\n\nQuestion: {input}\nAnswer:")
MAX_NEW = 32

STOP = set("a an the of in on at to for from by with and or is was were are be been who what which when where how "
           "did does do whose whom that this these those as it its his her their than".split())


# ------------------------------------------------------------------ official LongBench qa F1
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def score(pred: str, answers: List[str]) -> float:
    return max(qa_f1(pred, a) for a in answers)


# ------------------------------------------------------------------ passages
def split_passages(context: str) -> List[str]:
    parts = re.split(r"(?=Passage \d+:\n)", context)
    parts = [p for p in parts if p.strip()]
    if len(parts) < 3:   # no passage markers: fixed-size chunks of ~200 words (keeps the text exactly)
        toks = re.split(r"(?<=\s)", context)
        parts = ["".join(toks[i:i + 200]) for i in range(0, len(toks), 200)]
    return parts


def words(t: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]


def select_passages(passages: List[str], question: str, tok, budget_tokens: int) -> List[int]:
    n = len(passages)
    df = Counter(w for p in passages for w in set(words(p)))
    q = set(words(question))
    sc = [sum(math.log((n + 1) / (df[w] + 0.5)) for w in q & set(words(p))) for p in passages]
    lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in passages]
    keep, used = [], 0
    for i in sorted(range(n), key=lambda i: -sc[i]):
        if used + lens[i] <= budget_tokens:
            keep.append(i)
            used += lens[i]
    return sorted(keep)


# ------------------------------------------------------------------ generation
@torch.no_grad()
def greedy(model, tok, cache, first_logits, start_pos, dev, max_new=MAX_NEW):
    out = []
    nxt = int(first_logits.argmax())
    eos = set([tok.eos_token_id] + ([model.generation_config.eos_token_id] if isinstance(
        model.generation_config.eos_token_id, int) else list(model.generation_config.eos_token_id or [])))
    pos = start_pos
    while len(out) < max_new and nxt not in eos:
        out.append(nxt)
        o = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache,
                  position_ids=torch.tensor([[pos]], device=dev), use_cache=True)
        pos += 1
        nxt = int(o.logits[0, -1].argmax())
    return tok.decode(out, skip_special_tokens=True).strip()


@torch.no_grad()
def run_one(model, tok, ctx_text, q_text, method, keep_frac, dev, passages=None, question=None):
    from transformers import DynamicCache
    ctx_ids = tok(ctx_text, add_special_tokens=False)["input_ids"]
    q_ids = tok(q_text, add_special_tokens=False)["input_ids"]
    n = len(ctx_ids)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cache = DynamicCache()
    kept = n
    stepwise = False
    if method == "textsel_q":
        # rebuild the context from the selected passages (same head / instruction), re-encode from text
        head, body = ctx_text.split(PROMPT_HEAD, 1)
        body_tokens = n - len(tok(head + PROMPT_HEAD, add_special_tokens=False)["input_ids"])
        keep = select_passages(passages, question, tok, int(keep_frac * body_tokens))
        new_ctx = head + PROMPT_HEAD + "".join(passages[i] for i in keep)
        ids = tok(new_ctx, add_special_tokens=False)["input_ids"]
        kept = len(ids)
        model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True)
        o = model(input_ids=torch.tensor([q_ids], device=dev), past_key_values=cache, use_cache=True)
        ans = greedy(model, tok, cache, o.logits[0, -1], len(ids) + len(q_ids), dev)
    elif method == "snapkv_q":
        import kvpress as K
        allids = ctx_ids + q_ids
        ratio = max(0.0, 1.0 - keep_frac * n / len(allids))
        press = K.SnapKVPress(compression_ratio=ratio)
        with press(model):
            o = model(input_ids=torch.tensor([allids], device=dev), past_key_values=cache, use_cache=True)
        kept = int(cache.get_seq_length())
        ans = greedy(model, tok, cache, o.logits[0, -1], len(allids), dev)
    else:
        ratio = 0.0 if method == "full" else 1.0 - keep_frac
        press = make_press(method, ratio)
        x = torch.tensor([ctx_ids], device=dev)
        if press is None:
            model(input_ids=x, past_key_values=cache, use_cache=True)
        else:
            with press(model):
                model(input_ids=x, past_key_values=cache, use_cache=True)
            kept = round(n * keep_frac)
        L0 = int(cache.get_seq_length())
        pos = torch.arange(n, n + len(q_ids), device=dev)[None]
        try:
            o = model(input_ids=torch.tensor([q_ids], device=dev), past_key_values=cache, position_ids=pos, use_cache=True)
        except ValueError:
            stepwise = True
            cache.crop(L0)
            for j, t in enumerate(q_ids):
                o = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache,
                          position_ids=torch.tensor([[n + j]], device=dev), use_cache=True)
        ans = greedy(model, tok, cache, o.logits[0, -1], n + len(q_ids), dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return {"answer": ans, "ctx_tokens": n, "kept_tokens": kept, "seconds": round(time.perf_counter() - t0, 3),
            "stepwise": stepwise,
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None}


def user_frame(tok):
    """Chat template around a single user turn (no system turn), thinking disabled; -> (head, tail)."""
    from .bench_kvpress import SENTINEL
    msgs = [{"role": "user", "content": SENTINEL}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text.split(SENTINEL)


def build_prompt(tok, row):
    head, tail = user_frame(tok)
    ctx_text = head + PROMPT_HEAD + row["context"]
    q_text = PROMPT_TAIL.format(input=row["input"]) + tail
    return ctx_text, q_text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="LongBench jsonl (hotpotqa / 2wikimqa / musique)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100, help="first n samples (fixed order)")
    ap.add_argument("--keep", default="0.5,0.25,0.125")
    ap.add_argument("--methods", default="full,streaming,knorm,snapkv,adakv_snapkv,kvzip,snapkv_q,textsel_q")
    ap.add_argument("--max-ctx", type=int, default=30000, help="LongBench-style middle truncation (tokens)")
    ap.add_argument("--format", default="longbench", choices=["longbench", "babilong"])
    ap.add_argument("--chunk-words", type=int, default=150, help="babilong: words per passage")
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
    if a.format == "babilong":
        from . import babilong
        rows = babilong.load(a.data, a.chunk_words, a.n)
        scorer = lambda pred, row: babilong.score(pred, row["answers"], row["question_raw"])
    else:
        rows = [json.loads(l) for l in open(a.data)][: a.n]
        scorer = lambda pred, row: score(pred, row["answers"])
    keeps = [float(x) for x in a.keep.split(",")]
    methods = a.methods.split(",")
    path = os.path.join(a.out, "rows.jsonl")
    done = {json.loads(l)["_id"] for l in open(path)} if os.path.exists(path) else set()
    t0 = time.time()
    with open(path, "a") as fh:
        for i, row in enumerate(rows):
            if row["_id"] in done:
                continue
            ids = tok(row["context"], add_special_tokens=False)["input_ids"]
            if len(ids) > a.max_ctx:   # LongBench truncates in the middle
                half = a.max_ctx // 2
                row = dict(row, context=tok.decode(ids[:half]) + tok.decode(ids[-half:]))
            ctx_text, q_text = build_prompt(tok, row)
            passages = split_passages(row["context"])
            cells = []
            for m in methods:
                for kf in ([1.0] if m == "full" else keeps):
                    r = run_one(model, tok, ctx_text, q_text, m, kf, dev, passages=passages, question=row["input"])
                    r.update({"method": m, "keep": kf, "f1": round(scorer(r["answer"], row), 4)})
                    cells.append(r)
            fh.write(json.dumps({"_id": row["_id"], "answers": row["answers"], "n_passages": len(passages),
                                 "cells": cells}) + "\n")
            fh.flush()
            if (i + 1) % 10 == 0:
                print(f"{i + 1} samples, {time.time() - t0:.0f}s", flush=True)
    summarize(a.out)


def summarize(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "rows.jsonl"))]
    agg: Dict = {}
    for r in rows:
        for c in r["cells"]:
            agg.setdefault((c["method"], c["keep"]), []).append(c)
    full = {r["_id"]: next(c["f1"] for c in r["cells"] if c["method"] == "full") for r in rows if
            any(c["method"] == "full" for c in r["cells"])}
    lines = ["| method | keep | n | F1 | lo | hi | d_vs_full | kept_frac | s | peak_GiB |", "|" + "---|" * 10]
    summ = []
    import random
    for (m, kf), cs in sorted(agg.items(), key=lambda t: (-t[0][1], t[0][0])):
        n = len(cs)
        f1 = [c["f1"] for c in cs]
        mean = sum(f1) / n
        # bootstrap CI of the mean F1 and of the paired difference to full
        rng = random.Random(0)
        bs = sorted(sum(rng.choice(f1) for _ in range(n)) / n for _ in range(1000))
        d = [c["f1"] - full.get(r["_id"], 0) for r, c in zip(rows, cs)] if len(cs) == len(rows) else []
        s = {"method": m, "keep": kf, "n": n, "f1": round(mean, 4), "lo": round(bs[25], 4), "hi": round(bs[974], 4),
             "d_vs_full": round(sum(d) / len(d), 4) if d else None,
             "kept_frac": round(sum(c["kept_tokens"] for c in cs) / sum(c["ctx_tokens"] for c in cs), 4),
             "s": round(sum(c["seconds"] for c in cs) / n, 3), "peak_gib": max((c["peak_gib"] or 0) for c in cs)}
        summ.append(s)
        lines.append("| " + " | ".join(str(s[k]) for k in ["method", "keep", "n", "f1", "lo", "hi", "d_vs_full",
                                                          "kept_frac", "s", "peak_gib"]) + " |")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
