"""B3: BABILong (qa1-qa3) as a LongBench-style passage task, so the B2 harnesses run on it unchanged.

The haystack (PG19 text with the bAbI facts inserted) is cut at sentence boundaries into consecutive chunks of
~`chunk_words` words, labelled "Passage i:" in story order (the LongBench passage format, so passage splitting,
team partition and bridge scoring work as for LongBench). The question gets one sentence saying the passages are
consecutive parts of one story, identically for every method. Scoring follows BABILong's `compare_answers`:
correct iff the target location is the only task label in the answer (labels that appear in the question are ignored).
"""
from __future__ import annotations

import json
import re
from typing import Dict, List

LABELS = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]
ORDER_HINT = " (The passages are consecutive parts of one story, in order.)"


def chunk(text: str, chunk_words: int) -> List[str]:
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    out, cur, n = [], [], 0
    for s in sents:
        cur.append(s)
        n += len(s.split())
        if n >= chunk_words:
            out.append(" ".join(cur))
            cur, n = [], 0
    if cur:
        out.append(" ".join(cur))
    return out


def to_rows(data: List[Dict], chunk_words: int = 150, n: int = 100) -> List[Dict]:
    rows = []
    for i, r in enumerate(data[:n]):
        parts = chunk(r["input"], chunk_words)
        ctx = "".join(f"Passage {j + 1}:\n{p}\n\n" for j, p in enumerate(parts))
        rows.append({"_id": str(i), "context": ctx, "input": r["question"].strip() + ORDER_HINT,
                     "answers": [r["target"]], "question_raw": r["question"]})
    return rows


def load(path: str, chunk_words: int = 150, n: int = 100) -> List[Dict]:
    return to_rows(json.load(open(path)), chunk_words, n)


def score(pred: str, answers: List[str], question: str = "") -> float:
    out = pred.lower()
    in_q = {l for l in LABELS if l in question.lower()}
    found = {l for l in LABELS if l in out} - in_q
    return float(answers[0].lower() in found and len(found) == 1)
