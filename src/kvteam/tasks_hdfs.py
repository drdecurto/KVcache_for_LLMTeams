"""S4: distributed log triage on Loghub HDFS_v1 (see S4_DESIGN.md).

Two agents hold the two components' lines of one contiguous log window:
  NN = NameNode lines (dfs.FSNamesystem, dfs.PendingReplicationMonitor)
  DN = DataNode lines (dfs.DataNode*, dfs.FSDataset)
The partition uses only the component field of each line (fixed rule, no host reconstruction).

A query names one block id whose whole lifetime lies inside the window (its line count in the window equals its
total line count in the full log). Each agent answers about its side: 1 = problem, 0 = normal completion, X = no
record. Team rule: anomalous if any agent says 1, normal if all say 0, otherwise abstain. Gold = Loghub label.

Per-agent golds come from a template rule (the "side rule"), used for per-agent scoring and as the detection
ceiling; the team is scored against the human label.

Everything here is CPU-only. `build_episodes` writes a JSON list that bench_kvpress reads with --episodes-file.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

BLK = re.compile(r"blk_-?\d+")
NN_COMPONENTS = ("dfs.FSNamesystem", "dfs.PendingReplicationMonitor")

# side rule (template ids as in Loghub HDFS.log_templates.csv)
NN_DONE, NN_BAD = {"E26"}, {"E27", "E28", "E29"}
DN_DONE, DN_BAD = {"E9"}, {"E7", "E8", "E10", "E12", "E13", "E14", "E15", "E17", "E18", "E20"}

# unsupervised template frequency (share of blocks containing it, labels pooled; from the census, 575,061 blocks)
TEMPLATE_BLOCK_FREQ = {
    "E1": 1e-6, "E2": .1441, "E3": .2391, "E4": .2252, "E5": 1.0, "E6": .0094, "E7": .0057, "E8": 1e-4, "E9": .9892,
    "E10": 1.2e-4, "E11": .9893, "E12": 6e-5, "E13": 8.5e-4, "E14": 1.2e-4, "E15": 6e-5, "E16": .0091, "E17": 3e-5,
    "E18": .0091, "E19": 1e-6, "E20": .0093, "E21": .8114, "E22": 1.0, "E23": .8088, "E24": 1e-6, "E25": .0091,
    "E26": .9892, "E27": .0017, "E28": .0022, "E29": 9e-5}

SYSTEM = {
    "NN": ("You are the NameNode monitor of an HDFS cluster. Your log below contains only NameNode lines "
           "(dfs.FSNamesystem). For a block, a normal lifecycle on your side is: allocateBlock, then "
           "'addStoredBlock: blockMap updated' for its replicas (and possibly a later delete). Problems on your side "
           "are: no 'addStoredBlock: blockMap updated' line for the block, 'Redundant addStoredBlock', "
           "'does not belong to any file', or 'PendingReplicationMonitor timed out'."),
    "DN": ("You are the DataNode monitor of an HDFS cluster. Your log below contains only DataNode lines "
           "(dfs.DataNode, dfs.FSDataset). For a block, a normal lifecycle on your side is: 'Receiving block', "
           "'Received block ... of size ... from', and 'PacketResponder ... terminating'. Problems on your side are: "
           "the write never completed (no 'Received block ... of size' or no 'PacketResponder ... terminating' line "
           "for the block), or any exception or error for the block (writeBlock exception, Exception in receiveBlock, "
           "Exception writing block to mirror, Failed to transfer, Unexpected error trying to delete block, "
           "Interrupted, Changing block file offset, empty packet), or a re-replication transfer "
           "('Starting thread to transfer block')."),
}
INTRO = "Log (one line per event, in time order):\n"
READER = {
    "NN": "You are a careful log reader. Below is the NameNode part of an HDFS log. Answer each question about it exactly, from the log only.",
    "DN": "You are a careful log reader. Below is the DataNode part of an HDFS log. Answer each question about it exactly, from the log only.",
}
QUESTIONS = {
    "NN": {"done": "addStoredBlock: blockMap updated ... is added to {blk}",
           "bad": "'Redundant addStoredBlock', 'does not belong to any file' or 'PendingReplicationMonitor timed out'"},
    "DN": {"done": "Received block {blk} of size ... from ...",
           "bad": "an exception, an error, 'Failed to transfer', 'Interrupted', 'empty packet', 'Changing block file offset' "
                  "or 'Starting thread to transfer'"},
}
Q_DONE = ("\nQuestion: does your log contain a line of the form \"{pat}\"? Answer 1 if yes, 0 if your log has lines about "
          "{blk} but none of this form, X if your log has no line about {blk} at all. Answer with a single character.")
Q_BAD = ("\nQuestion: does your log contain a line about {blk} with {pat}? Answer 1 if yes. Answer 0 if no such line "
         "is there, including when the only lines about {blk} are normal ones. Answer X only if no line in your log "
         "mentions {blk} at all. Answer with a single character.")
QUERY = ("\nQuestion: according to your log only, does block {blk} show a problem on your side? "
         "Answer 1 if it shows a problem, 0 if it completed normally, X if your log has no line about this block. "
         "Answer with a single character.")


def load_templates(path: str) -> List[Tuple[str, re.Pattern]]:
    out = []
    for r in csv.DictReader(open(path)):
        parts = [re.escape(p) for p in r["EventTemplate"].split("[*]")]
        out.append((r["EventId"], re.compile(".*".join(parts))))
    # most specific first (longest literal text), so e.g. E9 is not swallowed by E6
    out.sort(key=lambda t: -len(t[1].pattern))
    return out


def classify(line: str, templates) -> Optional[str]:
    for tid, rx in templates:
        if rx.search(line):
            return tid
    return None


def component(line: str) -> str:
    f = line.split(" ", 5)
    return f[4].rstrip(":") if len(f) > 4 else ""


def side(line: str) -> Optional[str]:
    c = component(line)
    if c.startswith(NN_COMPONENTS):
        return "NN"
    if c.startswith("dfs.DataNode") or c.startswith("dfs.FSDataset"):
        return "DN"
    return None


def side_gold(side_name: str, tids: List[str]) -> Optional[int]:
    """Per-agent gold from the side rule; None if the side has no line about the block."""
    if not tids:
        return None
    s = set(tids)
    done, bad = (NN_DONE, NN_BAD) if side_name == "NN" else (DN_DONE, DN_BAD)
    return int(bool(s & bad) or not done <= s)


def rarity(tid: Optional[str]) -> float:
    return -math.log(TEMPLATE_BLOCK_FREQ.get(tid, 1e-6)) if tid else 0.0


def load_totals(traces_path: str) -> Dict[str, int]:
    tot = {}
    with open(traces_path) as fh:
        next(fh)
        for line in fh:
            blk, rest = line.split(",", 1)
            feats = rest[rest.index("[") + 1: rest.index("]")]
            tot[blk] = feats.count(",") + 1
    return tot


def load_labels(path: str) -> Dict[str, int]:
    return {r["BlockId"]: int(r["Label"] == "Anomaly") for r in csv.DictReader(open(path))}


def parse_lines(lines: List[str], templates) -> List[dict]:
    out = []
    for ln in lines:
        ln = ln.rstrip("\n")
        sd = side(ln)
        if sd is None:
            continue
        out.append({"text": ln, "side": sd, "tid": classify(ln, templates), "blks": BLK.findall(ln)})
    return out


def make_hdfs_episode(eid: int, rows: List[dict], start: int, width: int, query_blk: str, label: int,
                      group: int = 8) -> dict:
    win = rows[start:start + width]
    agents = []
    for sd in ("NN", "DN"):
        mine = [r for r in win if r["side"] == sd]
        blocks, ids, score = [], [], []
        for g in range(0, len(mine), group):
            chunk = mine[g:g + group]
            blocks.append("".join(r["text"] + "\n" for r in chunk))
            ids.append(sorted({b for r in chunk for b in r["blks"]}))
            score.append(max(rarity(r["tid"]) for r in chunk))
        tids = [r["tid"] for r in mine if query_blk in r["blks"]]
        relevant = [i for i, bl in enumerate(ids) if query_blk in bl]
        present = bool(tids)
        st = set(tids)
        done, bad = (NN_DONE, NN_BAD) if sd == "NN" else (DN_DONE, DN_BAD)
        queries = [
            {"name": "done", "text": Q_DONE.format(pat=QUESTIONS[sd]["done"].format(blk=query_blk), blk=query_blk),
             "gold": (int(done <= st) if present else None)},
            {"name": "bad", "text": Q_BAD.format(pat=QUESTIONS[sd]["bad"], blk=query_blk),
             "gold": (int(bool(st & bad)) if present else None)}]
        agents.append({"name": sd, "attr": "problem", "system": READER[sd], "intro": INTRO, "blocks": blocks,
                       "queries": queries,
                       "block_unit": [None] * len(blocks), "block_bit": [None] * len(blocks),
                       "query": QUERY.format(blk=query_blk), "gold": side_gold(sd, tids), "relevant": relevant,
                       "block_ids": ids, "block_score": score})
    return {"eid": eid, "task": "hdfs", "agents": agents, "query_unit": query_blk, "action_gold": label,
            "shared_units": [query_blk], "meta": {"start": start, "width": width}}


def complete_blocks(rows: List[dict], start: int, width: int, totals: Dict[str, int]) -> List[str]:
    cnt = Counter(b for r in rows[start:start + width] for b in set(r["blks"]))
    return [b for b, c in cnt.items() if totals.get(b) == c]


def block_positions(rows: List[dict]) -> Dict[str, List[int]]:
    pos = defaultdict(list)
    for i, r in enumerate(rows):
        for b in set(r["blks"]):
            pos[b].append(i)
    return pos


def slice_rows(rows: List[dict], P: List[int], width: int) -> List[dict]:
    """The query block's lines plus symmetric context around each of them, merged, capped at ~width lines.
    A block's events are spread over hours (write, later serves and deletion), so an agent's log is the set of
    time slices around them, in time order; neighbouring blocks appear as partial distractors."""
    m = max(0, (width - len(P)) // max(1, 2 * len(P)))
    keep = set()
    for p in P:
        keep.update(range(max(0, p - m), min(len(rows), p + m + 1)))
    idx = sorted(keep)
    if len(idx) > width:                      # too many events: keep all of the block's own lines, trim context
        own = set(P)
        ctx = [i for i in idx if i not in own]
        rng = random.Random(len(idx))
        idx = sorted(own | set(rng.sample(ctx, max(0, width - len(own)))))
    return [rows[i] for i in idx]


def build_episodes(rows, totals, labels, n: int, width: int, seed: int, group: int = 8, tries: int = 2000, exclude=()):
    """Balanced episodes over blocks whose whole lifetime lies in the parsed chunk (time-slice logs).
    `exclude`: block IDs never to query (e.g. blocks used in an earlier run, for a fresh confirmation set)."""
    rng = random.Random(f"hdfs/{seed}/{width}")
    pos = block_positions(rows)
    pool = {0: [], 1: []}
    for b, P in pos.items():
        if totals.get(b) == len(P) and b in labels and b not in exclude:
            pool[labels[b]].append(b)
    for k in pool:
        pool[k].sort()
    eps = []
    for j in range(n):
        lab = 1 - (j % 2)
        if not pool[lab]:
            continue
        b = rng.choice(pool[lab])
        sub = slice_rows(rows, pos[b], width)
        eps.append(make_hdfs_episode(len(eps), sub, 0, len(sub), b, lab, group))
    return eps


def build_episodes_windows(rows, totals, labels, n: int, width: int, seed: int, group: int = 8, tries: int = 2000):
    rng = random.Random(f"hdfs/{seed}/{width}")
    eps = []
    want = 1
    for _ in range(tries * n):
        if len(eps) >= n:
            break
        start = rng.randrange(0, max(1, len(rows) - width))
        cands = [b for b in complete_blocks(rows, start, width, totals) if labels.get(b) == want]
        if not cands:
            continue
        blk = rng.choice(sorted(cands))
        eps.append(make_hdfs_episode(len(eps), rows, start, width, blk, want, group))
        want = 1 - want
    return eps


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--templates", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-lines", type=int, default=2_000_000)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--width", type=int, default=150, help="log lines per window (both components)")
    ap.add_argument("--group", type=int, default=8, help="log lines per evictable block")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--exclude-from", nargs="*", default=[], help="episode files whose queried blocks are excluded")
    a = ap.parse_args(argv)
    tpl = load_templates(a.templates)
    lines = []
    with open(a.log) as fh:
        for i, ln in enumerate(fh):
            if i >= a.max_lines:
                break
            lines.append(ln)
    rows = parse_lines(lines, tpl)
    excl = {e["query_unit"] for f in a.exclude_from for e in json.load(open(f))}
    eps = build_episodes(rows, load_totals(a.traces), load_labels(a.labels), a.n, a.width, a.seed, a.group, exclude=excl)
    if excl:
        print(f"excluded {len(excl)} earlier query blocks; overlap with new set: {sum(e['query_unit'] in excl for e in eps)}")
    json.dump(eps, open(a.out, "w"))
    agree = sum(int(any(ag["gold"] == 1 for ag in e["agents"])) == e["action_gold"] for e in eps)
    print(f"{len(eps)} episodes, width {a.width}; side-rule agreement with labels {agree}/{len(eps)}; "
          f"mean blocks NN {sum(len(e['agents'][0]['blocks']) for e in eps)/max(1,len(eps)):.1f} "
          f"DN {sum(len(e['agents'][1]['blocks']) for e in eps)/max(1,len(eps)):.1f}")


if __name__ == "__main__":
    main()
