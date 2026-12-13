"""Merge shard rows and print/write summaries (team runs and leak probes)."""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

from .stats import paired_bootstrap, wilson


def load(d):
    rows = {}
    for p in sorted(glob.glob(os.path.join(d, "rows.shard*.jsonl"))):
        with open(p) as fh:
            for l in fh:
                if l.strip():
                    r = json.loads(l)
                    rows[r["eid"]] = r
    return [rows[k] for k in sorted(rows)]


def team(rows, ref="random"):
    cells = defaultdict(list)
    for r in rows:
        for c in r["cells"]:
            cells[(c["mode"], c["k"], c["policy"])].append((r["eid"], c))
    n_agents = len(rows[0]["golds"])
    out = []
    for (mode, k, pol), lst in sorted(cells.items(), key=lambda t: (t[0][0], -1 if t[0][1] is None else t[0][1], t[0][2])):
        n = len(lst)
        acc, lo, hi = wilson(sum(c["correct"] for _, c in lst), n)
        d = {"mode": mode, "k": k, "policy": pol, "n": n, "acc": round(acc, 4), "lo": round(lo, 4),
             "hi": round(hi, 4),
             "abstain": round(sum(c["abstain"] for _, c in lst) / n, 4),
             "wrong_action": round(sum((not c["abstain"]) and (not c["correct"]) for _, c in lst) / n, 4),
             "hit": round(sum(c["hit"] for _, c in lst) / n, 4),
            "stale_only": round(sum(c.get("stale_only", False) for _, c in lst) / n, 4),
             "agent_acc": round(sum(sum(c["agent_correct"]) for _, c in lst) / (n * n_agents), 4),
             "onformat": round(sum(c["onformat"] for _, c in lst) / n, 4),
             "resident_tokens": round(sum(c["resident_tokens"] for _, c in lst) / n, 1),
             "kv_mib": round(sum(c["kv_bytes"] for _, c in lst) / n / 2**20, 2),
             "comm_kib": round(sum(c.get("comm_bytes", 0) for _, c in lst) / n / 2**10, 2),
             "refresh_tok": round(sum(c.get("refresh_tokens", 0) for _, c in lst) / n, 1),
             "ms": round(1000 * sum(c["seconds"] for _, c in lst) / n, 2)}
        rl = cells.get((mode, k, ref))
        if rl and pol != ref and len(rl) == n:
            m, a, b = paired_bootstrap([float(c["correct"]) for _, c in lst], [float(c["correct"]) for _, c in rl])
            d["d_vs_" + ref] = [round(m, 4), round(a, 4), round(b, 4)]
        out.append(d)
    return out


def leak(rows):
    out = []
    n_blocks = rows[0]["n_blocks"]
    def band(s):
        return "early" if s < n_blocks / 3 else ("mid" if s < 2 * n_blocks / 3 else "late")
    for cond in rows[0]["cells"]:
        for b in ("all", "early", "mid", "late"):
            sel = [r for r in rows if b == "all" or band(r["slot"]) == b]
            if not sel:
                continue
            n = len(sel)
            acc, lo, hi = wilson(sum(r["cells"][cond]["correct"] for r in sel), n)
            out.append({"condition": cond, "slot_band": b, "n": n, "acc": round(acc, 4), "lo": round(lo, 4),
                        "hi": round(hi, 4),
                        "says_X": round(sum(r["cells"][cond]["report"] == "X" for r in sel) / n, 4),
                        "wrong_bit": round(sum(r["cells"][cond]["report"] not in ("X", str(r["gold"])) for r in sel) / n, 4),
                        "onformat": round(sum(r["cells"][cond]["onformat"] for r in sel) / n, 4)})
            if "lp" in sel[0]["cells"][cond]:
                # sub-threshold leak: does the gold bit outscore the other bit, whatever the report is?
                k = sum(r["cells"][cond]["lp"][r["gold"]] > r["cells"][cond]["lp"][1 - r["gold"]] for r in sel)
                g, glo, ghi = wilson(k, n)
                out[-1].update({"gold_bit_pref": round(g, 4), "pref_lo": round(glo, 4), "pref_hi": round(ghi, 4)})
    return out


def protocol(rows):
    out = []
    for key in rows[0]["cells"]:
        state, proto = key.split("|")
        n = len(rows)
        rep = [(r["cells"][key]["report"], str(r["gold"])) for r in rows]
        k_ok = sum(x == g for x, g in rep)
        k_ans = sum(x in ("0", "1") for x, _ in rep)
        p, lo, hi = wilson(k_ans, n)
        out.append({"state": state, "protocol": proto, "n": n,
                    "answers_bit": round(p, 4), "lo": round(lo, 4), "hi": round(hi, 4),
                    "correct": round(k_ok / n, 4),
                    "wrong_bit": round(sum(x in ("0", "1") and x != g for x, g in rep) / n, 4),
                    "abstain": round(sum(x == "X" for x, _ in rep) / n, 4),
                    "invalid": round(sum(x == "?" for x, _ in rep) / n, 4),
                    "gen_tokens": round(sum(r["cells"][key]["gen_tokens"] for r in rows) / n, 1)})
    return out


def table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ref", default="random")
    a = ap.parse_args(argv)
    rows = load(a.dir)
    if not rows:
        print("no rows in", a.dir)
        return
    if isinstance(rows[0]["cells"], dict) and "|" in next(iter(rows[0]["cells"])):
        s = protocol(rows)
        cols = ["state", "protocol", "n", "answers_bit", "lo", "hi", "correct", "wrong_bit", "abstain",
                "invalid", "gen_tokens"]
    elif isinstance(rows[0]["cells"], dict):
        s = leak(rows)
        cols = ["condition", "slot_band", "n", "acc", "lo", "hi", "says_X", "wrong_bit", "onformat",
                "gold_bit_pref", "pref_lo", "pref_hi"]
    else:
        s = team(rows, a.ref)
        cols = ["mode", "k", "policy", "n", "acc", "lo", "hi", "abstain", "wrong_action", "hit", "stale_only",
                "agent_acc", "onformat", "resident_tokens", "kv_mib", "comm_kib", "refresh_tok", "ms", "d_vs_" + a.ref]
    with open(os.path.join(a.dir, "summary.json"), "w") as fh:
        json.dump({"n_episodes": len(rows), "summary": s}, fh, indent=1)
    md = table(s, cols)
    with open(os.path.join(a.dir, "summary.md"), "w") as fh:
        fh.write(md + "\n")
    print(f"episodes: {len(rows)}")
    print(md)


if __name__ == "__main__":
    main()
