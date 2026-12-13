"""S6: text_exchange (written summaries, matched memory) vs hybrid and per-agent KVzip on the same LongBench questions
(round-robin, 2 agents; layout of experiments/reproduce.sh). Paired bootstrap, seed 0, 10,000."""
import json, random
import os
U = os.environ.get("KVTEAM_RESULTS", "results")   # directory with the run folders (see README)
DS = ("hotpotqa", "2wikimqa", "musique")
def rows(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        if "cells" in r: out[r["_id"]] = {(c["policy"], c["budget"]): c for c in r["cells"]}
    return out
def boot(v, n=10000):
    g = random.Random(0); m = sum(v) / len(v); bs = sorted(sum(v[g.randrange(len(v))] for _ in v) / len(v) for _ in range(n))
    return m, bs[250], bs[9749]
fmt = lambda r: f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"
mean = lambda v: sum(v) / len(v)
out = []
for m in ("Qwen3-8B", "Qwen3-14B"):
    out += [f"## {m}", "", "| budget | dataset | n | text F1 | KVzip F1 | hybrid F1 | hybrid − text [CI] | text − KVzip [CI] | summary bytes sent per agent | text memory / team context |", "|---|---|---|---|---|---|---|---|---|---|"]
    for b in (0.0625, 0.03125):
        pool_ht, pool_tk = [], []
        for d in DS + ("pooled",):
            if d == "pooled":
                ht, tk, T, K, H = pool_ht, pool_tk, None, None, None
                out.append(f"| {b*100:.3g}% | **pooled** | {len(ht)} | {mean(Tall):.3f} | {mean(Kall):.3f} | {mean(Hall):.3f} | **{fmt(boot(ht))}** | **{fmt(boot(tk))}** | | |")
                continue
            base = rows(f"{U}/longbench/{m}_roundrobin_{d}/rows.jsonl")
            txt = rows(f"{U}/text/{m}_roundrobin_{d}/rows.jsonl")
            ids = sorted(base.keys() & txt.keys())
            T = [txt[i][("text_exchange", b)]["f1"] for i in ids]; K = [base[i][("kvzip", b)]["f1"] for i in ids]; H = [base[i][("hybrid_kvzip", b)]["f1"] for i in ids]
            ht = [h - t for h, t in zip(H, T)]; tk = [t - k for t, k in zip(T, K)]
            if d == DS[0]: Tall, Kall, Hall = [], [], []
            Tall += T; Kall += K; Hall += H; pool_ht += ht; pool_tk += tk
            dig = mean([txt[i][("text_exchange", b)]["digest_bytes"] for i in ids]) / 2
            kf = mean([txt[i][("text_exchange", b)]["kept_tokens"] / txt[i][("text_exchange", b)]["team_ctx"] for i in ids])
            out.append(f"| {b*100:.3g}% | {d} | {len(ids)} | {mean(T):.3f} | {mean(K):.3f} | {mean(H):.3f} | {fmt(boot(ht))} | {fmt(boot(tk))} | {dig:.0f} | {kf:.4f} |")
    out.append("")
print("\n".join(out))
