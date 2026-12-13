"""S5 pre-registered analysis (S5_DESIGN.md). Usage: python analyze_s5.py <dir with main_<model>_<partition>_<dataset>/rows.jsonl> <model>
Paired by question (_id): Δ = F1(hybrid) − F1(KVzip) per budget. H1: mean(Δ_split − Δ_together) > 0, paired bootstrap
(10,000 resamples, seed 0) pooled over datasets; holds if the 95 % CI excludes 0 at 3.1 % and the point estimate is
positive at 6.25 %. H2: F1_KVzip(split) < F1_KVzip(together). H3: |F1_hybrid(split) − F1_hybrid(together)| < .05 or smaller
than the H2 drop. Control: full-cache team split vs together."""
import json, random, sys, collections
B, M = sys.argv[1], sys.argv[2]
DS = ("hotpotqa", "2wikimqa", "musique"); BUD = (0.0625, 0.03125)
def load(p, d):
    out = {}
    for l in open(f"{B}/main_{M}_{p}_{d}/rows.jsonl"):
        r = json.loads(l)
        if "cells" in r:
            out[r["_id"]] = {(c["policy"], c["budget"]): c["f1"] for c in r["cells"]}
    return out
pairs = []   # (dataset, split cells, together cells)
for d in DS:
    s, t = load("split", d), load("together", d)
    for k in s.keys() & t.keys():
        pairs.append((d, s[k], t[k]))
rng = random.Random(0)
def boot(vals, n=10000):
    m = sum(vals) / len(vals); bs = []
    for _ in range(n):
        bs.append(sum(vals[rng.randrange(len(vals))] for _ in vals) / len(vals))
    bs.sort(); return m, bs[int(.025 * n)], bs[int(.975 * n) - 1]
mean = lambda v: sum(v) / len(v)
f = lambda c, pol, b: c[(pol, b)]
out = [f"## {M} (n = {len(pairs)} paired questions; " + ", ".join(f"{d} {sum(1 for p in pairs if p[0]==d)}" for d in DS) + ")", ""]
out += ["| budget | KVzip F1 split / together | hybrid F1 split / together | Δ split | Δ together | **H1** Δ_split − Δ_together [95 % CI] | **H2** KVzip split − together [CI] | **H3** hybrid split − together [CI] |", "|---|---|---|---|---|---|---|---|"]
res = {}
for b in BUD:
    ks = [f(s, "kvzip", b) for _, s, t in pairs]; kt = [f(t, "kvzip", b) for _, s, t in pairs]
    hs = [f(s, "hybrid_kvzip", b) for _, s, t in pairs]; ht = [f(t, "hybrid_kvzip", b) for _, s, t in pairs]
    dd = [(h1 - k1) - (h2 - k2) for h1, k1, h2, k2 in zip(hs, ks, ht, kt)]
    h1 = boot(dd); h2 = boot([a - c for a, c in zip(ks, kt)]); h3 = boot([a - c for a, c in zip(hs, ht)])
    res[b] = (h1, h2, h3)
    out.append(f"| {b*100:.3g} % | {mean(ks):.3f} / {mean(kt):.3f} | {mean(hs):.3f} / {mean(ht):.3f} | {mean(hs)-mean(ks):+.3f} | {mean(ht)-mean(kt):+.3f} | "
               f"**{h1[0]:+.3f}** [{h1[1]:+.3f}, {h1[2]:+.3f}] | {h2[0]:+.3f} [{h2[1]:+.3f}, {h2[2]:+.3f}] | {h3[0]:+.3f} [{h3[1]:+.3f}, {h3[2]:+.3f}] |")
fs = [f(s, "team_full", 1.0) for _, s, t in pairs]; ft = [f(t, "team_full", 1.0) for _, s, t in pairs]
ctl = boot([a - c for a, c in zip(fs, ft)])
out += ["", f"Control, full caches: F1 split {mean(fs):.3f}, together {mean(ft):.3f}, difference {ctl[0]:+.3f} [{ctl[1]:+.3f}, {ctl[2]:+.3f}].", ""]
h1ok = res[0.03125][0][1] > 0 and res[0.0625][0][0] > 0
out.append(f"**H1 {'holds' if h1ok else 'does not hold'}** for {M} by the pre-registered rule (CI excludes 0 at 3.1 %: {res[0.03125][0][1] > 0}; positive at 6.25 %: {res[0.0625][0][0] > 0}).")
for b in BUD:
    h2 = res[b][1]; h3 = res[b][2]
    out.append(f"- {b*100:.3g} %: H2 (KVzip loses under split) {'holds' if h2[2] < 0 else 'not supported'}; H3 (hybrid robust) {'holds' if abs(h3[0]) < .05 or abs(h3[0]) < abs(h2[0]) else 'not supported'} (|{h3[0]:+.3f}| vs H2 {h2[0]:+.3f}).")
out += ["", "Per dataset (descriptive): Δ_split − Δ_together", "", "| dataset | n | 6.25 % | 3.1 % |", "|---|---|---|---|"]
for d in DS:
    P = [p for p in pairs if p[0] == d]
    row = [f"{mean([(f(s,'hybrid_kvzip',b)-f(s,'kvzip',b))-(f(t,'hybrid_kvzip',b)-f(t,'kvzip',b)) for _, s, t in P]):+.3f}" for b in BUD]
    out.append(f"| {d} | {len(P)} | {row[0]} | {row[1]} |")
print("\n".join(out))
