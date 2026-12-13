"""Offline study of question-agnostic passage selectors for the B2b hybrid (no GPU).

Proxy for "supporting passage": the passage contains a gold answer string (normalised). For each selector and team
budget f we take the hybrid's selection target (max(4*f*team_tokens, two top-ranked passages)) and report
  recall  = fraction of answer-containing passages selected,
  miss    = fraction of samples (with >= 1 answer-containing passage) where none is selected.
Selectors (all question-agnostic except `question_ref`, which is a reference only):
  bridge        current: IDF overlap of a passage's words with other agents' TITLES (and vice versa), max over passages
  body          IDF overlap of all words with other agents' passages (max), no titles
  inbound       number of other-agent passages that mention this passage's title (IDF-weighted title-word coverage >= .6)
                + the same for outbound mentions; rewards "bridge entities" named elsewhere
  entity        sum over capitalised tokens shared with other agents' passages of IDF (proper-noun co-occurrence)
  mix           rank-average of inbound and entity
  random        uniform (mean over 20 draws)
  question_ref  IDF overlap with the question (query-aware reference, not deployable before the question)
"""
import json, math, random, re, sys
from collections import Counter
sys.path.insert(0, sys.argv[1])
from kvteam.bench_longbench import split_passages, words, normalize_answer
from kvteam.bench_longbench_team import title_words, bridge_scores

def ntok(p): return max(1, int(len(p.split()) * 1.35))

def caps(p):
    body = p.split("\n", 2)[-1]
    return {w for w in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", body) if w.lower() not in {"the","this","that","his","her","they","there","when","after","before","during","with"}}

def idf_fn(sets):
    n = len(sets); df = Counter(w for s in sets for w in s)
    return lambda w: math.log((n + 1) / (df[w] + 0.5))

def scores_all(ps, owner, question):
    n = len(ps); W = [set(words(p)) for p in ps]; T = [title_words(p) for p in ps]; C = [caps(p) for p in ps]
    idf = idf_fn(W); idfc = idf_fn(C)
    out = {"bridge": bridge_scores(ps, owner)}
    out["body"] = [max([sum(idf(w) for w in W[i] & W[j]) for j in range(n) if owner[j] != owner[i]] or [0]) for i in range(n)]
    def covered(tw, ws):
        if not tw: return 0.0
        tot = sum(idf(w) for w in tw); return sum(idf(w) for w in tw & ws) / tot if tot else 0.0
    out["inbound"] = [sum(covered(T[i], W[j]) >= .6 for j in range(n) if owner[j] != owner[i]) +
                      sum(covered(T[j], W[i]) >= .6 for j in range(n) if owner[j] != owner[i]) + 1e-3 * out["bridge"][i] for i in range(n)]
    out["entity"] = [sum(idfc(w) for w in C[i] if any(w in C[j] for j in range(n) if owner[j] != owner[i])) for i in range(n)]
    def rk(v):
        order = sorted(range(n), key=lambda i: -v[i]); r = [0] * n
        for k, i in enumerate(order): r[i] = k
        return r
    ri, re_ = rk(out["inbound"]), rk(out["entity"])
    out["mix"] = [-(ri[i] + re_[i]) for i in range(n)]
    qw = set(words(question))
    out["question_ref"] = [sum(idf(w) for w in W[i] & qw) for i in range(n)]
    return out

def select(sc, lens, f):
    target = f * sum(lens)
    order = sorted(range(len(sc)), key=lambda i: -sc[i])
    target = max(4 * target, sum(lens[i] for i in order[:2]))
    keep, used = set(), 0
    for i in order:
        if used >= target: break
        keep.add(i); used += lens[i]
    return keep

def main():
    code, data_dir, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    for ds in ("hotpotqa", "2wikimqa", "musique"):
        rows = [json.loads(l) for l in open(f"{data_dir}/{ds}.jsonl")][:n]
        stats = {}
        nsup = 0
        for r in rows:
            ps = split_passages(r["context"]); owner = [k % 2 for k in range(len(ps))]
            golds = [normalize_answer(a) for a in r["answers"] if normalize_answer(a)]
            sup = {i for i, p in enumerate(ps) if any(g and g in normalize_answer(p) for g in golds)}
            if not sup: continue
            nsup += 1
            lens = [ntok(p) for p in ps]
            sc = scores_all(ps, owner, r["input"])
            rng = random.Random(0)
            for f in (0.0625, 0.03125):
                for name, s in list(sc.items()) + [("random", None)]:
                    if s is None:
                        rec = miss = 0.0
                        for _ in range(20):
                            k = select([rng.random() for _ in ps], lens, f)
                            rec += len(k & sup) / len(sup) / 20; miss += (not (k & sup)) / 20
                    else:
                        k = select(s, lens, f); rec = len(k & sup) / len(sup); miss = float(not (k & sup))
                    a = stats.setdefault((name, f), [0.0, 0.0]); a[0] += rec; a[1] += miss
        print(f"== {ds}: {nsup}/{len(rows)} samples with an answer-containing passage")
        print("  selector       f=6.25%: recall / miss     f=3.1%: recall / miss")
        for name in ("bridge", "body", "inbound", "entity", "mix", "random", "question_ref"):
            a, b = stats[(name, 0.0625)], stats[(name, 0.03125)]
            print(f"  {name:13s}  {a[0]/nsup:.2f} / {a[1]/nsup:.2f}          {b[0]/nsup:.2f} / {b[1]/nsup:.2f}")

main()
