"""S5: map LongBench multi-hop questions to their source dev sets and record which LongBench passages carry the
supporting evidence. Usage: python build_support.py <src_dir> <out_dir>
src_dir: hotpot_dev_distractor.parquet, 2wiki_dev.json, musique_ans_v1.0_dev.jsonl, longbench/{hotpotqa,2wikimqa,musique}.jsonl
Writes support_<dataset>.jsonl and match_report.md. Eligibility after the bench's 30k-token cut is decided by the benchmark itself."""
import json, re, sys, os, collections
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
norm = lambda q: re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()
normt = lambda t: re.sub(r"\s+", " ", t).strip().lower()


def lb_passages(ctx):
    parts = [p for p in re.split(r"(?=Passage \d+:\n)", ctx) if p.strip()]
    out = []
    for p in parts:
        lines = p.split("\n")
        out.append((normt(lines[1]) if len(lines) > 1 else "", normt(" ".join(lines[2:]))))
    return out


def sources():
    h = pd.read_parquet(f"{SRC}/hotpot_dev_distractor.parquet")
    hot = {}
    for _, r in h.iterrows():
        ctx = dict(zip(r["context"]["title"], [" ".join(s) for s in r["context"]["sentences"]]))
        titles = list(dict.fromkeys(r["supporting_facts"]["title"]))
        hot[norm(r["question"])] = [(normt(t), normt(ctx.get(t, ""))) for t in titles]
    wiki = {}
    for r in json.load(open(f"{SRC}/2wiki_dev.json")):
        ctx = {t: " ".join(s) for t, s in r["context"]}
        titles = list(dict.fromkeys(t for t, _ in r["supporting_facts"]))
        wiki[norm(r["question"])] = [(normt(t), normt(ctx.get(t, ""))) for t in titles]
    mus = {}
    for l in open(f"{SRC}/musique_ans_v1.0_dev.jsonl"):
        r = json.loads(l)
        mus[norm(r["question"])] = [(normt(p["title"]), normt(p["paragraph_text"])) for p in r["paragraphs"] if p["is_supporting"]]
    return {"hotpotqa": hot, "2wikimqa": wiki, "musique": mus}


def locate(passages, sup):
    """index of the LongBench passage for one supporting (title, text); text decides between equal titles."""
    cands = [i for i, (t, _) in enumerate(passages) if t == sup[0]]
    if len(cands) > 1 and sup[1]:
        key = sup[1][:80]
        exact = [i for i in cands if key and key in passages[i][1]]
        cands = exact or cands
    if not cands and sup[1]:                      # title differs: fall back to the text
        key = sup[1][:80]
        cands = [i for i, (_, b) in enumerate(passages) if key and key in b]
    return cands[0] if len(cands) >= 1 else None, len(cands)


src = sources()
rep = ["# S5 support match report", "", "| dataset | LongBench rows | question matched | all support found | >= 2 support passages | ambiguous title picks |", "|---|---|---|---|---|---|"]
for ds in ("hotpotqa", "2wikimqa", "musique"):
    rows = [json.loads(l) for l in open(f"{SRC}/longbench/{ds}.jsonl")]
    nm = nall = nelig = namb = 0
    with open(f"{OUT}/support_{ds}.jsonl", "w") as fh:
        for k, r in enumerate(rows):
            sup = src[ds].get(norm(r["input"]))
            rec = {"_id": r["_id"], "row": k, "input": r["input"], "matched": sup is not None}
            if sup is not None:
                nm += 1
                ps = lb_passages(r["context"])
                idx, amb = [], 0
                for s in sup:
                    i, c = locate(ps, s)
                    idx.append(i); amb += c > 1
                found = all(i is not None for i in idx)
                idx = sorted(set(i for i in idx if i is not None))
                rec.update({"support_idx": idx, "support_titles": [s[0] for s in sup], "all_found": found,
                            "n_passages": len(ps), "eligible_pre_cut": found and len(idx) >= 2})
                nall += found; nelig += rec["eligible_pre_cut"]; namb += amb > 0
            fh.write(json.dumps(rec) + "\n")
    rep.append(f"| {ds} | {len(rows)} | {nm} | {nall} | {nelig} | {namb} |")
open(f"{OUT}/match_report.md", "w").write("\n".join(rep) + "\n")
print("\n".join(rep))
