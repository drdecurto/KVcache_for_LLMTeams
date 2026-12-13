"""Restyled result figures (s47) from stored rows only (no GPU, no new data).

Usage: python make_figs_v2.py <back_dir> <out_dir> [fig ...]
  back_dir holds s2/, s15/, s17/, s18/, s20/, s21/, s24b/ exactly as fetched (see LOG.md).
  Figures whose inputs are missing are skipped with a message; nothing is estimated.
Same data selection as make_figs.py and fig5_hdfs.py (s34-s45); only the presentation changes:
print-size fonts, one colour per method (style.C), model size by line style, direct labels, vector PDF.
"""
import json, os, sys, statistics as st, collections
import numpy as np
from style import plt, C, MK, LS, NAME, INK, MUTED, FULLW, title, grid, method_legend, save
from matplotlib.patches import Patch

B, OUT = sys.argv[1], sys.argv[2]
WANT = set(sys.argv[3:])


def have(*paths):
    miss = [p for p in paths if not os.path.exists(os.path.join(B, p))]
    if miss:
        print("skip: missing", ", ".join(miss))
    return not miss


def load(p):
    return json.load(open(os.path.join(B, p)))


def series(rows, method, x="kept_frac", y="acc"):
    pts = sorted((r[x], r[y]) for r in rows if r["method"] == method and r.get("k", 1) is not None)
    return [p[0] for p in pts], [p[1] for p in pts]


def end_label(ax, x, y, s, color, dy=0.0):
    ax.annotate(s, (x, y), xytext=(4, dy), textcoords="offset points", va="center", ha="left",
                fontsize=6.5, color=color)


# ---------------------------------------------------------------- Fig. synthetic (paper Fig. 3)
def fig_synthetic():
    worlds = [("joinparity 2×32", "s15/s15/b1_join32", "s18/s18/hyb_join32", "s20/s20/hyb14_join32"),
              ("overlap 3×16", "s15/s15/b1_overlap", "s18/s18/hyb_overlap", "s20/s20/hyb14_overlap"),
              ("joinparity 2×128", "s15/s15/b1_join128", "s18/s18/hyb_join128", "s20/s20/hyb14_join128")]
    if not have(*[p + "/summary.json" for w in worlds for p in w[1:]]):
        return
    fig, axes = plt.subplots(1, 3, figsize=(FULLW, 2.25), sharey=True)
    for ax, (t, b1, h8, h14) in zip(axes, worlds):
        b1r, h8r, h14r = load(b1 + "/summary.json"), load(h8 + "/summary.json"), load(h14 + "/summary.json")
        for rows, m, key, model in [(b1r, "snapkv", "snapkv", "8B"), (b1r, "kvzip", "kvzip", "8B"),
                                    (h14r, "kvzip", "kvzip", "14B"), (h8r, "coordtext", "coord", "8B"),
                                    (h8r, "hybrid_kvzip", "hybrid", "8B"), (h14r, "hybrid_kvzip", "hybrid", "14B")]:
            xs, ys = series(rows, m)
            ax.plot([100 * v for v in xs], ys, ls=LS[model], color=C[key], marker=MK[key],
                    markeredgecolor="white", markeredgewidth=0.5, zorder=3 if key == "hybrid" else 2)
        title(ax, t)
        ax.set_xlabel("kept fraction of team KV (%)")
        ax.set_ylim(-0.03, 1.05)
        grid(ax)
    axes[0].set_ylabel("team decision accuracy")
    method_legend(fig, ["hybrid", "coord", "kvzip", "snapkv"], y=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    save(fig, OUT, "fig1_synthetic")


# ---------------------------------------------------------------- Fig. cost (paper Fig. 4)
def fig_cost():
    src = {"Qwen3-8B": {"kvzip": "s15/s15/b1_{w}", "coordtext": "s18/s18/hyb_{w}", "hybrid_kvzip": "s18/s18/hyb_{w}"},
           "Qwen3-14B": {"kvzip": "s20/s20/hyb14_{w}", "coordtext": "s20/s20/hyb14_{w}", "hybrid_kvzip": "s20/s20/hyb14_{w}"}}
    wl = [("join32", "joinparity 2×32"), ("overlap", "overlap 3×16"), ("join128", "joinparity 2×128")]
    if not have(*[p.format(w=w) + "/summary.json" for s in src.values() for p in s.values() for w, _ in wl]):
        return
    fig, axes = plt.subplots(1, 2, figsize=(5.1, 2.2), sharey=True)
    order = (("hybrid_kvzip", "hybrid"), ("coordtext", "coord"), ("kvzip", "kvzip"))
    for ax, (model, s) in zip(axes, src.items()):
        x = np.arange(len(wl)); width = 0.26
        for j, (m, key) in enumerate(order):
            vals = []
            for w, _ in wl:
                rows = load(s[m].format(w=w) + "/summary.json")
                ms = [r["ms"] for r in rows if r["method"] == m and r["k"] is not None]
                vals.append(sum(ms) / len(ms) / 1000)
            bars = ax.bar(x + (j - 1) * (width + 0.02), vals, width, color=C[key], label=NAME[key],
                          edgecolor="white", linewidth=0.6)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=6.5, color=MUTED)
        ax.set_xticks(x); ax.set_xticklabels([l.replace(" ", "\n") for _, l in wl])
        title(ax, model); grid(ax)
    axes[0].set_ylabel("s per team decision\n(mean over budgets)")
    fig.legend(handles=[Patch(color=C[k], label=NAME[k]) for k in ("hybrid", "coord", "kvzip")], loc="lower center",
               bbox_to_anchor=(0.5, 0.88), ncol=3, frameon=False, borderaxespad=0, handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.0)
    save(fig, OUT, "fig2_cost")


# ---------------------------------------------------------------- Fig. LongBench (paper Fig. 5)
def fig_longbench():
    dsets = [("HotpotQA", "s17/s17/lbt_hotpotqa_n2", "s21/s21/lbt14_hotpotqa_n2"),
             ("2WikiMQA", "s17/s17/lbt_2wikimqa_n2", "s21/s21/lbt14_2wikimqa_n2"),
             ("MuSiQue", "s17/s17/lbt_musique_n2", "s21/s21/lbt14_musique_n2")]
    if not have(*[p + "/summary.json" for d in dsets for p in d[1:]]):
        return
    fig, axes = plt.subplots(1, 3, figsize=(FULLW, 2.3))
    for ax, (t, p8, p14) in zip(axes, dsets):
        r8, r14 = load(p8 + "/summary.json"), load(p14 + "/summary.json")
        for rows, pol, key, model in [(r8, "kvzip", "kvzip", "8B"), (r14, "kvzip", "kvzip", "14B"),
                                      (r8, "hybrid_kvzip", "hybrid", "8B"), (r14, "hybrid_kvzip", "hybrid", "14B")]:
            pts = sorted((r["budget"], r["f1"]) for r in rows if r["policy"] == pol and r["budget"] <= 0.0626)
            ax.plot([100 * p[0] for p in pts], [p[1] for p in pts], ls=LS[model], color=C[key], marker=MK[key],
                    markeredgecolor="white", markeredgewidth=0.5)
        # references, drawn up to x = 7 and labelled directly to the right
        fulls = [(next(r["f1"] for r in rows if r["policy"] == "team_full"), model) for rows, model in ((r8, "8B"), (r14, "14B"))]
        for full, model in fulls:
            ax.hlines(full, 2.6, 7.0, color=C["full"], ls=LS[model], lw=0.8)
        if abs(fulls[0][0] - fulls[1][0]) < 0.03:
            end_label(ax, 7.0, sum(f for f, _ in fulls) / 2, "full, 8B/14B", C["full"])
        else:
            for full, model in fulls:
                end_label(ax, 7.0, full, f"full, {model}", C["full"])
        cb = next((r["f1"] for r in r14 if r["policy"] == "closed_book"), None)
        if cb is not None:
            ax.hlines(cb, 2.6, 7.0, color=C["ref"], ls=":", lw=0.9)
            end_label(ax, 7.0, cb, "closed book", C["ref"])
        ax.set_xticks([3.125, 6.25]); ax.set_xticklabels(["3.1", "6.25"]); ax.set_xlim(2.6, 9.4)
        title(ax, t); ax.set_xlabel("team KV budget (%)"); grid(ax)
    axes[0].set_ylabel("F1")
    method_legend(fig, ["hybrid", "kvzip"], y=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    save(fig, OUT, "fig3_longbench_team")


# ---------------------------------------------------------------- Fig. context damage (paper Fig. 6)
def fig_context():
    paths = [f"s2/holes_b{nb}/rows.shard0.jsonl" for nb in (32, 64, 128)]
    if not have(*paths):
        return
    bins = [(0, 1000, "<1k"), (1000, 2000, "1–2k"), (2000, 4000, "2–4k"), (4000, 6000, "4–6k"), (6000, 1e9, ">6k")]
    agg = {b[2]: {"m": [], "f": [], "c": []} for b in bins}
    for p in paths:
        nb = int(p.split("holes_b")[1].split("/")[0])
        for line in open(os.path.join(B, p)):
            r = json.loads(line); g = r["gold"]
            if g not in (0, 1):
                continue
            left = r["slot"] * r["ctx_tokens"] / r["n_blocks"]
            ev, cl = r["cells"]["only_rec"], r["cells"]["only_rec_clean"]
            for lo, hi, name in bins:
                if lo <= left < hi:
                    agg[name]["m"].append(ev["lp"][g] - ev["lp"][2]); agg[name]["f"].append(not ev["correct"])
                    agg[name]["c"].append(cl["lp"][g] - cl["lp"][2])
    names = [b[2] for b in bins]

    def mci(v):
        m = st.mean(v); h = 1.96 * st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else 0
        return m, h
    ev_m, ev_h = zip(*[mci(agg[n]["m"]) for n in names]); cl_m, cl_h = zip(*[mci(agg[n]["c"]) for n in names])
    fail = [100 * sum(agg[n]["f"]) / len(agg[n]["f"]) for n in names]; ns = [len(agg[n]["m"]) for n in names]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    xb = np.arange(len(names))
    ax.errorbar(xb, cl_m, yerr=cl_h, fmt="-o", color=C["hybrid"], capsize=1.5, elinewidth=0.7)
    ax.errorbar(xb, ev_m, yerr=ev_h, fmt="-s", color=C["kvzip"], capsize=1.5, elinewidth=0.7)
    end_label(ax, xb[-1], cl_m[-1], "re-encoded\nalone", C["hybrid"], dy=0)
    end_label(ax, xb[-1], ev_m[-1], "kept in place,\nleft evicted", C["kvzip"], dy=0)
    for xi, f, n in zip(xb, fail, ns):
        ax.text(xi, 2.0, f"{f:.0f}%\nn={n}", ha="center", va="bottom", fontsize=6, color=MUTED, linespacing=1.1)
    ax.text(0, 12.0, "wrong answers", fontsize=6, color=MUTED, ha="center", style="italic")
    ax.set_xticks(xb); ax.set_xticklabels(names); ax.set_xlim(-0.5, len(names) + 0.6)
    ax.set_xlabel("evicted context left of the block (tokens)")
    ax.set_ylabel("log-odds vs \"no record\" (nats)"); ax.set_ylim(0, 52); grid(ax)
    title(ax, "Qwen3-8B")
    fig.tight_layout()
    save(fig, OUT, "fig4_context_damage")


# ---------------------------------------------------------------- Fig. HDFS (paper Fig. 7)
def fig_hdfs():
    base = os.path.join(B, "s24b") if os.path.isdir(os.path.join(B, "s24b")) else B
    if not all(os.path.exists(f"{base}/hdfs_w{W}/rows.jsonl") for W in (150, 500)):
        print("skip: missing s24b rows"); return
    col = {"full": C["full"], "oracle_text": C["block"], "kvzip": C["kvzip"], "hybrid_rare": C["hybrid"], "snapkv": C["snapkv"]}
    name = {"full": "full", "oracle_text": "block\nonly", "kvzip": "KVzip", "hybrid_rare": "hybrid", "snapkv": "SnapKV"}
    cells = {150: {"full": None, "oracle_text": 2, "kvzip": 2, "hybrid_rare": 2, "snapkv": 2},
             500: {"full": None, "oracle_text": 4, "kvzip": 4, "hybrid_rare": 4, "snapkv": 4}}
    fig, axes = plt.subplots(1, 2, figsize=(FULLW, 2.35), sharey=True)
    for ax, W in zip(axes, (150, 500)):
        rows = [json.loads(l) for l in open(f"{base}/hdfs_w{W}/rows.jsonl")]
        stats = collections.defaultdict(collections.Counter)
        for r in rows:
            g = r["action_gold"]
            for c in r["cells"]:
                if cells[W].get(c["method"], -1) == c["k"]:
                    s = stats[(c["method"], g)]; s["n"] += 1; s["ok"] += c["correct"]; s["ab"] += c["abstain"]
        x = 0
        for m in cells[W]:
            x0 = x
            for g in (0, 1):
                s = stats[(m, g)]; ok, ab = s["ok"] / s["n"], s["ab"] / s["n"]; wr = 1 - ok - ab
                ax.bar(x, ok, color=col[m], width=.8)
                ax.bar(x, ab, bottom=ok, color=col[m], alpha=.28, width=.8, linewidth=0)
                ax.bar(x, wr, bottom=ok + ab, color="white", edgecolor=col[m], hatch="////", linewidth=.5, width=.8)
                ax.text(x, -.035, "N" if g == 0 else "A", ha="center", va="top", fontsize=6.5, color=MUTED)
                x += 1
            ax.text((x0 + x - 1) / 2, -.12, name[m], ha="center", va="top", fontsize=7, color=INK, linespacing=1.0)
            x += .6
        ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
        kept = "14%" if W == 150 else "11%"
        title(ax, f"{W}-line window, compressed at {kept}")
        ax.set_ylim(0, 1); grid(ax)
    axes[0].set_ylabel("fraction of episodes")
    fig.legend(handles=[Patch(color="#808080", label="correct"), Patch(color="#808080", alpha=.28, label="abstain"),
                        Patch(facecolor="white", edgecolor="#808080", hatch="////", label="wrong action")],
               loc="lower center", bbox_to_anchor=(.5, .9), ncol=3, frameon=False, borderaxespad=0)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    save(fig, OUT, "fig5_hdfs")


for nm, fn in [("synthetic", fig_synthetic), ("cost", fig_cost), ("longbench", fig_longbench),
               ("context", fig_context), ("hdfs", fig_hdfs)]:
    if not WANT or nm in WANT:
        fn()
print("done")
