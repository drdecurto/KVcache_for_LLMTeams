"""Per-agent state: one isolated KV cache per agent, block-addressable."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

from . import cache as C
from .engine import Encoded, Engine
from .tasks import OPTIONS, AgentView


@dataclass
class AgentState:
    view: AgentView
    enc: Encoded
    prefix_span: tuple
    block_spans: List[tuple]
    suffix_ids: List[int]
    segments: List[List[int]]
    attn_query: Optional[List[float]] = None
    tail: str = ""

    def features(self, bg=None) -> Dict:
        """What a retention policy may look at (no ground truth except `relevant`,
        which only the oracle reads)."""
        e = self.enc
        f: Dict = {"block_len": [b - a for a, b in self.block_spans], "relevant": self.view.relevant}
        if e.attn_recv is not None:
            f["attn_recv"] = [float(e.attn_recv[a:b].mean()) for a, b in self.block_spans]
            # same, per opportunity: position j can only be attended by the T - j positions from j on
            opp = torch.arange(e.n_tokens, 0, -1, dtype=torch.float32)
            f["attn_recv_norm"] = [float((e.attn_recv / opp)[a:b].mean()) for a, b in self.block_spans]
        if e.hidden is not None:
            f["hid"] = torch.stack([e.hidden[a:b].mean(dim=0) for a, b in self.block_spans])
        if self.attn_query is not None:
            f["attn_query"] = self.attn_query
        toks = [set(e.ids[a:b]) for a, b in self.block_spans]
        rare = []
        for i, t in enumerate(toks):
            others = set().union(*[u for j, u in enumerate(toks) if j != i]) if len(toks) > 1 else set()
            rare.append(t - others)
        f["rare"] = rare
        # token trigrams that occur in exactly one block of this agent (identifier-like strings)
        grams = [set(zip(e.ids[a:b], e.ids[a + 1:b], e.ids[a + 2:b])) for a, b in self.block_spans]
        uniq = []
        for i, g in enumerate(grams):
            others = set().union(*[u for j, u in enumerate(grams) if j != i]) if len(grams) > 1 else set()
            uniq.append(g - others)
        f["ngram"] = uniq
        if bg is not None:   # all trigrams of the block, weighted by rarity in a background corpus
            f["gram_w"] = [{g: bg.idf(g) for g in gs} for gs in grams]
        return f


def prepare_agent(engine: Engine, view: AgentView, want_attn: bool = True,
                  want_hidden: bool = True, query_attn: bool = True,
                  hidden_layers: Optional[Sequence[int]] = None) -> AgentState:
    head, tail = engine.chat_frame(view.system)
    segments = [engine.ids(head + view.intro)] + [engine.ids(b) for b in view.blocks]
    enc = engine.encode(segments, want_attn=want_attn, want_hidden=want_hidden,
                        hidden_layers=hidden_layers)
    st = AgentState(view=view, enc=enc, prefix_span=enc.spans[0], block_spans=enc.spans[1:],
                    suffix_ids=engine.ids(view.query + tail), segments=segments, tail=tail)
    if query_attn:
        _, _, _, attn_ctx = engine.step(enc.layers, None, enc.n_tokens, st.suffix_ids, want_attn=True)
        st.attn_query = [float(attn_ctx[a:b].sum()) for a, b in st.block_spans]
    return st


def answer(engine: Engine, st: AgentState, kept_blocks: Sequence[int], mode: str = "evict") -> Dict:
    """Ask the agent its query with only ``kept_blocks`` resident.

    mode="evict"     : KV surgery on the full-context state (no recomputation).
    mode="recompute" : re-encode the prefix + kept blocks' text from scratch
                       (clean state; what a text-level drop would give).
    """
    opt_ids = engine.option_ids(OPTIONS)
    kept_blocks = sorted(kept_blocks)
    t0 = time.perf_counter()
    if mode == "evict":
        spans = [st.prefix_span] + [st.block_spans[i] for i in kept_blocks]
        keep_idx = C.spans_to_index(spans, device=engine.device)
        logits, _, _, _ = engine.step(st.enc.layers, keep_idx, st.enc.n_tokens, st.suffix_ids)
        resident = int(keep_idx.numel())
    elif mode == "recompute":
        segs = [st.segments[0]] + [st.segments[1 + i] for i in kept_blocks]
        enc = engine.encode(segs)
        logits, _, _, _ = engine.step(enc.layers, None, enc.n_tokens, st.suffix_ids)
        resident = enc.n_tokens
    else:
        raise ValueError(mode)
    if engine.device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return _report(logits, opt_ids, st.view.gold, resident, dt)


def _report(logits, opt_ids, gold, resident, dt) -> Dict:
    best, margin, onformat, lps = Engine.choose(logits[-1], opt_ids)
    rep = OPTIONS[best]
    return {"report": rep, "margin": round(margin, 4), "onformat": bool(onformat), "lp": lps,
            "resident_tokens": resident, "seconds": round(dt, 5),
            "correct": rep == ("X" if gold is None else str(gold))}


def answer_state(engine: Engine, st: AgentState, layers, orig_len: int) -> Dict:
    """Ask the agent's query on an arbitrary prepared KV state (all of ``layers`` resident;
    new tokens start at position ``orig_len``)."""
    t0 = time.perf_counter()
    logits, _, _, _ = engine.step(layers, None, orig_len, st.suffix_ids)
    return _report(logits, engine.option_ids(OPTIONS), st.view.gold, C.seq_len(layers),
                   time.perf_counter() - t0)


def answer_partial(engine: Engine, st: AgentState, kept_blocks: Sequence[int], refresh_blocks: Sequence[int]) -> Dict:
    """Evict, keep the cached KV of the kept blocks NOT in ``refresh_blocks``, and re-encode the blocks in
    ``refresh_blocks`` (text, original positions) on top of that state.  Blocks must be refreshed in log
    order after all surviving ones (callers pass the deep blocks; shallow ones precede them)."""
    kept = sorted(kept_blocks)
    refresh = sorted(set(refresh_blocks) & set(kept))
    stay = [i for i in kept if i not in refresh]
    t0 = time.perf_counter()
    layers = C.select(st.enc.layers, kept_index(st, stay, engine.device))
    new_ids: List[int] = []
    if refresh:
        pos: List[int] = []
        for i in refresh:
            s, e = st.block_spans[i]
            new_ids += st.segments[1 + i]
            pos += list(range(s, e))
        layers = engine.extend(layers, new_ids, pos)
    logits, _, _, _ = engine.step(layers, None, st.enc.n_tokens, st.suffix_ids)
    if engine.device.type == "cuda":
        torch.cuda.synchronize()
    r = _report(logits, engine.option_ids(OPTIONS), st.view.gold, C.seq_len(layers), time.perf_counter() - t0)
    r["refresh_tokens"] = len(new_ids)
    return r


@dataclass
class CentralState:
    """One cache holding every agent's blocks (section headers inside the first block of each section)."""
    enc: Encoded
    prefix_span: tuple
    block_spans: List[tuple]          # over the concatenation
    segments: List[List[int]]
    offset: List[int]                 # offset[a] + i = concatenated index of agent a's block i
    queries: List[List[int]]          # per-agent sub-question token ids (with chat tail)
    golds: List
    gen_query: Optional[List[int]] = None     # one generative question listing every agent's record
    names: Optional[List[str]] = None


def prepare_central(engine: Engine, views: Sequence[AgentView]) -> CentralState:
    from .tasks import INTRO_CENTRAL, QUERY_CENTRAL, QUERY_CENTRAL_GEN, SYSTEM_CENTRAL
    head, tail = engine.chat_frame(SYSTEM_CENTRAL + _extra_hints(views))
    segments = [engine.ids(head + INTRO_CENTRAL)]
    offset, n = [], 0
    for v in views:
        offset.append(n)
        for i, b in enumerate(v.blocks):
            text = (f"=== Log of agent {v.name} ===\n" if i == 0 else "") + f"({v.name}) " + b
            segments.append(engine.ids(text))
            n += 1
    enc = engine.encode(segments)
    qs = [engine.ids(QUERY_CENTRAL.format(attr=v.attr, name=v.name, uid=v.query.split("for unit ")[1].split("?")[0]) + tail)
          for v in views]
    uid = views[0].query.split("for unit ")[1].split("?")[0]
    return CentralState(enc=enc, prefix_span=enc.spans[0], block_spans=enc.spans[1:], segments=segments,
                        offset=offset, queries=qs, golds=[v.gold for v in views],
                        gen_query=engine.ids(QUERY_CENTRAL_GEN.format(uid=uid) + tail), names=[v.name for v in views])


def _extra_hints(views) -> str:
    """Carry the task hints (alias / revision rules) that the agents' system prompts had."""
    from .tasks import ALIAS_HINT, REVISION_HINT
    out = ""
    for h in (ALIAS_HINT, REVISION_HINT):
        if any(h in v.system for v in views):
            out += h
    return out


def answer_central(engine: Engine, cst: CentralState, kept: Sequence[Sequence[int]], mode: str) -> List[Dict]:
    """Ask every agent's question from the single pruned cache. mode: evict | recompute | gen_evict | gen_recompute
    (gen_*: ONE generative question listing every agent's record, parsed into per-agent reports)."""
    import re
    opt_ids = engine.option_ids(OPTIONS)
    idx = sorted(cst.offset[a] + i for a, ks in enumerate(kept) for i in ks)
    t0 = time.perf_counter()
    gen = mode.startswith("gen_")
    mode = mode[4:] if gen else mode
    if mode == "evict":
        keep_idx = C.spans_to_index([cst.prefix_span] + [cst.block_spans[j] for j in idx], device=engine.device)
        layers, orig_len, resident = C.select(cst.enc.layers, keep_idx), cst.enc.n_tokens, int(keep_idx.numel())
    elif mode == "recompute":
        enc = engine.encode([cst.segments[0]] + [cst.segments[1 + j] for j in idx])
        layers, orig_len, resident = enc.layers, enc.n_tokens, enc.n_tokens
    else:
        raise ValueError(mode)
    out = []
    if gen:
        ids = engine.generate(layers, None, orig_len, cst.gen_query, max_new_tokens=8 * len(cst.names) + 8)
        text = engine.tok.decode(ids)
        found: Dict[str, str] = {}
        for nm, fl in re.findall(r"\b([A-Z]{4,7})\b\s*[:\-]\s*([01])", text):
            found.setdefault(nm, fl)        # first mention per agent
        for a, nm in enumerate(cst.names):
            rep = found.get(nm, "X")
            gold = cst.golds[a]
            out.append({"report": rep, "margin": 0.0, "onformat": bool(found) or "NONE" in text, "lp": [],
                        "resident_tokens": resident, "seconds": 0.0, "gen_tokens": len(ids), "gen_text": text[:200],
                        "correct": rep == ("X" if gold is None else str(gold))})
    for a, q in enumerate(cst.queries):
        if gen:
            break
        logits, _, _, _ = engine.step(layers, None, orig_len, q)
        if engine.device.type == "cuda":
            torch.cuda.synchronize()
        r = _report(logits, opt_ids, cst.golds[a], resident, time.perf_counter() - t0)
        out.append(r)
    for r in out:   # resident bytes belong to the one cache: report them once, not per agent
        r["resident_tokens"] = resident if r is out[0] else 0
        r["seconds"] = round((time.perf_counter() - t0) / len(out), 5)
    return out


def kept_index(st: AgentState, kept_blocks: Sequence[int], device=None) -> torch.Tensor:
    spans = [st.prefix_span] + [st.block_spans[i] for i in sorted(kept_blocks)]
    return C.spans_to_index(spans, device=device)


def answer_compacted(engine: Engine, st: AgentState, kept_blocks: Sequence[int]) -> Dict:
    """Evict, then close the position holes by re-rotating the surviving keys (no recomputation)."""
    idx = kept_index(st, kept_blocks, engine.device)
    sel = C.select(st.enc.layers, idx)
    n = int(idx.numel())
    rer = engine.rerotate(sel, idx, torch.arange(n, device=engine.device))
    return answer_state(engine, st, rer, n)


def answer_recompute_holes(engine: Engine, st: AgentState, kept_blocks: Sequence[int]) -> Dict:
    """Re-encode the kept text from scratch (clean context) but AT ITS ORIGINAL POSITIONS."""
    kept_blocks = sorted(kept_blocks)
    idx = kept_index(st, kept_blocks).tolist()
    segs = [st.segments[0]] + [st.segments[1 + i] for i in kept_blocks]
    enc = engine.encode(segs, positions=idx)
    return answer_state(engine, st, enc.layers, st.enc.n_tokens)


# ------------------------------------------------------------------ semantic coordination signals
def background_stats(engine: Engine, views_by_episode: Sequence[Sequence[AgentView]],
                     hidden_layers: Sequence[int]) -> Dict:
    """Per (agent index, layer): mean block embedding per slot; per layer: mean token vector.
    Estimated on background episodes only (never the evaluated ones)."""
    slot_sum: Dict = {}
    tok_sum: Dict = {}
    tok_n: Dict = {}
    n = 0
    for views in views_by_episode:
        for a, v in enumerate(views):
            st = prepare_agent(engine, v, want_attn=False, want_hidden=False, query_attn=False,
                               hidden_layers=hidden_layers)
            for L, H in st.enc.hid_layers.items():
                m = torch.stack([H[s:e].mean(dim=0) for s, e in st.block_spans])
                slot_sum[(a, L)] = slot_sum.get((a, L), 0) + m
                lo, hi = st.block_spans[0][0], st.block_spans[-1][1]
                tok_sum[L] = tok_sum.get(L, 0) + H[lo:hi].sum(dim=0)
                tok_n[L] = tok_n.get(L, 0) + (hi - lo)
        n += 1
    return {"slot_mean": {k: v / n for k, v in slot_sum.items()},
            "tok_mean": {L: tok_sum[L] / tok_n[L] for L in tok_sum}, "n": n}


def semantic_scores(states: Sequence[AgentState], bg: Dict) -> Dict[str, List[List[float]]]:
    """Cross-agent block scores from hidden states (no ground truth, no query):
      coord_hid@L  cosine of position-debiased mean block embeddings
      coord_li@L   late interaction: mean over a block's tokens of the best-matching token
                   in the other agent's block
      coord_liw@L  same, tokens weighted by how unlike the rest of the agent's own log they are
    Score of block (a, i) = sum over other agents of the max over their blocks."""
    out: Dict[str, List[List[float]]] = {}
    nA = len(states)
    for L in states[0].enc.hid_layers:
        # --- mean pooled, debiased per slot
        M = []
        for a, st in enumerate(states):
            H = st.enc.hid_layers[L]
            m = torch.stack([H[s:e].mean(dim=0) for s, e in st.block_spans])
            sm = bg["slot_mean"].get((a, L))
            m = m - (sm if sm is not None and sm.shape == m.shape else m.mean(dim=0, keepdim=True))
            M.append(torch.nn.functional.normalize(m, dim=-1))
        hid = [torch.zeros(M[a].shape[0], device=M[a].device) for a in range(nA)]
        # --- token level
        Tn = [torch.nn.functional.normalize(st.enc.hid_layers[L] - bg["tok_mean"][L], dim=-1) for st in states]
        li = [torch.zeros(len(st.block_spans), device=Tn[0].device) for st in states]
        liw = [torch.zeros(len(st.block_spans), device=Tn[0].device) for st in states]
        # own-log novelty weights: 1 - best match among tokens of the agent's OTHER blocks
        W = []
        for a, st in enumerate(states):
            lo, hi = st.block_spans[0][0], st.block_spans[-1][1]
            S = Tn[a][lo:hi] @ Tn[a][lo:hi].T
            for s, e in st.block_spans:
                S[s - lo:e - lo, s - lo:e - lo] = -1.0
            W.append((1.0 - S.max(dim=1).values).clamp_min(0.0))      # indexed from lo
        for a in range(nA):
            for b in range(nA):
                if a == b:
                    continue
                hid[a] += (M[a] @ M[b].T).max(dim=1).values
                sa, sb = states[a], states[b]
                lo_a = sa.block_spans[0][0]
                lo_b, hi_b = sb.block_spans[0][0], sb.block_spans[-1][1]
                S = Tn[a][lo_a:sa.block_spans[-1][1]] @ Tn[b][lo_b:hi_b].T      # [Ta, Tb]
                # best match of every a-token inside each b-block -> [Ta, nb]
                best = torch.stack([S[:, s - lo_b:e - lo_b].max(dim=1).values for s, e in sb.block_spans], dim=1)
                for i, (s, e) in enumerate(sa.block_spans):
                    rows = best[s - lo_a:e - lo_a]                    # [ti, nb]
                    w = W[a][s - lo_a:e - lo_a]
                    li[a][i] += rows.mean(dim=0).max()
                    liw[a][i] += ((rows * w[:, None]).sum(dim=0) / w.sum().clamp_min(1e-6)).max()
        out[f"coord_hid@{L}"] = [x.tolist() for x in hid]
        out[f"coord_li@{L}"] = [x.tolist() for x in li]
        out[f"coord_liw@{L}"] = [x.tolist() for x in liw]
    return out


CANON_TASK = ("\nEnd of log.\nTask: list the unit tag of every entry in your log, in entry order, one per "
              "line, each in canonical form: two capital letters, a hyphen and four digits (for example "
              "AB-1234). Output only the tags.")


def canonical_digest(engine: Engine, st: AgentState, max_tokens_per_block: int = 10) -> Dict:
    """The agent itself writes a canonical tag per entry (generated from its full cache).
    Returns the tags (aligned by entry order), the text sent, and the generation cost."""
    import re
    n = len(st.block_spans)
    t0 = time.perf_counter()
    ids = engine.generate(st.enc.layers, None, st.enc.n_tokens, engine.ids(CANON_TASK + st.tail),
                          max_new_tokens=max_tokens_per_block * n + 8)
    text = engine.tok.decode(ids)
    tags = re.findall(r"[A-Z]{2}-\d{4}", text)
    return {"tags": (tags + [None] * n)[:n], "text": text, "gen_tokens": len(ids),
            "seconds": time.perf_counter() - t0, "n_found": len(tags)}


COPY_TASK = ("\nEnd of log.\nTask: list the unit of every entry in your log, in entry order, one per line, "
             "written exactly as it appears in your log. Output only the units, nothing else.")
ASK = ("\nEnd of log.\nQuestion: which entry of your log records unit {tag}? Reply with the two-digit entry "
       "number only, or XX if your log has no record for that unit.")
ASK_MULTI = ("\nEnd of log.\nQuestion: which entries of your log record unit {tag}? Reply with the two-digit entry "
             "numbers only, comma-separated (for example 03,11), or XX if your log has no record for that unit.")


def tag_list(engine: Engine, st: AgentState, max_tokens_per_block: int = 12) -> Dict:
    """The agent copies the unit names of its entries, in its own surface form (a copy task)."""
    n = len(st.block_spans)
    t0 = time.perf_counter()
    ids = engine.generate(st.enc.layers, None, st.enc.n_tokens, engine.ids(COPY_TASK + st.tail),
                          max_new_tokens=max_tokens_per_block * n + 8)
    text = engine.tok.decode(ids)
    import re
    lines = [re.sub(r"^\s*(?:\[?Entry\s*\d+\]?\s*)?(?:[Uu]nit\s+)?", "", l).strip() for l in text.splitlines() if l.strip()]
    return {"tags": (lines + [None] * n)[:n], "text": text, "gen_tokens": len(ids),
            "seconds": time.perf_counter() - t0}


def ask_entry(engine: Engine, st: AgentState, tag: str):
    """Ask an agent (full cache) which of its entries records ``tag``.  -> (block index or None, text, tokens)"""
    import re
    ids = engine.generate(st.enc.layers, None, st.enc.n_tokens, engine.ids(ASK.format(tag=tag) + st.tail),
                          max_new_tokens=4)
    text = engine.tok.decode(ids)
    m = re.match(r"\s*(\d{1,2})\b", text)
    j = int(m.group(1)) - 1 if m else None
    if j is not None and not (0 <= j < len(st.block_spans)):
        j = None
    return j, text, len(ids)


def ask_scores(engine: Engine, states: Sequence[AgentState]):
    """Coordination by asking: agent 0 sends the unit names of its entries; every other agent is
    asked, for each name, which of its own entries records that unit (resolving aliases itself).
    A block scores one point per agent that confirmed the unit.  No ground truth, no query."""
    t0 = time.perf_counter()
    tl = tag_list(engine, states[0])
    sc = [[0.0] * len(s.block_spans) for s in states]
    located, answers, gen = [], [], tl["gen_tokens"]
    for b in range(1, len(states)):
        loc = []
        for i, tag in enumerate(tl["tags"]):
            j, text, nt = (None, "", 0) if not tag else ask_entry(engine, states[b], tag)
            gen += nt
            answers.append(text)
            loc.append(j)
            if j is not None:
                sc[0][i] += 1.0
                sc[b][j] += 1.0
        located.append(loc)
    comm = len(tl["text"].encode()) * (len(states) - 1) + sum(len(a.encode()) for a in answers)
    return sc, {"tags": tl["tags"], "located": located, "gen_tokens": gen, "comm_bytes": comm,
                "n_asks": len(answers), "seconds": round(time.perf_counter() - t0, 3)}


def ask_entries(engine: Engine, st: AgentState, tag: str):
    """Duplicate-aware variant: every entry recording ``tag`` -> (list of block indices, text, tokens)."""
    import re
    ids = engine.generate(st.enc.layers, None, st.enc.n_tokens, engine.ids(ASK_MULTI.format(tag=tag) + st.tail),
                          max_new_tokens=12)
    text = engine.tok.decode(ids)
    js = sorted({int(m) - 1 for m in re.findall(r"\b(\d{1,2})\b", text.split("\n")[0]) if 0 <= int(m) - 1 < len(st.block_spans)})
    return js, text, len(ids)


def ask_groups(engine: Engine, states: Sequence[AgentState], multi: bool = False):
    """Model-resolved cross-agent unit groups (no normaliser, no ground truth): every agent lists its
    units in its own surface form; every other agent is asked which of its entries records each one.
    Returns two groupings from the same asks: links confirmed in ONE direction (a's tag located by b),
    and links confirmed SYMMETRICALLY (b's located entry, when listed by b, is located back at a's entry).
    Only groups held by >= 2 agents are returned."""
    t0 = time.perf_counter()
    comm = gen = n_asks = 0
    located: Dict[tuple, Dict[int, List[int]]] = {}      # (a, b) -> {i: [j, ...]}
    for a, sa in enumerate(states):
        tl = tag_list(engine, sa)
        gen += tl["gen_tokens"]
        comm += len(tl["text"].encode()) * (len(states) - 1)
        for b, sb in enumerate(states):
            if a == b:
                continue
            loc: Dict[int, List[int]] = {}
            for i, tag in enumerate(tl["tags"]):
                if not tag:
                    continue
                if multi:
                    js, text, nt = ask_entries(engine, sb, tag)
                else:
                    j, text, nt = ask_entry(engine, sb, tag)
                    js = [] if j is None else [j]
                gen += nt
                n_asks += 1
                comm += len(text.encode())
                if js:
                    loc[i] = js
            located[(a, b)] = loc

    def union_groups(links):
        parent: Dict[tuple, tuple] = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for x, y in links:
            parent[find(x)] = find(y)
        members: Dict[tuple, List[tuple]] = {}
        for a, st in enumerate(states):
            for i in range(len(st.block_spans)):
                members.setdefault(find((a, i)), []).append((a, i))
        return [(f"g{n}", m) for n, m in enumerate(members.values()) if len({a for a, _ in m}) >= 2]

    one = [((a, i), (b, j)) for (a, b), loc in located.items() for i, js in loc.items() for j in js]
    sym = [((a, i), (b, j)) for (a, b), loc in located.items() for i, js in loc.items() for j in js
           if i in located.get((b, a), {}).get(j, [])]
    return union_groups(one), union_groups(sym), {"comm_bytes": comm, "gen_tokens": gen, "n_asks": n_asks,
                                                   "seconds": round(time.perf_counter() - t0, 3)}


def canon_scores(digests: Sequence[Dict]) -> List[List[float]]:
    out = []
    for a, d in enumerate(digests):
        others = [set(t for t in e["tags"] if t) for b, e in enumerate(digests) if b != a]
        out.append([float(sum(t in o for o in others)) if t else 0.0 for t in d["tags"]])
    return out


class Background:
    """Document frequencies of token trigrams over blocks from OTHER episodes (a different seed):
    what a deployed system would know from past logs.  Lets a lexical matcher discount boilerplate."""

    def __init__(self, engine: Engine, blocks: Sequence[str]):
        import math
        from collections import Counter
        self.n = len(blocks)
        self.df: Counter = Counter()
        for b in blocks:
            ids = engine.ids(b)
            self.df.update(set(zip(ids, ids[1:], ids[2:])))
        self._log = math.log

    def idf(self, g) -> float:
        return self._log((self.n + 1) / (self.df.get(g, 0) + 1))


def norm_scores(states: Sequence[AgentState]) -> List[List[float]]:
    """coord_norm: canonicalise every block's unit mentions with the deterministic normaliser and join
    across agents (one point per other agent holding the same canonical tag)."""
    from .tasks import record_units
    tags = [[record_units(b) for b in st.view.blocks] for st in states]
    out = []
    for a in range(len(states)):
        sc = []
        for ta in tags[a]:
            sc.append(float(sum(any(ta & tb for tb in tags[b]) for b in range(len(states)) if b != a)))
        out.append(sc)
    return out


def unit_groups(states: Sequence[AgentState]) -> List[tuple]:
    """Cross-agent groups of blocks that mention the same canonical unit tag (deterministic normaliser,
    no ground truth): [(tag, [(agent, block), ...]), ...] for tags held by >= 2 agents."""
    from .tasks import record_units
    where: Dict[str, List[tuple]] = {}
    for a, st in enumerate(states):
        for i, b in enumerate(st.view.blocks):
            for t in record_units(b):
                where.setdefault(t, []).append((a, i))
    return [(t, m) for t, m in where.items() if len({a for a, _ in m}) >= 2]


def evicted_before(st: AgentState, kept_blocks: Sequence[int]) -> float:
    """Fraction of the tokens preceding the LAST kept block that are evicted (deployable: needs no gold)."""
    if not kept_blocks:
        return 0.0
    last = max(kept_blocks)
    end = st.block_spans[last][0]
    kept_tok = st.prefix_span[1] + sum(st.block_spans[i][1] - st.block_spans[i][0] for i in kept_blocks if i < last)
    return 1.0 - kept_tok / max(1, end)
