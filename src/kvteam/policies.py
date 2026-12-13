"""Block-retention policies under a team budget of ``k_team`` blocks.

Independent policies see ONE agent at a time and receive an equal share of the
budget (k_team / n_agents blocks each).  Coordinated policies see per-block
digests of every agent and rank all (agent, block) pairs jointly.

``coord_idf`` matches blocks across agents by shared token trigrams weighted by
squared IDF from a background corpus (exponent chosen offline on seed-0 episodes;
report it on other seeds).  It needs each agent to ship a lexical digest of its
blocks to the controller: that communication is counted (``comm_bytes``).

``h2o`` and ``snapkv`` are block-level *-style* comparators (accumulated attention received /
query attention), not the published methods; report them as "H2O-style" / "SnapKV-style".
``oracle`` keeps the designated decisive blocks and fills spare budget with other blocks, so it is
an evidence-retention reference, not an accuracy ceiling.

None of the deployable policies sees ground truth.  ``oracle`` does (ceiling);
``snapkv`` sees the query (query-aware comparator); every other policy acts
before the query is known.
"""
from __future__ import annotations

import random
from typing import Dict, List, Sequence

import torch

INDEPENDENT = ["random", "recency", "oldest", "focus", "h2o", "h2o_norm", "snapkv"]
COORDINATED = ["coord_lex", "coord_ngram", "coord_idf", "coord_hid", "coord_unit", "coord_unit_latest", "coord_unit_ask", "coord_unit_asksym", "coord_unit_asksym_latest", "coord_unit_focus", "oracle"]
ALL = ["full", "none", "anti_oracle"] + INDEPENDENT + COORDINATED
QUERY_AWARE = {"snapkv", "oracle"}


def _topk(scores: Sequence[float], k: int, rng: random.Random) -> List[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], rng.random()))
    return sorted(order[:k])


def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = torch.nn.functional.normalize(a, dim=-1)
    b = torch.nn.functional.normalize(b, dim=-1)
    return a @ b.T


def block_scores(policy: str, team: List[Dict], rng: random.Random) -> List[List[float]]:
    """team[a] = per-agent features (see team.AgentState.features()).
    Returns one score per block per agent (higher = keep)."""
    out: List[List[float]] = []
    if all("sc" in f and policy in f["sc"] for f in team):   # scores computed outside (semantic, digests)
        return [list(map(float, f["sc"][policy])) for f in team]
    if policy == "random":
        return [[rng.random() for _ in f["block_len"]] for f in team]
    if policy == "recency":
        return [[float(i) for i in range(len(f["block_len"]))] for f in team]
    if policy == "focus":   # intent-aware at retention time: blocks mentioning the ANNOUNCED unit first, then recency
        return [[(1e6 if x else 0.0) + i for i, x in enumerate(f.get("focus", [False] * len(f["block_len"])))] for f in team]
    if policy == "oldest":
        return [[-float(i) for i in range(len(f["block_len"]))] for f in team]
    if policy == "h2o":
        return [list(map(float, f["attn_recv"])) for f in team]
    if policy == "h2o_norm":
        return [list(map(float, f["attn_recv_norm"])) for f in team]
    if policy == "coord_ngram":
        for a, f in enumerate(team):
            sc = [0.0] * len(f["block_len"])
            for b, g in enumerate(team):
                if a != b:
                    for i, ri in enumerate(f["ngram"]):
                        sc[i] += max((len(ri & rj) for rj in g["ngram"]), default=0)
            out.append(sc)
        return out
    if policy == "coord_idf":
        for a, f in enumerate(team):
            sc = [0.0] * len(f["block_len"])
            for b, g in enumerate(team):
                if a != b:
                    for i, wi in enumerate(f["gram_w"]):
                        sc[i] += max((sum(wi[x] ** 2 for x in wi.keys() & wj.keys()) for wj in g["gram_w"]), default=0.0)
            out.append(sc)
        return out
    if policy == "snapkv":
        return [list(map(float, f["attn_query"])) for f in team]
    if policy == "oracle":
        return [[1.0 if i in f["relevant"] else 0.0 for i in range(len(f["block_len"]))] for f in team]
    if policy == "coord_lex":
        for a, f in enumerate(team):
            sc = [0.0] * len(f["block_len"])
            for b, g in enumerate(team):
                if a == b:
                    continue
                for i, ri in enumerate(f["rare"]):
                    best = 0.0
                    for rj in g["rare"]:
                        u = len(ri | rj)
                        if u:
                            best = max(best, len(ri & rj) / u)
                    sc[i] += best
            out.append(sc)
        return out
    if policy == "coord_hid":
        cent = [f["hid"] - f["hid"].mean(dim=0, keepdim=True) for f in team]
        for a in range(len(team)):
            sc = torch.zeros(cent[a].shape[0])
            for b in range(len(team)):
                if a != b:
                    sc += _cos(cent[a], cent[b]).max(dim=1).values
            out.append(sc.tolist())
        return out
    raise ValueError(policy)


def select_blocks(policy: str, team: List[Dict], k_team: int, rng: random.Random) -> List[List[int]]:
    """-> kept block indices per agent."""
    n_agents = len(team)
    n_blocks = [len(f["block_len"]) for f in team]
    if policy == "full":
        return [list(range(n)) for n in n_blocks]
    if policy == "none":
        return [[] for _ in n_blocks]
    if policy == "anti_oracle":   # control: everything EXCEPT the decision-relevant blocks
        return [[i for i in range(n) if i not in f["relevant"]] for n, f in zip(n_blocks, team)]
    if policy == "dispatch_only":   # control (late task): only the last block (the dispatch note) resident
        return [[n - 1] for n in n_blocks]
    if policy in ("coord_unit", "coord_unit_latest", "coord_unit_ask", "coord_unit_asksym", "coord_unit_asksym_latest",
                  "coord_unit_focus"):
        # keep whole cross-agent unit groups (largest first); `_latest` keeps one block per agent per
        # group, the last one in log order (a correction supersedes the earlier entry)
        key = {"coord_unit": "groups", "coord_unit_latest": "groups", "coord_unit_ask": "groups_ask",
               "coord_unit_asksym": "groups_asksym", "coord_unit_asksym_latest": "groups_asksym",
               "coord_unit_focus": "groups"}[policy]
        groups = [(t, m) for t, m in team[0].get(key, [])]
        if policy == "coord_unit_focus":   # the announced unit's group first, whatever its size
            foc = {(a, i) for a, f in enumerate(team) for i, x in enumerate(f.get("focus", [])) if x}
            groups = [(t, m) for t, m in groups if foc & set(m)] + [(t, m) for t, m in groups if not foc & set(m)]
            first = groups[:1] if groups and foc & set(groups[0][1]) else []
            groups = first + sorted(groups[len(first):], key=lambda g: (-len(g[1]), rng.random()))
        if policy.endswith("_latest"):
            groups = [(t, [(a, max(i for x, i in m if x == a)) for a in sorted({x for x, _ in m})]) for t, m in groups]
        if policy != "coord_unit_focus":
            groups = sorted(groups, key=lambda g: (-len(g[1]), rng.random()))
        keep: List[List[int]] = [[] for _ in range(n_agents)]
        used = 0
        for _, members in groups:
            if used + len(members) <= k_team:
                for a, i in members:
                    if i not in keep[a]:
                        keep[a].append(i)
                used += len(members)
        grouped = {(a, i) for _, m in groups for a, i in m}
        # spare budget: private (ungrouped) blocks first, so no group is ever half kept while that holds
        rest = [((a, i) in grouped, rng.random(), a, i) for a in range(n_agents) for i in range(n_blocks[a])
                if i not in keep[a]]
        for _, _, a, i in sorted(rest)[:max(0, k_team - used)]:
            keep[a].append(i)
        return [sorted(k) for k in keep]
    sc = block_scores(policy, team, rng)
    if policy in COORDINATED or policy.startswith("coord_"):
        flat = [(sc[a][i], rng.random(), a, i) for a in range(n_agents) for i in range(n_blocks[a])]
        flat.sort(key=lambda t: (-t[0], t[1]))
        keep: List[List[int]] = [[] for _ in range(n_agents)]
        for _, _, a, i in flat[:k_team]:
            keep[a].append(i)
        return [sorted(k) for k in keep]
    per = k_team // n_agents
    return [_topk(sc[a], min(per, n_blocks[a]), rng) for a in range(n_agents)]
