"""A small learned cross-agent "same unit?" probe on frozen hidden states.

Features per block: mean of the residual stream over the block's tokens at a few middle layers
(the layers where the context damage sits, S2), concatenated.  Score of a pair of blocks from
two agents: a low-rank bilinear form  s(x, y) = (W x) · (W y)  trained with a contrastive loss
on background episodes (different seed AND, when asked, different surface forms from the
evaluation).  The probe never sees the query or the decision; only block pairs and whether
they refer to the same unit (which the generator knows).  At evaluation each block's score is
the max over the other agents' blocks, exactly as the non-learned coordinated policies.

Cost model: each agent ships one vector per block (d_feat floats) — counted as comm_bytes.
"""
from __future__ import annotations

import json
import math
import time
from typing import Dict, List, Optional, Sequence

import torch

from .engine import Engine
from .tasks import make_episode
from .team import AgentState, prepare_agent


def block_feats(st: AgentState, layers: Sequence[int]) -> torch.Tensor:
    """[n_blocks, len(layers) * d] float32 (on the model device)."""
    cols = []
    for L in layers:
        H = st.enc.hid_layers[L]
        cols.append(torch.stack([H[s:e].mean(dim=0) for s, e in st.block_spans]))
    return torch.cat(cols, dim=-1)


class Probe(torch.nn.Module):
    def __init__(self, d_in: int, rank: int = 64):
        super().__init__()
        self.norm = torch.nn.LayerNorm(d_in)
        self.proj = torch.nn.Linear(d_in, rank, bias=False)
        self.scale = torch.nn.Parameter(torch.tensor(10.0))

    def embed(self, x):
        return torch.nn.functional.normalize(self.proj(self.norm(x)), dim=-1)

    def score(self, x, y):             # [n, d], [m, d] -> [n, m]
        return self.scale * (self.embed(x) @ self.embed(y).T)


def collect(engine: Engine, layers: Sequence[int], task: str, seed: int, episodes: int, n_agents: int,
            n_blocks: int, n_shared: int, n_fill: int, alias: str) -> List[Dict]:
    """Per episode: features of every agent's blocks + the unit of every block."""
    rows = []
    for eid in range(episodes):
        ep = make_episode(task, eid, seed, n_agents, n_blocks, n_shared, n_fill, alias)
        feats, units = [], []
        for v in ep.agents:
            st = prepare_agent(engine, v, want_attn=False, want_hidden=False, query_attn=False,
                               hidden_layers=layers)
            feats.append(block_feats(st, layers).cpu())
            units.append(list(v.block_unit))
            del st
        rows.append({"feats": feats, "units": units})
    return rows


def train(rows: List[Dict], rank: int = 64, epochs: int = 30, lr: float = 1e-3, seed: int = 0,
          device="cpu") -> Probe:
    torch.manual_seed(seed)
    d = rows[0]["feats"][0].shape[-1]
    probe = Probe(d, rank).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-2)
    pairs = []
    for r in rows:
        nA = len(r["feats"])
        for a in range(nA):
            for b in range(nA):
                if a != b:
                    pairs.append((r["feats"][a].to(device), r["feats"][b].to(device),
                                  torch.tensor([[ua == ub and ua is not None for ub in r["units"][b]]
                                                for ua in r["units"][a]], device=device)))
    for ep in range(epochs):
        perm = torch.randperm(len(pairs))
        tot = 0.0
        for i in perm.tolist():
            x, y, same = pairs[i]
            S = probe.score(x, y)                                  # [n, m]
            # for each block of x that has a partner in y: softmax over y's blocks must pick it
            has = same.any(dim=1)
            if has.any():
                loss = torch.nn.functional.cross_entropy(S[has], same[has].float().argmax(dim=1))
            else:
                loss = S.new_zeros(())
            # blocks without a partner: push their max score below a margin (so unmatched stays low)
            no = ~has
            if no.any():
                loss = loss + torch.relu(S[no].max(dim=1).values - 0.0).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
    probe.eval()
    return probe


@torch.no_grad()
def pair_accuracy(probe: Probe, rows: List[Dict], device="cpu") -> Dict:
    """Held-out check: for blocks that have a partner, is the argmax over the other agent the partner?
    For blocks without one, how often does the max score exceed the matched blocks' median?"""
    hit = n = 0
    matched_scores, unmatched_max = [], []
    for r in rows:
        nA = len(r["feats"])
        for a in range(nA):
            for b in range(nA):
                if a == b:
                    continue
                S = probe.score(r["feats"][a].to(device), r["feats"][b].to(device)).cpu()
                for i, ua in enumerate(r["units"][a]):
                    js = [j for j, ub in enumerate(r["units"][b]) if ua is not None and ua == ub]
                    if js:
                        n += 1
                        hit += int(S[i].argmax()) in js
                        matched_scores.append(float(S[i, js[0]]))
                    else:
                        unmatched_max.append(float(S[i].max()))
    med = sorted(matched_scores)[len(matched_scores) // 2] if matched_scores else float("nan")
    fp = sum(x > med for x in unmatched_max) / max(1, len(unmatched_max))
    return {"partner_argmax_acc": round(hit / max(1, n), 4), "n_pairs": n,
            "unmatched_above_matched_median": round(fp, 4), "matched_median_score": round(med, 3)}


@torch.no_grad()
def probe_scores(probe: Probe, states: Sequence[AgentState], layers: Sequence[int], device="cpu"):
    F = [block_feats(st, layers).to(device) for st in states]
    out = []
    for a in range(len(states)):
        sc = torch.zeros(F[a].shape[0], device=device)
        for b in range(len(states)):
            if a != b:
                sc += probe.score(F[a], F[b]).max(dim=1).values
        out.append(sc.cpu().tolist())
    # each agent projects locally and ships one bf16 vector of `rank` dims per block
    comm = sum(f.shape[0] * probe.proj.out_features * 2 for f in F)
    return out, comm


def save(probe: Probe, path: str, meta: Dict):
    torch.save({"state": probe.state_dict(), "meta": meta}, path)


def load(path: str, device="cpu") -> tuple:
    ck = torch.load(path, map_location=device)
    m = ck["meta"]
    p = Probe(m["d_in"], m["rank"]).to(device)
    p.load_state_dict(ck["state"])
    p.eval()
    return p, m


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="train the same-unit probe on background episodes")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="12,18,24")
    ap.add_argument("--task", default="joinparity")
    ap.add_argument("--train-seed", type=int, default=100)
    ap.add_argument("--val-seed", type=int, default=101)
    ap.add_argument("--train-alias", default="each", help="surface forms in training (none|fmt|spelled|words|each)")
    ap.add_argument("--val-alias", default="each")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--val-episodes", type=int, default=50)
    ap.add_argument("--n-agents", type=int, default=2)
    ap.add_argument("--n-blocks", type=int, default=8)
    ap.add_argument("--n-shared", type=int, default=1)
    ap.add_argument("--n-fill", type=int, default=2)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="sdpa")
    a = ap.parse_args(argv)
    layers = [int(x) for x in a.layers.split(",")]
    eng = Engine.load(a.model, dtype=a.dtype, attn=a.attn)
    t0 = time.time()
    tr = collect(eng, layers, a.task, a.train_seed, a.episodes, a.n_agents, a.n_blocks, a.n_shared, a.n_fill, a.train_alias)
    va = collect(eng, layers, a.task, a.val_seed, a.val_episodes, a.n_agents, a.n_blocks, a.n_shared, a.n_fill, a.val_alias)
    t_collect = time.time() - t0
    dev = eng.device
    t1 = time.time()
    probe = train(tr, a.rank, a.epochs, device=dev)
    t_train = time.time() - t1
    res = {"train": pair_accuracy(probe, tr, dev), "val": pair_accuracy(probe, va, dev),
           "collect_seconds": round(t_collect, 1), "train_seconds": round(t_train, 1),
           "n_train_episodes": a.episodes, "layers": layers, "rank": a.rank,
           "train_alias": a.train_alias, "val_alias": a.val_alias}
    meta = {"d_in": tr[0]["feats"][0].shape[-1], "rank": a.rank, "layers": layers, "train_alias": a.train_alias,
            "train_seed": a.train_seed, "task": a.task, "n_blocks": a.n_blocks, "model": a.model}
    save(probe, a.out, meta)
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
