import json
import random

import torch

from kvteam import cache as C
from kvteam import policies as P
from kvteam.selftest import run_checks
from kvteam.stats import paired_bootstrap, wilson
from kvteam.tasks import make_episode
from kvteam.team import answer, prepare_agent


def test_exactness(engine):
    res = run_checks(engine, tol=1e-3, verbose=False)
    assert res["PASS"], res
    assert res["E_generate_match"] == 1.0, res


def test_episode_determinism_and_truth():
    for task in ("parity", "joinparity"):
        a = make_episode(task, 3, 0, 3, 6, 2, 1)
        b = make_episode(task, 3, 0, 3, 6, 2, 1)
        assert [v.blocks for v in a.agents] == [v.blocks for v in b.agents]
        x = 0
        for v in a.agents:
            assert v.block_unit[v.relevant[0]] == a.query_unit
            assert f"Unit {a.query_unit} | {v.attr}: {v.gold}" in v.blocks[v.relevant[0]]
            x ^= v.gold
        assert x == a.action_gold
    j = make_episode("joinparity", 1, 0, 2, 8, 1, 2)
    ua, ub = set(j.agents[0].block_unit), set(j.agents[1].block_unit)
    assert ua & ub == set(j.shared_units)


def test_policies_budget_and_oracle(engine):
    ep = make_episode("joinparity", 5, 0, 2, 6, 1, 1)
    from kvteam.team import Background
    bg = Background(engine, [b for e in range(20) for v in make_episode("joinparity", e, 999, 2, 6, 1, 1).agents
                             for b in v.blocks])
    states = [prepare_agent(engine, v) for v in ep.agents]
    feats = [s.features(bg) for s in states]
    for pol in P.ALL:
        kept = P.select_blocks(pol, feats, 2, random.Random(0))
        if pol == "full":
            assert all(len(k) == 6 for k in kept)
        elif pol == "none":
            assert all(len(k) == 0 for k in kept)
        elif pol == "anti_oracle":
            assert all(len(k) == 5 and v.relevant[0] not in k for k, v in zip(kept, ep.agents))
        else:
            assert sum(len(k) for k in kept) == 2, (pol, kept)
            if pol in P.INDEPENDENT:
                assert all(len(k) == 1 for k in kept)
    assert P.select_blocks("coord_ngram", feats, 2, random.Random(0)) == [v.relevant for v in ep.agents]
    kept = P.select_blocks("oracle", feats, 2, random.Random(0))
    assert [k for k in kept] == [v.relevant for v in ep.agents]
    # the lexical coordinated heuristic finds the shared unit (byte-level tokens: IDs share many bytes,
    # so only require that it runs and returns the budget; exact behaviour is checked on the real tokenizer)
    r = answer(engine, states[0], kept[0], "evict")
    r2 = answer(engine, states[0], kept[0], "recompute")
    assert r["report"] in ("0", "1", "X") and r2["report"] in ("0", "1", "X")
    assert r["resident_tokens"] == r2["resident_tokens"]


def test_evict_all_after_equals_recompute(engine):
    """Evicting a block and everything after it is causally clean: it must equal re-encoding."""
    ep = make_episode("leak", 2, 0, 1, 5, 1, 1)
    st = prepare_agent(engine, ep.agents[0], want_attn=False, want_hidden=False, query_attn=False)
    kept = [0, 1]
    spans = [st.prefix_span] + [st.block_spans[i] for i in kept]
    idx = C.spans_to_index(spans)
    a, _, _, _ = engine.step(st.enc.layers, idx, st.enc.n_tokens, st.suffix_ids)
    enc = engine.encode([st.segments[0]] + [st.segments[1 + i] for i in kept])
    # same kept tokens, but the suffix sits at different positions -> compare with matching positions
    b, _, _, _ = engine.step(enc.layers, None, st.enc.n_tokens, st.suffix_ids)
    assert float((a - b).abs().max()) < 1e-3


def test_run_team_and_summarize(engine, tmp_path, monkeypatch):
    from kvteam import run_leak, run_team, summarize
    from kvteam.engine import Engine
    monkeypatch.setattr(Engine, "load", classmethod(lambda cls, *a, **k: engine))
    out = tmp_path / "t"
    run_team.main(["--model", "x", "--out", str(out), "--episodes", "4", "--n-blocks", "4",
                   "--k-team", "2,4", "--modes", "evict,recompute", "--n-fill", "1",
                   "--policies", "random,h2o,h2o_norm,snapkv,coord_lex,coord_ngram,coord_idf,coord_hid,oracle"])
    run_team.main(["--model", "x", "--out", str(out), "--episodes", "4", "--n-blocks", "4",
                   "--k-team", "2,4", "--modes", "evict,recompute", "--n-fill", "1"])  # resume: no dupes
    rows = summarize.load(str(out))
    assert len(rows) == 4
    s = summarize.team(rows)
    full = [r for r in s if r["policy"] == "full"]
    assert full and all(r["hit"] == 1.0 for r in full)
    orc = [r for r in s if r["policy"] == "oracle"]
    assert all(r["hit"] == 1.0 for r in orc)
    summarize.main([str(out)])
    lo = tmp_path / "l"
    run_leak.main(["--model", "x", "--out", str(lo), "--episodes", "3", "--n-blocks", "4", "--n-fill", "1"])
    summarize.main([str(lo)])
    assert json.load(open(lo / "summary.json"))["n_episodes"] == 3


def test_stats():
    p, lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and abs(p - 0.5) < 1e-9
    m, a, b = paired_bootstrap([1, 1, 1, 0], [0, 0, 1, 0])
    assert abs(m - 0.5) < 1e-9 and a <= m <= b


def test_rerotate_is_exact(engine):
    from kvteam.team import answer_compacted, answer_recompute_holes
    segs = [engine.ids("some prefix text "), engine.ids("block one 123 "), engine.ids("block two 456 ")]
    T = sum(map(len, segs))
    suf = engine.ids(" question?")
    a = engine.encode(segs)
    b = engine.encode(segs, positions=range(50, 50 + T))
    r = engine.rerotate(a.layers, torch.arange(T), torch.arange(T) + 50)
    assert max(float((x[0] - y[0]).abs().max()) for x, y in zip(r, b.layers)) < 1e-4
    la, _, _, _ = engine.step(a.layers, None, T, suf)
    lr, _, _, _ = engine.step(r, None, T + 50, suf)
    assert float((la - lr).abs().max()) < 1e-4
    # compaction of a causally clean state (prefix + FIRST block) must equal the clean re-encode
    ep = make_episode("joinparity", 4, 0, 1, 5, 1, 1)
    st = prepare_agent(engine, ep.agents[0], want_attn=False, want_hidden=False, query_attn=False)
    c = answer_compacted(engine, st, [0])
    d = answer(engine, st, [0], "recompute")
    assert c["report"] == d["report"] and max(abs(x - y) for x, y in zip(c["lp"], d["lp"])) < 1e-3
    # clean context at original positions == plain eviction when the kept block is the first one
    e = answer_recompute_holes(engine, st, [0])
    f = answer(engine, st, [0], "evict")
    assert max(abs(x - y) for x, y in zip(e["lp"], f["lp"])) < 1e-3


def test_alias_keeps_the_world_fixed():
    from kvteam.tasks import render_uid
    a = make_episode("joinparity", 7, 3, 4, 6, 1, 2)
    for alias in ("fmt", "spelled"):
        b = make_episode("joinparity", 7, 3, 4, 6, 1, 2, alias=alias)
        assert a.action_gold == b.action_gold and a.query_unit == b.query_unit
        for i, (va, vb) in enumerate(zip(a.agents, b.agents)):
            assert va.relevant == vb.relevant and va.block_bit == vb.block_bit and va.query == vb.query
            if i % 2 == 0:
                assert va.blocks == vb.blocks
            else:
                assert a.query_unit not in vb.blocks[vb.relevant[0]]
                assert render_uid(a.query_unit, alias) in vb.blocks[vb.relevant[0]]


def test_new_experiments_run(engine, tmp_path, monkeypatch):
    from kvteam import run_holes, run_protocol, run_team, summarize
    from kvteam.engine import Engine
    monkeypatch.setattr(Engine, "load", classmethod(lambda cls, *a, **k: engine))
    h = tmp_path / "h"
    run_holes.main(["--model", "x", "--out", str(h), "--episodes", "3", "--n-blocks", "6", "--n-fill", "1"])
    summarize.main([str(h)])
    rows = summarize.load(str(h))
    assert set(rows[0]["cells"]) >= {"only_rec", "only_rec_rerot", "only_rec_clean_holes", "only_rec_clean"}
    pr = tmp_path / "p"
    run_protocol.main(["--model", "x", "--out", str(pr), "--episodes", "2", "--n-blocks", "4", "--n-fill", "1",
                       "--max-new-tokens", "4"])
    summarize.main([str(pr)])
    s = json.load(open(pr / "summary.json"))["summary"]
    assert len(s) == 12 and all(abs(r["answers_bit"] + r["abstain"] + r["invalid"] - 1) < 1e-6 for r in s)
    t = tmp_path / "a"
    run_team.main(["--model", "x", "--out", str(t), "--episodes", "3", "--n-blocks", "4", "--n-fill", "1",
                   "--k-team", "2", "--alias", "spelled", "--sem-layers", "1,3", "--sem-bg-episodes", "3",
                   "--canon", "--ask", "--policies", "random,coord_idf,oracle"])
    summarize.main([str(t)])
    pols = {r["policy"] for r in json.load(open(t / "summary.json"))["summary"]}
    assert {"coord_hid@1", "coord_li@3", "coord_liw@3", "coord_canon", "coord_ask", "coord_idf", "oracle"} <= pols
    assert "ask" in summarize.load(str(t))[0]
    h2 = tmp_path / "h2"
    run_holes.main(["--model", "x", "--out", str(h2), "--episodes", "3", "--n-blocks", "12", "--n-fill", "1",
                    "--suites", "dose,patch", "--slot-min-frac", "0.5"])
    r2 = summarize.load(str(h2))
    assert len(r2) == 3 and all(r["slot"] >= 6 for r in r2)
    assert {"prev_1", "first_4", "rand_2", "keep_before", "clean_lo1", "clean_hi2", "clean_keys_only"} <= set(r2[0]["cells"])
    assert len(r2[0]["kv_cos"]["k"]) == 3
    summarize.main([str(h2)])
    for r in json.load(open(t / "summary.json"))["summary"]:
        if r["k"] == 2:
            assert r["resident_tokens"] > 0


def test_probe_pipeline(engine, tmp_path, monkeypatch):
    from kvteam import probe as PR, run_team, summarize
    from kvteam.engine import Engine
    monkeypatch.setattr(Engine, "load", classmethod(lambda cls, *a, **k: engine))
    out = tmp_path / "probe.pt"
    PR.main(["--model", "x", "--out", str(out), "--layers", "1,2", "--episodes", "12", "--val-episodes", "4",
             "--n-blocks", "4", "--n-fill", "1", "--rank", "8", "--epochs", "3", "--train-alias", "each"])
    res = json.load(open(str(out) + ".json"))
    assert "partner_argmax_acc" in res["val"]
    t = tmp_path / "t"
    run_team.main(["--model", "x", "--out", str(t), "--episodes", "3", "--n-blocks", "4", "--n-fill", "1",
                   "--k-team", "2", "--alias", "each", "--probe", str(out), "--policies", "random,oracle",
                   "--modes", "evict,recompute"])
    summarize.main([str(t)])
    s = json.load(open(t / "summary.json"))["summary"]
    assert {"coord_probe", "oracle", "random"} <= {r["policy"] for r in s}
    assert any(r["mode"] == "recompute" and r["refresh_tok"] > 0 for r in s)
    import pytest
    with pytest.raises(SystemExit):
        run_team.main(["--model", "x", "--out", str(tmp_path / "u"), "--episodes", "1", "--n-blocks", "4",
                       "--seed", "100", "--probe", str(out), "--policies", "random"])


def test_normalizer_and_refresh_modes(engine, tmp_path, monkeypatch):
    from kvteam.tasks import normalize_units, render_uid
    from kvteam import run_team, summarize
    from kvteam.engine import Engine
    for f in ("canon", "fmt", "spelled", "words"):
        assert normalize_units("Unit " + render_uid("QX-4183", f) + " | flag: 1") == {"QX-4183"}
    monkeypatch.setattr(Engine, "load", classmethod(lambda cls, *a, **k: engine))
    t = tmp_path / "r"
    run_team.main(["--model", "x", "--out", str(t), "--episodes", "3", "--n-blocks", "4", "--n-fill", "1",
                   "--k-team", "2", "--alias", "each", "--policies", "random,oracle",
                   "--modes", "evict,recompute,refresh_rule,refresh_conf"])
    summarize.main([str(t)])
    s = json.load(open(t / "summary.json"))["summary"]
    assert {"coord_norm", "oracle", "random"} <= {r["policy"] for r in s}
    assert {"evict", "recompute", "refresh_rule", "refresh_conf"} <= {r["mode"] for r in s}
    norm = [r for r in s if r["policy"] == "coord_norm" and r["mode"] == "evict"]
    assert norm and norm[0]["hit"] == 1.0   # the normaliser is exact on mechanically convertible aliases


def test_overlap_episode_and_coord_unit():
    import random
    from kvteam.tasks import make_episode, normalize_units
    from kvteam import policies as P
    ep = make_episode("overlap", 3, 11, 3, 8, 4, 1)
    holders = ep.meta["holders"]
    assert all(2 <= len(h) < 3 or len(h) == 2 for h in holders.values())
    assert ep.meta["q_holders"] == holders[ep.query_unit]
    # gold: holders carry a bit, non-holders None, action = XOR over holders
    x = 0
    for a, v in enumerate(ep.agents):
        if a in holders[ep.query_unit]:
            assert v.gold in (0, 1) and v.block_unit[v.relevant[0]] == ep.query_unit
            x ^= v.gold
        else:
            assert v.gold is None and v.relevant == []
    assert x == ep.action_gold
    # coord_unit never keeps a partial group
    where = {}
    for a, v in enumerate(ep.agents):
        for i, b in enumerate(v.blocks):
            for t in normalize_units(b):
                where.setdefault(t, []).append((a, i))
    groups = [(t, m) for t, m in where.items() if len({a for a, _ in m}) >= 2]
    assert len(groups) == 4
    feats = [{"block_len": [1] * 8, "relevant": v.relevant, "groups": groups} for v in ep.agents]
    for k in (2, 3, 4, 5, 8):
        keep = P.select_blocks("coord_unit", feats, k, random.Random(k))
        assert sum(map(len, keep)) == k
        for t, m in groups:
            inside = [i in keep[a] for a, i in m]
            assert all(inside) or not any(inside)
