import json, os


def test_run_team_overlap_end_to_end(engine, tmp_path, monkeypatch):
    """Whole pipeline on the tiny model: overlap task, parametrised refresh modes, coord_unit."""
    from kvteam import run_team
    monkeypatch.setattr(run_team.Engine, "load", staticmethod(lambda *a, **k: engine))
    out = tmp_path / "o"
    run_team.main(["--model", "x", "--out", str(out), "--task", "overlap", "--episodes", "2", "--seed", "3",
                   "--n-agents", "3", "--n-blocks", "4", "--n-shared", "2", "--n-fill", "1", "--k-team", "2,4",
                   "--policies", "random,coord_idf,coord_unit,oracle", "--attn", "eager",
                   "--modes", "evict,recompute,refresh_conf@12,refresh_pos@50,refresh_rule@0.5", "--bg-episodes", "2"])
    rows = [json.loads(l) for l in open(out / "rows.shard0.jsonl")]
    assert len(rows) == 2
    modes = {c["mode"] for c in rows[0]["cells"]}
    assert modes == {"evict", "recompute", "refresh_conf@12", "refresh_pos@50", "refresh_rule@0.5"}
    for c in rows[0]["cells"]:
        assert c["abstain"] == all(r == "X" for r in c["reports"]) or c["policy"] == "none"
        if c["policy"] == "oracle" and c["mode"] == "recompute":
            assert c["hit"]
        if c["policy"] == "coord_unit":
            assert c["comm_bytes"] > 0
    from kvteam import summarize
    summarize.main([str(out)]) if hasattr(summarize, "main") else None


def test_answer_partial_matches_limits(engine):
    """refresh none -> evict answer; refresh all kept -> clean re-encode at original positions."""
    import torch
    from kvteam.tasks import make_episode
    from kvteam.team import prepare_agent, answer, answer_partial, answer_recompute_holes
    ep = make_episode("joinparity", 1, 5, 2, 6, 1, 1)
    st = prepare_agent(engine, ep.agents[0], want_attn=False, want_hidden=False, query_attn=False)
    kept = [1, 3, 4]
    a = answer(engine, st, kept, "evict")
    p0 = answer_partial(engine, st, kept, [])
    assert p0["refresh_tokens"] == 0 and torch.allclose(torch.tensor(a["lp"]), torch.tensor(p0["lp"]), atol=1e-3)
    pa = answer_partial(engine, st, kept, kept)
    rh = answer_recompute_holes(engine, st, kept)
    assert pa["refresh_tokens"] == sum(len(st.segments[1 + i]) for i in kept)
    assert torch.allclose(torch.tensor(pa["lp"]), torch.tensor(rh["lp"]), atol=1e-3)
    # deep-only refresh: tokens = deep blocks only, state size unchanged
    pd = answer_partial(engine, st, kept, [4])
    assert pd["refresh_tokens"] == len(st.segments[5]) and pd["resident_tokens"] == pa["resident_tokens"]


def test_run_team_new_modes_and_ask_groups(engine, tmp_path, monkeypatch):
    import json
    from kvteam import run_team
    monkeypatch.setattr(run_team.Engine, "load", staticmethod(lambda *a, **k: engine))
    out = tmp_path / "o2"
    run_team.main(["--model", "x", "--out", str(out), "--task", "overlap", "--episodes", "1", "--seed", "4",
                   "--n-agents", "3", "--n-blocks", "3", "--n-shared", "2", "--n-fill", "1", "--k-team", "2",
                   "--policies", "oracle", "--attn", "eager", "--ask-groups",
                   "--modes", "evict,refresh_block@50,refresh_both@50:16", "--bg-episodes", "1"])
    row = json.loads(open(out / "rows.shard0.jsonl").readline())
    assert "ask_groups" in row and row["ask_groups"]["n_asks"] > 0
    pols = {c["policy"] for c in row["cells"]}
    assert {"coord_unit_ask", "coord_unit_asksym"} <= pols
    assert {c["mode"] for c in row["cells"]} == {"evict", "refresh_block@50", "refresh_both@50:16"}


def test_revision_task_and_latest_policy(engine, tmp_path, monkeypatch):
    import json, random
    from kvteam.tasks import make_episode
    from kvteam import policies as P
    from kvteam.team import unit_groups
    # generator: a revised holder has two blocks for the unit; relevant = latest, stale = earlier
    seen = 0
    for e in range(20):
        ep = make_episode("revision", e, 3, 3, 8, 4, 1)
        for v in ep.agents:
            if v.stale:
                seen += 1
                assert v.relevant[0] > v.stale[0] and v.block_unit[v.relevant[0]] == v.block_unit[v.stale[0]] == ep.query_unit
                assert "Correction" in v.blocks[v.relevant[0]] and "Correction" not in v.blocks[v.stale[0]]
    assert seen > 0
    # coord_unit_latest keeps one block per agent per group, the later one
    ep = next(make_episode("revision", e, 3, 3, 8, 4, 1) for e in range(20) if any(v.stale for v in make_episode("revision", e, 3, 3, 8, 4, 1).agents))
    class S:  # minimal stand-in for AgentState in unit_groups
        def __init__(self, v): self.view = v
    groups = unit_groups([S(v) for v in ep.agents])
    feats = [{"block_len": [1] * 8, "relevant": v.relevant, "groups": groups} for v in ep.agents]
    keep = P.select_blocks("coord_unit_latest", feats, 8, random.Random(0))
    for a, v in enumerate(ep.agents):
        for i in v.stale:
            assert i not in keep[a] or all(j in keep[a] for j in v.relevant)
    # end to end with recompute_holes and stale accounting
    from kvteam import run_team
    monkeypatch.setattr(run_team.Engine, "load", staticmethod(lambda *a, **k: engine))
    out = tmp_path / "o3"
    run_team.main(["--model", "x", "--out", str(out), "--task", "revision", "--episodes", "2", "--seed", "3",
                   "--n-agents", "3", "--n-blocks", "4", "--n-shared", "2", "--n-fill", "1", "--k-team", "2,4",
                   "--policies", "oracle,coord_unit,coord_unit_latest", "--attn", "eager",
                   "--modes", "evict,recompute_holes", "--bg-episodes", "1"])
    rows = [json.loads(l) for l in open(out / "rows.shard0.jsonl")]
    assert all("stale_only" in c for r in rows for c in r["cells"])
    from kvteam import summarize
    summarize.main([str(out)])
    assert "stale_only" in open(out / "summary.md").readline()


def test_central_baseline_and_multi_ask(engine, tmp_path, monkeypatch):
    import json
    from kvteam.tasks import make_episode
    from kvteam.team import prepare_agent, prepare_central, answer_central, answer
    ep = make_episode("overlap", 2, 7, 3, 4, 2, 1)
    cst = prepare_central(engine, ep.agents)
    assert len(cst.block_spans) == 12 and cst.offset == [0, 4, 8] and len(cst.queries) == 3
    kept = [[0, 1], [2], [3]]
    for mode in ("evict", "recompute"):
        rs = answer_central(engine, cst, kept, mode)
        assert len(rs) == 3 and all(r["report"] in ("0", "1", "X") for r in rs)
        assert rs[0]["resident_tokens"] > 0 and rs[1]["resident_tokens"] == 0
    # with everything kept, recompute == evict on the central cache (same text, same positions)
    full = [list(range(4))] * 3
    import torch
    e, r = answer_central(engine, cst, full, "evict"), answer_central(engine, cst, full, "recompute")
    for x, y in zip(e, r):
        assert torch.allclose(torch.tensor(x["lp"]), torch.tensor(y["lp"]), atol=1e-3)
    from kvteam import run_team
    monkeypatch.setattr(run_team.Engine, "load", staticmethod(lambda *a, **k: engine))
    out = tmp_path / "o4"
    run_team.main(["--model", "x", "--out", str(out), "--task", "revision", "--episodes", "1", "--seed", "4",
                   "--n-agents", "3", "--n-blocks", "4", "--n-shared", "2", "--n-fill", "1", "--k-team", "3",
                   "--policies", "oracle,coord_unit_latest", "--attn", "eager", "--ask-groups", "--ask-multi",
                   "--modes", "evict,central_evict,central_recompute", "--bg-episodes", "1"])
    row = json.loads(open(out / "rows.shard0.jsonl").readline())
    assert row["central_tokens"] > max(row["ctx_tokens"])
    modes = {c["mode"] for c in row["cells"]}
    assert modes == {"evict", "central_evict", "central_recompute"}
    c = [c for c in row["cells"] if c["mode"] == "central_recompute" and c["policy"] == "oracle"][0]
    assert c["refresh_tokens"] > 0 and c["resident_tokens"] > 0


def test_late_task_focus_and_central_gen(engine, tmp_path, monkeypatch):
    import json, random
    from kvteam.tasks import make_episode
    from kvteam import policies as P
    # late task: action consistent with golds; the dispatch block is last and carries no unit
    for e in range(10):
        ep = make_episode("late", e, 11, 3, 8, 4, 1)
        x = 0
        for v in ep.agents:
            assert "Dispatch update" in v.blocks[-1]
            if v.gold is not None:
                x ^= v.gold
        assert x == ep.action_gold and ("Standing instruction" in ep.agents[0].system)
        if ep.meta["changed"]:
            assert ep.query_unit != ep.meta["announced"] and ep.query_unit in ep.agents[0].blocks[-1]
    # focus keeps flagged blocks first; coord_unit_focus keeps the announced group first
    feats = [{"block_len": [1] * 4, "relevant": [], "focus": [False, True, False, False],
              "groups": [("g0", [(0, 1), (1, 2)]), ("g1", [(0, 3), (1, 0), (2, 0)])]} for _ in range(3)]
    keep = P.select_blocks("focus", feats, 3, random.Random(0))
    assert all(1 in k for k in keep)
    keep = P.select_blocks("coord_unit_focus", feats, 2, random.Random(0))
    assert keep[0] == [1] and keep[1] == [2]
    from kvteam import run_team
    monkeypatch.setattr(run_team.Engine, "load", staticmethod(lambda *a, **k: engine))
    out = tmp_path / "o5"
    run_team.main(["--model", "x", "--out", str(out), "--task", "late", "--episodes", "1", "--seed", "4",
                   "--n-agents", "3", "--n-blocks", "4", "--n-shared", "2", "--n-fill", "1", "--k-team", "3",
                   "--policies", "focus,coord_unit_focus,oracle", "--attn", "eager", "--ask-groups",
                   "--modes", "evict,central_gen_evict,central_gen_recompute", "--bg-episodes", "1"])
    row = json.loads(open(out / "rows.shard0.jsonl").readline())
    assert "changed" in row
    pols = {c["policy"] for c in row["cells"]}
    assert {"focus", "coord_unit_focus", "coord_unit_asksym_latest"} <= pols
    c = [c for c in row["cells"] if c["mode"] == "central_gen_evict"][0]
    assert all(r in ("0", "1", "X") for r in c["reports"])


def test_record_units_ignores_mentions():
    from kvteam.tasks import make_episode, record_units
    ep = make_episode("late", 1, 11, 3, 16, 4, 2)
    for v in ep.agents:
        assert record_units(v.blocks[-1]) == set()          # dispatch note mentions units but records none
        for i, u in enumerate(v.block_unit[:-1]):
            assert record_units(v.blocks[i]) == {u}
    ep = make_episode("overlap", 0, 9, 3, 8, 4, 1, alias="each")
    for v in ep.agents:
        assert all(record_units(b) == {u} for b, u in zip(v.blocks, v.block_unit))


def test_record_contract_flag(engine, tmp_path, monkeypatch):
    import json
    from kvteam import run_team
    monkeypatch.setattr(run_team.Engine, "load", staticmethod(lambda *a, **k: engine))
    out = tmp_path / "o6"
    run_team.main(["--model", "x", "--out", str(out), "--task", "late", "--episodes", "1", "--seed", "4",
                   "--n-agents", "3", "--n-blocks", "4", "--n-shared", "2", "--n-fill", "1", "--k-team", "3",
                   "--policies", "dispatch_only,oracle", "--attn", "eager", "--contract", "record", "--bg-episodes", "1"])
    cfg = json.load(open(out / "config.shard0.json"))
    assert cfg["contract"] == "record"


def test_bench_kvpress_smoke(tmp_path):
    """B1 harness (needs kvpress; skipped in the main env)."""
    import pytest
    pytest.importorskip("kvpress")
    import json, sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from conftest import tiny_tokenizer
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=8192)
    d = tmp_path / "tiny"
    Qwen3ForCausalLM(cfg).float().save_pretrained(d); tok.save_pretrained(d)
    from kvteam import bench_kvpress
    out = tmp_path / "b"
    bench_kvpress.main(["--model", str(d), "--out", str(out), "--episodes", "1", "--n-blocks", "4", "--n-fill", "1",
                        "--k-team", "2", "--methods", "full,snapkv,streaming,coordtext,hybrid_kvzip", "--dtype", "fp32"])
    row = json.loads(open(out / "rows.jsonl").readline())
    assert {c["method"] for c in row["cells"]} == {"full", "snapkv", "streaming", "coordtext", "hybrid_kvzip"}
    assert all(c["physical_tokens"] <= c["ctx_tokens"] for c in row["cells"])


def test_longbench_scoring_and_passages():
    from kvteam.bench_longbench import score, qa_f1, normalize_answer, split_passages
    assert normalize_answer("The U.S.!") == "us"
    assert score("The Paris", ["paris", "lyon"]) == 1.0
    assert abs(qa_f1("new york city", "york") - 0.5) < 1e-9
    ps = split_passages("Passage 1:\nA\nx\nPassage 2:\nB\ny\nPassage 3:\nC\nz\n")
    assert len(ps) == 3 and ps[1].startswith("Passage 2:")
    assert "".join(split_passages("no markers " * 500)) == "no markers " * 500


def test_bridge_scores_prefer_cross_agent_links():
    from kvteam.bench_longbench_team import bridge_scores
    ps = ["Passage 1:\nAlpha Corp\nAlpha Corp was founded by Zygmunt Bauer in Gdansk.\n",
          "Passage 2:\nZygmunt Bauer\nZygmunt Bauer was a sailor born in 1901.\n",
          "Passage 3:\nWeather\nIt rained in Lisbon yesterday.\n",
          "Passage 4:\nOther\nNothing to see here at all.\n"]
    owner = [0, 1, 0, 1]
    sc = bridge_scores(ps, owner)
    assert sc[0] > sc[2] and sc[1] > sc[3]          # the bridged pair across agents ranks first
    assert bridge_scores(ps, [0, 0, 0, 0]) == [0.0] * 4   # no other agent -> no bridge


def test_coord_select_keeps_whole_groups():
    from kvteam.bench_kvpress import coord_select
    from kvteam.tasks import make_episode
    ep = make_episode("joinparity", 0, 8, 2, 16, 1, 2)
    sel = coord_select(ep.agents, 4, 0)
    assert sum(len(s) for s in sel) == 4
    sel_all = coord_select(ep.agents, 32, 0)
    assert [len(s) for s in sel_all] == [16, 16]


def test_babilong_rows_and_score():
    from kvteam import babilong
    from kvteam.bench_longbench import split_passages
    text = " ".join(["The sea was calm and the sky grey."] * 30 + ["Mary went to the kitchen."] + ["It rained."] * 20)
    rows = babilong.to_rows([{"input": text, "question": "Where is Mary? ", "target": "kitchen"}], chunk_words=40)
    ps = split_passages(rows[0]["context"])
    assert len(ps) >= 6 and ps[0].startswith("Passage 1:\n") and "Mary went to the kitchen." in rows[0]["context"]
    assert babilong.score("kitchen", ["kitchen"], "Where is Mary?") == 1.0
    assert babilong.score("The kitchen, then the garden", ["kitchen"], "Where is Mary?") == 0.0
    assert babilong.score("garden", ["kitchen"], "Where was the football before the garden?") == 0.0
    assert babilong.score("kitchen", ["kitchen"], "Where was the football before the garden?") == 1.0


def test_team_rounds_two_tiny(tmp_path):
    """Two-round note protocol (needs kvpress)."""
    import pytest
    pytest.importorskip("kvpress")
    import json, sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from conftest import tiny_tokenizer
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=8192)
    d = tmp_path / "tiny"
    Qwen3ForCausalLM(cfg).float().save_pretrained(d); tok.save_pretrained(d)
    data = tmp_path / "bab.json"
    s = ["The ship sailed on."] * 60; s.insert(20, "Mary went to the kitchen.")
    json.dump([{"input": " ".join(s), "question": "Where is Mary? ", "target": "kitchen"}], open(data, "w"))
    from kvteam import bench_longbench_team as T
    out = tmp_path / "o"
    T.main(["--model", str(d), "--data", str(data), "--format", "babilong", "--chunk-words", "40", "--out", str(out),
            "--n", "1", "--agents", "2", "--budgets", "0.25", "--policies", "team_full,kvzip", "--rounds", "2", "--dtype", "fp32"])
    row = json.loads(open(out / "rows.jsonl").readline())
    assert all(len(c["notes2"]) == 2 for c in row["cells"])


HDFS_SAMPLE = """081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/f1. blk_111
081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_111 src: /10.0.0.1:1 dest: /10.0.0.1:50010
081109 203519 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/f2. blk_222
081109 203519 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_222 src: /10.0.0.2:1 dest: /10.0.0.2:50010
081109 203520 143 INFO dfs.DataNode$PacketResponder: Received block blk_111 of size 67108864 from /10.0.0.1
081109 203520 143 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_111 terminating
081109 203521 19 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.0.0.1:50010 is added to blk_111 size 67108864
081109 203522 143 WARN dfs.DataNode$DataXceiver: writeBlock blk_222 received exception java.io.IOException: x
"""
HDFS_TEMPLATES = """EventId,EventTemplate
E5,[*]Receiving block[*]src:[*]dest:[*]
E7,[*]writeBlock[*]received exception[*]
E9,[*]Received block[*]of size[*]from[*]
E11,[*]PacketResponder[*]for block[*]terminating[*]
E22,[*]BLOCK* NameSystem[*]allocateBlock:[*]
E26,[*]BLOCK* NameSystem[*]addStoredBlock: blockMap updated:[*]is added to[*]size[*]
"""


def test_hdfs_episode_builder_and_rules(tmp_path):
    from kvteam import tasks_hdfs as H
    (tmp_path / "t.csv").write_text(HDFS_TEMPLATES)
    tpl = H.load_templates(str(tmp_path / "t.csv"))
    rows = H.parse_lines(HDFS_SAMPLE.splitlines(True), tpl)
    assert [r["side"] for r in rows] == ["NN", "DN", "NN", "DN", "DN", "DN", "NN", "DN"]
    assert [r["tid"] for r in rows] == ["E22", "E5", "E22", "E5", "E9", "E11", "E26", "E7"]
    totals = {"blk_111": 5, "blk_222": 3}
    assert sorted(H.complete_blocks(rows, 0, len(rows), totals)) == ["blk_111", "blk_222"]
    ok = H.make_hdfs_episode(0, rows, 0, len(rows), "blk_111", 0, group=2)
    bad = H.make_hdfs_episode(1, rows, 0, len(rows), "blk_222", 1, group=2)
    assert [a["gold"] for a in ok["agents"]] == [0, 0]          # complete on both sides
    assert [a["gold"] for a in bad["agents"]] == [1, 1]         # NN: never stored; DN: exception
    assert all(a["relevant"] for a in ok["agents"])
    # rarity: the block holding the exception scores highest on DN
    dn = bad["agents"][1]
    assert dn["block_score"][-1] == max(dn["block_score"])


def test_hdfs_team_rule_and_rare_select(tmp_path):
    from kvteam.bench_kvpress import team_rule
    assert team_rule("hdfs", ["0", "1"]) == (False, 1)
    assert team_rule("hdfs", ["X", "1"]) == (False, 1)
    assert team_rule("hdfs", ["0", "0"]) == (False, 0)
    assert team_rule("hdfs", ["0", "X"]) == (True, None)
    import json
    from kvteam import tasks_hdfs as H
    from kvteam.bench_kvpress import load_episodes_file, rare_select
    (tmp_path / "t.csv").write_text(HDFS_TEMPLATES)
    rows = H.parse_lines(HDFS_SAMPLE.splitlines(True), H.load_templates(str(tmp_path / "t.csv")))
    ep = H.make_hdfs_episode(0, rows, 0, len(rows), "blk_222", 1, group=1)
    (tmp_path / "e.json").write_text(json.dumps([ep]))
    E = load_episodes_file(str(tmp_path / "e.json"))[0]
    sel = rare_select(E, 2)
    dn_ids = E.meta["block_ids"][1]
    assert any("blk_222" in dn_ids[i] for i in sel[1])         # the exception block is kept
    assert sum(len(s) for s in sel) == 2


def test_hdfs_time_slice_episodes(tmp_path):
    from kvteam import tasks_hdfs as H
    (tmp_path / "t.csv").write_text(HDFS_TEMPLATES)
    rows = H.parse_lines(HDFS_SAMPLE.splitlines(True), H.load_templates(str(tmp_path / "t.csv")))
    eps = H.build_episodes(rows, {"blk_111": 5, "blk_222": 3}, {"blk_111": 0, "blk_222": 1}, 4, 6, seed=0, group=2)
    assert [e["action_gold"] for e in eps] == [1, 0, 1, 0]
    for e in eps:
        b = e["query_unit"]
        assert all(any(b in ids for ids in a["block_ids"]) for a in e["agents"])   # both sides hold the block
        assert sum(len(a["blocks"]) for a in e["agents"]) >= 2


def test_hdfs_presence_queries(tmp_path):
    from kvteam import tasks_hdfs as H
    (tmp_path / "t.csv").write_text(HDFS_TEMPLATES)
    rows = H.parse_lines(HDFS_SAMPLE.splitlines(True), H.load_templates(str(tmp_path / "t.csv")))
    ok = H.make_hdfs_episode(0, rows, 0, len(rows), "blk_111", 0, group=2)
    bad = H.make_hdfs_episode(1, rows, 0, len(rows), "blk_222", 1, group=2)
    g = lambda e: [{q["name"]: q["gold"] for q in a["queries"]} for a in e["agents"]]
    assert g(ok) == [{"done": 1, "bad": 0}, {"done": 1, "bad": 0}]
    assert g(bad) == [{"done": 0, "bad": 0}, {"done": 0, "bad": 1}]
    assert "blk_222" in bad["agents"][0]["queries"][0]["text"]


def test_hdfs_exclude_and_compose_verdict(tmp_path):
    from kvteam import tasks_hdfs as H
    from kvteam.bench_kvpress import compose_verdict
    (tmp_path / "t.csv").write_text(HDFS_TEMPLATES)
    rows = H.parse_lines(HDFS_SAMPLE.splitlines(True), H.load_templates(str(tmp_path / "t.csv")))
    eps = H.build_episodes(rows, {"blk_111": 5, "blk_222": 3}, {"blk_111": 0, "blk_222": 1}, 4, 6, seed=0, group=2,
                           exclude={"blk_222"})
    assert eps and all(e["query_unit"] == "blk_111" for e in eps)
    assert compose_verdict("1", "X") == "0"          # completion seen, no problem line
    assert compose_verdict("1", "0") == "0"
    assert compose_verdict("1", "1") == "1"
    assert compose_verdict("0", "X") == "1"          # lines about the block, no completion
    assert compose_verdict("X", "X") == "X"
    assert compose_verdict("X", "0") == "X"


def test_model_paths_run_without_grad():
    """Guard for the v0.5.3 bug: a helper inserted under @torch.no_grad() left answer_agent building autograd graphs (OOM on 8B)."""
    import inspect, torch
    from kvteam import bench_kvpress as B
    src = inspect.getsource(B)
    assert "@torch.no_grad()\ndef answer_agent(" in src
    torch.set_grad_enabled(True)
    called = {}
    @torch.no_grad()
    def probe():
        called["grad"] = torch.is_grad_enabled()
    probe(); assert called["grad"] is False
