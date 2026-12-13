"""S6 text-message baseline (kvteam v0.5.6): summary length matches the KV budget."""
from kvteam.bench_longbench_team import text_share


def test_text_memory_matches_kv_budget():
    for team_ctx in (4000, 12000, 30000):
        for f in (0.0625, 0.03125):
            for n, head in ((2, 60), (3, 60)):
                s = text_share(f, team_ctx, n, head)
                held = n * (head + n * s)                 # every agent holds its head and all n summaries
                assert abs(held - f * team_ctx) <= n * n + 1 or s == 8


def test_floor():
    assert text_share(0.001, 1000, 2, 60) == 8
