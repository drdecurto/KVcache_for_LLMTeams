"""S5 placements (kvteam v0.5.5): supporting passages where intended, balanced agents, round-robin unchanged."""
import random

from kvteam.bench_longbench_team import make_owner


def _case(seed):
    rnd = random.Random(seed)
    n = rnd.randint(6, 30)
    lens = [rnd.randint(80, 400) for _ in range(n)]
    sup = sorted(rnd.sample(range(n), rnd.randint(2, 4)))
    return lens, sup


def test_roundrobin_matches_v054():
    lens, sup = _case(0)
    assert make_owner(lens, sup, "roundrobin", 2) == [k % 2 for k in range(len(lens))]
    assert make_owner(lens, sup, "roundrobin", 3) == [k % 3 for k in range(len(lens))]


def test_split_and_together_placement_and_balance():
    for seed in range(300):
        lens, sup = _case(seed)
        for mode in ("split", "together"):
            own = make_owner(lens, sup, mode, 2)
            assert len(own) == len(lens) and set(own) <= {0, 1}
            placed = [own[k] for k in sup]
            if mode == "split":
                assert placed == [j % 2 for j in range(len(sup))]
            else:
                assert set(placed) == {0}
            tot = [sum(l for l, o in zip(lens, own) if o == a) for a in (0, 1)]
            # balanced within one passage, unless the supporting passages alone already exceed it
            sup_tot = [sum(lens[k] for k in sup if own[k] == a) for a in (0, 1)]
            assert abs(tot[0] - tot[1]) <= max(max(lens), abs(sup_tot[0] - sup_tot[1]))


def test_same_passages_both_placements():
    lens, sup = _case(7)
    a, b = make_owner(lens, sup, "split", 2), make_owner(lens, sup, "together", 2)
    assert len(a) == len(b) == len(lens)
    assert len({a[k] for k in sup}) == 2 and len({b[k] for k in sup}) == 1
