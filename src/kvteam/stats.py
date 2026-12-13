from __future__ import annotations

import math
import random
from typing import Sequence, Tuple


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """-> (p, lo, hi) Wilson score interval."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 2000,
                     seed: int = 0) -> Tuple[float, float, float]:
    """Mean of (a - b) over paired episodes with a 95 % percentile interval."""
    assert len(a) == len(b) and len(a) > 0
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(d) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]
