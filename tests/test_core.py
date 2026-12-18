import numpy as np

import alerts
import rootcause


def test_thin_hits_target_median():
    rng = np.random.default_rng(0)
    s = np.full(400, 10_000.0)
    x = alerts.thin(s, 333, rng)
    assert abs(np.median(x) - 333) < 15
    assert alerts.thin(np.full(400, 400.0), 333, rng) is None  # too small to thin


def test_simple_rules():
    x = np.full(120, 100.0)
    assert alerts.rule_fires(x, 100, "dod", value=70)
    assert not alerts.rule_fires(x, 100, "dod", value=90)
    assert alerts.rule_fires(x, 100, "wow", value=79)


def test_baseline_rule_quiet_on_noise_and_fires_on_big_drop():
    rng = np.random.default_rng(1)
    x = rng.poisson(333, 400).astype(float)
    st = alerts.baseline_stats(x)
    quiet = sum(alerts.rule_fires(x, t, "baseline", stats=st) for t in range(alerts.WARMUP, 400))
    assert quiet <= 5  # 3 robust SDs on pure Poisson noise
    assert alerts.rule_fires(x, 300, "baseline", value=150, stats=st)


def test_rank_finds_clean_injected_segment():
    rng = np.random.default_rng(2)
    n = 20_000
    X = np.column_stack([rng.integers(0, 4, n), rng.integers(0, 3, n)])
    y = (rng.random(n) < 0.2).astype(float)
    yB = y.copy()
    yB[(X[:, 0] == 2) & (y == 1)] = 0  # segment dim0=2 stops converting
    segA = rootcause.seg_counts(X, y, [4, 3])
    segB = rootcause.seg_counts(X, yB, [4, 3])
    picks = rootcause.rank(segA, segB)
    assert all(p == (0, 2) for p in picks.values())


def test_mix_rate_split_is_exact():
    nA, cA = [100, 300, 50], [20, 30, 1]
    nB, cB = [60, 400, 0], [15, 36, 0]
    mix, rate = rootcause.mix_rate_split(nA, cA, nB, cB)
    total = sum(cB) / sum(nB) - sum(cA) / sum(nA)
    assert abs((mix + rate) - total) < 1e-12
    # pure mix: same rates, different shares -> rate part is zero
    mix, rate = rootcause.mix_rate_split([100, 100], [10, 50], [50, 150], [5, 75])
    assert abs(rate) < 1e-12 and mix > 0
