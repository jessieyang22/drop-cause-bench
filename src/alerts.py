"""Part A. How big does a traffic drop have to be before a daily alert can see it?

Real daily traffic shapes come from Wikimedia pageviews (human traffic only,
2024-2025). Each series is thinned with a binomial draw down to a small-site
volume (333, 3,333, or 33,333 visitors a day) so the day-to-day noise matches a
site of that size while the weekly cycle and trends stay real.

Three alert rules are scored.
  dod      today < 80% of yesterday
  wow      today < 80% of the same weekday last week
  baseline today's log ratio to the median of the last 4 same weekdays is more
           than 3 robust standard deviations below zero (MAD of the prior 8 weeks)
  weekly   the same baseline test on 7-day totals, checked once a week, scored
           against a drop that lasts the whole week

"Quiet" alert rate is alerts per 30 days on the untouched series. Detection is
the share of injected one-day drops that fire the rule on that day.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VOLUMES = [100, 333, 1_000]
DROPS = [0.10, 0.20, 0.30, 0.50]
WARMUP = 84  # days of history needed before a rule is scored
RULES = ["dod", "wow", "baseline"]


def load_series(folder: str | Path) -> dict[str, np.ndarray]:
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        rows = json.loads(f.read_text())
        if len(rows) < 700:
            continue
        out[f.stem] = np.array([r["views"] for r in rows], dtype=float)
    return out


def thin(series: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray | None:
    """Scale a real series down to a median of `target` per day. None if too small."""
    med = np.median(series)
    if med < target * 1.5:  # need room so thinning adds noise, not removes it
        return None
    p = target / med
    return rng.binomial(series.astype(np.int64), p).astype(float)


def baseline_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each day, the same-weekday baseline and the robust center and spread of
    the prior 8 weeks of log ratios. Arrays are NaN before day 28 + 56."""
    n = len(x)
    base = np.full(n, np.nan)
    for t in range(28, n):
        base[t] = np.median(x[[t - 7, t - 14, t - 21, t - 28]])
    lr = np.log((x + 1) / (base + 1))
    center = np.full(n, np.nan)
    spread = np.full(n, np.nan)
    for t in range(28 + 56, n):
        h = lr[t - 56:t]
        c = np.median(h)
        center[t] = c
        spread[t] = max(1.4826 * np.median(np.abs(h - c)), 1e-6)
    return base, center, spread


def rule_fires(x: np.ndarray, t: int, rule: str, value: float | None = None, stats=None) -> bool:
    """Does `rule` alert on day t? `value` overrides x[t] (used for injected drops)."""
    v = x[t] if value is None else value
    if rule == "dod":
        return bool(x[t - 1] > 0 and v < 0.8 * x[t - 1])
    if rule == "wow":
        return bool(x[t - 7] > 0 and v < 0.8 * x[t - 7])
    if rule == "baseline":
        base, center, spread = stats if stats is not None else baseline_stats(x)
        z = (np.log((v + 1) / (base[t] + 1)) - center[t]) / spread[t]
        return bool(z < -3.0)
    raise ValueError(rule)


def weekly_stats(x: np.ndarray):
    w = np.convolve(x, np.ones(7), mode="full")[: len(x)]  # w[t] = sum x[t-6..t]
    w[:6] = np.nan
    return w, baseline_stats(np.nan_to_num(w))


def weekly_fires(w, wstats, t, value=None) -> bool:
    base, center, spread = wstats
    v = w[t] if value is None else value
    return bool((np.log((v + 1) / (base[t] + 1)) - center[t]) / spread[t] < -3.0)


def run(series: dict[str, np.ndarray], seed: int = 7, inject_per_series: int = 40) -> dict:
    rng = np.random.default_rng(seed)
    res: dict = {"volumes": {}, "n_series_total": len(series)}
    for vol in VOLUMES:
        quiet = {r: [0, 0] for r in RULES}  # alerts, days
        det = {r: {d: [0, 0] for d in DROPS} for r in RULES + ["weekly"]}
        quiet["weekly"] = [0, 0]
        used = 0
        for name, s in series.items():
            x = thin(s, vol, rng)
            if x is None:
                continue
            used += 1
            st = baseline_stats(x)
            days = range(WARMUP, len(x))
            for r in RULES:
                fires = sum(rule_fires(x, t, r, stats=st) for t in days)
                quiet[r][0] += fires
                quiet[r][1] += len(days)
            w, wst = weekly_stats(x)
            wdays = range(WARMUP + 7, len(x), 7)
            quiet["weekly"][0] += sum(weekly_fires(w, wst, t) for t in wdays)
            quiet["weekly"][1] += 7 * len(wdays)
            inj_days = rng.choice(np.arange(WARMUP, len(x)), size=inject_per_series, replace=False)
            for t in inj_days:
                for d in DROPS:
                    v = float(rng.binomial(int(x[t]), 1 - d))
                    for r in RULES:
                        det[r][d][0] += rule_fires(x, t, r, v, stats=st)
                        det[r][d][1] += 1
                    if t >= WARMUP + 7:
                        wv = float(rng.binomial(x[t - 6:t + 1].astype(np.int64), 1 - d).sum())
                        det["weekly"][d][0] += weekly_fires(w, wst, t, wv)
                        det["weekly"][d][1] += 1
        res["volumes"][str(vol)] = {
            "n_series": used,
            "quiet_alerts_per_30d": {r: 30 * a / max(n, 1) for r, (a, n) in quiet.items()},
            "detection": {r: {f"{int(d*100)}": a / max(n, 1) for d, (a, n) in det[r].items()} for r in RULES + ["weekly"]},
        }
    return res


if __name__ == "__main__":
    import sys
    s = load_series(sys.argv[1] if len(sys.argv) > 1 else "data/raw/pageviews")
    out = run(s)
    Path("results").mkdir(exist_ok=True)
    Path("results/alerts.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
