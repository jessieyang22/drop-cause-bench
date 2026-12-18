"""Part B. When conversion drops, which segment do simple attribution methods blame?

Data: UCI Online Shoppers Purchasing Intention (12,330 real e-commerce sessions,
CC BY 4.0). Each run draws two weeks of sessions (A and B) by bootstrap at a set
daily volume. In week B one segment (one value of one dimension, like
TrafficType=2) loses half of its purchases. Three ranking methods then name the
segment they think caused the drop.

  rate_drop      biggest relative drop in conversion rate (segments with 30+
                 sessions in both weeks, a common dashboard filter)
  z_score        most negative two-proportion z statistic
  lost_orders    most purchases lost to the rate change, n_B * (rate_A - rate_B)

A pure mix-shift scenario is also run. Week B sends more traffic to a
low-converting source with no change in any segment's rate. We measure how
often rate_drop still names a segment with a 20%+ "drop", and how much of the
total change a mix/rate split assigns to mix.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = ["TrafficType", "VisitorType", "Region", "Browser", "OperatingSystems"]
VOLUMES = [333, 3_333, 33_333]
METHODS = ["rate_drop", "z_score", "lost_orders"]
MIN_N = 30
DROP = 0.5


def load(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    df = pd.read_csv(path)
    codes, labels = [], []
    for d in DIMS:
        c = pd.Categorical(df[d].astype(str))
        codes.append(c.codes.astype(np.int64))
        labels.append([f"{d}={v}" for v in c.categories])
    y = df["Revenue"].astype(str).str.upper().eq("TRUE").to_numpy()
    return np.vstack(codes).T, y, labels


def eligible_targets(X: np.ndarray, y: np.ndarray, labels, min_share=0.02):
    """Segments big enough to matter (2%+ of sessions) and with purchases."""
    out = []
    n = len(y)
    for j in range(X.shape[1]):
        for k in range(len(labels[j])):
            m = X[:, j] == k
            if m.sum() / n >= min_share and y[m].sum() >= 20:
                out.append((j, k, m.sum() / n))
    return out


def seg_counts(X, y, n_levels):
    """Per (dim, level): sessions and purchases."""
    res = []
    for j, L in enumerate(n_levels):
        n = np.bincount(X[:, j], minlength=L)
        c = np.bincount(X[:, j], weights=y, minlength=L)
        res.append((n, c))
    return res


def rank(segA, segB):
    """Return the (dim, level) each method names."""
    best = {m: (None, np.inf) for m in METHODS}
    for j, ((nA, cA), (nB, cB)) in enumerate(zip(segA, segB)):
        with np.errstate(divide="ignore", invalid="ignore"):
            rA = cA / nA
            rB = cB / nB
            rel = (rB - rA) / rA
            p = (cA + cB) / (nA + nB)
            se = np.sqrt(p * (1 - p) * (1 / nA + 1 / nB))
            z = (rB - rA) / se
            lost = -(nB * (rA - rB))  # negative = more lost
        ok = (nA > 0) & (nB > 0) & np.isfinite(rA)
        ok_min = ok & (nA >= MIN_N) & (nB >= MIN_N) & (cA > 0)
        for m, score, mask in (("rate_drop", rel, ok_min), ("z_score", z, ok & np.isfinite(z)), ("lost_orders", lost, ok)):
            if mask.any():
                s = np.where(mask, score, np.inf)
                k = int(np.argmin(s))
                if s[k] < best[m][1]:
                    best[m] = ((j, k), s[k])
    return {m: v[0] for m, v in best.items()}


def two_prop_p(cA, nA, cB, nB):
    from math import erf, sqrt
    p = (cA + cB) / (nA + nB)
    se = sqrt(p * (1 - p) * (1 / nA + 1 / nB))
    z = (cB / nB - cA / nA) / se
    return 0.5 * (1 + erf(z / sqrt(2)))  # one-sided, drop


def run_injected(X, y, labels, runs=600, seed=11):
    rng = np.random.default_rng(seed)
    L = [len(l) for l in labels]
    targets = eligible_targets(X, y, labels)
    out = {"n_sessions": int(len(y)), "base_conversion": float(y.mean()), "n_targets": len(targets), "volumes": {}}
    for vol in VOLUMES:
        N = vol * 7
        hits = {m: 0 for m in METHODS}
        hits_by_share = {"small (2-10%)": {m: [0, 0] for m in METHODS}, "large (10%+)": {m: [0, 0] for m in METHODS}}
        overall_sig = 0
        for _ in range(runs):
            j, k, share = targets[rng.integers(len(targets))]
            ia = rng.integers(0, len(y), N)
            ib = rng.integers(0, len(y), N)
            XA, yA = X[ia], y[ia].astype(float)
            XB, yB = X[ib], y[ib].astype(float).copy()
            hit = (XB[:, j] == k) & (yB == 1)
            yB[hit & (rng.random(N) < DROP)] = 0
            picks = rank(seg_counts(XA, yA, L), seg_counts(XB, yB, L))
            bucket = "small (2-10%)" if share < 0.10 else "large (10%+)"
            for m in METHODS:
                ok = picks[m] == (j, k)
                hits[m] += ok
                hits_by_share[bucket][m][0] += ok
                hits_by_share[bucket][m][1] += 1
            overall_sig += two_prop_p(yA.sum(), N, yB.sum(), N) < 0.05
        out["volumes"][str(vol)] = {
            "top1": {m: hits[m] / runs for m in METHODS},
            "top1_by_share": {b: {m: a / max(n, 1) for m, (a, n) in d.items()} for b, d in hits_by_share.items()},
            "overall_drop_significant": overall_sig / runs,
        }
    return out


def mix_rate_split(nA, cA, nB, cB) -> tuple[float, float]:
    """Split the change in overall conversion into a mix part (traffic moved
    between segments) and a rate part (segments converted differently).
    mix + rate equals overall_rate_B - overall_rate_A exactly."""
    nA, cA, nB, cB = map(lambda a: np.asarray(a, float), (nA, cA, nB, cB))
    with np.errstate(divide="ignore", invalid="ignore"):
        rA = np.where(nA > 0, cA / np.where(nA > 0, nA, 1), 0.0)
        rB = np.where(nB > 0, cB / np.where(nB > 0, nB, 1), rA)
    sA, sB = nA / nA.sum(), nB / nB.sum()
    # a segment absent in A has no A rate, so its B share counts as rate change from 0
    mix = float(np.sum((sB - sA) * rA))
    rate = float(np.sum(sB * (rB - rA)))
    return mix, rate


def run_mix_shift(X, y, labels, runs=600, seed=12, boost=2.0):
    """Week B doubles the share of the lowest-converting large TrafficType. Rates unchanged."""
    rng = np.random.default_rng(seed)
    L = [len(l) for l in labels]
    j = DIMS.index("TrafficType")
    n_lvls = L[j]
    share = np.bincount(X[:, j], minlength=n_lvls) / len(y)
    conv = np.bincount(X[:, j], weights=y, minlength=n_lvls) / np.maximum(np.bincount(X[:, j], minlength=n_lvls), 1)
    big = np.where(share >= 0.05)[0]
    k = int(big[np.argmin(conv[big])])
    w = np.where(X[:, j] == k, boost, 1.0)
    w = w / w.sum()
    out = {"shifted_segment": labels[j][k], "segment_share_A": float(share[k]),
           "segment_conversion": float(conv[k]), "volumes": {}}
    for vol in VOLUMES:
        N = vol * 7
        false_lead, mix_share, total_change = 0, [], []
        for _ in range(runs):
            ia = rng.integers(0, len(y), N)
            ib = rng.choice(len(y), N, p=w)
            XA, yA, XB, yB = X[ia], y[ia].astype(float), X[ib], y[ib].astype(float)
            segA, segB = seg_counts(XA, yA, L), seg_counts(XB, yB, L)
            mix, rate = mix_rate_split(*segA[j], *segB[j])
            tot = mix + rate
            total_change.append(tot)
            if tot < 0:
                mix_share.append(mix / tot)
            # did rate_drop name something with a 20%+ relative drop?
            worst = 0.0
            for (na, ca), (nb, cb) in zip(segA, segB):
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = (cb / nb - ca / na) / (ca / na)
                m = (na >= MIN_N) & (nb >= MIN_N) & (ca > 0) & np.isfinite(rel)
                if m.any():
                    worst = min(worst, float(rel[m].min()))
            false_lead += worst <= -0.20
        out["volumes"][str(vol)] = {
            "mean_total_change_pts": 100 * float(np.mean(total_change)),
            "median_mix_share_of_drop": float(np.median(mix_share)) if mix_share else None,
            "rate_drop_false_lead": false_lead / runs,
        }
    return out


if __name__ == "__main__":
    import sys
    X, y, labels = load(sys.argv[1] if len(sys.argv) > 1 else "data/raw/online_shoppers_intention.csv")
    res = {"injected": run_injected(X, y, labels), "mix_shift": run_mix_shift(X, y, labels)}
    Path("results").mkdir(exist_ok=True)
    Path("results/rootcause.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
