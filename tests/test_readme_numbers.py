"""Fails if the README's numbers drift from what the code wrote to results/."""
import json
import re

from conftest import ROOT

import headline

# every key the README quotes, by name
README_KEYS = [
    "n_wiki_series", "a333_n_series", "a100_n_series", "a1000_n_series",
    *[f"a333_quiet_{r}" for r in ["dod", "wow", "baseline", "weekly"]],
    *[f"a333_det_{r}_{d}" for r in ["dod", "wow", "baseline", "weekly"] for d in ["10", "20", "30", "50"]],
    "a100_quiet_dod", "a100_quiet_baseline", "a100_det_baseline_20", "a1000_det_baseline_20",
    "n_sessions", "base_conversion", "n_targets",
    *[f"r{v}_{k}" for v in ["333", "3333", "33333"] for k in ["overall_sig", "top1_rate_drop", "top1_z_score", "top1_lost_orders"]],
    "r333_small_z_score", "r333_large_z_score", "r333_large_rate_drop", "r333_small_lost_orders",
    "mix_segment", "mix_seg_share", "mix_seg_conv",
    "m333_false_lead", "m3333_false_lead", "m333_mix_share", "m3333_mix_share", "m333_total_change_pts",
]
# decimals in the README that are settings, not results
SETTINGS = {"1.5", "3.12", "4.0"}  # thinning floor, python version, CC BY 4.0


def test_headline_file_is_current():
    saved = json.loads((ROOT / "results/headline.json").read_text())
    assert saved == headline.build(ROOT / "results")


def test_readme_quotes_every_key():
    readme = (ROOT / "README.md").read_text()
    h = headline.build(ROOT / "results")
    missing = [k for k in README_KEYS if h[k].lstrip("-") not in readme]
    assert not missing, missing


def test_no_stray_decimals_in_readme():
    readme = (ROOT / "README.md").read_text()
    h = headline.build(ROOT / "results")
    allowed = {v.lstrip("-").rstrip("%") for v in h.values()} | SETTINGS
    found = re.findall(r"(?<![\w.])(\d+\.\d+)", readme)
    stray = sorted(set(f for f in found if f not in allowed))
    assert not stray, stray
