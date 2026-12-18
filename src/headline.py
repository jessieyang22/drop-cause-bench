"""Turn results/*.json into the exact strings the README quotes (results/headline.json)."""
import json
from pathlib import Path


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build(res_dir: str | Path = "results") -> dict[str, str]:
    a = json.loads((Path(res_dir) / "alerts.json").read_text())
    r = json.loads((Path(res_dir) / "rootcause.json").read_text())
    h: dict[str, str] = {}
    h["n_wiki_series"] = str(a["n_series_total"])
    for vol, v in a["volumes"].items():
        h[f"a{vol}_n_series"] = str(v["n_series"])
        for rule, q in v["quiet_alerts_per_30d"].items():
            h[f"a{vol}_quiet_{rule}"] = f"{q:.2f}"
        for rule, det in v["detection"].items():
            for d, x in det.items():
                h[f"a{vol}_det_{rule}_{d}"] = pct(x)
    inj = r["injected"]
    h["n_sessions"] = f"{inj['n_sessions']:,}"
    h["base_conversion"] = pct(inj["base_conversion"])
    h["n_targets"] = str(inj["n_targets"])
    for vol, v in inj["volumes"].items():
        for m, x in v["top1"].items():
            h[f"r{vol}_top1_{m}"] = pct(x)
        for b, d in v["top1_by_share"].items():
            key = "small" if b.startswith("small") else "large"
            for m, x in d.items():
                h[f"r{vol}_{key}_{m}"] = pct(x)
        h[f"r{vol}_overall_sig"] = pct(v["overall_drop_significant"])
    mx = r["mix_shift"]
    h["mix_segment"] = mx["shifted_segment"]
    h["mix_seg_share"] = pct(mx["segment_share_A"])
    h["mix_seg_conv"] = pct(mx["segment_conversion"])
    for vol, v in mx["volumes"].items():
        h[f"m{vol}_total_change_pts"] = f"{v['mean_total_change_pts']:.2f}"
        h[f"m{vol}_mix_share"] = pct(v["median_mix_share_of_drop"])
        h[f"m{vol}_false_lead"] = pct(v["rate_drop_false_lead"])
    return h


if __name__ == "__main__":
    h = build()
    Path("results/headline.json").write_text(json.dumps(h, indent=1))
    for k, v in h.items():
        print(f"{k:32s} {v}")
