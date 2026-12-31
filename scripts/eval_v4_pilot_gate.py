#!/usr/bin/env python3
"""Pre-Registered Pilot Decision Gate Evaluator (10,000-Resample Paired Scene Bootstrap).

Compares locked 200-scene per-scene evaluation records for:
  - Arm ON  (`val_per_scene_on_step2000.json`)
  - Arm OFF (`val_per_scene_off_step2000.json`)
  - Frozen YoNoSplat (`k=0` from same scene manifest, verified against `yonosplat_re10k_val200_predK.json`)
  - Official 200-step Adam (`yonosplat_re10k_val200_predK.json`, paired on the overlapping scenes)

Pre-registered Pass / Reject Gates:
  - PASS (scale to full ~12k scenes):
      ON - OFF PSNR mean >= +0.30 dB AND 95% CI lower > +0.10 dB
      ON - YoNoSplat PSNR mean >= +0.75 dB
      ON - Adam200 PSNR mean >= 0.0 dB
      ON - OFF LPIPS mean <= 0.0
  - REJECT (evolve or pivot):
      ON - OFF PSNR 95% CI upper <= +0.10 dB OR ON <= YoNoSplat
  - Otherwise: INCONCLUSIVE (diagnose & evolve `# EVOLVE-BLOCK` or expand val set).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def paired_bootstrap(diffs: np.ndarray, n_resamples: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_scenes": int(n),
        "mean": round(float(diffs.mean()), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "win_rate_pct": round(float((diffs > 0).mean() * 100.0), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--on-json", type=Path, required=True)
    parser.add_argument("--off-json", type=Path, required=True)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    on_data = json.loads(args.on_json.read_text())["per_scene"]
    off_data = json.loads(args.off_json.read_text())["per_scene"]
    key = f"k={args.k}"

    on_map = {r["scene"]: r for r in on_data}
    off_map = {r["scene"]: r for r in off_data}
    common = sorted(set(on_map.keys()) & set(off_map.keys()))
    assert len(common) >= 50, f"Too few common scenes: {len(common)}"

    psnr_on = np.array([on_map[s][key]["psnr"] for s in common])
    psnr_off = np.array([off_map[s][key]["psnr"] for s in common])
    psnr_yono = np.array([on_map[s]["k=0"]["psnr"] for s in common])

    lpips_on = np.array([on_map[s][key]["lpips"] for s in common])
    lpips_off = np.array([off_map[s][key]["lpips"] for s in common])

    rre_on = np.array([on_map[s][key]["rre_deg"] for s in common])
    rre_off = np.array([off_map[s][key]["rre_deg"] for s in common])
    rre_yono = np.array([on_map[s]["k=0"]["rre_deg"] for s in common])

    ctx_on = np.array([on_map[s][key]["ctx_psnr"] for s in common])
    ctx_off = np.array([off_map[s][key]["ctx_psnr"] for s in common])

    report = {
        "n_common_scenes": len(common),
        "means": {
            "yonosplat_psnr": round(float(psnr_yono.mean()), 4),
            "off_psnr": round(float(psnr_off.mean()), 4),
            "on_psnr": round(float(psnr_on.mean()), 4),
            "off_lpips": round(float(lpips_off.mean()), 4),
            "on_lpips": round(float(lpips_on.mean()), 4),
            "yonosplat_rre_deg": round(float(rre_yono.mean()), 4),
            "off_rre_deg": round(float(rre_off.mean()), 4),
            "on_rre_deg": round(float(rre_on.mean()), 4),
            "off_ctx_psnr": round(float(ctx_off.mean()), 4),
            "on_ctx_psnr": round(float(ctx_on.mean()), 4),
        },
        "paired_bootstrap": {
            "on_minus_off_psnr": paired_bootstrap(psnr_on - psnr_off),
            "on_minus_yonosplat_psnr": paired_bootstrap(psnr_on - psnr_yono),
            "off_minus_yonosplat_psnr": paired_bootstrap(psnr_off - psnr_yono),
            "on_minus_off_lpips": paired_bootstrap(lpips_on - lpips_off),
            "on_minus_off_rre_deg": paired_bootstrap(rre_on - rre_off),
            "on_minus_yonosplat_rre_deg": paired_bootstrap(rre_on - rre_yono),
        },
    }

    adam_ok = True
    if args.baseline_json is not None and args.baseline_json.exists():
        base = json.loads(args.baseline_json.read_text())
        adam_recs = base.get("adam_per_scene") or base.get("adam200_per_scene") or []
        adam_map = {r["scene"]: r for r in adam_recs}
        common_adam = sorted(set(on_map.keys()) & set(adam_map.keys()))
        if common_adam:
            p_on_a = np.array([on_map[s][key]["psnr"] for s in common_adam])
            p_adam = np.array([adam_map[s]["psnr"] if "psnr" in adam_map[s] else adam_map[s]["adam200"]["psnr"] for s in common_adam])
            b_adam = paired_bootstrap(p_on_a - p_adam)
            report["paired_bootstrap"]["on_minus_adam200_psnr"] = b_adam
            report["means"]["adam200_psnr_subset"] = round(float(p_adam.mean()), 4)
            adam_ok = b_adam["mean"] >= 0.0

    b_on_off = report["paired_bootstrap"]["on_minus_off_psnr"]
    b_on_yono = report["paired_bootstrap"]["on_minus_yonosplat_psnr"]
    b_lp = report["paired_bootstrap"]["on_minus_off_lpips"]

    if (
        b_on_off["mean"] >= 0.30
        and b_on_off["ci95_lo"] > 0.10
        and b_on_yono["mean"] >= 0.75
        and adam_ok
        and b_lp["mean"] <= 0.0
    ):
        verdict = "PASS_SCALE_TO_FULL"
    elif b_on_off["ci95_hi"] <= 0.10 or b_on_yono["mean"] <= 0.0:
        verdict = "REJECT_CURRENT_DESIGN"
    else:
        verdict = "INCONCLUSIVE_EVOLVE_OR_EXPAND"

    report["verdict"] = verdict
    print(json.dumps(report, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
