#!/usr/bin/env python3
"""10,000-Resample Paired Scene Bootstrap Matrix Evaluator for PoseFree-TTT-3DGS v5 6-Arm Ablation."""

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
        "n": int(n),
        "mean": round(float(diffs.mean()), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "win_rate_pct": round(float((diffs > 0).mean() * 100.0), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=3500)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    variants = ["deltasplat_repro", "no_probe", "no_moments", "no_3d_precond", "no_pose_cov", "full"]
    key = f"k={args.k}"

    loaded = {}
    for var in variants:
        p = args.ablation_dir / var / f"val_per_scene_{var}_step{args.step}.json"
        if p.exists():
            data = json.loads(p.read_text())["per_scene"]
            loaded[var] = {r["scene"]: r for r in data}

    assert "full" in loaded, "Missing 'full' per-scene JSON!"
    common = sorted(set.intersection(*(set(m.keys()) for m in loaded.values())))
    full_map = loaded["full"]
    p_full = np.array([full_map[s][key]["psnr"] for s in common])
    l_full = np.array([full_map[s][key]["lpips"] for s in common])
    p_yono = np.array([full_map[s]["k=0"]["psnr"] for s in common])
    l_yono = np.array([full_map[s]["k=0"]["lpips"] for s in common])

    report = {"n_common_scenes": len(common), "step": args.step, "k": args.k, "variants": {}}
    for var, m in loaded.items():
        pv = np.array([m[s][key]["psnr"] for s in common])
        sv = np.array([m[s][key]["ssim"] for s in common])
        lv = np.array([m[s][key]["lpips"] for s in common])
        rv = np.array([m[s][key]["rre_deg"] for s in common])
        cv = np.array([m[s][key]["ctx_psnr"] for s in common])
        entry = {
            "psnr": round(float(pv.mean()), 4),
            "ssim": round(float(sv.mean()), 4),
            "lpips": round(float(lv.mean()), 4),
            "ctx_psnr": round(float(cv.mean()), 4),
            "rre_deg": round(float(rv.mean()), 4),
            "vs_yonosplat_psnr": paired_bootstrap(pv - p_yono),
            "vs_yonosplat_lpips": paired_bootstrap(lv - l_yono),
        }
        if var != "full":
            entry["full_minus_variant_psnr"] = paired_bootstrap(p_full - pv)
            entry["full_minus_variant_lpips"] = paired_bootstrap(l_full - lv)
        report["variants"][var] = entry

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
