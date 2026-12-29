#!/usr/bin/env python3
"""Paired scene-level bootstrap comparison between two v3 DDP metric JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def paired_bootstrap(diffs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare_eval(eval_b: dict, eval_a: dict, label: str, k_key: str = "k=6") -> None:
    map_b = {r["scene"]: r for r in eval_b["per_scene"]}
    map_a = {r["scene"]: r for r in eval_a["per_scene"]}
    common = sorted(set(map_b.keys()) & set(map_a.keys()))
    assert len(common) > 0, f"No overlapping scenes for {label}"

    print(f"\n=== {label} (N={len(common)} paired scenes, {k_key}) ===")
    for metric in ("psnr", "ssim", "lpips"):
        vb = np.array([map_b[s][k_key][metric] for s in common], dtype=np.float64)
        va = np.array([map_a[s][k_key][metric] for s in common], dtype=np.float64)
        v0 = np.array([map_b[s]["k=0"][metric] for s in common], dtype=np.float64)

        mb, lb, ub = paired_bootstrap(vb - va)
        m0, l0, u0 = paired_bootstrap(vb - v0)
        win_frac = float((vb > va).mean()) if metric != "lpips" else float((vb < va).mean())
        print(
            f"  {metric.upper():5s} | k=0: {v0.mean():.4f} | Reset(A): {va.mean():.4f} | Persist(B): {vb.mean():.4f} "
            f"| B-A: {mb:+.4f} [{lb:+.4f}, {ub:+.4f}] (win={win_frac*100:.1f}%) "
            f"| B-k0: {m0:+.4f} [{l0:+.4f}, {u0:+.4f}]"
        )

    print("  Loop progression (Persistent B):")
    for k, vals in eval_b["loops"].items():
        print(f"    {k}: PSNR={vals['psnr']:.4f}  SSIM={vals['ssim']:.4f}  LPIPS={vals['lpips']:.4f}  Comp={vals['composite']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired 95% scene-bootstrap comparison for v3 arms")
    parser.add_argument("--arm-b", type=Path, required=True, help="Primary arm metrics JSON (e.g. persistent)")
    parser.add_argument("--arm-a", type=Path, required=True, help="Baseline arm metrics JSON (e.g. reset)")
    parser.add_argument("--step", type=int, default=None, help="Specific step to compare (default: latest common)")
    args = parser.parse_args()

    hb = {e["step"]: e for e in json.loads(args.arm_b.read_text())}
    ha = {e["step"]: e for e in json.loads(args.arm_a.read_text())}
    common_steps = sorted(set(hb.keys()) & set(ha.keys()))
    step = args.step if args.step is not None else common_steps[-1]
    print(f"Comparing step={step} | B={args.arm_b.name} vs A={args.arm_a.name}")

    compare_eval(hb[step]["dev_eval"], ha[step]["dev_eval"], label="Disjoint Dev Set")
    if "locked_eval" in hb[step] and "locked_eval" in ha[step]:
        compare_eval(hb[step]["locked_eval"], ha[step]["locked_eval"], label="Locked-20 Confirmation Set")
    if "latency" in hb[step]:
        print("\nWarm Inference Latency Profile (B):", json.dumps(hb[step]["latency"]))


if __name__ == "__main__":
    main()
