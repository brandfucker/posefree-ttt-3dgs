#!/usr/bin/env python3
"""Polite idle GPU/NPU selector for shared multi-GPU clusters.

Ensures we never launch jobs onto GPUs currently running other users' workloads.
Usage:
    python scripts/check_gpu_idle.py --min-free-gb 30 --max-util 15
    export CUDA_VISIBLE_DEVICES=$(python scripts/check_gpu_idle.py --format csv --count 4)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys


def query_nvidia(min_free_gb: float, max_util: float) -> list[dict]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        idx = int(parts[0])
        used_gb = float(parts[2]) / 1024.0
        free_gb = float(parts[3]) / 1024.0
        total_gb = float(parts[4]) / 1024.0
        util = float(parts[5])
        idle = (free_gb >= min_free_gb) and (util <= max_util)
        gpus.append(
            {
                "index": idx,
                "name": parts[1],
                "used_gb": used_gb,
                "free_gb": free_gb,
                "total_gb": total_gb,
                "util": util,
                "idle": idle,
            }
        )
    return gpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Find idle GPUs without disturbing other users.")
    parser.add_argument("--min-free-gb", type=float, default=30.0)
    parser.add_argument("--max-util", type=float, default=15.0)
    parser.add_argument("--count", type=int, default=0, help="Max number of idle GPUs to return (0 = all)")
    parser.add_argument("--format", choices=["table", "csv"], default="table")
    args = parser.parse_args()

    if not shutil.which("nvidia-smi"):
        print("nvidia-smi not found on this host.", file=sys.stderr)
        sys.exit(2)

    gpus = query_nvidia(args.min_free_gb, args.max_util)
    idle_ids = [g["index"] for g in gpus if g["idle"]]
    if args.count > 0:
        idle_ids = idle_ids[: args.count]

    if args.format == "csv":
        if not idle_ids:
            sys.exit(1)
        print(",".join(map(str, idle_ids)))
        return

    for g in gpus:
        status = "IDLE" if g["idle"] else "BUSY"
        print(
            f"GPU {g['index']}: [{status:4s}] {g['name']} | "
            f"Free {g['free_gb']:.1f}/{g['total_gb']:.1f} GB | Util {g['util']:.0f}%"
        )
    print(f"\nRecommended CUDA_VISIBLE_DEVICES: {','.join(map(str, idle_ids)) if idle_ids else 'NONE (all GPUs busy)'}")
    sys.exit(0 if idle_ids else 1)


if __name__ == "__main__":
    main()
