#!/usr/bin/env python3
"""Download a clean subset of preprocessed RealEstate10K `.torch` chunks from HuggingFace."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download RE10K .torch chunks")
    parser.add_argument("--repo-id", type=str, default="lhmd/re10k_torch")
    parser.add_argument("--out-dir", type=Path, default=Path("data/re10k"))
    parser.add_argument("--train-chunks", type=int, default=8)
    parser.add_argument("--test-chunks", type=int, default=2)
    args = parser.parse_args()

    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    api = HfApi(endpoint=endpoint)
    files = api.list_repo_files(args.repo_id, repo_type="dataset")
    train_files = sorted([f for f in files if f.startswith("train/") and f.endswith(".torch")])[: args.train_chunks]
    test_files = sorted([f for f in files if f.startswith("test/") and f.endswith(".torch")])[: args.test_chunks]

    print(f"[download_re10k] Endpoint={endpoint} | Downloading {len(train_files)} train + {len(test_files)} test chunks")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for rel in train_files + test_files:
        dst = args.out_dir / rel
        if dst.exists() and dst.stat().st_size > 0:
            print(f"  [skip] {rel}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        local_p = hf_hub_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            filename=rel,
            local_dir=str(args.out_dir),
            endpoint=endpoint,
        )
        print(f"  [ok] {rel} -> {local_p}")


if __name__ == "__main__":
    main()
