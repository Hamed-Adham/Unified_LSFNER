#!/usr/bin/env python3
"""Score pre-extracted *_groups.pt files with Pointwise, Listwise, and RRF rankers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline.overlap_ranker import load_ranker, score_groups  # noqa: E402
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Score pre-extracted *_groups.pt file")
    parser.add_argument("--groups_pt", type=str, required=True)
    parser.add_argument("--models_dir", type=str, default=str(REPO_ROOT / "models"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_jsonl", type=str, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    models_dir = Path(args.models_dir)
    pt_bundle = load_ranker(models_dir / "best_pointwise_mlp.pt", device=device)
    lw_bundle = load_ranker(models_dir / "best_listwise_mlp.pt", device=device)

    data = torch.load(args.groups_pt, weights_only=False)
    scored = score_groups(data["groups"], pt_bundle=pt_bundle, lw_bundle=lw_bundle, device=device)

    if args.out_jsonl:
        out_p = Path(args.out_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for g in scored:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        print(f"Saved {len(scored)} scored groups to {out_p}")
    else:
        print(json.dumps(scored[:3], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
