#!/usr/bin/env python3
"""Calibrate finite-sample CRC threshold (crc_ov_nono / crc_ex_nono) on a .txt/.ann split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    calibrate_crc_lambda,
    compute_fnr_loss_matrix,
    extract_candidates_from_text,
    load_brat_dataset,
    load_spanner,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate CRC Stage-1 threshold on a BRAT calibration split")
    parser.add_argument("--cal_dir", type=str, required=True, help="Calibration folder with .txt and .ann files")
    parser.add_argument(
        "--spanner_dir",
        type=str,
        default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner",
    )
    parser.add_argument("--mode", choices=["overlap", "exact"], default="overlap")
    parser.add_argument("--score_key", choices=["lsf_total_prob", "prob"], default="lsf_total_prob")
    parser.add_argument("--alpha", type=float, default=0.20, help="Target FNR risk budget (e.g. 0.20)")
    parser.add_argument("--min_pre_score", type=float, default=0.001, help="Pre-filter floor before grid sweep")
    parser.add_argument("--grid_steps", type=int, default=2000)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(Path(args.cal_dir))
    spanner_model, tokenizer, cfg = load_spanner(args.spanner_dir, device=args.device)
    max_len = int(cfg.get("max_length", 2048))
    score_type = "nono" if args.score_key == "lsf_total_prob" else "lsf_max"

    cands_by_doc = {}
    for did in doc_ids:
        cands = extract_candidates_from_text(
            spanner_model,
            tokenizer,
            text_by_doc[did],
            max_length=max_len,
            min_score=args.min_pre_score,
            score_type=score_type,
            mc_passes=1,
        )
        # Drop tensors to save memory during calibration
        for c in cands:
            for k in ("span_embedding", "left_context_embedding", "right_context_embedding"):
                c.pop(k, None)
        cands_by_doc[did] = cands

    lambda_grid = np.linspace(0.0, 1.0 - args.min_pre_score, args.grid_steps)
    losses = compute_fnr_loss_matrix(
        doc_ids,
        cands_by_doc,
        gold_by_doc,
        lambda_grid=lambda_grid,
        mode=args.mode,
        score_key=args.score_key,
    )
    res = calibrate_crc_lambda(losses, lambda_grid=lambda_grid, alpha=args.alpha, B=1.0)
    summary = {
        "mode": args.mode,
        "score_key": args.score_key,
        "alpha": res.alpha,
        "n_cal": res.n_cal,
        "lambda_hat": round(res.lambda_hat, 6),
        "cutoff_threshold": res.cutoff_threshold,
        "emp_risk": round(res.emp_risk, 6),
        "crc_bound": round(res.crc_bound, 6),
        "infeasible": res.infeasible,
    }
    print(json.dumps(summary, indent=2))
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
