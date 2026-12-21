#!/usr/bin/env python3
"""Experiment: CRC Risk-Budget Sweep (alpha = 0.05..0.30) & Reverse CRC evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    apply_crc_filter,
    calibrate_crc_lambda,
    cluster_overlapping_candidates,
    compute_5way_ner,
    compute_fnr_loss_matrix,
    extract_candidates_from_text,
    greedy_nms,
    load_brat_dataset,
    load_ranker,
    load_spanner,
)
from lsf_pipeline.eval_5way import format_5way_summary  # noqa: E402
from lsf_pipeline.overlap_ranker import score_and_select_clusters  # noqa: E402
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402


def _to_tuples(cands: List[Dict[str, Any]]) -> List[Tuple[int, int, str]]:
    return [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in cands]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep CRC alpha budgets on cal_dir and evaluate on eval_dir")
    parser.add_argument("--cal_dir", type=str, required=True, help="Calibration BRAT split (e.g. lsf200_cal160 or val400)")
    parser.add_argument("--eval_dir", type=str, required=True, help="Evaluation BRAT split (e.g. lsf200_test)")
    parser.add_argument("--spanner_dir", type=str, default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner")
    parser.add_argument("--models_dir", type=str, default=str(REPO_ROOT / "models"))
    parser.add_argument("--mode", choices=["overlap", "exact"], default="overlap")
    parser.add_argument("--score_key", choices=["lsf_total_prob", "prob"], default="lsf_total_prob")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    parser.add_argument("--ranker_mode", choices=["pointwise", "listwise", "rrf", "greedy_nms"], default="pointwise")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    cal_ids, cal_txt, cal_gold = load_brat_dataset(Path(args.cal_dir))
    ev_ids, ev_txt, ev_gold = load_brat_dataset(Path(args.eval_dir))

    spanner_model, tokenizer, cfg = load_spanner(args.spanner_dir, device=device)
    max_len = int(cfg.get("max_length", 2048))
    score_type = "nono" if args.score_key == "lsf_total_prob" else "lsf_max"

    pt_bundle = lw_bundle = None
    if args.ranker_mode != "greedy_nms":
        models_dir = Path(args.models_dir)
        if args.ranker_mode in ("pointwise", "rrf"):
            pt_bundle = load_ranker(models_dir / "best_pointwise_mlp.pt", device=device)
        if args.ranker_mode in ("listwise", "rrf"):
            lw_bundle = load_ranker(models_dir / "best_listwise_mlp.pt", device=device)

    cal_cands = {
        did: extract_candidates_from_text(
            spanner_model, tokenizer, cal_txt[did], max_length=max_len, min_score=0.001, score_type=score_type, mc_passes=1
        )
        for did in cal_ids
    }
    ev_cands = {
        did: extract_candidates_from_text(
            spanner_model, tokenizer, ev_txt[did], max_length=max_len, min_score=0.001, score_type=score_type, mc_passes=5
        )
        for did in ev_ids
    }

    lambda_grid = np.linspace(0.0, 0.999, 2000)
    losses = compute_fnr_loss_matrix(cal_ids, cal_cands, cal_gold, lambda_grid, mode=args.mode, score_key=args.score_key)

    sweep_results = []
    print(f"\n=== CRC Budget Sweep ({args.mode}, {args.score_key}, ranker={args.ranker_mode}) ===")
    for alpha in args.alphas:
        cal_res = calibrate_crc_lambda(losses, lambda_grid, alpha=alpha, B=1.0)
        thr = cal_res.cutoff_threshold
        preds: Dict[str, List[Tuple[int, int, str]]] = {}
        for did in ev_ids:
            kept = apply_crc_filter(ev_cands[did], threshold=thr, score_key=args.score_key)
            if args.ranker_mode == "greedy_nms":
                sel = greedy_nms(kept, score_key=args.score_key)
            else:
                groups = cluster_overlapping_candidates(did, kept)
                sel, _ = score_and_select_clusters(
                    groups, pt_bundle=pt_bundle, lw_bundle=lw_bundle, ranker_mode=args.ranker_mode, device=device
                )
            preds[did] = _to_tuples(sel)
        m = compute_5way_ner(ev_gold, preds, ev_ids)
        print(format_5way_summary(m, label=f"alpha={alpha:.2f} (thr={thr:.4f})"))
        sweep_results.append({"alpha": alpha, "threshold": thr, "cal_emp_risk": cal_res.emp_risk, "metrics": m})

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(sweep_results, indent=2), encoding="utf-8")
        print(f"\nSaved sweep results to {out_p}")


if __name__ == "__main__":
    main()
