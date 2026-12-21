#!/usr/bin/env python3
"""Ablation: Greedy NMS vs Pointwise / Listwise / RRF across top1, topk_margin, and keep_drop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    Stage2Decider,
    apply_crc_filter,
    cluster_overlapping_candidates,
    compute_5way_ner,
    compute_tripartite,
    extract_candidates_from_text,
    greedy_nms,
    load_brat_dataset,
    load_ranker,
    load_spanner,
)
from lsf_pipeline.eval_5way import format_5way_summary  # noqa: E402
from lsf_pipeline.overlap_ranker import score_groups, select_from_scored_groups  # noqa: E402
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402


def _to_pred_tuples(cands: List[Dict[str, Any]]) -> List[Tuple[int, int, str]]:
    return [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in cands]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Greedy NMS vs Overlap Ranker variants")
    parser.add_argument("--txt_dir", type=str, required=True, help="Evaluation folder with .txt and .ann")
    parser.add_argument("--spanner_dir", type=str, default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner")
    parser.add_argument("--models_dir", type=str, default=str(REPO_ROOT / "models"))
    parser.add_argument("--crc_threshold", type=float, default=0.1082)
    parser.add_argument("--crc_score_key", choices=["lsf_total_prob", "prob"], default="lsf_total_prob")
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--margin_threshold", type=float, default=0.15)
    parser.add_argument("--keep_drop_threshold", type=float, default=0.50)
    parser.add_argument("--run_stage2", action="store_true", help="Also run Stage-2 10-card decider on each variant")
    parser.add_argument("--stage2_model", type=str, default="perplexity/pplx-decider-v1.3:free")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(Path(args.txt_dir))
    spanner_model, tokenizer, cfg = load_spanner(args.spanner_dir, device=device)
    max_len = int(cfg.get("max_length", 2048))

    models_dir = Path(args.models_dir)
    pt_bundle = load_ranker(models_dir / "best_pointwise_mlp.pt", device=device)
    lw_bundle = load_ranker(models_dir / "best_listwise_mlp.pt", device=device)

    score_type = "nono" if args.crc_score_key == "lsf_total_prob" else "lsf_max"
    crc_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    scored_groups_by_doc: Dict[str, List[Dict[str, Any]]] = {}

    for did in doc_ids:
        raw = extract_candidates_from_text(
            spanner_model,
            tokenizer,
            text_by_doc[did],
            max_length=max_len,
            min_score=args.crc_threshold,
            score_type=score_type,
        )
        crc_cands = apply_crc_filter(raw, threshold=args.crc_threshold, score_key=args.crc_score_key)
        crc_by_doc[did] = crc_cands
        groups = cluster_overlapping_candidates(did, crc_cands)
        scored_groups_by_doc[did] = score_groups(groups, pt_bundle=pt_bundle, lw_bundle=lw_bundle, device=device)

    variants = [
        ("greedy_nms", None, None),
        ("pointwise_top1", "pointwise", "top1"),
        ("listwise_top1", "listwise", "top1"),
        ("rrf_top1", "rrf", "top1"),
        ("pointwise_topk_margin", "pointwise", "topk_margin"),
        ("pointwise_keep_drop", "pointwise", "keep_drop"),
    ]

    stage1_preds_by_var: Dict[str, Dict[str, List[Tuple[int, int, str]]]] = {}
    selected_by_var: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    results: Dict[str, Any] = {}

    print("\n=== Stage 1.5 Ablation (5-Way NER Metrics) ===")
    for name, rmode, smode in variants:
        sel_map: Dict[str, List[Dict[str, Any]]] = {}
        pred_map: Dict[str, List[Tuple[int, int, str]]] = {}
        for did in doc_ids:
            if rmode is None:
                sel = greedy_nms(crc_by_doc[did], score_key="prob")
            else:
                sel = select_from_scored_groups(
                    scored_groups_by_doc[did],
                    ranker_mode=rmode,
                    selection_mode=smode,
                    topk=args.topk,
                    margin_threshold=args.margin_threshold,
                    keep_drop_threshold=args.keep_drop_threshold,
                )
            sel_map[did] = sel
            pred_map[did] = _to_pred_tuples(sel)
        selected_by_var[name] = sel_map
        stage1_preds_by_var[name] = pred_map

        m = compute_5way_ner(gold_by_doc, pred_map, doc_ids)
        tri = compute_tripartite(gold_by_doc, stage1_preds_by_var["greedy_nms"], pred_map, doc_ids)
        print(format_5way_summary(m, label=name) + f" | TriPartite vs NMS: {tri}")
        results[name] = {"stage1_5": m, "tripartite_vs_nms_stage1_5": tri}

    if args.run_stage2:
        decider = Stage2Decider(model_name=args.stage2_model)
        s2_preds_by_var: Dict[str, Dict[str, List[Tuple[int, int, str]]]] = {}
        print(f"\n=== Stage 2 End-to-End Ablation ({args.stage2_model}) ===")
        for name, _, _ in variants:
            s2_preds, _ = decider.decide_documents(text_by_doc, selected_by_var[name])
            s2_preds_by_var[name] = s2_preds
            m2 = compute_5way_ner(gold_by_doc, s2_preds, doc_ids)
            tri2 = compute_tripartite(gold_by_doc, s2_preds_by_var["greedy_nms"], s2_preds, doc_ids)
            print(format_5way_summary(m2, label=f"{name}+Stage2") + f" | TriPartite vs NMS+Stage2: {tri2}")
            results[name]["stage2"] = m2
            results[name]["tripartite_vs_nms_stage2"] = tri2

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved ablation results to {out_p}")


if __name__ == "__main__":
    main()
