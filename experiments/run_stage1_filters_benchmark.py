#!/usr/bin/env python3
"""
Experiment: Stage-1 Filter Benchmark (Def 1/2/3, MC5, CRC ov/ex)
Compares Raw (Before NMS) vs Greedy NMS vs Learned Overlap Ranker (Pointwise/Listwise/RRF),
and optionally evaluates Conformal Label Shortlists (`c_set`) when `--cal_dir` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    apply_cset_shortlist,
    apply_stage1_filter,
    calibrate_cset_threshold,
    cluster_overlapping_candidates,
    compute_5way_ner,
    extract_candidates_from_text,
    greedy_nms,
    greedy_nms_mc5,
    load_brat_dataset,
    load_ranker,
    load_spanner,
)
from lsf_pipeline.eval_5way import format_5way_summary  # noqa: E402
from lsf_pipeline.overlap_ranker import score_and_select_clusters  # noqa: E402
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402

DEFAULT_FILTERS = ("def1", "def2", "def3", "mc5", "crc_ov_nono", "crc_ov_margin", "crc_ex_nono")


def _to_tuples(cands: List[Dict[str, Any]]) -> List[Tuple[int, int, str]]:
    return [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in cands]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Stage-1 filters (Raw vs NMS vs Overlap Ranker)")
    parser.add_argument("--txt_dir", type=str, required=True, help="Evaluation BRAT folder (.txt + .ann)")
    parser.add_argument("--cal_dir", type=str, default=None, help="Optional calibration BRAT folder for c_set")
    parser.add_argument("--spanner_dir", type=str, default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner")
    parser.add_argument("--models_dir", type=str, default=str(REPO_ROOT / "models"))
    parser.add_argument("--ranker_mode", choices=["pointwise", "listwise", "rrf"], default="pointwise")
    parser.add_argument("--selection_mode", choices=["top1", "topk_margin", "keep_drop"], default="top1")
    parser.add_argument("--alpha_cset", type=float, default=0.05, help="Target miss budget for c_set shortlists")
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

    # Single fresh extraction at floor P(non-O) >= 0.01 covers all filters
    raw_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for did in doc_ids:
        raw_by_doc[did] = extract_candidates_from_text(
            spanner_model,
            tokenizer,
            text_by_doc[did],
            max_length=max_len,
            min_score=0.01,
            score_type="nono",
            mc_passes=5,
        )

    results: Dict[str, Any] = {"filters": {}}
    print("\n=== Stage-1 Filter Benchmark (Raw vs Greedy NMS vs Overlap Ranker) ===")
    for fname in DEFAULT_FILTERS:
        raw_preds: Dict[str, List[Tuple[int, int, str]]] = {}
        nms_preds: Dict[str, List[Tuple[int, int, str]]] = {}
        rnk_preds: Dict[str, List[Tuple[int, int, str]]] = {}

        for did in doc_ids:
            filt = apply_stage1_filter(raw_by_doc[did], filter_name=fname)
            raw_preds[did] = _to_tuples(filt)

            if fname == "mc5":
                nms_cands = greedy_nms_mc5(filt)
            else:
                nms_key = "lsf_total_prob" if fname in ("def2", "crc_ov_nono", "crc_ex_nono") else "prob"
                nms_cands = greedy_nms(filt, score_key=nms_key)
            nms_preds[did] = _to_tuples(nms_cands)

            groups = cluster_overlapping_candidates(did, filt)
            sel, _ = score_and_select_clusters(
                groups,
                pt_bundle=pt_bundle,
                lw_bundle=lw_bundle,
                ranker_mode=args.ranker_mode,
                selection_mode=args.selection_mode,
                device=device,
            )
            rnk_preds[did] = _to_tuples(sel)

        m_raw = compute_5way_ner(gold_by_doc, raw_preds, doc_ids)
        m_nms = compute_5way_ner(gold_by_doc, nms_preds, doc_ids)
        m_rnk = compute_5way_ner(gold_by_doc, rnk_preds, doc_ids)
        print(format_5way_summary(m_raw, label=f"{fname} [Raw]"))
        print(format_5way_summary(m_nms, label=f"{fname} [GreedyNMS]"))
        print(format_5way_summary(m_rnk, label=f"{fname} [{args.ranker_mode}/{args.selection_mode}]"))
        results["filters"][fname] = {"raw": m_raw, "greedy_nms": m_nms, "overlap_ranker": m_rnk}

    if args.cal_dir:
        cal_ids, cal_txt, cal_gold = load_brat_dataset(Path(args.cal_dir))
        cal_raw = {
            did: extract_candidates_from_text(
                spanner_model, tokenizer, cal_txt[did], max_length=max_len, min_score=0.01, score_type="nono", mc_passes=1
            )
            for did in cal_ids
        }
        cset_res = calibrate_cset_threshold(
            cal_ids, cal_raw, cal_gold, pool_threshold=0.1082, alpha_cset=args.alpha_cset
        )
        t_cset = cset_res.cutoff_threshold
        kept_sizes = []
        o_inc = 0
        for did in doc_ids:
            filt = apply_stage1_filter(raw_by_doc[did], filter_name="crc_ov_nono")
            with_cset = apply_cset_shortlist(filt, t_cset=t_cset)
            for c in with_cset:
                kept_sizes.append(len(c["c_set"]))
                if "O" in c["c_set"]:
                    o_inc += 1
        avg_sz = round(sum(kept_sizes) / len(kept_sizes), 2) if kept_sizes else 0.0
        o_pct = round(o_inc / len(kept_sizes) * 100.0, 1) if kept_sizes else 0.0
        results["c_set"] = {
            "alpha_cset": args.alpha_cset,
            "t_cset": t_cset,
            "kept_spans": len(kept_sizes),
            "avg_cset_size": avg_sz,
            "o_included_pct": o_pct,
        }
        print(f"\n[c_set alpha={args.alpha_cset}] t_cset={t_cset} | avg |c_set|={avg_sz} | O included={o_pct}%")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark results to {out_p}")


if __name__ == "__main__":
    main()
