#!/usr/bin/env python3
"""Main CLI for the Two-Stage LSF NER Pipeline (SpanNER -> CRC -> Overlap Ranker -> 10-Card Stage 2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    LSFPipeline,
    PipelineConfig,
    STAGE1_FILTER_CHOICES,
    compute_5way_ner,
    load_brat_dataset,
)
from lsf_pipeline.eval_5way import format_5way_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Two-Stage LSF NER Pipeline")
    parser.add_argument("--txt_dir", type=str, default=None, help="Directory of .txt (and optional .ann) files")
    parser.add_argument("--text", type=str, default=None, help="Single raw text string")
    parser.add_argument(
        "--spanner_dir",
        type=str,
        default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner",
        help="Local SpanNER checkpoint directory or HuggingFace repo ID",
    )
    parser.add_argument("--models_dir", type=str, default=str(REPO_ROOT / "models"))
    parser.add_argument("--cards_path", type=str, default=str(REPO_ROOT / "configs" / "lsf_category_cards.json"))
    parser.add_argument("--device", type=str, default=None, help="cuda | mps | cpu (auto if omitted)")

    # Stage 1 & Filter
    parser.add_argument(
        "--stage1_filter",
        choices=list(STAGE1_FILTER_CHOICES),
        default="crc_ov_nono",
        help="Stage-1 filter rule: Def 1/2/3, MC5, CRC (ov/ex nono/tau/margin), or custom",
    )
    parser.add_argument(
        "--crc_threshold",
        type=float,
        default=None,
        help="Optional threshold override for CRC / Def 2 / Def 3 / custom",
    )
    parser.add_argument("--crc_score_key", choices=["lsf_total_prob", "prob"], default="lsf_total_prob")
    parser.add_argument("--mc_passes", type=int, default=5)

    # Stage 1.5 Overlap Ranker
    parser.add_argument(
        "--ranker_mode",
        choices=["pointwise", "listwise", "rrf", "greedy_nms", "none"],
        default="pointwise",
    )
    parser.add_argument("--selection_mode", choices=["top1", "topk_margin", "keep_drop"], default="top1")
    parser.add_argument("--topk", type=int, default=2, help="Max spans per cluster for topk_margin mode")
    parser.add_argument("--margin_threshold", type=float, default=0.15, help="Score margin for topk_margin mode")
    parser.add_argument("--keep_drop_threshold", type=float, default=0.50, help="Min pointwise_score for keep_drop mode")

    # Stage 2
    parser.add_argument("--no_stage2", action="store_true", help="Skip Stage-2 API calls and output Stage-1.5 only")
    parser.add_argument("--stage2_model", type=str, default="perplexity/pplx-decider-v1.3:free")
    parser.add_argument(
        "--stage2_prompt",
        choices=["10card", "plain_O"],
        default="10card",
        help="10card = 9 LSF cards + explicit O card; plain_O = 9 LSF cards + plain O option",
    )
    parser.add_argument("--stage2_workers", type=int, default=4)
    parser.add_argument("--enable_fallback", action="store_true")

    parser.add_argument("--out_json", type=str, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    if not args.txt_dir and not args.text:
        raise SystemExit("Provide either --txt_dir or --text")

    if args.txt_dir:
        doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(Path(args.txt_dir))
    else:
        doc_ids = ["input_text"]
        text_by_doc = {"input_text": args.text}
        gold_by_doc = {}

    cfg = PipelineConfig(
        spanner_dir=args.spanner_dir,
        models_dir=Path(args.models_dir),
        cards_path=Path(args.cards_path),
        device=args.device,
        stage1_filter=args.stage1_filter,
        crc_threshold=args.crc_threshold,
        crc_score_key=args.crc_score_key,
        mc_passes=args.mc_passes,
        ranker_mode=args.ranker_mode,
        selection_mode=args.selection_mode,
        topk=args.topk,
        margin_threshold=args.margin_threshold,
        keep_drop_threshold=args.keep_drop_threshold,
        run_stage2=not args.no_stage2,
        stage2_model=args.stage2_model,
        stage2_prompt=args.stage2_prompt,
        stage2_workers=args.stage2_workers,
        stage2_enable_fallback=args.enable_fallback,
    )

    pipeline = LSFPipeline(cfg)
    result = pipeline.run(text_by_doc)

    has_gold = any(gold_by_doc.get(d) for d in doc_ids)
    if has_gold:
        if "stage1_predictions" in result:
            s1_m = compute_5way_ner(gold_by_doc, result["stage1_predictions"], doc_ids)
            print(format_5way_summary(s1_m, label=f"Stage1.5 ({args.ranker_mode}/{args.selection_mode})"))
            result["metrics_stage1_5"] = s1_m
        final_m = compute_5way_ner(gold_by_doc, result["predictions"], doc_ids)
        lbl = f"Final ({'Stage2' if not args.no_stage2 else args.ranker_mode})"
        print(format_5way_summary(final_m, label=lbl))
        result["metrics_final"] = final_m

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        # Drop large tensor embeddings before JSON serialization
        for cands in result.get("stage1_selected", {}).values():
            for c in cands:
                for k in ("span_embedding", "left_context_embedding", "right_context_embedding"):
                    c.pop(k, None)
        out_p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved results to {out_p}")
    elif not has_gold:
        print(json.dumps(result["predictions"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
