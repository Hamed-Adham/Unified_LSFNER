#!/usr/bin/env python3
"""Experiment: Stage-2 Prompt Ablation (10-Card with explicit O card vs Plain-O 9-Card)."""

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
    Stage2Decider,
    compute_5way_ner,
    compute_tripartite,
    load_brat_dataset,
)
from lsf_pipeline.eval_5way import format_5way_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare 10-Card vs Plain-O Stage-2 prompts")
    parser.add_argument("--txt_dir", type=str, required=True, help="Evaluation BRAT folder (.txt + .ann)")
    parser.add_argument("--spanner_dir", type=str, default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner")
    parser.add_argument("--stage1_filter", choices=list(STAGE1_FILTER_CHOICES), default="crc_ex_nono")
    parser.add_argument("--ranker_mode", choices=["pointwise", "listwise", "rrf", "greedy_nms"], default="pointwise")
    parser.add_argument("--selection_mode", choices=["top1", "topk_margin", "keep_drop"], default="top1")
    parser.add_argument("--stage2_model", type=str, default="perplexity/pplx-decider-v1.3:free")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(Path(args.txt_dir))
    cfg = PipelineConfig(
        spanner_dir=args.spanner_dir,
        stage1_filter=args.stage1_filter,
        ranker_mode=args.ranker_mode,
        selection_mode=args.selection_mode,
        run_stage2=False,
        device=args.device,
    )
    pipe = LSFPipeline(cfg)
    selected_by_doc, _ = pipe.run_stage1_and_ranker(text_by_doc)

    dec_10 = Stage2Decider(model_name=args.stage2_model, prompt_mode="10card")
    dec_plain = Stage2Decider(model_name=args.stage2_model, prompt_mode="plain_O")

    preds_10, _ = dec_10.decide_documents(text_by_doc, selected_by_doc)
    preds_plain, _ = dec_plain.decide_documents(text_by_doc, selected_by_doc)

    m_10 = compute_5way_ner(gold_by_doc, preds_10, doc_ids)
    m_plain = compute_5way_ner(gold_by_doc, preds_plain, doc_ids)
    tri = compute_tripartite(gold_by_doc, preds_plain, preds_10, doc_ids)

    print("\n=== Stage-2 Prompt Ablation (10-Card vs Plain-O) ===")
    print(format_5way_summary(m_10, label="10card (with O card)"))
    print(format_5way_summary(m_plain, label="plain_O (no O card)"))
    print(f"Tri-Partite (10card vs plain_O): {tri}")

    out = {"10card": m_10, "plain_O": m_plain, "tripartite_10card_vs_plain_O": tri}
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved prompt ablation results to {out_p}")


if __name__ == "__main__":
    main()
