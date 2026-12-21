#!/usr/bin/env python3
"""
Fresh Stage-1 Raw Pool Ceiling vs. GreedyNMS Audit across all 5 Stage-1 filters
(`def3`, `def2`, `mc5`, `crc_ov_nono`, `crc_ex_nono`) on `lsf200_test` (OOD) and `val400` (ID).

Measures for every pool:
  1. Raw Pool Ceiling: total spans, Exact GT covered (IoU=1.0), High-Overlap GT covered (IoU>0.7),
     Any-Overlap GT covered (IoU>0), Missed GTs, Raw Pure-FP spans, Raw Fragment spans.
  2. GreedyNMS Effect: spans kept, Exact / IoU>0.7 / Any-Overlap kept & exact deltas vs Raw Ceiling,
     breakdown of Exact GTs killed by GreedyNMS (downgraded to IoU>0.7, IoU<=0.7, or completely missed),
     full 5-way NER, and normalized IoU-Credit (`Net/Span`, `Soft/Span`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    apply_stage1_filter,
    compute_5way_ner,
    compute_iou_credit,
    extract_candidates_from_text,
    greedy_nms,
    greedy_nms_mc5,
    load_brat_dataset,
    load_spanner,
)
from lsf_pipeline.overlap_ranker import char_iou  # noqa: E402
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402


def apply_pool_nms(pool: List[Dict[str, Any]], fname: str) -> List[Dict[str, Any]]:
    if fname == "mc5":
        return greedy_nms_mc5(pool)
    key = "lsf_total_prob" if fname in ("def2", "crc_ov_nono", "crc_ex_nono") else "prob"
    return greedy_nms(pool, score_key=key)


def audit_pool_set(
    docs: List[Dict[str, Any]],
    doc_ids: List[str],
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    cands_by_doc: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    total_gt = 0
    total_spans = 0
    gt_exact = 0
    gt_exact_same_lbl = 0
    gt_high70 = 0
    gt_high70_nonexact = 0
    gt_any_ov = 0
    gt_missed = 0

    span_exact = 0
    span_high70_frag = 0
    span_low_frag = 0
    span_pure_fp = 0

    pred_by_doc: Dict[str, List[Tuple[int, int, str]]] = {}
    gt_best_iou_map: Dict[Tuple[str, int], float] = {}

    for d in docs:
        did = d["doc_id"]
        golds = d["golds"]
        cands = cands_by_doc[did]
        total_gt += len(golds)
        total_spans += len(cands)
        pred_by_doc[did] = [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in cands]

        # Per-GT best coverage
        for gi, (gs, ge, gl) in enumerate(golds):
            best_iou = 0.0
            has_exact_same = False
            for c in cands:
                cs, ce, cl = int(c["start"]), int(c["end"]), str(c["predicted_label"])
                iou = char_iou(cs, ce, gs, ge)
                if iou > best_iou:
                    best_iou = iou
                if cs == gs and ce == ge and cl == gl:
                    has_exact_same = True
            gt_best_iou_map[(did, gi)] = best_iou
            if best_iou >= 1.0 - 1e-9:
                gt_exact += 1
            if has_exact_same:
                gt_exact_same_lbl += 1
            if best_iou > 0.7:
                gt_high70 += 1
                if best_iou < 1.0 - 1e-9:
                    gt_high70_nonexact += 1
            if best_iou > 0.0:
                gt_any_ov += 1
            else:
                gt_missed += 1

        # Per-span breakdown
        for c in cands:
            cs, ce = int(c["start"]), int(c["end"])
            best_iou = max((char_iou(cs, ce, gs, ge) for gs, ge, _ in golds), default=0.0)
            if best_iou >= 1.0 - 1e-9:
                span_exact += 1
            elif best_iou > 0.7:
                span_high70_frag += 1
            elif best_iou > 0.0:
                span_low_frag += 1
            else:
                span_pure_fp += 1

    m5 = compute_5way_ner(gold_by_doc, pred_by_doc, doc_ids)
    ic = compute_iou_credit(gold_by_doc, pred_by_doc, doc_ids)
    tp = ic["total_pred"]
    ic["net_per_span"] = round(ic["net_iou_credit"] / tp, 4) if tp else 0.0
    ic["soft_per_span"] = round(ic["sum_iou_credit"] / tp, 4) if tp else 0.0

    return {
        "total_gt": total_gt,
        "total_spans": total_spans,
        "gt_exact": gt_exact,
        "gt_exact_pct": round(gt_exact / total_gt * 100, 2) if total_gt else 0.0,
        "gt_exact_same_lbl": gt_exact_same_lbl,
        "gt_high70": gt_high70,
        "gt_high70_pct": round(gt_high70 / total_gt * 100, 2) if total_gt else 0.0,
        "gt_high70_nonexact": gt_high70_nonexact,
        "gt_any_ov": gt_any_ov,
        "gt_any_ov_pct": round(gt_any_ov / total_gt * 100, 2) if total_gt else 0.0,
        "gt_missed": gt_missed,
        "span_exact": span_exact,
        "span_high70_frag": span_high70_frag,
        "span_low_frag": span_low_frag,
        "span_pure_fp": span_pure_fp,
        "five_way": m5,
        "iou_credit": ic,
        "_gt_best_iou": gt_best_iou_map,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fresh Stage-1 Raw Ceiling vs GreedyNMS Audit")
    parser.add_argument("--spanner_dir", type=str, default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner")
    parser.add_argument("--lsf200_test_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/test"))
    parser.add_argument("--val400_dir", type=str, default=str(REPO_ROOT / "data/400Abstracts/reviewed_balanced/val"))
    parser.add_argument("--out_json", type=str, default=str(REPO_ROOT / "reports/STAGE1_RAW_VS_GREEDYNMS_AUDIT.json"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = resolve_device(args.device)
    spanner_model, tokenizer, cfg = load_spanner(args.spanner_dir, device=device)
    max_len = int(cfg.get("max_length", 2048))

    @torch.no_grad()
    def extract_split(name: str, sdir: Path) -> Dict[str, Any]:
        doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(sdir)
        docs = []
        for did in doc_ids:
            txt, golds = text_by_doc[did], gold_by_doc[did]
            raw = extract_candidates_from_text(
                spanner_model, tokenizer, txt, max_length=max_len,
                min_score=0.01, score_type="nono", mc_passes=5, seed=42,
            )
            for c in raw:
                for k in ("span_embedding", "left_context_embedding", "right_context_embedding"):
                    c.pop(k, None)
            docs.append({"doc_id": did, "raw": raw, "golds": golds})
        print(f"[{name:<11}] {len(docs):3d} docs extracted ({time.perf_counter()-t0:.1f}s)", flush=True)
        return {"doc_ids": doc_ids, "gold_by_doc": gold_by_doc, "docs": docs}

    sp_tst = extract_split("lsf200_test", Path(args.lsf200_test_dir))
    sp_val400 = extract_split("val400", Path(args.val400_dir))

    filters = ["def3", "def2", "mc5", "crc_ov_nono", "crc_ex_nono"]
    report: Dict[str, Any] = {"splits": {}}

    for sname, sp in [("lsf200_test", sp_tst), ("val400", sp_val400)]:
        print(f"\n==================== {sname} (GT={sum(len(d['golds']) for d in sp['docs'])}) ====================", flush=True)
        split_out = {}
        for fname in filters:
            raw_by_doc = {d["doc_id"]: apply_stage1_filter(d["raw"], fname) for d in sp["docs"]}
            nms_by_doc = {d["doc_id"]: apply_pool_nms(raw_by_doc[d["doc_id"]], fname) for d in sp["docs"]}

            r_aud = audit_pool_set(sp["docs"], sp["doc_ids"], sp["gold_by_doc"], raw_by_doc)
            n_aud = audit_pool_set(sp["docs"], sp["doc_ids"], sp["gold_by_doc"], nms_by_doc)

            # Exact-GT kill breakdown: among GTs that had IoU==1.0 in Raw, what happened after GreedyNMS?
            ex_kept = ex_to_high70 = ex_to_low = ex_to_miss = 0
            for key, raw_iou in r_aud["_gt_best_iou"].items():
                if raw_iou >= 1.0 - 1e-9:
                    nms_iou = n_aud["_gt_best_iou"][key]
                    if nms_iou >= 1.0 - 1e-9:
                        ex_kept += 1
                    elif nms_iou > 0.7:
                        ex_to_high70 += 1
                    elif nms_iou > 0.0:
                        ex_to_low += 1
                    else:
                        ex_to_miss += 1

            # High-IoU (>0.7) kill breakdown
            h70_kept = h70_to_low = h70_to_miss = 0
            for key, raw_iou in r_aud["_gt_best_iou"].items():
                if raw_iou > 0.7:
                    nms_iou = n_aud["_gt_best_iou"][key]
                    if nms_iou > 0.7:
                        h70_kept += 1
                    elif nms_iou > 0.0:
                        h70_to_low += 1
                    else:
                        h70_to_miss += 1

            r_aud.pop("_gt_best_iou")
            n_aud.pop("_gt_best_iou")

            nms_damage = {
                "exact_kept": ex_kept,
                "exact_killed_total": ex_to_high70 + ex_to_low + ex_to_miss,
                "exact_to_high70": ex_to_high70,
                "exact_to_low_ov": ex_to_low,
                "exact_to_missed": ex_to_miss,
                "high70_kept": h70_kept,
                "high70_to_low_ov": h70_to_low,
                "high70_to_missed": h70_to_miss,
            }
            split_out[fname] = {"raw": r_aud, "greedy_nms": n_aud, "nms_damage": nms_damage}

            def _5w(m5):
                return " / ".join(f"{m5[k]['F1']:.2f}" for k in ("strict_exact", "partial_muc7", "candidate_mention", "boundary_mention", "neutral_mention"))

            print(
                f"  [{fname:<11} RAW] spans={r_aud['total_spans']:4d} (Ex={r_aud['span_exact']:3d}, >0.7={r_aud['span_high70_frag']:3d}, low={r_aud['span_low_frag']:4d}, PureFP={r_aud['span_pure_fp']:4d}) | "
                f"GT Cov: Ex={r_aud['gt_exact']:3d} ({r_aud['gt_exact_pct']:5.1f}%) >0.7={r_aud['gt_high70']:3d} ({r_aud['gt_high70_pct']:5.1f}%) Any={r_aud['gt_any_ov']:3d} ({r_aud['gt_any_ov_pct']:5.1f}%) Miss={r_aud['gt_missed']:3d} | "
                f"5W={_5w(r_aud['five_way'])}",
                flush=True,
            )
            print(
                f"  [{fname:<11} NMS] spans={n_aud['total_spans']:4d} (Ex={n_aud['span_exact']:3d}, >0.7={n_aud['span_high70_frag']:3d}, low={n_aud['span_low_frag']:4d}, PureFP={n_aud['span_pure_fp']:4d}) | "
                f"GT Cov: Ex={n_aud['gt_exact']:3d} ({n_aud['gt_exact_pct']:5.1f}%) >0.7={n_aud['gt_high70']:3d} ({n_aud['gt_high70_pct']:5.1f}%) Any={n_aud['gt_any_ov']:3d} ({n_aud['gt_any_ov_pct']:5.1f}%) Miss={n_aud['gt_missed']:3d} | "
                f"5W={_5w(n_aud['five_way'])}",
                flush=True,
            )
            print(
                f"      -> NMS Kill Breakdown: Exact killed={nms_damage['exact_killed_total']} "
                f"(-> >0.7: {ex_to_high70}, -> <=0.7: {ex_to_low}, -> Missed: {ex_to_miss}) | "
                f"IoU>0.7 lost={h70_to_low + h70_to_miss} (-> <=0.7: {h70_to_low}, -> Missed: {h70_to_miss}) | "
                f"NetCr={n_aud['iou_credit']['net_iou_credit']:+.1f} ({n_aud['iou_credit']['net_per_span']:+.3f}/sp)",
                flush=True,
            )
        report["splits"][sname] = split_out

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
