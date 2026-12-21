#!/usr/bin/env python3
"""
Spec 011 — US4 (`P3`, SpanNER): Candidate Hygiene Filter Benchmark (`none` vs `L1` vs `L2`).

Zero-training benchmark comparing:
  - `none`: unfiltered `crc_ex_nono (0.0361)` candidates
  - `L1`  : drop standalone non-alphanumeric punctuation spans only
  - `L2`  : `L1` + drop mid-word subword splits (preserving valid hyphens/acronyms)

Applied BEFORE blind anchor clustering and evaluated across:
  - `Top-1` (Greedy-NMS anchor of each surviving cluster)
  - `Top-2` (anchor + next highest `lsf_total_prob` span inside each surviving cluster)
  - `Whole Surviving Cluster` (all spans inside each surviving cluster)

Strict split isolation:
  - Fresh forward passes on `lsf200_test` (OOD, 251 GT) and `val400` (ID, 1,021 GT)
  - Uses saved `best_lora_entityness_spanonly.pt` (`cal <= 1%, 2%, 5%` frozen thresholds)
  - `test400` strictly locked; zero Stage-2 API calls
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

from lsf_pipeline import (  # noqa: E402
    apply_stage1_filter,
    classify_hygiene_issue,
    extract_bottom_hidden,
    extract_candidates_from_text,
    greedy_nms,
    hygiene_filter_candidates,
    load_brat_dataset,
    load_lora_entityness,
    load_spanner,
)
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402
from _stage15_common import (  # noqa: E402
    DEFAULT_SPANNER_DIR,
    DEFAULT_SPLITS,
    FILTER_NAME,
    FILTER_THRESHOLD,
    assert_no_test400,
    build_blind_anchor_clusters,
    build_stage15_report,
    compute_split_ceilings,
    evaluate_predictions_against_ceilings,
    get_provenance_config,
    save_json_report,
)


def _extract_pool_preds(
    docs: List[Dict[str, Any]],
    clusters_key: str,
    probs_by_doc: Dict[str, List[float]],
    thr: float,
    pool_mode: str,
) -> Tuple[Dict[str, List[Tuple[int, int, str]]], List[Tuple[str, int, int, str]]]:
    """Return `(pred_by_doc, span_text_records)` for `top1`, `top2`, or `whole_cluster`."""
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]] = {}
    records: List[Tuple[str, int, int, str]] = []
    for d in docs:
        did = d["doc_id"]
        txt = d["text"]
        out_t: List[Tuple[int, int, str]] = []
        for cl, p in zip(d[clusters_key], probs_by_doc[did]):
            if p < thr:
                continue
            if pool_mode == "top1":
                chosen = [cl[0]]
            elif pool_mode == "top2":
                rest = sorted(cl[1:], key=lambda c: -float(c.get("lsf_total_prob", 0.0)))
                chosen = [cl[0]] + rest[:1]
            else:
                chosen = cl
            for c in chosen:
                cs, ce, clbl = int(c["start"]), int(c["end"]), str(c["predicted_label"])
                out_t.append((cs, ce, clbl))
                records.append((txt, cs, ce, txt[cs:ce]))
        pred_by_doc[did] = out_t
    return pred_by_doc, records


def _count_hygiene_issues(records: List[Tuple[str, int, int, str]]) -> Dict[str, Any]:
    counts: Counter[str] = Counter()
    examples: Dict[str, List[str]] = {}
    for txt, cs, ce, seg in records:
        issue = classify_hygiene_issue(txt, cs, ce)
        if issue is not None:
            counts[issue] += 1
            examples.setdefault(issue, [])
            if len(examples[issue]) < 8 and seg not in examples[issue]:
                examples[issue].append(seg)
    return {"total_illegal": int(sum(counts.values())), "by_type": dict(counts), "examples": examples}


def _find_removed_gold_exact(
    docs: List[Dict[str, Any]],
    mode: str,
) -> List[Dict[str, Any]]:
    """Log any exact gold spans present in unfiltered raw pool that a hygiene filter drops."""
    dropped: List[Dict[str, Any]] = []
    for d in docs:
        txt = d["text"]
        gold_set = {(int(gs), int(ge)) for gs, ge, _ in d["golds"]}
        for c in d["raw_unfiltered"]:
            cs, ce = int(c["start"]), int(c["end"])
            if (cs, ce) in gold_set:
                issue = classify_hygiene_issue(txt, cs, ce)
                if (mode == "L1" and issue == "punctuation") or (mode == "L2" and issue is not None):
                    dropped.append({
                        "doc_id": d["doc_id"],
                        "text": txt[cs:ce],
                        "context": txt[max(0, cs - 6) : min(len(txt), ce + 6)],
                        "issue": issue,
                    })
    return dropped


def main() -> None:
    parser = argparse.ArgumentParser(description="Spec 011 US4 Candidate Hygiene Filter Benchmark")
    parser.add_argument("--spanner_dir", type=str, default=DEFAULT_SPANNER_DIR)
    parser.add_argument("--lora_ckpt", type=str, default=str(REPO_ROOT / "models/best_lora_entityness_v2.pt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_report", type=str, default=str(REPO_ROOT / "reports/STAGE15_US4_HYGIENE.json"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = resolve_device(args.device)
    assert_no_test400(DEFAULT_SPLITS)

    spanner_model, tokenizer, cfg = load_spanner(args.spanner_dir, device=device)
    max_len = int(cfg.get("max_length", 2048))
    spanner_model.eval()

    lora_model, thresholds, lora_ckpt = load_lora_entityness(args.lora_ckpt, spanner_model, device=device)
    lora_model.eval()
    n_top_layers = int(lora_ckpt["config"]["n_top_layers"])
    lora_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    print(f"US4 Hygiene Benchmark | device={device} | lora_thr={thresholds}", flush=True)

    eval_splits: Dict[str, Dict[str, Any]] = {}
    ceilings: Dict[str, Dict[str, Any]] = {}
    for sname in ("lsf200_test", "val400"):
        doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(DEFAULT_SPLITS[sname])
        docs: List[Dict[str, Any]] = []
        for did in doc_ids:
            txt = text_by_doc[did]
            golds = gold_by_doc[did]
            h_in, attn_1d = extract_bottom_hidden(
                spanner_model, tokenizer, txt, n_top_layers=n_top_layers, max_length=max_len
            )
            raw = extract_candidates_from_text(
                spanner_model, tokenizer, txt, max_length=max_len,
                min_score=FILTER_THRESHOLD, score_type="nono", mc_passes=1, seed=args.seed,
            )
            for c in raw:
                for k in ("span_embedding", "left_context_embedding", "right_context_embedding"):
                    c.pop(k, None)
            pool_unf = apply_stage1_filter(raw, filter_name=FILTER_NAME, threshold=FILTER_THRESHOLD)
            d_obj: Dict[str, Any] = {
                "doc_id": did,
                "text": txt,
                "golds": golds,
                "raw_unfiltered": pool_unf,
                "raw_pool": pool_unf,
                "anchors": greedy_nms(pool_unf, score_key="lsf_total_prob"),
            }
            with torch.no_grad():
                seq_h = lora_model.forward_top_layers(
                    h_in.to(device=device, dtype=torch.float32), attn_1d.to(device)
                )
                for mode in ("none", "L1", "L2"):
                    filt_pool = hygiene_filter_candidates(pool_unf, txt, mode=mode)
                    clusters = build_blind_anchor_clusters(filt_pool)
                    tok_sp = [(int(cl[0]["token_start"]), int(cl[0]["token_end"])) for cl in clusters]
                    probs = (
                        torch.sigmoid(lora_model.score_token_spans(seq_h, tok_sp)).cpu().tolist()
                        if tok_sp
                        else []
                    )
                    d_obj[f"pool_{mode}"] = filt_pool
                    d_obj[f"clusters_{mode}"] = clusters
                    d_obj[f"probs_{mode}"] = probs
            docs.append(d_obj)
        eval_splits[sname] = {"doc_ids": doc_ids, "gold_by_doc": gold_by_doc, "docs": docs}
        ceilings[sname] = compute_split_ceilings(eval_splits[sname])
        print(
            f"[{sname:<11}] docs={len(docs)} gt={ceilings[sname]['dataset_gt_total']} "
            f"raw={ceilings[sname]['raw_ceiling']['total_pred']} nms={ceilings[sname]['nms_ceiling']['total_pred']} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    modes_out: Dict[str, Any] = {}
    base_pool_preds: Dict[str, Dict[str, Dict[str, List[Tuple[int, int, str]]]]] = {}
    base_illegal_counts: Dict[str, Dict[str, Dict[str, int]]] = {}

    for mode in ("none", "L1", "L2"):
        mode_res: Dict[str, Any] = {}
        for sname in ("lsf200_test", "val400"):
            sobj = eval_splits[sname]
            ceil = ceilings[sname]
            probs_by_doc = {d["doc_id"]: d[f"probs_{mode}"] for d in sobj["docs"]}
            raw_issue = _count_hygiene_issues(
                [(d["text"], int(c["start"]), int(c["end"]), d["text"][int(c["start"]) : int(c["end"])])
                 for d in sobj["docs"] for c in d[f"pool_{mode}"]]
            )
            dropped_exact_golds = _find_removed_gold_exact(sobj["docs"], mode) if mode != "none" else []
            sp_entry: Dict[str, Any] = {
                "dataset_gt_total": ceil["dataset_gt_total"],
                "raw_ceiling": ceil["raw_ceiling"],
                "nms_ceiling": ceil["nms_ceiling"],
                "raw_pool_size": sum(len(d[f"pool_{mode}"]) for d in sobj["docs"]),
                "raw_pool_hygiene_issues": raw_issue,
                "dropped_exact_gold_cases": dropped_exact_golds,
                "pools": {},
            }
            for pool_mode in ("top1", "top2", "whole_cluster"):
                pool_entry: Dict[str, Any] = {}
                for cname in ("cal_1pct", "cal_2pct", "cal_5pct"):
                    preds, recs = _extract_pool_preds(
                        sobj["docs"], f"clusters_{mode}", probs_by_doc, float(thresholds[cname]), pool_mode
                    )
                    issues = _count_hygiene_issues(recs)
                    if mode == "none":
                        base_pool_preds.setdefault(sname, {}).setdefault(pool_mode, {})[cname] = preds
                        base_illegal_counts.setdefault(sname, {}).setdefault(pool_mode, {})[cname] = issues["total_illegal"]
                    base_p = base_pool_preds[sname][pool_mode][cname]
                    ev = evaluate_predictions_against_ceilings(sobj, preds, base_p, ceil["nms_ceiling"], lora_params)
                    base_ill = base_illegal_counts[sname][pool_mode][cname]
                    rem_pct = round(100.0 * (base_ill - issues["total_illegal"]) / max(1, base_ill), 2) if base_ill > 0 else 100.0
                    ev["hygiene_issues"] = issues
                    ev["illegal_removed_vs_none"] = base_ill - issues["total_illegal"]
                    ev["illegal_removed_pct"] = rem_pct
                    pool_entry[cname] = ev
                sp_entry["pools"][pool_mode] = pool_entry
            mode_res[sname] = sp_entry
        modes_out[mode] = mode_res

    # Evaluate SC-004 adoption decision strictly at primary cal_1pct
    l2_ood_ex_loss = len(modes_out["L2"]["lsf200_test"]["dropped_exact_gold_cases"])
    l2_id_ex_loss = len(modes_out["L2"]["val400"]["dropped_exact_gold_cases"])
    l2_rem_ood_top2 = modes_out["L2"]["lsf200_test"]["pools"]["top2"]["cal_1pct"]["illegal_removed_pct"]
    l2_rem_ood_wc = modes_out["L2"]["lsf200_test"]["pools"]["whole_cluster"]["cal_1pct"]["illegal_removed_pct"]
    l2_rem_id_top2 = modes_out["L2"]["val400"]["pools"]["top2"]["cal_1pct"]["illegal_removed_pct"]
    l2_rem_id_wc = modes_out["L2"]["val400"]["pools"]["whole_cluster"]["cal_1pct"]["illegal_removed_pct"]
    l2_passes_sc004 = (
        l2_ood_ex_loss == 0
        and l2_id_ex_loss <= 4
        and min(l2_rem_ood_top2, l2_rem_ood_wc, l2_rem_id_top2, l2_rem_id_wc) >= 90.0
    )
    l1_ood_ex_loss = len(modes_out["L1"]["lsf200_test"]["dropped_exact_gold_cases"])
    l1_id_ex_loss = len(modes_out["L1"]["val400"]["dropped_exact_gold_cases"])
    adopted_mode = "L2" if l2_passes_sc004 else ("L1" if (l1_ood_ex_loss == 0 and l1_id_ex_loss == 0) else "none")

    report = build_stage15_report(
        experiment="STAGE15_US4_HYGIENE",
        config=get_provenance_config(
            spanner_dir=args.spanner_dir,
            extra={"lora_ckpt": args.lora_ckpt, "thresholds": thresholds, "modes": ["none", "L1", "L2"]},
        ),
        runtime_sec=time.perf_counter() - t0,
        seed=args.seed,
        extra={
            "adopted_hygiene_mode": adopted_mode,
            "sc004_check": {
                "l2_passes": l2_passes_sc004,
                "l2_ood_exact_loss": l2_ood_ex_loss,
                "l2_id_exact_loss": l2_id_ex_loss,
                "l2_illegal_removed_pct": {
                    "lsf200_test_top2": l2_rem_ood_top2,
                    "lsf200_test_whole_cluster": l2_rem_ood_wc,
                    "val400_top2": l2_rem_id_top2,
                    "val400_whole_cluster": l2_rem_id_wc,
                },
            },
            "modes": modes_out,
        },
    )
    out_p = save_json_report(report, Path(args.out_report))
    print(f"\n=== US4 Hygiene Summary (adopted={adopted_mode}, l2_passes_sc004={l2_passes_sc004}) ===", flush=True)
    for mode in ("none", "L1", "L2"):
        for sname in ("lsf200_test", "val400"):
            for pm in ("top1", "top2", "whole_cluster"):
                e = modes_out[mode][sname]["pools"][pm]["cal_1pct"]
                ic = e["iou_credit"]
                print(
                    f"  {mode:<4} | {sname:<11} | {pm:<13} | n={ic['total_pred']:4d} Ex={ic['n_exact']:3d} "
                    f"PureFP={ic['n_pure_fp']:4d} Net/Sp={ic['net_credit_per_pred']:+.3f} "
                    f"Illegal={e['hygiene_issues']['total_illegal']:3d} (rem={e['illegal_removed_pct']:.1f}%)",
                    flush=True,
                )
    print(f"Saved: {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
