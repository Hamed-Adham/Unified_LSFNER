#!/usr/bin/env python3
"""
Fresh Pareto Sweep of Global Listwise DP-NMS (`nono * ent`) across `split_penalty in [0.00..0.40]`
on BOTH high-recall CRC pools (`crc_ex_nono` and `crc_ov_nono`), evaluated on `lsf200_test` (OOD)
and `val400` (ID), with `P1_span_filter` calibrated strictly on `lsf200_val40` (`cal <= 1%`).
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
    DEFAULT_CRC_THRESHOLDS,
    build_blind_clusters_p1_span_filter,
    calibrate_p1_span_threshold,
    compute_5way_ner,
    compute_iou_credit,
    compute_tripartite,
    extract_bottom_hidden,
    extract_candidates_from_text,
    greedy_nms,
    load_brat_dataset,
    load_lora_entityness,
    load_spanner,
)
from lsf_pipeline.advanced_nms import dp_weighted_interval_nms, greedy_select_by_scores  # noqa: E402
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402


def preds_to_tuples(cands: List[Dict[str, Any]]) -> List[Tuple[int, int, str]]:
    return [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in cands]


def eval_preds(
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]],
    doc_ids: List[str],
    base_pred: Dict[str, List[Tuple[int, int, str]]] | None = None,
) -> Dict[str, Any]:
    m5 = compute_5way_ner(gold_by_doc, pred_by_doc, doc_ids)
    ic = compute_iou_credit(gold_by_doc, pred_by_doc, doc_ids)
    tp = ic["total_pred"]
    ic["net_per_span"] = round(ic["net_iou_credit"] / tp, 4) if tp else 0.0
    ic["soft_per_span"] = round(ic["sum_iou_credit"] / tp, 4) if tp else 0.0
    out: Dict[str, Any] = {"five_way": m5, "iou_credit": ic}
    if base_pred is not None:
        out["tripartite_vs_p1_nms"] = compute_tripartite(gold_by_doc, base_pred, pred_by_doc, doc_ids)
    return out


def fmt_5way(m5: Dict[str, Any]) -> str:
    return " / ".join(
        f"{m5[k]['F1']:.2f}"
        for k in ("strict_exact", "partial_muc7", "candidate_mention", "boundary_mention", "neutral_mention")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DP-NMS split_penalty Pareto sweep across crc_ex_nono & crc_ov_nono")
    parser.add_argument("--lora_ckpt", type=str, default=str(REPO_ROOT / "models/best_lora_entityness_v2.pt"))
    parser.add_argument("--spanner_dir", type=str, default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner")
    parser.add_argument("--lsf200_val_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/val"))
    parser.add_argument("--lsf200_test_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/test"))
    parser.add_argument("--val400_dir", type=str, default=str(REPO_ROOT / "data/400Abstracts/reviewed_balanced/val"))
    parser.add_argument("--out_json", type=str, default=str(REPO_ROOT / "reports/DP_NMS_PARETO_SWEEP.json"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = resolve_device(args.device)
    ex_tau = float(DEFAULT_CRC_THRESHOLDS["crc_ex_nono"][1])
    ov_tau = float(DEFAULT_CRC_THRESHOLDS["crc_ov_nono"][1])

    spanner_model, tokenizer, cfg = load_spanner(args.spanner_dir, device=device)
    max_len = int(cfg.get("max_length", 2048))
    lora_model, _, lora_ckpt = load_lora_entityness(args.lora_ckpt, spanner_model, device=device)
    n_top = int(lora_ckpt["config"]["n_top_layers"])

    @torch.no_grad()
    def extract_split(name: str, sdir: Path) -> Dict[str, Any]:
        doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(sdir)
        docs = []
        for did in doc_ids:
            txt, golds = text_by_doc[did], gold_by_doc[did]
            pool = extract_candidates_from_text(
                spanner_model, tokenizer, txt, max_length=max_len,
                min_score=ex_tau, score_type="nono", mc_passes=5, seed=42,
            )
            if pool:
                h_in, attn_1d = extract_bottom_hidden(
                    spanner_model, tokenizer, txt, n_top_layers=n_top, max_length=max_len
                )
                seq_h = lora_model.forward_top_layers(
                    h_in.to(device=device, dtype=torch.float32), attn_1d.to(device)
                )
                tok_spans = [(int(c["token_start"]), int(c["token_end"])) for c in pool]
                ent_probs = torch.sigmoid(lora_model.score_token_spans(seq_h, tok_spans)).cpu().tolist()
                for c, ep in zip(pool, ent_probs):
                    c["ent_prob"] = round(float(ep), 6)
            docs.append({"doc_id": did, "raw_ex": pool, "golds": golds})
        print(f"[{name:<12}] {len(docs):3d} docs ready ({time.perf_counter()-t0:.1f}s)", flush=True)
        return {"doc_ids": doc_ids, "gold_by_doc": gold_by_doc, "docs": docs}

    sp_va40 = extract_split("lsf200_val40", Path(args.lsf200_val_dir))
    sp_tst = extract_split("lsf200_test", Path(args.lsf200_test_dir))
    sp_val400 = extract_split("val400", Path(args.val400_dir))

    penalties = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    report: Dict[str, Any] = {"penalties": penalties, "pools": {}}

    for pool_name, p_tau in [("crc_ex_nono", ex_tau), ("crc_ov_nono", ov_tau)]:
        def filter_pool(sp: Dict[str, Any]) -> List[Dict[str, Any]]:
            return [
                {
                    "doc_id": d["doc_id"],
                    "golds": d["golds"],
                    "pool": [c for c in d["raw_ex"] if float(c["lsf_total_prob"]) >= p_tau],
                }
                for d in sp["docs"]
            ]

        va_docs = filter_pool(sp_va40)
        tst_docs = filter_pool(sp_tst)
        v400_docs = filter_pool(sp_val400)
        tau_p1 = calibrate_p1_span_threshold(va_docs, quantile=0.01)

        pool_entry: Dict[str, Any] = {"pool_tau": p_tau, "tau_p1": tau_p1, "splits": {}}
        print(f"\n==================== {pool_name} (nono>={p_tau:.4f}, tau_p1={tau_p1:.6f}) ====================", flush=True)

        for sname, sdocs, sp in [("lsf200_test", tst_docs, sp_tst), ("val400", v400_docs, sp_val400)]:
            raw_pred = {d["doc_id"]: preds_to_tuples(greedy_nms(d["pool"], score_key="lsf_total_prob")) for d in sdocs}
            raw_ev = eval_preds(sp["gold_by_doc"], raw_pred, sp["doc_ids"])

            groups_by_doc = {
                d["doc_id"]: build_blind_clusters_p1_span_filter(d["doc_id"], d["pool"], tau_span=tau_p1)
                for d in sdocs
            }

            p1_nms_pred = {}
            for d in sdocs:
                sel = []
                for g in groups_by_doc[d["doc_id"]]:
                    cands = g["candidates"]
                    sc = [float(c["lsf_total_prob"]) for c in cands]
                    sel.extend(greedy_select_by_scores(cands, sc))
                sel.sort(key=lambda x: (int(x["start"]), int(x["end"])))
                p1_nms_pred[d["doc_id"]] = preds_to_tuples(sel)
            p1_nms_ev = eval_preds(sp["gold_by_doc"], p1_nms_pred, sp["doc_ids"])

            print(f"\n--- {pool_name} | {sname} (GT={raw_ev['iou_credit']['total_gold']}) ---", flush=True)
            for lbl, ev in [("RAW + GreedyNMS", raw_ev), ("P1 + GreedyNMS", p1_nms_ev)]:
                ic = ev["iou_credit"]
                print(
                    f"  {lbl:<22} | preds={ic['total_pred']:4d} Ex={ic['n_exact']:3d} Pt={ic['n_partial']:3d} FP={ic['n_pure_fp']:4d} | "
                    f"NetCr={ic['net_iou_credit']:+7.2f} ({ic['net_per_span']:+.3f}/sp) Soft={ic['soft_iou_F1']:5.2f} ({ic['soft_per_span']:.3f}/sp) | "
                    f"5W={fmt_5way(ev['five_way'])}",
                    flush=True,
                )

            sweep_res = {}
            for pen in penalties:
                dp_pred = {}
                for d in sdocs:
                    sel = []
                    for g in groups_by_doc[d["doc_id"]]:
                        cands = g["candidates"]
                        ws = [float(c["lsf_total_prob"]) * float(c["ent_prob"]) for c in cands]
                        sel.extend(dp_weighted_interval_nms(cands, ws, split_penalty=pen))
                    sel.sort(key=lambda x: (int(x["start"]), int(x["end"])))
                    dp_pred[d["doc_id"]] = preds_to_tuples(sel)
                ev = eval_preds(sp["gold_by_doc"], dp_pred, sp["doc_ids"], base_pred=p1_nms_pred)
                sweep_res[f"{pen:.2f}"] = ev
                ic = ev["iou_credit"]
                tri = ev["tripartite_vs_p1_nms"]
                d_ex = ic["n_exact"] - p1_nms_ev["iou_credit"]["n_exact"]
                d_fp = ic["n_pure_fp"] - p1_nms_ev["iou_credit"]["n_pure_fp"]
                print(
                    f"  DP(p={pen:.2f})             | preds={ic['total_pred']:4d} Ex={ic['n_exact']:3d} ({d_ex:+3d}) Pt={ic['n_partial']:3d} FP={ic['n_pure_fp']:4d} ({d_fp:+4d}) | "
                    f"NetCr={ic['net_iou_credit']:+7.2f} ({ic['net_per_span']:+.3f}/sp) Soft={ic['soft_iou_F1']:5.2f} ({ic['soft_per_span']:.3f}/sp) | "
                    f"5W={fmt_5way(ev['five_way'])} | Tri={tri['true_causal_wins']}/{tri['neutral_inert']}/{tri['regressions_hurt']}",
                    flush=True,
                )

            pool_entry["splits"][sname] = {
                "raw_greedy_nms": raw_ev,
                "p1_greedy_nms": p1_nms_ev,
                "dp_sweep": sweep_res,
            }
        report["pools"][pool_name] = pool_entry

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
