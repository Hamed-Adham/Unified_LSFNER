#!/usr/bin/env python3
"""
Fresh Head-to-Head Benchmark of Advanced GreedyNMS Algorithms on `P1_span_filter` (`crc_ex_nono`).

Compares vanilla `P1 + GreedyNMS` against:
  1. MBR-NMS (Pure Zero-Param Pairwise Expected-IoU: `nono` and `nono * ent`)
  2. DP-NMS (Global Listwise Weighted Interval Scheduling, `split_penalty` calibrated on `lsf200_val40`)
  3. Harnessed GreedyNMS (`logit_nono + alpha*logit_ent + beta*consensus - gamma*bad_edge + delta_sup`)
  4. Hybrid Advanced NMS (Harnessed + MBR + Global DP-NMS)

All hyperparameters are grid-calibrated strictly on `lsf200_val40` (zero leakage).
Blind evaluation on `lsf200_test` (OOD) and `val400` (ID); `test400` locked.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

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
    load_brat_dataset,
    load_lora_entityness,
    load_spanner,
)
from lsf_pipeline.advanced_nms import (  # noqa: E402
    compute_harnessed_scores,
    compute_mbr_scores,
    dp_weighted_interval_nms,
    greedy_select_by_scores,
)
from lsf_pipeline.overlap_ranker import char_iou  # noqa: E402
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402


def ndcg_at_k(relevances: Sequence[float], ideal_relevances: Sequence[float], k: int = 3) -> float:
    def _dcg(vals: Sequence[float]) -> float:
        return sum(float(v) / math.log2(i + 2) for i, v in enumerate(vals[:k]))

    idcg = _dcg(sorted(ideal_relevances, reverse=True))
    return (_dcg(relevances) / idcg) if idcg > 0 else 0.0


def eval_decoder(
    packed_docs: List[Dict[str, Any]],
    doc_ids: List[str],
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    decode_cluster_fn: Callable[[List[Dict[str, Any]]], Tuple[List[Dict[str, Any]], List[float]]],
    base_pred_by_doc: Dict[str, List[Tuple[int, int, str]]] | None = None,
) -> Tuple[Dict[str, Any], Dict[str, List[Tuple[int, int, str]]]]:
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]] = {}
    n_multi = ex1 = ex2 = ex3 = 0
    mrr_sum = ndcg3_sum = iou1_sum = 0.0

    for d in packed_docs:
        did = d["doc_id"]
        golds = d["golds"]
        gold_bounds = {(gs, ge) for gs, ge, _ in golds}
        doc_preds: List[Dict[str, Any]] = []

        for g in d["groups"]:
            cands = g["candidates"]
            if not cands:
                continue
            selected, scores = decode_cluster_fn(cands)
            doc_preds.extend(selected)

            if len(cands) > 1 and golds:
                cand_ious = [max(char_iou(int(c["start"]), int(c["end"]), gs, ge) for gs, ge, _ in golds) for c in cands]
                if any((int(c["start"]), int(c["end"])) in gold_bounds for c in cands):
                    n_multi += 1
                    order = sorted(
                        range(len(cands)),
                        key=lambda i: (-float(scores[i]), -(int(cands[i]["end"]) - int(cands[i]["start"])), int(cands[i]["start"])),
                    )
                    ranked_ious = [cand_ious[i] for i in order]
                    exact_ranks = [
                        r for r, idx in enumerate(order, start=1)
                        if (int(cands[idx]["start"]), int(cands[idx]["end"])) in gold_bounds
                    ]
                    fr = exact_ranks[0]
                    if fr <= 1:
                        ex1 += 1
                    if fr <= 2:
                        ex2 += 1
                    if fr <= 3:
                        ex3 += 1
                    mrr_sum += 1.0 / fr
                    ndcg3_sum += ndcg_at_k(ranked_ious, cand_ious, k=3)
                    iou1_sum += ranked_ious[0]

        doc_preds.sort(key=lambda x: (int(x["start"]), int(x["end"])))
        pred_by_doc[did] = [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in doc_preds]

    m5 = compute_5way_ner(gold_by_doc, pred_by_doc, doc_ids)
    ic = compute_iou_credit(gold_by_doc, pred_by_doc, doc_ids)
    tp = ic["total_pred"]
    ic["net_per_span"] = round(ic["net_iou_credit"] / tp, 4) if tp else 0.0
    ic["soft_per_span"] = round(ic["sum_iou_credit"] / tp, 4) if tp else 0.0
    res: Dict[str, Any] = {
        "n_preds": tp,
        "ranking": {
            "n_multi_exact": n_multi,
            "ex_at_1": round(ex1 / n_multi * 100, 2) if n_multi else 0.0,
            "ex_at_2": round(ex2 / n_multi * 100, 2) if n_multi else 0.0,
            "ex_at_3": round(ex3 / n_multi * 100, 2) if n_multi else 0.0,
            "mrr": round(mrr_sum / n_multi, 4) if n_multi else 0.0,
            "ndcg_at_3": round(ndcg3_sum / n_multi, 4) if n_multi else 0.0,
            "iou_at_1": round(iou1_sum / n_multi, 4) if n_multi else 0.0,
        },
        "five_way": m5,
        "iou_credit": ic,
    }
    if base_pred_by_doc is not None:
        res["tripartite_vs_greedy"] = compute_tripartite(gold_by_doc, base_pred_by_doc, pred_by_doc, doc_ids)
    return res, pred_by_doc


def fmt_5way(m5: Dict[str, Any]) -> str:
    return " / ".join(
        f"{m5[k]['F1']:.2f}"
        for k in ("strict_exact", "partial_muc7", "candidate_mention", "boundary_mention", "neutral_mention")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Advanced GreedyNMS Upgrades Benchmark")
    parser.add_argument("--lora_ckpt", type=str, default=str(REPO_ROOT / "models/best_lora_entityness_v2.pt"))
    parser.add_argument("--spanner_dir", type=str, default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner")
    parser.add_argument("--lsf200_val_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/val"))
    parser.add_argument("--lsf200_test_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/test"))
    parser.add_argument("--val400_dir", type=str, default=str(REPO_ROOT / "data/400Abstracts/reviewed_balanced/val"))
    parser.add_argument("--out_json", type=str, default=str(REPO_ROOT / "reports/ADVANCED_GREEDY_NMS_BENCHMARK.json"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = resolve_device(args.device)
    _, pool_tau = DEFAULT_CRC_THRESHOLDS["crc_ex_nono"]
    pool_tau = float(pool_tau)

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
                min_score=pool_tau, score_type="nono", mc_passes=5, seed=42,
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
            docs.append({"doc_id": did, "pool": pool, "golds": golds})
        print(f"[{name:<12}] {len(docs):3d} docs ready ({time.perf_counter()-t0:.1f}s)", flush=True)
        return {"doc_ids": doc_ids, "gold_by_doc": gold_by_doc, "docs": docs}

    sp_va40 = extract_split("lsf200_val40", Path(args.lsf200_val_dir))
    sp_tst = extract_split("lsf200_test", Path(args.lsf200_test_dir))
    sp_val400 = extract_split("val400", Path(args.val400_dir))

    tau_p1 = calibrate_p1_span_threshold(sp_va40["docs"], quantile=0.01)

    def pack(sp: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [
            {
                "doc_id": d["doc_id"],
                "golds": d["golds"],
                "groups": build_blind_clusters_p1_span_filter(d["doc_id"], d["pool"], tau_span=tau_p1),
            }
            for d in sp["docs"]
        ]

    va_p = pack(sp_va40)
    tst_p = pack(sp_tst)
    v400_p = pack(sp_val400)

    # Baseline: Vanilla P1 + GreedyNMS
    def fn_vanilla(cands):
        sc = [float(c["lsf_total_prob"]) for c in cands]
        return greedy_select_by_scores(cands, sc), sc

    _, base_tst_preds = eval_decoder(tst_p, sp_tst["doc_ids"], sp_tst["gold_by_doc"], fn_vanilla)
    _, base_v400_preds = eval_decoder(v400_p, sp_val400["doc_ids"], sp_val400["gold_by_doc"], fn_vanilla)

    # 1. Calibrate DP-NMS split_penalty on lsf200_val40
    best_dp = (-1e9, -1e9, 0.0, "nono")
    for wmode in ("nono", "nono_x_ent"):
        for pen in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
            def _fn(cands, wm=wmode, p=pen):
                ws = [float(c["lsf_total_prob"]) * (float(c["ent_prob"]) if wm == "nono_x_ent" else 1.0) for c in cands]
                return dp_weighted_interval_nms(cands, ws, split_penalty=p), ws
            ev, _ = eval_decoder(va_p, sp_va40["doc_ids"], sp_va40["gold_by_doc"], _fn)
            key = (ev["iou_credit"]["net_iou_credit"], ev["five_way"]["strict_exact"]["F1"])
            if key > (best_dp[0], best_dp[1]):
                best_dp = (key[0], key[1], pen, wmode)
    _, _, best_dp_pen, best_dp_wmode = best_dp
    print(f"[Cal val40] Best DP-NMS: wmode={best_dp_wmode}, split_penalty={best_dp_pen:.2f} (va40 NetCr={best_dp[0]:+.2f})", flush=True)

    # 2. Calibrate Harnessed GreedyNMS (alpha_ent, beta_cons, gamma_edge, delta_sup) on lsf200_val40
    best_h = (-1e9, -1e9, (0.0, 0.0, 0.0, 0.0))
    for ae, bc, ge, ds in itertools.product(
        (0.0, 0.25, 0.5, 1.0),
        (0.0, 0.5, 1.0, 2.0),
        (0.0, 0.5, 1.0, 2.0),
        (0.0, 0.5, 1.0, 1.5),
    ):
        def _fn(cands, a=ae, b=bc, g=ge, d=ds):
            sc = compute_harnessed_scores(cands, alpha_ent=a, beta_cons=b, gamma_edge=g, delta_sup=d)
            return greedy_select_by_scores(cands, sc), sc
        ev, _ = eval_decoder(va_p, sp_va40["doc_ids"], sp_va40["gold_by_doc"], _fn)
        key = (ev["iou_credit"]["net_iou_credit"], ev["five_way"]["strict_exact"]["F1"])
        if key > (best_h[0], best_h[1]):
            best_h = (key[0], key[1], (ae, bc, ge, ds))
    h_ae, h_bc, h_ge, h_ds = best_h[2]
    print(f"[Cal val40] Best Harnessed GreedyNMS: alpha_ent={h_ae}, beta_cons={h_bc}, gamma_edge={h_ge}, delta_sup={h_ds} (va40 NetCr={best_h[0]:+.2f})", flush=True)

    # 3. Calibrate Hybrid (Harnessed + MBR + optional DP) on lsf200_val40
    best_hyb = (-1e9, -1e9, (0.0, False, 0.0))
    for w_mbr in (0.0, 0.5, 1.0, 2.0, 3.0):
        for use_dp, pen in [(False, 0.0)] + [(True, p) for p in (0.20, 0.35, 0.50, 0.65)]:
            def _fn(cands, wm=w_mbr, udp=use_dp, p=pen):
                sc = compute_harnessed_scores(
                    cands, alpha_ent=h_ae, beta_cons=h_bc, gamma_edge=h_ge, delta_sup=h_ds, w_mbr=wm
                )
                if udp:
                    # Convert logit-scale score to [0, 1] probability weight for DP
                    ws = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x)))) for x in sc]
                    return dp_weighted_interval_nms(cands, ws, split_penalty=p), sc
                return greedy_select_by_scores(cands, sc), sc
            ev, _ = eval_decoder(va_p, sp_va40["doc_ids"], sp_va40["gold_by_doc"], _fn)
            key = (ev["iou_credit"]["net_iou_credit"], ev["five_way"]["strict_exact"]["F1"])
            if key > (best_hyb[0], best_hyb[1]):
                best_hyb = (key[0], key[1], (w_mbr, use_dp, pen))
    hyb_wm, hyb_dp, hyb_pen = best_hyb[2]
    print(f"[Cal val40] Best Hybrid: w_mbr={hyb_wm}, use_dp={hyb_dp}, pen={hyb_pen} (va40 NetCr={best_hyb[0]:+.2f})", flush=True)

    def fn_mbr_nono(cands):
        sc = compute_mbr_scores(cands, "nono")
        return greedy_select_by_scores(cands, sc), sc

    def fn_mbr_nono_ent(cands):
        sc = compute_mbr_scores(cands, "nono_x_ent")
        return greedy_select_by_scores(cands, sc), sc

    def fn_dp(cands):
        ws = [float(c["lsf_total_prob"]) * (float(c["ent_prob"]) if best_dp_wmode == "nono_x_ent" else 1.0) for c in cands]
        return dp_weighted_interval_nms(cands, ws, split_penalty=best_dp_pen), ws

    def fn_harnessed(cands):
        sc = compute_harnessed_scores(cands, alpha_ent=h_ae, beta_cons=h_bc, gamma_edge=h_ge, delta_sup=h_ds)
        return greedy_select_by_scores(cands, sc), sc

    def fn_hybrid(cands):
        sc = compute_harnessed_scores(cands, alpha_ent=h_ae, beta_cons=h_bc, gamma_edge=h_ge, delta_sup=h_ds, w_mbr=hyb_wm)
        if hyb_dp:
            ws = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x)))) for x in sc]
            return dp_weighted_interval_nms(cands, ws, split_penalty=hyb_pen), sc
        return greedy_select_by_scores(cands, sc), sc

    methods: List[Tuple[str, Callable]] = [
        ("0_Vanilla_GreedyNMS", fn_vanilla),
        ("1a_MBR_Pure_nono", fn_mbr_nono),
        ("1b_MBR_Pure_nono_x_ent", fn_mbr_nono_ent),
        (f"2_DP_Listwise({best_dp_wmode},p={best_dp_pen:.2f})", fn_dp),
        (f"3_Harnessed_Greedy(a={h_ae},b={h_bc},g={h_ge},d={h_ds})", fn_harnessed),
        (f"4_Hybrid(wm={hyb_wm},dp={hyb_dp},p={hyb_pen})", fn_hybrid),
    ]

    report: Dict[str, Any] = {
        "tau_p1": tau_p1,
        "calibrated_params": {
            "dp": {"wmode": best_dp_wmode, "split_penalty": best_dp_pen},
            "harnessed": {"alpha_ent": h_ae, "beta_cons": h_bc, "gamma_edge": h_ge, "delta_sup": h_ds},
            "hybrid": {"w_mbr": hyb_wm, "use_dp": hyb_dp, "split_penalty": hyb_pen},
        },
        "results": {},
    }

    for sname, packed, sp, base_preds in [
        ("lsf200_test", tst_p, sp_tst, base_tst_preds),
        ("val400", v400_p, sp_val400, base_v400_preds),
    ]:
        print(f"\n=== {sname} ===", flush=True)
        report["results"][sname] = {}
        for mname, fn in methods:
            ev, _ = eval_decoder(
                packed, sp["doc_ids"], sp["gold_by_doc"], fn,
                base_pred_by_doc=None if mname == "0_Vanilla_GreedyNMS" else base_preds,
            )
            report["results"][sname][mname] = ev
            ic = ev["iou_credit"]
            rk = ev["ranking"]
            tri = ev.get("tripartite_vs_greedy")
            tri_s = f"{tri['true_causal_wins']}/{tri['neutral_inert']}/{tri['regressions_hurt']}" if tri else "-"
            print(
                f"  {mname:<48} | preds={ic['total_pred']:4d} Ex={ic['n_exact']:3d} Pt={ic['n_partial']:3d} FP={ic['n_pure_fp']:3d} | "
                f"NetCr={ic['net_iou_credit']:+7.2f} ({ic['net_per_span']:+.3f}/sp) Soft={ic['soft_iou_F1']:5.2f} ({ic['soft_per_span']:.3f}/sp) | "
                f"Ex@1={rk['ex_at_1']:5.2f} MRR={rk['mrr']:.4f} NDCG@3={rk['ndcg_at_3']:.4f} | "
                f"5W={fmt_5way(ev['five_way'])} | Tri={tri_s}",
                flush=True,
            )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
