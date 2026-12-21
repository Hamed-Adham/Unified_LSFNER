#!/usr/bin/env python3
"""US2: Cross-Pool Generalization Benchmark of saved `A3_LoRA_SpanOnly` across all 5 Stage-1 pools."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    apply_stage1_filter,
    compute_5way_ner,
    compute_iou_credit,
    compute_tripartite,
    extract_bottom_hidden,
    extract_candidates_from_text,
    greedy_nms,
    greedy_nms_mc5,
    load_brat_dataset,
    load_lora_entityness,
    load_spanner,
)
from lsf_pipeline.overlap_ranker import char_iou  # noqa: E402
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402


def spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def get_anchors(pool: List[Dict[str, Any]], fname: str) -> List[Dict[str, Any]]:
    if fname == "mc5":
        return greedy_nms_mc5(pool)
    key = "lsf_total_prob" if fname in ("def2", "crc_ov_nono", "crc_ex_nono") else "prob"
    return greedy_nms(pool, score_key=key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark saved A3_LoRA_SpanOnly across 5 Stage-1 pools")
    parser.add_argument("--ckpt", type=str, default=str(REPO_ROOT / "models/best_lora_entityness_v2.pt"))
    parser.add_argument("--spanner_dir", type=str, default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner")
    parser.add_argument("--lsf200_val_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/val"))
    parser.add_argument("--lsf200_test_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/test"))
    parser.add_argument("--val400_dir", type=str, default=str(REPO_ROOT / "data/400Abstracts/reviewed_balanced/val"))
    parser.add_argument("--out_json", type=str, default=str(REPO_ROOT / "reports/LORA_ENTITYNESS_CROSS_POOL.json"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = resolve_device(args.device)
    spanner_model, tokenizer, cfg = load_spanner(args.spanner_dir, device=device)
    max_len = int(cfg.get("max_length", 2048))
    lora_model, _, ckpt = load_lora_entityness(args.ckpt, spanner_model, device=device)
    n_top = int(ckpt["config"]["n_top_layers"])

    def load_split(name: str, sdir: Path):
        doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(sdir)
        docs = []
        with torch.no_grad():
            for did in doc_ids:
                txt, golds = text_by_doc[did], gold_by_doc[did]
                h_in, attn_1d = extract_bottom_hidden(spanner_model, tokenizer, txt, n_top_layers=n_top, max_length=max_len)
                seq_h = lora_model.forward_top_layers(h_in.to(device=device, dtype=torch.float32), attn_1d.to(device)).cpu().to(torch.float16)
                raw = extract_candidates_from_text(
                    spanner_model, tokenizer, txt, max_length=max_len, min_score=0.01, score_type="nono", mc_passes=5
                )
                for c in raw:
                    for k in ("span_embedding", "left_context_embedding", "right_context_embedding"):
                        c.pop(k, None)
                docs.append({"doc_id": did, "seq_h": seq_h, "raw": raw, "golds": golds})
        print(f"[{name:<11}] {len(docs):3d} docs ready ({time.perf_counter()-t0:.1f}s)", flush=True)
        return {"doc_ids": doc_ids, "gold_by_doc": gold_by_doc, "docs": docs}

    sp_va40 = load_split("lsf200_va40", Path(args.lsf200_val_dir))
    sp_tst = load_split("lsf200_test", Path(args.lsf200_test_dir))
    sp_val400 = load_split("val400", Path(args.val400_dir))

    @torch.no_grad()
    def score_filter(sp_obj: dict, fname: str):
        out = {}
        raw_total = 0
        for d in sp_obj["docs"]:
            pool = apply_stage1_filter(d["raw"], filter_name=fname)
            raw_total += len(pool)
            anchors = get_anchors(pool, fname)
            if not anchors:
                out[d["doc_id"]] = []
                continue
            seq_h = d["seq_h"].to(device=device, dtype=torch.float32)
            tok_spans = [(int(a["token_start"]), int(a["token_end"])) for a in anchors]
            probs = torch.sigmoid(lora_model.score_token_spans(seq_h, tok_spans)).cpu().tolist()
            recs = []
            for a, p in zip(anchors, probs):
                is_real = int(any(spans_overlap((int(a["start"]), int(a["end"])), (gs, ge)) for gs, ge, _ in d["golds"]))
                recs.append({"anchor": a, "ent_prob": float(p), "is_real": is_real})
            out[d["doc_id"]] = recs
        return out, raw_total

    def eval_preds(sp_obj: dict, preds_by_doc: Dict[str, List[Dict[str, Any]]], base_t=None):
        pred_t = {d: [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in cs] for d, cs in preds_by_doc.items()}
        m5 = compute_5way_ner(sp_obj["gold_by_doc"], pred_t, sp_obj["doc_ids"])
        ic = compute_iou_credit(sp_obj["gold_by_doc"], pred_t, sp_obj["doc_ids"])
        # High-IoU >= 0.70 count
        i70 = 0
        for d in sp_obj["docs"]:
            preds = preds_by_doc[d["doc_id"]]
            for gs, ge, _ in d["golds"]:
                if any(char_iou(int(p["start"]), int(p["end"]), gs, ge) >= 0.70 - 1e-9 for p in preds):
                    i70 += 1
        res = {"ner_5way": m5, "iou_credit": ic, "iou70_gt": i70}
        if base_t is not None:
            res["tripartite_vs_nms"] = compute_tripartite(sp_obj["gold_by_doc"], base_t, pred_t, sp_obj["doc_ids"])
        return res

    filters = ("def3", "def2", "mc5", "crc_ov_nono", "crc_ex_nono")
    report: Dict[str, Any] = {"ckpt": str(args.ckpt), "filters": {}}

    for fname in filters:
        va_sc, _ = score_filter(sp_va40, fname)
        va_real = np.sort([r["ent_prob"] for v in va_sc.values() for r in v if r["is_real"] == 1])
        thrs = {f"cal_{p}pct": round(float(np.quantile(va_real, p / 100.0)), 6) for p in (1, 2, 5)}
        report["filters"][fname] = {"va40_thresholds": thrs, "splits": {}}
        print(f"\n=== FILTER: {fname} (va40 thrs={thrs}) ===", flush=True)

        for sname, sobj in [("lsf200_test", sp_tst), ("val400", sp_val400)]:
            sc, raw_tot = score_filter(sobj, fname)
            y_all = [r["is_real"] for v in sc.values() for r in v]
            p_all = [r["ent_prob"] for v in sc.values() for r in v]
            auc = round(float(roc_auc_score(y_all, p_all)), 4)

            nms_map = {d: [r["anchor"] for r in v] for d, v in sc.items()}
            base_t = {d: [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in cs] for d, cs in nms_map.items()}
            r_nms = eval_preds(sobj, nms_map)
            sp_out = {"raw_spans": raw_tot, "auc": auc, "greedy_nms": r_nms}

            def _log(lbl, r):
                ic = r["iou_credit"]
                s, n = r["ner_5way"]["strict_exact"], r["ner_5way"]["neutral_mention"]
                print(
                    f"  [{sname:<11}] {lbl:<12} | out={ic['total_pred']:4d} (Ex={ic['n_exact']:3d} Part={ic['n_partial']:3d} FP={ic['n_pure_fp']:3d}) | "
                    f"SoftIoU={ic['soft_iou_F1']:5.2f} NetCr={ic['net_iou_credit']:+6.1f} | "
                    f"Strict={s['F1']:5.2f} Neutral={n['F1']:5.2f}",
                    flush=True,
                )

            _log("GreedyNMS", r_nms)
            for cname, thr in thrs.items():
                kept_map = {d: [r["anchor"] for r in v if r["ent_prob"] >= thr] for d, v in sc.items()}
                rk = eval_preds(sobj, kept_map, base_t=base_t)
                _log(cname, rk)
                sp_out[cname] = rk
            report["filters"][fname]["splits"][sname] = sp_out

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved US2 cross-pool report -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
