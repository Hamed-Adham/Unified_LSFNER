#!/usr/bin/env python3
"""
Train, calibrate, and save the baseline `A3_LoRA_SpanOnly` Entityness adapter.

Split isolation (zero leakage):
  - Train       : train240 (in-domain) + lsf200_train120 (OOD)
  - Early-stop  : lsf200_val40 (also used to calibrate Keep-0 thresholds at cal <= 1%, 2%, 5%)
  - Blind eval  : lsf200_test (OOD) & val400 (in-domain)
  - Locked test : test400 (NEVER touched)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    apply_stage1_filter,
    compute_5way_ner,
    compute_tripartite,
    extract_candidates_from_text,
    greedy_nms,
    load_brat_dataset,
    load_spanner,
)
from lsf_pipeline.lora_entityness import (  # noqa: E402
    LoRAEntitynessSpanOnly,
    extract_bottom_hidden,
    save_lora_entityness,
)
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402


def spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & save baseline A3_LoRA_SpanOnly Entityness adapter")
    parser.add_argument("--spanner_dir", type=str, default="HamedAdham/bioclinical-modernbert-large-lsf400-spanner")
    parser.add_argument("--train240_dir", type=str, default=str(REPO_ROOT / "data/400Abstracts/reviewed_balanced/train"))
    parser.add_argument("--lsf200_train_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/train"))
    parser.add_argument("--lsf200_val_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/val"))
    parser.add_argument("--lsf200_test_dir", type=str, default=str(REPO_ROOT / "data/200Abstracts/test"))
    parser.add_argument("--val400_dir", type=str, default=str(REPO_ROOT / "data/400Abstracts/reviewed_balanced/val"))
    parser.add_argument("--n_top_layers", type=int, default=4)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_ckpt", type=str, default=str(REPO_ROOT / "models/best_lora_entityness_v2.pt"))
    parser.add_argument("--out_report", type=str, default=str(REPO_ROOT / "reports/LORA_ENTITYNESS_BASELINE.json"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)

    spanner_model, tokenizer, cfg = load_spanner(args.spanner_dir, device=device)
    max_len = int(cfg.get("max_length", 2048))
    spanner_model.eval()
    for p in spanner_model.parameters():
        p.requires_grad = False

    def prepare(name: str, sdir: Path):
        doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(sdir)
        docs = []
        for did in doc_ids:
            txt, golds = text_by_doc[did], gold_by_doc[did]
            h_in, attn_1d = extract_bottom_hidden(spanner_model, tokenizer, txt, n_top_layers=args.n_top_layers, max_length=max_len)
            raw = extract_candidates_from_text(
                spanner_model, tokenizer, txt, max_length=max_len, min_score=0.0361, score_type="nono", mc_passes=1
            )
            for c in raw:
                for k in ("span_embedding", "left_context_embedding", "right_context_embedding"):
                    c.pop(k, None)
            pool = apply_stage1_filter(raw, filter_name="crc_ex_nono", threshold=0.0361)
            anchors = greedy_nms(pool, score_key="lsf_total_prob")
            tok_spans = [(int(a["token_start"]), int(a["token_end"])) for a in anchors]
            ys = [float(int(any(spans_overlap((int(a["start"]), int(a["end"])), (gs, ge)) for gs, ge, _ in golds))) for a in anchors]
            docs.append({
                "doc_id": did,
                "h_in": h_in.cpu().to(torch.float16),
                "attn_1d": attn_1d.cpu(),
                "tok_spans": tok_spans,
                "ys": ys,
                "cands": anchors,
                "golds": golds,
            })
        print(f"[{name:<12}] {len(docs):3d} docs, {sum(len(d['cands']) for d in docs):4d} anchors ({time.perf_counter()-t0:.1f}s)", flush=True)
        return {"doc_ids": doc_ids, "gold_by_doc": gold_by_doc, "docs": docs}

    sp_tr240 = prepare("train240", Path(args.train240_dir))
    sp_tr120 = prepare("lsf200_tr120", Path(args.lsf200_train_dir))
    sp_va40 = prepare("lsf200_va40", Path(args.lsf200_val_dir))
    sp_tst = prepare("lsf200_test", Path(args.lsf200_test_dir))
    sp_val400 = prepare("val400", Path(args.val400_dir))

    tr_docs = [d for d in sp_tr240["docs"] + sp_tr120["docs"] if d["cands"]]
    va_docs = [d for d in sp_va40["docs"] if d["cands"]]

    model = LoRAEntitynessSpanOnly(
        spanner_model.encoder, n_top_layers=args.n_top_layers, r=args.r, alpha=float(args.r * 2)
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"Trainable params (A3_LoRA_SpanOnly): {n_params:,}", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)

    best_vl, best_weights, best_ep = 1e9, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr_docs))
        tr_ls = []
        opt.zero_grad()
        for step, idx in enumerate(perm, 1):
            d = tr_docs[int(idx)]
            seq_h = model.forward_top_layers(d["h_in"].to(device=device, dtype=torch.float32), d["attn_1d"].to(device))
            logits = model.score_token_spans(seq_h, d["tok_spans"])
            loss = F.binary_cross_entropy_with_logits(logits, torch.tensor(d["ys"], dtype=torch.float32, device=device))
            (loss / 4.0).backward()
            tr_ls.append(float(loss.item()))
            if step % 4 == 0 or step == len(perm):
                nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad()
        model.eval()
        va_ls = []
        with torch.no_grad():
            for d in va_docs:
                seq_h = model.forward_top_layers(d["h_in"].to(device=device, dtype=torch.float32), d["attn_1d"].to(device))
                logits = model.score_token_spans(seq_h, d["tok_spans"])
                va_ls.append(float(F.binary_cross_entropy_with_logits(logits, torch.tensor(d["ys"], dtype=torch.float32, device=device)).item()))
        vl = float(np.mean(va_ls))
        print(f"Epoch {ep}/{args.epochs} | tr_loss={np.mean(tr_ls):.4f} | va40_loss={vl:.4f}", flush=True)
        if vl < best_vl:
            best_vl, best_ep = vl, ep
            best_weights = model.trainable_state_dict()

    model.load_trainable_state_dict(best_weights)
    model.eval()

    # Calibrate Keep-0 thresholds on va40
    va_real = []
    with torch.no_grad():
        for d in va_docs:
            seq_h = model.forward_top_layers(d["h_in"].to(device=device, dtype=torch.float32), d["attn_1d"].to(device))
            pr = torch.sigmoid(model.score_token_spans(seq_h, d["tok_spans"])).cpu().tolist()
            for p, y in zip(pr, d["ys"]):
                if y == 1.0:
                    va_real.append(p)
    thresholds = {
        "cal_1pct": round(float(np.quantile(va_real, 0.01)), 6),
        "cal_2pct": round(float(np.quantile(va_real, 0.02)), 6),
        "cal_5pct": round(float(np.quantile(va_real, 0.05)), 6),
    }
    print(f"Best ep={best_ep} (va40_loss={best_vl:.4f}) | thresholds={thresholds}", flush=True)

    # Evaluate blind on lsf200_test & val400
    eval_report: Dict[str, Any] = {
        "adapter_type": "A3_LoRA_SpanOnly",
        "trainable_params": n_params,
        "best_epoch": best_ep,
        "va40_loss": round(best_vl, 4),
        "thresholds": thresholds,
        "splits": {},
    }
    for sname, sobj in [("lsf200_test", sp_tst), ("val400", sp_val400)]:
        y_all, p_all = [], []
        probs_by_doc = {}
        with torch.no_grad():
            for d in sobj["docs"]:
                if not d["cands"]:
                    probs_by_doc[d["doc_id"]] = []
                    continue
                seq_h = model.forward_top_layers(d["h_in"].to(device=device, dtype=torch.float32), d["attn_1d"].to(device))
                pr = torch.sigmoid(model.score_token_spans(seq_h, d["tok_spans"])).cpu().tolist()
                probs_by_doc[d["doc_id"]] = pr
                y_all.extend(d["ys"])
                p_all.extend(pr)

        auc = round(float(roc_auc_score(y_all, p_all)), 4)
        base_t = {d["doc_id"]: [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in d["cands"]] for d in sobj["docs"]}
        sp_res = {"auc": auc, "greedy_nms": compute_5way_ner(sobj["gold_by_doc"], base_t, sobj["doc_ids"])}
        for cname, thr in thresholds.items():
            kept_t = {
                d["doc_id"]: [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c, p in zip(d["cands"], probs_by_doc[d["doc_id"]]) if p >= thr]
                for d in sobj["docs"]
            }
            m5 = compute_5way_ner(sobj["gold_by_doc"], kept_t, sobj["doc_ids"])
            tri = compute_tripartite(sobj["gold_by_doc"], base_t, kept_t, sobj["doc_ids"])
            sp_res[cname] = {"ner_5way": m5, "tripartite_vs_nms": tri}
        eval_report["splits"][sname] = sp_res
        c1 = sp_res["cal_1pct"]["ner_5way"]
        print(
            f"[{sname:<11}] AUC={auc:.4f} | cal_1pct: spans={c1['strict_exact']['total_pred']} "
            f"Strict={c1['strict_exact']['F1']:.2f} Neutral={c1['neutral_mention']['F1']:.2f} "
            f"Tri={sp_res['cal_1pct']['tripartite_vs_nms']}",
            flush=True,
        )

    ckpt_path = save_lora_entityness(model, args.out_ckpt, thresholds=thresholds, metadata=eval_report)
    rep_path = Path(args.out_report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(f"Saved baseline adapter ({ckpt_path.stat().st_size / 1e6:.2f} MB) -> {ckpt_path}", flush=True)
    print(f"Saved baseline report -> {rep_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
