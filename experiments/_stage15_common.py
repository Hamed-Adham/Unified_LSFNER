"""Shared fresh-execution harness for Spec 011 Stage-1.5 paper-backed ablations."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    LoRAEntitynessSpanOnly,
    apply_stage1_filter,
    compute_5way_ner,
    compute_iou_credit,
    compute_tripartite,
    extract_bottom_hidden,
    extract_candidates_from_text,
    greedy_nms,
    hygiene_filter_candidates,
    load_brat_dataset,
)

DEFAULT_SPANNER_DIR = "HamedAdham/bioclinical-modernbert-large-lsf400-spanner"
FILTER_NAME = "crc_ex_nono"
FILTER_THRESHOLD = 0.0361
FILTER_LABEL = f"{FILTER_NAME} ({FILTER_THRESHOLD:.4f})"

# Strictly excludes test400 (`data/400Abstracts/reviewed_balanced/test`)
DEFAULT_SPLITS: Dict[str, Path] = {
    "train240": REPO_ROOT / "data/400Abstracts/reviewed_balanced/train",
    "lsf200_train120": REPO_ROOT / "data/200Abstracts/train",
    "lsf200_val40": REPO_ROOT / "data/200Abstracts/val",
    "lsf200_test": REPO_ROOT / "data/200Abstracts/test",
    "val400": REPO_ROOT / "data/400Abstracts/reviewed_balanced/val",
}


def spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def char_iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter == 0:
        return 0.0
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def assert_no_test400(split_dirs: Dict[str, Path]) -> None:
    for name, path in split_dirs.items():
        norm = str(path.resolve()).replace("\\", "/")
        if "400Abstracts/reviewed_balanced/test" in norm:
            raise RuntimeError(f"Locked split violation: {name} points to test400 ({norm})")


def get_provenance_config(
    spanner_dir: str = DEFAULT_SPANNER_DIR,
    filter_name: str = FILTER_NAME,
    filter_threshold: float = FILTER_THRESHOLD,
    split_dirs: Dict[str, Path] | None = None,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    sdirs = split_dirs or DEFAULT_SPLITS
    assert_no_test400(sdirs)
    cfg: Dict[str, Any] = {
        "git_commit": git_short_commit(),
        "base_checkpoint": spanner_dir,
        "tokenizer_path": spanner_dir,
        "filter_name": filter_name,
        "filter_threshold": filter_threshold,
        "splits": {k: str(v) for k, v in sdirs.items()},
    }
    if extra:
        cfg.update(extra)
    return cfg


def build_blind_anchor_clusters(pool: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """
    Build blind anchor clusters from Stage-1 pool (zero GT access):
      - Anchor seeds = greedy_nms(pool, score_key='lsf_total_prob')
      - Every candidate is assigned to its highest-IoU overlapping anchor
      - Anchor is always index 0 of its cluster
    """
    anchors = greedy_nms(pool, score_key="lsf_total_prob")
    if not anchors:
        return []
    clusters: List[List[Dict[str, Any]]] = [[a] for a in anchors]
    anchor_keys = {(int(a["start"]), int(a["end"])): idx for idx, a in enumerate(anchors)}

    for c in pool:
        key = (int(c["start"]), int(c["end"]))
        if key in anchor_keys:
            continue
        best_idx = -1
        best_iou = 0.0
        for idx, a in enumerate(anchors):
            ov = char_iou(key, (int(a["start"]), int(a["end"])))
            if ov > best_iou:
                best_iou = ov
                best_idx = idx
        if best_idx >= 0 and best_iou > 0.0:
            clusters[best_idx].append(c)
    return clusters


def align_gold_token_boundaries(
    tokenizer: Any,
    text: str,
    golds: Sequence[Tuple[int, int, str]],
    max_length: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build binary `[seq_len]` start-token and end-token masks strictly from training/val gold spans."""
    enc = tokenizer(
        text,
        return_offsets_mapping=True,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    offsets = enc["offset_mapping"][0].tolist()
    seq_len = len(offsets)
    start_mask = torch.zeros(seq_len, dtype=torch.float32)
    end_mask = torch.zeros(seq_len, dtype=torch.float32)

    valid_tokens = [(i, int(ts), int(te)) for i, (ts, te) in enumerate(offsets) if te > ts]
    if not valid_tokens or not golds:
        return start_mask, end_mask

    for gs, ge, _ in golds:
        gs_i, ge_i = int(gs), int(ge)
        ov_toks = [i for i, ts, te in valid_tokens if max(ts, gs_i) < min(te, ge_i)]
        if ov_toks:
            start_mask[ov_toks[0]] = 1.0
            end_mask[ov_toks[-1]] = 1.0
    return start_mask, end_mask


def count_span_types(
    docs: Sequence[Dict[str, Any]],
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]],
) -> Dict[str, int]:
    """Count exact, high-IoU (>=0.70), low-IoU (0<IoU<0.70), and pure-FP spans."""
    n_exact = n_high = n_low = n_pure_fp = 0
    for d in docs:
        golds = [(int(gs), int(ge)) for gs, ge, _ in d["golds"]]
        for ps, pe, _ in pred_by_doc.get(d["doc_id"], []):
            best = max((char_iou((ps, pe), g) for g in golds), default=0.0)
            if best >= 1.0 - 1e-9:
                n_exact += 1
            elif best >= 0.70:
                n_high += 1
            elif best > 0.0:
                n_low += 1
            else:
                n_pure_fp += 1
    return {
        "n_exact": n_exact,
        "n_high_iou_070": n_high,
        "n_low_iou": n_low,
        "n_pure_fp": n_pure_fp,
        "total_pred": n_exact + n_high + n_low + n_pure_fp,
    }


def _strip_embeddings(cands: List[Dict[str, Any]]) -> None:
    for c in cands:
        for k in ("span_embedding", "left_context_embedding", "right_context_embedding"):
            c.pop(k, None)


def prepare_stage15_splits(
    spanner_model: nn.Module,
    tokenizer: Any,
    max_len: int = 2048,
    n_top_layers: int = 4,
    hygiene_mode: str = "none",
    filter_name: str = FILTER_NAME,
    filter_threshold: float = FILTER_THRESHOLD,
    split_dirs: Dict[str, Path] | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Run fresh forward passes on all 5 splits (never test400, zero cached predictions)."""
    sdirs = split_dirs or DEFAULT_SPLITS
    assert_no_test400(sdirs)
    t0 = time.perf_counter()
    prepared: Dict[str, Dict[str, Any]] = {}

    for name, sdir in sdirs.items():
        doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(sdir)
        docs: List[Dict[str, Any]] = []
        for did in doc_ids:
            txt = text_by_doc[did]
            golds = gold_by_doc[did]
            gold_spans = [(int(gs), int(ge)) for gs, ge, _ in golds]

            h_in, attn_1d = extract_bottom_hidden(
                spanner_model, tokenizer, txt, n_top_layers=n_top_layers, max_length=max_len
            )
            raw = extract_candidates_from_text(
                spanner_model,
                tokenizer,
                txt,
                max_length=max_len,
                min_score=filter_threshold,
                score_type="nono",
                mc_passes=1,
                seed=seed,
            )
            _strip_embeddings(raw)
            pool_unfiltered = apply_stage1_filter(raw, filter_name=filter_name, threshold=filter_threshold)
            pool = hygiene_filter_candidates(pool_unfiltered, txt, mode=hygiene_mode)
            anchors = greedy_nms(pool, score_key="lsf_total_prob")
            clusters = build_blind_anchor_clusters(pool)

            tok_spans_raw = [(int(c["token_start"]), int(c["token_end"])) for c in pool]
            ys_raw = [
                float(int(any(spans_overlap((int(c["start"]), int(c["end"])), g) for g in gold_spans)))
                for c in pool
            ]
            tok_spans_anchor = [(int(a["token_start"]), int(a["token_end"])) for a in anchors]
            ys_anchor = [
                float(int(any(spans_overlap((int(a["start"]), int(a["end"])), g) for g in gold_spans)))
                for a in anchors
            ]
            start_mask, end_mask = align_gold_token_boundaries(tokenizer, txt, golds, max_length=max_len)

            docs.append(
                {
                    "doc_id": did,
                    "text": txt,
                    "h_in": h_in.cpu().to(torch.float16),
                    "attn_1d": attn_1d.cpu(),
                    "raw_unfiltered": pool_unfiltered,
                    "raw_pool": pool,
                    "anchors": anchors,
                    "clusters": clusters,
                    "tok_spans_raw": tok_spans_raw,
                    "ys_raw": ys_raw,
                    "tok_spans_anchor": tok_spans_anchor,
                    "ys_anchor": ys_anchor,
                    "gold_start_mask": start_mask,
                    "gold_end_mask": end_mask,
                    "golds": golds,
                }
            )
        if verbose:
            n_raw = sum(len(d["raw_pool"]) for d in docs)
            n_anc = sum(len(d["anchors"]) for d in docs)
            n_gt = sum(len(d["golds"]) for d in docs)
            print(
                f"[{name:<15}] docs={len(docs):3d} gt={n_gt:4d} raw={n_raw:4d} nms={n_anc:4d} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        prepared[name] = {
            "doc_ids": doc_ids,
            "text_by_doc": text_by_doc,
            "gold_by_doc": gold_by_doc,
            "docs": docs,
        }
    return prepared


def _cands_to_tuples(docs: Sequence[Dict[str, Any]], key: str) -> Dict[str, List[Tuple[int, int, str]]]:
    return {
        d["doc_id"]: [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in d[key]]
        for d in docs
    }


def _count_gold_coverage(
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]],
    doc_ids: Sequence[str],
) -> Tuple[int, int]:
    """Label-agnostic exact and overlap gold coverage counts."""
    exact_g = overlap_g = 0
    for did in doc_ids:
        preds = [(ps, pe) for ps, pe, _ in pred_by_doc.get(did, [])]
        for gs, ge, _ in gold_by_doc.get(did, []):
            if any(ps == gs and pe == ge for ps, pe in preds):
                exact_g += 1
                overlap_g += 1
            elif any(spans_overlap((ps, pe), (gs, ge)) for ps, pe in preds):
                overlap_g += 1
    return exact_g, overlap_g


def compute_split_ceilings(sobj: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Dataset GT total, Raw Ceiling, and Greedy NMS Ceiling for a split."""
    doc_ids = sobj["doc_ids"]
    gold_by_doc = sobj["gold_by_doc"]
    docs = sobj["docs"]

    raw_preds = _cands_to_tuples(docs, "raw_pool")
    nms_preds = _cands_to_tuples(docs, "anchors")

    raw_ex, raw_ov = _count_gold_coverage(gold_by_doc, raw_preds, doc_ids)
    nms_ex, nms_ov = _count_gold_coverage(gold_by_doc, nms_preds, doc_ids)

    raw_ic = compute_iou_credit(gold_by_doc, raw_preds, doc_ids)
    nms_ic = compute_iou_credit(gold_by_doc, nms_preds, doc_ids)
    raw_5w = compute_5way_ner(gold_by_doc, raw_preds, doc_ids)
    nms_5w = compute_5way_ner(gold_by_doc, nms_preds, doc_ids)
    raw_st = count_span_types(docs, raw_preds)
    nms_st = count_span_types(docs, nms_preds)

    return {
        "dataset_gt_total": sum(len(gold_by_doc.get(did, [])) for did in doc_ids),
        "raw_ceiling": {
            "total_pred": raw_ic["total_pred"],
            "exact_gold": raw_ex,
            "overlap_gold": raw_ov,
            "iou_credit": raw_ic,
            "ner_5way": raw_5w,
            "span_types": raw_st,
        },
        "nms_ceiling": {
            "total_pred": nms_ic["total_pred"],
            "exact_gold": nms_ex,
            "overlap_gold": nms_ov,
            "iou_credit": nms_ic,
            "ner_5way": nms_5w,
            "span_types": nms_st,
        },
        "base_nms_preds": nms_preds,
    }


def calibrate_val40_thresholds(real_probs: Sequence[float]) -> Dict[str, float]:
    if not real_probs:
        return {"cal_1pct": 0.0, "cal_2pct": 0.0, "cal_5pct": 0.0}
    arr = np.asarray(real_probs, dtype=np.float64)
    return {
        "cal_1pct": round(float(np.quantile(arr, 0.01)), 6),
        "cal_2pct": round(float(np.quantile(arr, 0.02)), 6),
        "cal_5pct": round(float(np.quantile(arr, 0.05)), 6),
    }


def evaluate_predictions_against_ceilings(
    sobj: Dict[str, Any],
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]],
    base_preds: Dict[str, List[Tuple[int, int, str]]],
    nms_ceiling: Dict[str, Any],
    trainable_params: int,
) -> Dict[str, Any]:
    """Build standardized Stage15ExperimentReport calibration block."""
    doc_ids = sobj["doc_ids"]
    gold_by_doc = sobj["gold_by_doc"]
    docs = sobj["docs"]

    ic = compute_iou_credit(gold_by_doc, pred_by_doc, doc_ids)
    ner5 = compute_5way_ner(gold_by_doc, pred_by_doc, doc_ids)
    tri = compute_tripartite(gold_by_doc, base_preds, pred_by_doc, doc_ids)
    st = count_span_types(docs, pred_by_doc)
    ex_g, ov_g = _count_gold_coverage(gold_by_doc, pred_by_doc, doc_ids)

    base_st = nms_ceiling["span_types"]
    pure_fp_dropped = base_st["n_pure_fp"] - st["n_pure_fp"]
    pure_fp_drop_pct = round(100.0 * pure_fp_dropped / max(1, base_st["n_pure_fp"]), 2)

    return {
        "trainable_params": int(trainable_params),
        "delta_vs_nms_ceiling": {
            "exact_delta": ex_g - int(nms_ceiling["exact_gold"]),
            "overlap_delta": ov_g - int(nms_ceiling["overlap_gold"]),
            "exact_gold": ex_g,
            "overlap_gold": ov_g,
            "exact_plus_high_iou_070": st["n_exact"] + st["n_high_iou_070"],
            "pure_fp_dropped": pure_fp_dropped,
            "pure_fp_drop_pct": pure_fp_drop_pct,
        },
        "ner_5way": ner5,
        "iou_credit": ic,
        "tripartite_vs_baseline": tri,
        "span_types": st,
    }


def save_json_report(report: Dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out_path


def count_trainable_params(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head_p = sum(p.numel() for p in model.head.parameters() if p.requires_grad) if hasattr(model, "head") else 0
    aux_p = 0
    for attr in ("start_head", "end_head", "attn_pool_scorer"):
        mod = getattr(model, attr, None)
        if mod is not None:
            aux_p += sum(p.numel() for p in mod.parameters() if p.requires_grad)
    lora_p = total - head_p - aux_p
    return {"total": total, "lora": lora_p, "head": head_p, "aux": aux_p}


def train_lora_variant(
    spanner_model: nn.Module,
    tr_docs: Sequence[Dict[str, Any]],
    va_docs: Sequence[Dict[str, Any]],
    device: str,
    mode: str = "post_nms",
    epochs: int = 4,
    lr: float = 3e-4,
    seed: int = 42,
    grad_accum: int = 4,
    n_top_layers: int = 4,
    r: int = 8,
    head_arch: str = "baseline_256_128",
    boundary_mode: str = "none",
    boundary_lambda: float = 0.2,
    use_ext_boundaries: bool = False,
    use_attn_pool: bool = False,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    label: str = "variant",
) -> Tuple[LoRAEntitynessSpanOnly, Dict[str, float], Dict[str, Any]]:
    """
    Train one LoRAEntitynessSpanOnly variant in `post_nms` or `raw_prenms` mode.
    Early stopping always uses plain entityness BCE on `lsf200_val40` for apples-to-apples comparisons.
    """
    assert mode in ("post_nms", "raw_prenms"), f"Unsupported mode={mode!r}"
    span_key = "tok_spans_anchor" if mode == "post_nms" else "tok_spans_raw"
    y_key = "ys_anchor" if mode == "post_nms" else "ys_raw"

    tr_use = [d for d in tr_docs if d[span_key]]
    va_use = [d for d in va_docs if d[span_key]]

    torch.manual_seed(seed)
    np.random.seed(seed)
    t_start = time.perf_counter()

    model = LoRAEntitynessSpanOnly(
        spanner_model.encoder,
        n_top_layers=n_top_layers,
        r=r,
        alpha=float(r * 2),
        head_arch=head_arch,
        boundary_mode=boundary_mode,
        boundary_lambda=boundary_lambda,
        use_ext_boundaries=use_ext_boundaries,
        use_attn_pool=use_attn_pool,
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    pcounts = count_trainable_params(model)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)

    ent_loss_fn = loss_fn or (lambda lo, y: F.binary_cross_entropy_with_logits(lo, y))
    best_vl = 1e9
    best_ep = 0
    best_weights: Dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr_use))
        tr_losses: List[float] = []
        opt.zero_grad()
        for step, idx in enumerate(perm, 1):
            d = tr_use[int(idx)]
            h_in = d["h_in"].to(device=device, dtype=torch.float32)
            attn_1d = d["attn_1d"].to(device)
            seq_h = model.forward_top_layers(h_in, attn_1d)
            logits = model.score_token_spans(seq_h, d[span_key])
            ys_t = torch.tensor(d[y_key], dtype=torch.float32, device=device)
            loss = ent_loss_fn(logits, ys_t)

            if boundary_mode != "none":
                st_logits, en_logits = model.score_token_boundaries(seq_h)
                valid_mask = attn_1d[0].bool()
                bnd_loss = logits.sum() * 0.0
                if st_logits is not None:
                    st_y = d["gold_start_mask"].to(device)
                    bnd_loss = bnd_loss + F.binary_cross_entropy_with_logits(st_logits[valid_mask], st_y[valid_mask])
                if en_logits is not None:
                    en_y = d["gold_end_mask"].to(device)
                    bnd_loss = bnd_loss + F.binary_cross_entropy_with_logits(en_logits[valid_mask], en_y[valid_mask])
                loss = loss + boundary_lambda * bnd_loss

            (loss / float(grad_accum)).backward()
            tr_losses.append(float(loss.item()))
            if step % grad_accum == 0 or step == len(perm):
                nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad()

        model.eval()
        va_losses: List[float] = []
        with torch.no_grad():
            for d in va_use:
                seq_h = model.forward_top_layers(
                    d["h_in"].to(device=device, dtype=torch.float32), d["attn_1d"].to(device)
                )
                logits = model.score_token_spans(seq_h, d[span_key])
                ys_t = torch.tensor(d[y_key], dtype=torch.float32, device=device)
                va_losses.append(float(F.binary_cross_entropy_with_logits(logits, ys_t).item()))
        vl = float(np.mean(va_losses))
        print(
            f"  [{label} | {mode}] Ep {ep}/{epochs} | tr_loss={np.mean(tr_losses):.4f} | va40_bce={vl:.4f}",
            flush=True,
        )
        if vl < best_vl:
            best_vl = vl
            best_ep = ep
            best_weights = model.trainable_state_dict()

    if best_weights is not None:
        model.load_trainable_state_dict(best_weights)
    model.eval()

    va_real_probs: List[float] = []
    va_start_real: List[float] = []
    va_end_real: List[float] = []
    with torch.no_grad():
        for d in va_use:
            seq_h = model.forward_top_layers(
                d["h_in"].to(device=device, dtype=torch.float32), d["attn_1d"].to(device)
            )
            pr = torch.sigmoid(model.score_token_spans(seq_h, d[span_key])).cpu().tolist()
            for p, y in zip(pr, d[y_key]):
                if y == 1.0:
                    va_real_probs.append(p)
            if boundary_mode != "none":
                st_l, en_l = model.score_token_boundaries(seq_h)
                st_m = d["gold_start_mask"].bool().tolist()
                en_m = d["gold_end_mask"].bool().tolist()
                if st_l is not None:
                    sp = torch.sigmoid(st_l).cpu().tolist()
                    va_start_real.extend(sp[i] for i, flag in enumerate(st_m) if flag)
                if en_l is not None:
                    ep_l = torch.sigmoid(en_l).cpu().tolist()
                    va_end_real.extend(ep_l[i] for i, flag in enumerate(en_m) if flag)

    thresholds = calibrate_val40_thresholds(va_real_probs)
    meta: Dict[str, Any] = {
        "best_epoch": best_ep,
        "va40_bce": round(best_vl, 4),
        "train_time_sec": round(time.perf_counter() - t_start, 2),
        "param_counts": pcounts,
        "thresholds": thresholds,
    }
    if boundary_mode != "none":
        meta["start_thresholds"] = calibrate_val40_thresholds(va_start_real)
        if boundary_mode == "start_and_end":
            meta["end_thresholds"] = calibrate_val40_thresholds(va_end_real)
    return model, thresholds, meta


def evaluate_lora_on_splits(
    model: LoRAEntitynessSpanOnly,
    splits: Dict[str, Dict[str, Any]],
    ceilings: Dict[str, Dict[str, Any]],
    thresholds: Dict[str, float],
    device: str,
    mode: str = "post_nms",
    baseline_preds_by_split: Dict[str, Dict[str, List[Tuple[int, int, str]]]] | None = None,
    boundary_start_thrs: Dict[str, float] | None = None,
    boundary_end_thrs: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """Evaluate a trained LoRA model on blind `lsf200_test` and `val400` in post-NMS or raw pre-NMS mode."""
    assert mode in ("post_nms", "raw_prenms")
    cand_key = "anchors" if mode == "post_nms" else "raw_pool"
    span_key = "tok_spans_anchor" if mode == "post_nms" else "tok_spans_raw"
    y_key = "ys_anchor" if mode == "post_nms" else "ys_raw"
    pcounts = count_trainable_params(model)
    out: Dict[str, Any] = {}

    model.eval()
    for sname in ("lsf200_test", "val400"):
        sobj = splits[sname]
        ceil = ceilings[sname]
        base_preds = (
            baseline_preds_by_split[sname]
            if baseline_preds_by_split is not None
            else ceil["base_nms_preds"]
        )
        probs_by_doc: Dict[str, List[float]] = {}
        st_probs_by_doc: Dict[str, List[float]] = {}
        en_probs_by_doc: Dict[str, List[float]] = {}
        y_all: List[float] = []
        p_all: List[float] = []

        with torch.no_grad():
            for d in sobj["docs"]:
                if not d[cand_key]:
                    probs_by_doc[d["doc_id"]] = []
                    st_probs_by_doc[d["doc_id"]] = []
                    en_probs_by_doc[d["doc_id"]] = []
                    continue
                seq_h = model.forward_top_layers(
                    d["h_in"].to(device=device, dtype=torch.float32), d["attn_1d"].to(device)
                )
                pr = torch.sigmoid(model.score_token_spans(seq_h, d[span_key])).cpu().tolist()
                probs_by_doc[d["doc_id"]] = pr
                y_all.extend(d[y_key])
                p_all.extend(pr)
                if boundary_start_thrs is not None or boundary_end_thrs is not None:
                    st_l, en_l = model.score_token_boundaries(seq_h)
                    st_probs_by_doc[d["doc_id"]] = torch.sigmoid(st_l).cpu().tolist() if st_l is not None else []
                    en_probs_by_doc[d["doc_id"]] = torch.sigmoid(en_l).cpu().tolist() if en_l is not None else []

        auc = round(float(roc_auc_score(y_all, p_all)), 4) if len(set(y_all)) > 1 else 0.0
        sp_entry: Dict[str, Any] = {
            "dataset_gt_total": ceil["dataset_gt_total"],
            "raw_ceiling": ceil["raw_ceiling"],
            "nms_ceiling": ceil["nms_ceiling"],
            "auc": auc,
        }

        for cname in ("cal_1pct", "cal_2pct", "cal_5pct"):
            thr = float(thresholds[cname])
            s_thr = float(boundary_start_thrs[cname]) if boundary_start_thrs is not None else None
            e_thr = float(boundary_end_thrs[cname]) if boundary_end_thrs is not None else None
            pred_by_doc: Dict[str, List[Tuple[int, int, str]]] = {}
            for d in sobj["docs"]:
                did = d["doc_id"]
                kept: List[Dict[str, Any]] = []
                sp = st_probs_by_doc.get(did, [])
                ep = en_probs_by_doc.get(did, [])
                for c, p in zip(d[cand_key], probs_by_doc[did]):
                    if p < thr:
                        continue
                    if s_thr is not None and sp and sp[int(c["token_start"])] < s_thr:
                        continue
                    if e_thr is not None and ep and ep[int(c["token_end"])] < e_thr:
                        continue
                    kept.append(c)
                if mode == "raw_prenms":
                    kept = greedy_nms(kept, score_key="lsf_total_prob")
                pred_by_doc[did] = [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in kept]

            sp_entry[cname] = evaluate_predictions_against_ceilings(
                sobj, pred_by_doc, base_preds, ceil["nms_ceiling"], pcounts["total"]
            )
            sp_entry[cname]["_preds_cache_in_mem"] = pred_by_doc  # popped before JSON save

        out[sname] = sp_entry
    return out


def strip_mem_preds(eval_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Return a clean JSON-serializable copy without in-memory prediction maps."""
    cleaned: Dict[str, Any] = {}
    for sname, sp in eval_dict.items():
        new_sp = {}
        for k, v in sp.items():
            if isinstance(v, dict) and "_preds_cache_in_mem" in v:
                new_sp[k] = {ik: iv for ik, iv in v.items() if ik != "_preds_cache_in_mem"}
            else:
                new_sp[k] = v
        cleaned[sname] = new_sp
    return cleaned


def check_sc003_winner(
    variant_eval: Dict[str, Any],
    baseline_eval: Dict[str, Any],
    cal_key: str = "cal_1pct",
) -> Dict[str, Any]:
    """
    Evaluate SC-003 promotion gate on both blind splits at `cal_1pct`:
      - Must NOT lose > 2% of NMS Exact ceiling (relative to baseline or ceiling)
      - Must improve Pure-FP drop% OR per-span Net Credit (`net_credit_per_pred`) on BOTH blind splits
    """
    details: Dict[str, Any] = {}
    all_pass = True
    for sname in ("lsf200_test", "val400"):
        v = variant_eval[sname][cal_key]
        b = baseline_eval[sname][cal_key]
        nms_ex = int(variant_eval[sname]["nms_ceiling"]["exact_gold"])
        max_exact_loss = max(1, int(np.floor(0.02 * nms_ex)))
        ex_delta_vs_nms = int(v["delta_vs_nms_ceiling"]["exact_delta"])
        exact_ok = (-ex_delta_vs_nms) <= max_exact_loss

        fp_drop_delta = round(
            float(v["delta_vs_nms_ceiling"]["pure_fp_drop_pct"])
            - float(b["delta_vs_nms_ceiling"]["pure_fp_drop_pct"]),
            2,
        )
        net_sp_delta = round(
            float(v["iou_credit"]["net_credit_per_pred"])
            - float(b["iou_credit"]["net_credit_per_pred"]),
            4,
        )
        improved = (fp_drop_delta > 0.0) or (net_sp_delta > 0.0)
        passed = exact_ok and improved
        all_pass = all_pass and passed
        details[sname] = {
            "exact_ok": exact_ok,
            "exact_delta_vs_nms": ex_delta_vs_nms,
            "max_allowed_loss": max_exact_loss,
            "pure_fp_drop_pct_delta_vs_base": fp_drop_delta,
            "net_credit_per_pred_delta_vs_base": net_sp_delta,
            "improved": improved,
            "passed": passed,
        }
    return {"passed_sc003": all_pass, "cal_key": cal_key, "splits": details}


def build_stage15_report(
    experiment: str,
    config: Dict[str, Any],
    runtime_sec: float,
    seed: int = 42,
    filter_label: str = FILTER_LABEL,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    rep: Dict[str, Any] = {
        "experiment": experiment,
        "filter": filter_label,
        "seed": seed,
        "runtime_sec": round(float(runtime_sec), 2),
        "config": config,
    }
    if extra:
        rep.update(extra)
    return rep
