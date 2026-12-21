"""Mandatory 5-Way NER Evaluation Suite & BRAT Dataset Loader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from .stage1_spanner import ID2LABEL_10

CANONICAL_9 = set(ID2LABEL_10[1:])
LABEL_NORMALIZATION = {
    "Beauty_and_Cleaning": "Personal_care_products_and_cosmetic_procedures",
    "Drugs": "Substance_use",
    "Physical_activity": "Physical_activities",
    "Personal_care_products_and_cosmetic_procedures": "Personal_care_products_and_cosmetic_procedures",
    "Substance_use": "Substance_use",
    "Physical_activities": "Physical_activities",
    "Environmental_exposures": "Environmental_exposures",
    "Mental_health_practices": "Mental_health_practices",
    "Non_physical_leisure_time_activities": "Non_physical_leisure_time_activities",
    "Nutrition": "Nutrition",
    "Sleep": "Sleep",
    "Socioeconomic_factors": "Socioeconomic_factors",
}


def spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def parse_brat_entities(ann_path: Path) -> List[Tuple[int, int, str]]:
    """Parse BRAT `.ann` entity lines into `(start_char, end_char, canonical_label)` tuples."""
    entities: List[Tuple[int, int, str]] = []
    if not ann_path.exists():
        return entities
    for raw in ann_path.read_text(encoding="utf-8").splitlines():
        if not raw.startswith("T"):
            continue
        parts = raw.split("\t")
        if len(parts) < 2:
            continue
        meta = parts[1].strip()
        m = re.match(r"^(\S+)\s+(.+)$", meta)
        if not m:
            continue
        raw_lbl = m.group(1)
        lbl = LABEL_NORMALIZATION.get(raw_lbl, raw_lbl)
        if lbl not in CANONICAL_9:
            continue
        offsets_part = m.group(2)
        seg_pairs = [seg.strip().split() for seg in offsets_part.split(";")]
        try:
            start = min(int(p[0]) for p in seg_pairs if len(p) >= 2)
            end = max(int(p[-1]) for p in seg_pairs if len(p) >= 2)
        except ValueError:
            continue
        if end > start:
            entities.append((start, end, lbl))
    return sorted(set(entities))


def load_brat_dataset(data_dir: Path) -> Tuple[List[str], Dict[str, str], Dict[str, List[Tuple[int, int, str]]]]:
    """Load all `.txt` (and optional `.ann`) files from `data_dir`."""
    txt_files = sorted(data_dir.glob("*.txt"))
    doc_ids: List[str] = []
    text_by_doc: Dict[str, str] = {}
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]] = {}
    for tp in txt_files:
        did = tp.stem
        doc_ids.append(did)
        text_by_doc[did] = tp.read_text(encoding="utf-8")
        ann_path = tp.with_suffix(".ann")
        gold_by_doc[did] = parse_brat_entities(ann_path) if ann_path.exists() else []
    return doc_ids, text_by_doc, gold_by_doc


def compute_5way_ner(
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]],
    doc_ids: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """
    Compute all 5 mandatory NER formulations over `doc_ids`:
      1. strict_exact: exact (start, end, label), 1-to-1
      2. partial_muc7: overlap + same label, 1-to-1 greedy matching
      3. candidate_mention: overlap + same label, coverage-aware (many-to-one P)
      4. boundary_mention: overlap (label-agnostic), coverage-aware (many-to-one P)
      5. neutral_mention: overlap + same label; unoccupied matching golds = TP,
         already-occupied overlapping predictions = Neutral (excluded from P & R), non-overlapping = FP
    """
    total_g = total_p = strict_tp = muc_tp = 0
    cand_p_tp = cand_g_cov = bnd_p_tp = bnd_g_cov = 0
    neut_tp = neut_fp = neut_dup = 0

    for did in doc_ids:
        golds = gold_by_doc.get(did, [])
        preds = pred_by_doc.get(did, [])
        total_g += len(golds)
        total_p += len(preds)

        strict_tp += len(set(golds) & set(preds))

        matched_g: Set[int] = set()
        for ps, pe, pl in preds:
            for gi, (gs, ge, gl) in enumerate(golds):
                if gi not in matched_g and pl == gl and spans_overlap((ps, pe), (gs, ge)):
                    matched_g.add(gi)
                    muc_tp += 1
                    break

        for ps, pe, pl in preds:
            if any(pl == gl and spans_overlap((ps, pe), (gs, ge)) for gs, ge, gl in golds):
                cand_p_tp += 1
        for gs, ge, gl in golds:
            if any(pl == gl and spans_overlap((ps, pe), (gs, ge)) for ps, pe, pl in preds):
                cand_g_cov += 1

        for ps, pe, _ in preds:
            if any(spans_overlap((ps, pe), (gs, ge)) for gs, ge, _ in golds):
                bnd_p_tp += 1
        for gs, ge, _ in golds:
            if any(spans_overlap((ps, pe), (gs, ge)) for ps, pe, _ in preds):
                bnd_g_cov += 1

        doc_cov_neutral: Set[int] = set()
        for ps, pe, pl in preds:
            hits = [gi for gi, (gs, ge, gl) in enumerate(golds) if pl == gl and spans_overlap((ps, pe), (gs, ge))]
            if not hits:
                neut_fp += 1
            else:
                new_g = [gi for gi in hits if gi not in doc_cov_neutral]
                if new_g:
                    for gi in new_g:
                        doc_cov_neutral.add(gi)
                        neut_tp += 1
                else:
                    neut_dup += 1

    def _prf(tp_p: int, tp_r: int) -> Dict[str, Any]:
        p = tp_p / total_p if total_p else 0.0
        r = tp_r / total_g if total_g else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return {
            "P": round(p * 100, 2),
            "R": round(r * 100, 2),
            "F1": round(f1 * 100, 2),
            "covered_gold": tp_r,
            "total_gold": total_g,
            "total_pred": total_p,
        }

    neut_denom = neut_tp + neut_fp
    neut_p = neut_tp / neut_denom if neut_denom else 0.0
    neut_r = neut_tp / total_g if total_g else 0.0
    neut_f1 = 2 * neut_p * neut_r / (neut_p + neut_r) if (neut_p + neut_r) else 0.0

    return {
        "strict_exact": _prf(strict_tp, strict_tp),
        "partial_muc7": _prf(muc_tp, muc_tp),
        "candidate_mention": _prf(cand_p_tp, cand_g_cov),
        "boundary_mention": _prf(bnd_p_tp, bnd_g_cov),
        "neutral_mention": {
            "P": round(neut_p * 100, 2),
            "R": round(neut_r * 100, 2),
            "F1": round(neut_f1 * 100, 2),
            "tp": neut_tp,
            "fp": neut_fp,
            "neutral": neut_dup,
            "covered_gold": neut_tp,
            "total_gold": total_g,
            "total_pred": total_p,
        },
    }


def compute_tripartite(
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    base_by_doc: Dict[str, List[Tuple[int, int, str]]],
    model_by_doc: Dict[str, List[Tuple[int, int, str]]],
    doc_ids: Sequence[str],
) -> Dict[str, Any]:
    """Tri-Partite Outcome Classification (Strict Exact): True Causal Wins, Neutral/Inert, Regressions/Hurt."""
    wins = hurt = inert = 0
    for did in doc_ids:
        g_set = set(gold_by_doc.get(did, []))
        b_set = set(base_by_doc.get(did, []))
        m_set = set(model_by_doc.get(did, []))
        for g in g_set:
            in_b, in_m = g in b_set, g in m_set
            if not in_b and in_m:
                wins += 1
            elif in_b and not in_m:
                hurt += 1
            elif in_b and in_m:
                inert += 1
        for p in m_set - g_set:
            if p not in b_set:
                hurt += 1
        for p in b_set - g_set:
            if p not in m_set:
                wins += 1
    return {"true_causal_wins": wins, "neutral_inert": inert, "regressions_hurt": hurt}


def compute_iou_credit(
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]],
    doc_ids: Sequence[str],
) -> Dict[str, Any]:
    """
    Boundary-aware Stage-1.5 IoU-Credit metric (label-agnostic char IoU):
      - Greedy 1-to-1 match predictions to gold spans by descending char_IoU
        (prevents duplicate overlapping predictions from double-counting the same gold).
      - Exact match (`IoU == 1.0`): credit = +1.0 (`n_exact`)
      - Partial overlap (`0 < IoU < 1.0`): credit = +IoU (`n_partial`)
      - Pure FP (`IoU == 0.0` or unmatched duplicate): `n_pure_fp`
      - Reports BOTH:
          * Soft IoU-P/R/F1 (Pure FP = 0)
          * Net IoU-Credit = sum_iou_credit - 1.0 * n_pure_fp (Pure FP = -1)
    """
    n_exact = 0
    n_partial = 0
    n_pure_fp = 0
    total_gold = 0
    total_pred = 0
    sum_credit = 0.0

    for did in doc_ids:
        golds = gold_by_doc.get(did, [])
        preds = pred_by_doc.get(did, [])
        total_gold += len(golds)
        total_pred += len(preds)

        pairs: List[Tuple[float, int, int]] = []
        for pi, (ps, pe, _) in enumerate(preds):
            for gi, (gs, ge, _) in enumerate(golds):
                inter = max(0, min(pe, ge) - max(ps, gs))
                if inter > 0:
                    union = (pe - ps) + (ge - gs) - inter
                    iou = inter / union if union > 0 else 0.0
                    if iou > 0.0:
                        pairs.append((iou, pi, gi))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_p: Set[int] = set()
        matched_g: Set[int] = set()
        for iou, pi, gi in pairs:
            if pi in matched_p or gi in matched_g:
                continue
            matched_p.add(pi)
            matched_g.add(gi)
            if iou >= 1.0 - 1e-9:
                n_exact += 1
                sum_credit += 1.0
            else:
                n_partial += 1
                sum_credit += iou

        n_pure_fp += len(preds) - len(matched_p)

    net_credit = sum_credit - float(n_pure_fp)
    net_per_gold = net_credit / total_gold if total_gold else 0.0
    net_per_pred = net_credit / total_pred if total_pred else 0.0
    soft_per_pred = sum_credit / total_pred if total_pred else 0.0
    soft_p = soft_per_pred * 100.0
    soft_r = (sum_credit / total_gold * 100.0) if total_gold else 0.0
    soft_f1 = (2.0 * soft_p * soft_r / (soft_p + soft_r)) if (soft_p + soft_r) else 0.0

    return {
        "n_exact": n_exact,
        "n_partial": n_partial,
        "n_pure_fp": n_pure_fp,
        "total_pred": total_pred,
        "total_gold": total_gold,
        "sum_iou_credit": round(sum_credit, 4),
        "net_iou_credit": round(net_credit, 4),
        "net_credit_per_gold": round(net_per_gold, 4),
        "net_credit_per_pred": round(net_per_pred, 4),
        "soft_credit_per_pred": round(soft_per_pred, 4),
        "soft_iou_P": round(soft_p, 2),
        "soft_iou_R": round(soft_r, 2),
        "soft_iou_F1": round(soft_f1, 2),
    }


def format_iou_credit_summary(iou_rep: Dict[str, Any], label: str = "Model") -> str:
    net_per_sp = iou_rep.get("net_credit_per_pred", 0.0)
    soft_per_sp = iou_rep.get("soft_credit_per_pred", 0.0)
    return (
        f"[{label}] Exact={iou_rep['n_exact']} Part={iou_rep['n_partial']} PureFP={iou_rep['n_pure_fp']} "
        f"(n={iou_rep['total_pred']}) | "
        f"SoftIoU={iou_rep['soft_iou_P']:.1f}/{iou_rep['soft_iou_R']:.1f}/{iou_rep['soft_iou_F1']:.2f} | "
        f"NetCredit={iou_rep['net_iou_credit']:+.1f} "
        f"(Net/Sp={net_per_sp:+.3f}, Soft/Sp={soft_per_sp:.3f}, {iou_rep['net_credit_per_gold']:+.3f}/gold)"
    )


def format_5way_summary(metrics: Dict[str, Dict[str, Any]], label: str = "Model") -> str:
    s = metrics["strict_exact"]
    m = metrics["partial_muc7"]
    c = metrics["candidate_mention"]
    b = metrics["boundary_mention"]
    n = metrics["neutral_mention"]
    return (
        f"[{label}] preds={s['total_pred']} gold={s['total_gold']} | "
        f"Strict={s['P']:.1f}/{s['R']:.1f}/{s['F1']:.2f} ({s['covered_gold']}) | "
        f"MUC7={m['P']:.1f}/{m['R']:.1f}/{m['F1']:.2f} ({m['covered_gold']}) | "
        f"Cand={c['P']:.1f}/{c['R']:.1f}/{c['F1']:.2f} | "
        f"Bound={b['P']:.1f}/{b['R']:.1f}/{b['F1']:.2f} | "
        f"Neutral={n['P']:.1f}/{n['R']:.1f}/{n['F1']:.2f} (cov={n['covered_gold']}, neut={n['neutral']})"
    )
