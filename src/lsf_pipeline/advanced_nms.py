"""Advanced GreedyNMS Upgrades: Pairwise MBR-NMS, Global Listwise DP-NMS, and Harnessed GreedyNMS."""

from __future__ import annotations

import bisect
import math
import re
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from .overlap_ranker import char_iou, cluster_overlapping_candidates


def prob_to_logit(p: float, eps: float = 1e-5) -> float:
    p_c = min(max(float(p), eps), 1.0 - eps)
    return math.log(p_c / (1.0 - p_c))


def attach_cluster_ent_features(groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Populate `ent_prob` (default 0.5) and `ent_prob_diff_from_max` on every candidate in each group."""
    for g in groups:
        cands = g.get("candidates", [])
        if not cands:
            continue
        ent_vals = [float(c.get("ent_prob", 0.5)) for c in cands]
        max_ent = max(ent_vals)
        for c, ev in zip(cands, ent_vals):
            c["ent_prob"] = round(ev, 6)
            c["ent_prob_diff_from_max"] = round(ev - max_ent, 6)
    return groups


def build_blind_clusters_p1_span_filter(
    doc_id: str,
    raw_candidates: List[Dict[str, Any]],
    tau_span: float,
) -> List[Dict[str, Any]]:
    """
    Mode P1 (Per-span LoRA Entityness pre-filter before clustering):
      Drop raw candidates with `ent_prob < tau_span`, then build blind connected components.
    """
    kept = [c for c in raw_candidates if float(c.get("ent_prob", 1.0)) >= tau_span]
    groups = cluster_overlapping_candidates(doc_id, kept)
    return attach_cluster_ent_features(groups)


def calibrate_p1_span_threshold(
    val_docs: Sequence[Dict[str, Any]],
    quantile: float = 0.01,
) -> float:
    """Calibrate per-span `tau_span` on `lsf200_val40` so at most `quantile` of Exact-match raw spans are dropped."""
    exact_probs: List[float] = []
    for d in val_docs:
        gold_spans = {(gs, ge) for gs, ge, _ in d["golds"]}
        for c in d["pool"]:
            if (int(c["start"]), int(c["end"])) in gold_spans:
                exact_probs.append(float(c["ent_prob"]))
    if not exact_probs:
        return 0.0
    return float(np.quantile(exact_probs, quantile))

BAD_EDGE_WORDS = {
    "of", "the", "a", "an", "and", "or", "in", "on", "to", "for", "with", "by",
    "at", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "that", "this", "these", "those", "than", "into", "onto", "upon", "about",
    "between", "among", "during", "through", "after", "before", "without", "within",
    "such", "both", "either", "neither", "not", "nor", "but", "if", "when", "while",
}
BAD_EDGE_PUNCT = {",", ";", ":", "-", "–", "—", "/", "&", "+"}


def has_bad_edge_token(span_text: str) -> float:
    """Return 1.0 if span starts/ends on a dangling stopword, punctuation, or unmatched bracket."""
    t = span_text.strip()
    if not t:
        return 1.0
    if t[0] in BAD_EDGE_PUNCT or t[-1] in BAD_EDGE_PUNCT:
        return 1.0
    if t.count("(") != t.count(")") or t.count("[") != t.count("]"):
        return 1.0
    toks = re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", t)
    if not toks:
        return 1.0
    first_w = toks[0].lower()
    last_w = toks[-1].lower()
    # Allow single-word spans only if not a pure stopword
    if first_w in BAD_EDGE_WORDS or last_w in BAD_EDGE_WORDS:
        return 1.0
    return 0.0


def greedy_select_by_scores(
    cands: Sequence[Dict[str, Any]],
    scores: Sequence[float],
) -> List[Dict[str, Any]]:
    """Standard greedy non-overlapping selection sorted descending by `scores`."""
    if not cands:
        return []
    order = sorted(
        range(len(cands)),
        key=lambda i: (-float(scores[i]), -(int(cands[i]["end"]) - int(cands[i]["start"])), int(cands[i]["start"])),
    )
    accepted: List[Dict[str, Any]] = []
    for i in order:
        c = cands[i]
        cs, ce = int(c["start"]), int(c["end"])
        if any(max(cs, int(a["start"])) < min(ce, int(a["end"])) for a in accepted):
            continue
        item = dict(c)
        item["nms_score"] = round(float(scores[i]), 6)
        accepted.append(item)
    accepted.sort(key=lambda x: (int(x["start"]), int(x["end"])))
    return accepted


def dp_weighted_interval_nms(
    cands: Sequence[Dict[str, Any]],
    weights: Sequence[float],
    split_penalty: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Exact Global Listwise DP-NMS (Weighted Interval Scheduling in O(n log n)):
      Finds the non-overlapping subset maximizing sum_i (weight_i - split_penalty).
      Solves bridged multi-GT clusters globally without greedy myopic traps.
    """
    if not cands:
        return []
    items = [
        (int(c["start"]), int(c["end"]), float(w) - float(split_penalty), idx)
        for idx, (c, w) in enumerate(zip(cands, weights))
    ]
    # Keep only positive-net-weight candidates (if all <= 0, fall back to top-1 highest weight)
    pos_items = [it for it in items if it[2] > 0.0]
    if not pos_items:
        best_idx = max(range(len(cands)), key=lambda i: (float(weights[i]), int(cands[i]["end"]) - int(cands[i]["start"])))
        out = dict(cands[best_idx])
        out["nms_score"] = round(float(weights[best_idx]), 6)
        return [out]

    # Sort by end ascending, tie-break by start ascending
    pos_items.sort(key=lambda x: (x[1], x[0]))
    ends = [it[1] for it in pos_items]
    n = len(pos_items)

    # p[i] = largest index j < i with ends[j] <= pos_items[i].start
    p = [0] * n
    for i in range(n):
        j = bisect.bisect_right(ends, pos_items[i][0], 0, i) - 1
        p[i] = j

    dp = [0.0] * (n + 1)
    take = [False] * n
    for i in range(1, n + 1):
        w_i = pos_items[i - 1][2]
        prev = p[i - 1] + 1
        val_take = w_i + dp[prev]
        if val_take > dp[i - 1]:
            dp[i] = val_take
            take[i - 1] = True
        else:
            dp[i] = dp[i - 1]

    selected_indices: List[int] = []
    i = n
    while i > 0:
        if take[i - 1]:
            selected_indices.append(pos_items[i - 1][3])
            i = p[i - 1] + 1
        else:
            i -= 1

    accepted = []
    for idx in selected_indices:
        item = dict(cands[idx])
        item["nms_score"] = round(float(weights[idx]), 6)
        accepted.append(item)
    accepted.sort(key=lambda x: (int(x["start"]), int(x["end"])))
    return accepted


def compute_mbr_scores(
    cands: Sequence[Dict[str, Any]],
    weight_mode: str = "nono",
    power: float = 1.0,
) -> List[float]:
    """
    Pairwise Expected-IoU (Minimum Bayes Risk) score inside a blind cluster:
      MBR(i) = sum_j (w_j ** power) * char_IoU(i, j)
    """
    n = len(cands)
    if n == 0:
        return []
    if n == 1:
        return [float(cands[0]["lsf_total_prob"])]

    ws = []
    for c in cands:
        nono = float(c["lsf_total_prob"])
        ent = float(c.get("ent_prob", 1.0))
        if weight_mode == "nono":
            w = nono
        elif weight_mode == "nono_x_ent":
            w = nono * ent
        elif weight_mode == "prob":
            w = float(c["prob"])
        else:
            raise ValueError(f"Unknown weight_mode={weight_mode!r}")
        ws.append(max(0.0, w) ** power)

    scores: List[float] = []
    for i in range(n):
        si, ei = int(cands[i]["start"]), int(cands[i]["end"])
        s = 0.0
        for j in range(n):
            sj, ej = int(cands[j]["start"]), int(cands[j]["end"])
            s += ws[j] * char_iou(si, ei, sj, ej)
        scores.append(s)
    return scores


def compute_harnessed_scores(
    cands: Sequence[Dict[str, Any]],
    alpha_ent: float = 0.0,
    beta_cons: float = 0.0,
    gamma_edge: float = 0.0,
    delta_sup: float = 0.0,
    w_mbr: float = 0.0,
    mbr_weight_mode: str = "nono_x_ent",
) -> List[float]:
    """
    Explainable Harnessed GreedyNMS score:
      score(i) = logit(lsf_total_prob_i)
                 + alpha_ent * logit(ent_prob_i)
                 + beta_cons * 0.5 * (start_support_i + end_support_i)
                 - gamma_edge * bad_edge_token(i)
                 + w_mbr * log(MBR_i + 1e-6)
    Optionally applies the pairwise containment guardrail (`delta_sup > 0`):
      if clean super-span B strictly contains sub-span A and score(A) - score(B) <= delta_sup,
      promote B slightly above A.
    """
    n = len(cands)
    if n == 0:
        return []
    mbr = compute_mbr_scores(cands, weight_mode=mbr_weight_mode) if w_mbr != 0.0 else [1.0] * n
    bad_edges = [has_bad_edge_token(str(c["span_text"])) for c in cands]

    scores: List[float] = []
    for i, c in enumerate(cands):
        s = prob_to_logit(float(c["lsf_total_prob"]))
        if alpha_ent != 0.0:
            s += alpha_ent * prob_to_logit(float(c.get("ent_prob", 0.5)))
        if beta_cons != 0.0:
            cons = 0.5 * (float(c.get("boundary_left_agreement", 0.0)) + float(c.get("boundary_right_agreement", 0.0)))
            s += beta_cons * cons
        if gamma_edge != 0.0:
            s -= gamma_edge * bad_edges[i]
        if w_mbr != 0.0:
            s += w_mbr * math.log(max(mbr[i], 1e-6))
        scores.append(s)

    if delta_sup > 0.0 and n > 1:
        # Pairwise containment guardrail: promote clean super-spans within `delta_sup` of a sub-span
        adjusted = list(scores)
        for i in range(n):
            si, ei = int(cands[i]["start"]), int(cands[i]["end"])
            for j in range(n):
                if i == j or bad_edges[j] > 0.5:
                    continue
                sj, ej = int(cands[j]["start"]), int(cands[j]["end"])
                # j strictly contains i
                if sj <= si and ej >= ei and (sj < si or ej > ei):
                    if scores[i] >= scores[j] and (scores[i] - scores[j]) <= delta_sup:
                        adjusted[j] = max(adjusted[j], scores[i] + 1e-3)
        scores = adjusted

    return scores
