"""Stage 1.5: Overlap clustering, Pointwise/Listwise/RRF rankers, and selection modes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SCALAR_FEATURE_NAMES: list[str] = [
    "prob",
    "prob_O",
    "lsf_total_prob",
    "is_argmax_lsf",
    "prob_margin",
    "entropy",
    "mc5_mean_prob",
    "mc5_std_prob",
    "mc5_confidence",
    "mc5_predictive_entropy",
    "mc5_epistemic_uncertainty",
    "mc5_vote_agreement",
    "mc5_conf_diff_from_max",
    "mc5_conf_rank_norm",
    "char_len",
    "token_len",
    "rel_start",
    "rel_end",
    "group_size",
    "is_singleton",
    "mean_emb_cosine_sim",
    "max_emb_cosine_sim",
    "min_emb_cosine_sim",
    "mean_group_iou",
    "max_group_iou",
    "subset_count",
    "superset_count",
    "subset_ratio",
    "superset_ratio",
    "prob_diff_from_max",
    "prob_diff_from_mean",
    "prob_rank",
    "prob_rank_norm",
    "len_ratio_to_mean",
    "len_ratio_to_max",
    "label_agreement_ratio",
    "boundary_left_agreement",
    "boundary_right_agreement",
]
NUM_CLASS_PROBS = 10


class PointwiseSpanMLP(nn.Module):
    """Shared 3-branch MLP architecture used by both Pointwise and Listwise rankers."""

    def __init__(
        self,
        span_dim: int = 512,
        ctx_dim: int = 2048,
        num_dim: int = len(SCALAR_FEATURE_NAMES) + NUM_CLASS_PROBS,
        branch_dim: int = 96,
        hidden_dim: int = 192,
        emb_dropout: float = 0.55,
        num_dropout: float = 0.30,
        head_dropout: float = 0.45,
    ):
        super().__init__()
        self.span_branch = nn.Sequential(
            nn.Linear(span_dim, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
            nn.Dropout(emb_dropout),
        )
        self.ctx_branch = nn.Sequential(
            nn.Linear(ctx_dim, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
            nn.Dropout(emb_dropout),
        )
        self.num_branch = nn.Sequential(
            nn.Linear(num_dim, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
            nn.Dropout(num_dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(branch_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(num_dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, span_emb: torch.Tensor, ctx_emb: torch.Tensor, num_feat: torch.Tensor) -> torch.Tensor:
        h_span = self.span_branch(span_emb)
        h_ctx = self.ctx_branch(ctx_emb)
        h_num = self.num_branch(num_feat)
        return self.head(torch.cat([h_span, h_ctx, h_num], dim=-1)).squeeze(-1)


@dataclass
class RankerBundle:
    model: PointwiseSpanMLP
    scaler_mean: torch.Tensor
    scaler_std: torch.Tensor
    checkpoint: dict[str, Any]


def load_ranker(ckpt_path: str | Path, device: str = "cpu") -> RankerBundle:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PointwiseSpanMLP(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return RankerBundle(
        model=model,
        scaler_mean=ckpt["scaler_mean"].to(device),
        scaler_std=ckpt["scaler_std"].to(device),
        checkpoint=ckpt,
    )


def char_iou(s1: int, e1: int, s2: int, e2: int) -> float:
    inter = max(0, min(e1, e2) - max(s1, s2))
    if inter == 0:
        return 0.0
    union = (e1 - s1) + (e2 - e2)
    union = (e1 - s1) + (e2 - s2) - inter
    return inter / union if union > 0 else 0.0


def greedy_nms(candidates: list[dict[str, Any]], score_key: str = "prob") -> list[dict[str, Any]]:
    """Baseline Greedy NMS: sort descending by `score_key` and drop overlapping lower-scoring spans."""
    ordered = sorted(
        candidates,
        key=lambda x: (-float(x[score_key]), -(int(x["end"]) - int(x["start"])), int(x["start"])),
    )
    accepted: list[dict[str, Any]] = []
    for cand in ordered:
        cs, ce = int(cand["start"]), int(cand["end"])
        if any(max(cs, int(a["start"])) < min(ce, int(a["end"])) for a in accepted):
            continue
        accepted.append(cand)
    accepted.sort(key=lambda x: (int(x["start"]), int(x["end"])))
    return accepted


def cluster_overlapping_candidates(doc_id: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group overlapping candidates into Connected Components and compute in-group features."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda x: (int(x["start"]), int(x["end"])))
    clusters: list[list[dict[str, Any]]] = []
    cur = [ordered[0]]
    cur_end = int(ordered[0]["end"])
    for c in ordered[1:]:
        if int(c["start"]) < cur_end:
            cur.append(c)
            cur_end = max(cur_end, int(c["end"]))
        else:
            clusters.append(cur)
            cur = [c]
            cur_end = int(c["end"])
    clusters.append(cur)

    groups: list[dict[str, Any]] = []
    for g_idx, cl in enumerate(clusters, start=1):
        n = len(cl)
        embs = torch.stack([p["span_embedding"].float() for p in cl], dim=0)
        embs_norm = F.normalize(embs, p=2, dim=-1)
        cos_mat = torch.mm(embs_norm, embs_norm.t())

        probs = [float(p["prob"]) for p in cl]
        max_prob, mean_prob = max(probs), sum(probs) / n
        mc5s = [float(p["mc5_confidence"]) for p in cl]
        max_mc5 = max(mc5s)
        lens = [int(p["char_len"]) for p in cl]
        max_len, mean_len = max(lens), sum(lens) / n

        prob_ranks = [0] * n
        for r, idx in enumerate(sorted(range(n), key=lambda i: probs[i], reverse=True)):
            prob_ranks[idx] = r
        mc5_ranks = [0] * n
        for r, idx in enumerate(sorted(range(n), key=lambda i: mc5s[i], reverse=True)):
            mc5_ranks[idx] = r

        members = []
        for i, p in enumerate(cl):
            if n > 1:
                other_cos = [float(cos_mat[i, j].item()) for j in range(n) if j != i]
                mean_cos, max_cos, min_cos = sum(other_cos) / (n - 1), max(other_cos), min(other_cos)
                other_ious = []
                sub_c = sup_c = same_l = same_s = same_e = 0
                for j, q in enumerate(cl):
                    if j == i:
                        continue
                    other_ious.append(char_iou(p["start"], p["end"], q["start"], q["end"]))
                    if p["start"] >= q["start"] and p["end"] <= q["end"] and (p["start"] > q["start"] or p["end"] < q["end"]):
                        sub_c += 1
                    if p["start"] <= q["start"] and p["end"] >= q["end"] and (p["start"] < q["start"] or p["end"] > q["end"]):
                        sup_c += 1
                    if p["predicted_label_id"] == q["predicted_label_id"]:
                        same_l += 1
                    if p["start"] == q["start"]:
                        same_s += 1
                    if p["end"] == q["end"]:
                        same_e += 1
                mean_giou, max_giou = sum(other_ious) / (n - 1), max(other_ious)
                sub_r, sup_r = sub_c / (n - 1), sup_c / (n - 1)
                lbl_ag, left_ag, right_ag = same_l / (n - 1), same_s / (n - 1), same_e / (n - 1)
                pr_norm, mc_norm = prob_ranks[i] / (n - 1), mc5_ranks[i] / (n - 1)
            else:
                mean_cos = max_cos = min_cos = mean_giou = max_giou = 0.0
                sub_c = sup_c = 0
                sub_r = sup_r = 0.0
                lbl_ag = left_ag = right_ag = 1.0
                pr_norm = mc_norm = 0.0

            m = dict(p)
            m.update(
                {
                    "group_size": n,
                    "is_singleton": int(n == 1),
                    "mean_emb_cosine_sim": round(mean_cos, 6),
                    "max_emb_cosine_sim": round(max_cos, 6),
                    "min_emb_cosine_sim": round(min_cos, 6),
                    "mean_group_iou": round(mean_giou, 6),
                    "max_group_iou": round(max_giou, 6),
                    "subset_count": sub_c,
                    "superset_count": sup_c,
                    "subset_ratio": round(sub_r, 6),
                    "superset_ratio": round(sup_r, 6),
                    "prob_diff_from_max": round(float(p["prob"]) - max_prob, 6),
                    "prob_diff_from_mean": round(float(p["prob"]) - mean_prob, 6),
                    "prob_rank": prob_ranks[i],
                    "prob_rank_norm": round(pr_norm, 6),
                    "mc5_conf_diff_from_max": round(float(p["mc5_confidence"]) - max_mc5, 6),
                    "mc5_conf_rank_norm": round(mc_norm, 6),
                    "len_ratio_to_mean": round(int(p["char_len"]) / max(1e-6, mean_len), 6),
                    "len_ratio_to_max": round(int(p["char_len"]) / max(1, max_len), 6),
                    "label_agreement_ratio": round(lbl_ag, 6),
                    "boundary_left_agreement": round(left_ag, 6),
                    "boundary_right_agreement": round(right_ag, 6),
                }
            )
            members.append(m)

        groups.append({"doc_id": doc_id, "group_id": f"G{g_idx}", "group_size": n, "candidates": members})
    return groups


@torch.no_grad()
def score_groups(
    groups: list[dict[str, Any]],
    pt_bundle: RankerBundle | None = None,
    lw_bundle: RankerBundle | None = None,
    rrf_k: int = 60,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Score every candidate in each group with Pointwise, Listwise, and RRF rankers."""
    if pt_bundle is None and lw_bundle is None:
        raise ValueError("Provide at least one of pt_bundle or lw_bundle")

    dev = torch.device(device)
    outputs: list[dict[str, Any]] = []
    for g in groups:
        cands = g["candidates"]
        if not cands:
            continue

        span_emb = torch.stack([c["span_embedding"].float() for c in cands], dim=0).to(dev)
        ctx_emb = torch.stack(
            [
                torch.cat([c["left_context_embedding"].float(), c["right_context_embedding"].float()], dim=-1)
                for c in cands
            ],
            dim=0,
        ).to(dev)
        raw_num = torch.tensor(
            [[float(c[k]) for k in SCALAR_FEATURE_NAMES] + [float(x) for x in c["class_probs"]] for c in cands],
            dtype=torch.float32,
            device=dev,
        )

        n = len(cands)
        pt_probs = [0.0] * n
        pt_logits_list = [0.0] * n
        pt_ranks = [1] * n
        if pt_bundle is not None:
            pt_logits = pt_bundle.model(
                span_emb, ctx_emb, (raw_num - pt_bundle.scaler_mean.to(dev)) / pt_bundle.scaler_std.to(dev)
            ).cpu()
            pt_p = torch.sigmoid(pt_logits)
            pt_probs = [float(x) for x in pt_p.tolist()]
            pt_logits_list = [float(x) for x in pt_logits.tolist()]
            for r, idx in enumerate(torch.argsort(pt_p, descending=True).tolist(), start=1):
                pt_ranks[idx] = r

        lw_soft_list = [0.0] * n
        lw_sig_list = [0.0] * n
        lw_logits_list = [0.0] * n
        lw_ranks = [1] * n
        if lw_bundle is not None:
            lw_logits = lw_bundle.model(
                span_emb, ctx_emb, (raw_num - lw_bundle.scaler_mean.to(dev)) / lw_bundle.scaler_std.to(dev)
            ).cpu()
            lw_soft = F.softmax(lw_logits, dim=0)
            lw_sig = torch.sigmoid(lw_logits)
            lw_soft_list = [float(x) for x in lw_soft.tolist()]
            lw_sig_list = [float(x) for x in lw_sig.tolist()]
            lw_logits_list = [float(x) for x in lw_logits.tolist()]
            for r, idx in enumerate(torch.argsort(lw_logits, descending=True).tolist(), start=1):
                lw_ranks[idx] = r

        rrf_scores = [
            (1.0 / (rrf_k + pt_ranks[i]) if pt_bundle is not None else 0.0)
            + (1.0 / (rrf_k + lw_ranks[i]) if lw_bundle is not None else 0.0)
            for i in range(n)
        ]
        rrf_ranks = [0] * n
        for r, idx in enumerate(sorted(range(n), key=lambda i: rrf_scores[i], reverse=True), start=1):
            rrf_ranks[idx] = r

        out_cands = []
        for i, c in enumerate(cands):
            item = {
                "doc_id": g.get("doc_id"),
                "group_id": g.get("gt_id", g.get("group_id")),
                "group_size": n,
                "start": int(c["start"]),
                "end": int(c["end"]),
                "start_char": int(c.get("start_char", c["start"])),
                "end_char": int(c.get("end_char", c["end"])),
                "span_text": c["span_text"],
                "predicted_label": c["predicted_label"],
                "prob": float(c["prob"]),
                "lsf_total_prob": float(c.get("lsf_total_prob", 1.0 - float(c.get("prob_O", 0.0)))),
                "mc5_confidence": float(c["mc5_confidence"]),
                "pointwise_score": round(pt_probs[i], 6),
                "pointwise_logit": round(pt_logits_list[i], 6),
                "pointwise_rank": pt_ranks[i],
                "listwise_score": round(lw_soft_list[i], 6),
                "listwise_sigmoid": round(lw_sig_list[i], 6),
                "listwise_logit": round(lw_logits_list[i], 6),
                "listwise_rank": lw_ranks[i],
                "rrf_score": round(rrf_scores[i], 6),
                "rrf_rank": rrf_ranks[i],
            }
            if "exact_match" in c:
                item["exact_match"] = c["exact_match"]
                item["overlap_ratio"] = c["overlap_ratio"]
                item["target"] = c["target"]
            out_cands.append(item)

        outputs.append(
            {
                "doc_id": g.get("doc_id"),
                "group_id": g.get("gt_id", g.get("group_id")),
                "group_size": n,
                "candidates": out_cands,
            }
        )
    return outputs


def select_from_scored_groups(
    scored_groups: list[dict[str, Any]],
    ranker_mode: str = "pointwise",
    selection_mode: str = "top1",
    topk: int = 2,
    margin_threshold: float = 0.15,
    keep_drop_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """
    Select Stage-1.5 survivors per overlap cluster.

    Args:
        ranker_mode: 'pointwise' | 'listwise' | 'rrf'
        selection_mode:
          - 'top1': Top-1 candidate per cluster.
          - 'topk_margin': Top-1 if (s1 - s2) >= margin_threshold, else Top-k.
          - 'keep_drop': Top-1 per cluster, dropped if pointwise_score < keep_drop_threshold.
    """
    if ranker_mode not in ("pointwise", "listwise", "rrf"):
        raise ValueError(f"Unsupported ranker_mode={ranker_mode!r}")
    if selection_mode not in ("top1", "topk_margin", "keep_drop"):
        raise ValueError(f"Unsupported selection_mode={selection_mode!r}")

    score_field = {
        "pointwise": "pointwise_score",
        "listwise": "listwise_score",
        "rrf": "rrf_score",
    }[ranker_mode]

    selected: list[dict[str, Any]] = []
    for g in scored_groups:
        cands = sorted(g["candidates"], key=lambda x: float(x[score_field]), reverse=True)
        if not cands:
            continue

        if selection_mode == "top1":
            selected.append(cands[0])
        elif selection_mode == "keep_drop":
            if float(cands[0]["pointwise_score"]) >= keep_drop_threshold:
                selected.append(cands[0])
        elif selection_mode == "topk_margin":
            if len(cands) == 1:
                selected.append(cands[0])
            else:
                margin = float(cands[0][score_field]) - float(cands[1][score_field])
                if margin >= margin_threshold:
                    selected.append(cands[0])
                else:
                    selected.extend(cands[: max(1, topk)])

    selected.sort(key=lambda x: (int(x["start"]), int(x["end"])))
    return selected


def score_and_select_clusters(
    groups: list[dict[str, Any]],
    pt_bundle: RankerBundle | None = None,
    lw_bundle: RankerBundle | None = None,
    ranker_mode: str = "pointwise",
    selection_mode: str = "top1",
    topk: int = 2,
    margin_threshold: float = 0.15,
    keep_drop_threshold: float = 0.50,
    rrf_k: int = 60,
    device: str = "cpu",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score all groups and return `(selected_candidates, scored_groups)`."""
    scored = score_groups(groups, pt_bundle=pt_bundle, lw_bundle=lw_bundle, rrf_k=rrf_k, device=device)
    selected = select_from_scored_groups(
        scored,
        ranker_mode=ranker_mode,
        selection_mode=selection_mode,
        topk=topk,
        margin_threshold=margin_threshold,
        keep_drop_threshold=keep_drop_threshold,
    )
    return selected, scored
