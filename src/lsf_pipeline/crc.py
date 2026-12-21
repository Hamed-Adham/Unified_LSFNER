"""Conformal Risk Control (CRC) calibration and candidate-pool filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CRCCalibrationResult:
    """Result of finite-sample CRC threshold calibration."""

    lambda_hat: float
    lambda_idx: int
    emp_risk: float
    crc_bound: float
    infeasible: bool
    n_cal: int
    alpha: float
    B: float
    cutoff_threshold: float = 0.0


def calibrate_crc_lambda(
    doc_losses: np.ndarray,
    lambda_grid: np.ndarray,
    alpha: float,
    B: float = 1.0,
    check_monotone: bool = True,
) -> CRCCalibrationResult:
    """
    Solve the finite-sample CRC rule over document-level losses:
        lambda_hat = inf { lambda in grid : (n/(n+1))*R_hat_n(lambda) + B/(n+1) <= alpha }.
    """
    losses = np.asarray(doc_losses, dtype=np.float64)
    grid = np.asarray(lambda_grid, dtype=np.float64)
    if losses.ndim != 2:
        raise ValueError(f"Expected 2D doc_losses, got shape {losses.shape}")
    if losses.shape[1] != len(grid):
        raise ValueError(f"doc_losses cols ({losses.shape[1]}) != len(lambda_grid) ({len(grid)})")
    if losses.shape[0] == 0:
        raise ValueError("doc_losses must contain at least 1 calibration document")
    if np.any(np.diff(grid) < 0):
        raise ValueError("lambda_grid must be sorted ascending")
    if np.any(losses < -1e-12) or np.any(losses > B + 1e-12):
        raise ValueError(f"doc_losses out of [0, {B}] bounds: min={losses.min()}, max={losses.max()}")

    if check_monotone and losses.shape[1] > 1:
        max_inc = float(np.max(np.diff(losses, axis=1)))
        assert max_inc <= 1e-12, f"CRC loss monotonicity violated: max increase {max_inc:.6g}"

    n = losses.shape[0]
    r_hat = losses.mean(axis=0)
    crc_bound = (n / (n + 1.0)) * r_hat + (B / (n + 1.0))
    feasible = np.nonzero(crc_bound <= alpha + 1e-12)[0]
    if len(feasible) == 0:
        idx = len(grid) - 1
        lam = float(grid[idx])
        return CRCCalibrationResult(
            lambda_hat=lam,
            lambda_idx=int(idx),
            emp_risk=float(r_hat[idx]),
            crc_bound=float(crc_bound[idx]),
            infeasible=True,
            n_cal=n,
            alpha=float(alpha),
            B=float(B),
            cutoff_threshold=round(1.0 - lam, 6),
        )

    idx = int(feasible[0])
    lam = float(grid[idx])
    return CRCCalibrationResult(
        lambda_hat=lam,
        lambda_idx=idx,
        emp_risk=float(r_hat[idx]),
        crc_bound=float(crc_bound[idx]),
        infeasible=False,
        n_cal=n,
        alpha=float(alpha),
        B=float(B),
        cutoff_threshold=round(1.0 - lam, 6),
    )


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def compute_fnr_loss_matrix(
    doc_ids: Sequence[str],
    candidates_by_doc: dict[str, list[dict[str, Any]]],
    gold_by_doc: dict[str, list[tuple[int, int, str]]],
    lambda_grid: np.ndarray,
    mode: str = "overlap",
    score_key: str = "lsf_total_prob",
) -> np.ndarray:
    """
    Build the monotone (n_docs, len(lambda_grid)) FNR loss matrix for CRC calibration.

    Here `lambda` is the permissiveness parameter so cutoff = 1.0 - lambda:
    higher lambda -> lower score threshold -> more candidates kept -> lower FNR.
    Only documents with >= 1 gold entity are included in calibration.
    """
    if mode not in ("overlap", "exact"):
        raise ValueError(f"Unsupported CRC mode={mode!r}; expected 'overlap' or 'exact'")

    rows = []
    for did in doc_ids:
        golds = gold_by_doc.get(did, [])
        if not golds:
            continue
        cands = candidates_by_doc.get(did, [])
        doc_row = np.zeros(len(lambda_grid), dtype=np.float64)
        for li, lam in enumerate(lambda_grid):
            thr = 1.0 - float(lam)
            kept = [c for c in cands if float(c[score_key]) >= thr]
            missed = 0
            for gs, ge, _ in golds:
                if mode == "exact":
                    hit = any(int(c["start"]) == gs and int(c["end"]) == ge for c in kept)
                else:
                    hit = any(_spans_overlap((int(c["start"]), int(c["end"])), (gs, ge)) for c in kept)
                if not hit:
                    missed += 1
            doc_row[li] = missed / len(golds)
        rows.append(doc_row)

    if not rows:
        raise ValueError("No documents with gold spans found for CRC calibration")
    return np.vstack(rows)


def apply_crc_filter(
    candidates: list[dict[str, Any]],
    threshold: float,
    score_key: str = "lsf_total_prob",
) -> list[dict[str, Any]]:
    """Filter Stage-1 candidates using a CRC-calibrated threshold."""
    return [c for c in candidates if float(c[score_key]) >= threshold]


def calibrate_cset_threshold(
    doc_ids: Sequence[str],
    candidates_by_doc: dict[str, list[dict[str, Any]]],
    gold_by_doc: dict[str, list[tuple[int, int, str]]],
    pool_threshold: float,
    alpha_cset: float = 0.05,
    score_key: str = "lsf_total_prob",
    label_to_id: dict[str, int] | None = None,
    grid_steps: int = 1001,
) -> CRCCalibrationResult:
    """
    Calibrate per-span conformal label shortlist cutoff `t_cset` (Experiment 3.5).

    Among kept exact-offset gold spans in each calibration document, measures the
    fraction whose true class probability P(y_true) < t_cset.
    """
    from .stage1_spanner import ID2LABEL_10

    lbl_map = label_to_id or {lbl: idx for idx, lbl in enumerate(ID2LABEL_10)}
    grid = np.round(np.linspace(0.0, 1.0, grid_steps), 6)
    ths = 1.0 - grid

    rows = []
    for did in doc_ids:
        golds = gold_by_doc.get(did, [])
        if not golds:
            continue
        by_off = {(int(c["start"]), int(c["end"])): c for c in candidates_by_doc.get(did, [])}
        kept_true_p = []
        for gs, ge, gl in golds:
            cand = by_off.get((gs, ge))
            if cand is not None and float(cand[score_key]) >= pool_threshold:
                lid = lbl_map.get(gl)
                if lid is not None:
                    kept_true_p.append(float(cand["class_probs"][lid]))
        if not kept_true_p:
            rows.append(np.zeros(len(grid), dtype=np.float64))
        else:
            tp = np.asarray(kept_true_p, dtype=np.float64)
            rows.append((tp[:, None] < ths[None, :]).mean(axis=0))

    if not rows:
        raise ValueError("No calibration documents found for c_set calibration")
    return calibrate_crc_lambda(np.vstack(rows), grid, alpha=alpha_cset, B=1.0, check_monotone=True)


def apply_cset_shortlist(
    candidates: list[dict[str, Any]],
    t_cset: float,
    labels_10: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Attach `c_set` label shortlist to each candidate (always keeping at least argmax)."""
    from .stage1_spanner import ID2LABEL_10

    names = list(labels_10 or ID2LABEL_10)
    out = []
    for c in candidates:
        probs = c["class_probs"]
        shortlist = [names[i] for i, p in enumerate(probs) if float(p) >= t_cset]
        if not shortlist:
            best_i = max(range(len(probs)), key=lambda i: float(probs[i]))
            shortlist = [names[best_i]]
        item = dict(c)
        item["c_set"] = shortlist
        out.append(item)
    return out
