"""Stage-1 candidate pool filters: Def 1/2/3, MC5 Bayes Union, and CRC pools."""

from __future__ import annotations

from typing import Any

STAGE1_FILTER_CHOICES: tuple[str, ...] = (
    "def1",
    "def2",
    "def3",
    "mc5",
    "crc_ov_nono",
    "crc_ex_nono",
    "crc_ov_tau",
    "crc_ex_tau",
    "crc_ov_margin",
    "custom",
)

# Default calibrated thresholds from LSF-200 cal160 (alpha=0.20)
DEFAULT_CRC_THRESHOLDS: dict[str, tuple[str, float]] = {
    "crc_ov_nono": ("lsf_total_prob", 0.1082),
    "crc_ex_nono": ("lsf_total_prob", 0.0361),
    "crc_ov_tau": ("prob", 0.0980),
    "crc_ex_tau": ("prob", 0.0350),
    "crc_ov_margin": ("lsf_margin", 0.0930),
}


def filter_def1(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Def 1 (argmax != O): keep spans where max_{c != O} P(c) > P(O)."""
    return [c for c in candidates if int(c.get("is_argmax_lsf", 0)) == 1]


def filter_def2(candidates: list[dict[str, Any]], threshold: float = 0.50) -> list[dict[str, Any]]:
    """Def 2 (P(non-O) > 0.50): keep spans where 1 - P(O) > threshold."""
    return [c for c in candidates if float(c["lsf_total_prob"]) > threshold]


def filter_def3(candidates: list[dict[str, Any]], threshold: float = 0.50) -> list[dict[str, Any]]:
    """Def 3 (max_LSF > 0.50): keep spans where max_{c != O} P(c) > threshold."""
    return [c for c in candidates if float(c["prob"]) > threshold]


def filter_mc5(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """MC5 Bayes Union: keep spans where P_k(non-O) > 0.50 in at least 1 of K=5 MC passes."""
    return [c for c in candidates if int(c.get("mc5_nono_pass_count", 0)) >= 1]


def greedy_nms_mc5(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Canonical MC5 Greedy NMS: rank by (-mc5_nono_pass_count, -mc5_nono_max, -len, start)."""
    ordered = sorted(
        candidates,
        key=lambda x: (
            -int(x.get("mc5_nono_pass_count", 0)),
            -float(x.get("mc5_nono_max", x.get("lsf_total_prob", 0.0))),
            -(int(x["end"]) - int(x["start"])),
            int(x["start"]),
        ),
    )
    accepted: list[dict[str, Any]] = []
    for cand in ordered:
        cs, ce = int(cand["start"]), int(cand["end"])
        if any(max(cs, int(a["start"])) < min(ce, int(a["end"])) for a in accepted):
            continue
        accepted.append(cand)
    accepted.sort(key=lambda x: (int(x["start"]), int(x["end"])))
    return accepted


def apply_stage1_filter(
    candidates: list[dict[str, Any]],
    filter_name: str = "crc_ov_nono",
    threshold: float | None = None,
    score_key: str = "lsf_total_prob",
) -> list[dict[str, Any]]:
    """
    Apply any named Stage-1 filter rule to extracted candidates.

    Args:
        filter_name: One of STAGE1_FILTER_CHOICES.
        threshold: Optional threshold override (used for CRC / custom / Def 2 / Def 3).
        score_key: Score field used when `filter_name == 'custom'`.
    """
    if filter_name == "def1":
        return filter_def1(candidates)
    if filter_name == "def2":
        return filter_def2(candidates, threshold=0.50 if threshold is None else threshold)
    if filter_name == "def3":
        return filter_def3(candidates, threshold=0.50 if threshold is None else threshold)
    if filter_name == "mc5":
        return filter_mc5(candidates)
    if filter_name in DEFAULT_CRC_THRESHOLDS:
        key, default_thr = DEFAULT_CRC_THRESHOLDS[filter_name]
        thr = default_thr if threshold is None else threshold
        return [c for c in candidates if float(c[key]) >= thr]
    if filter_name == "custom":
        thr = 0.1082 if threshold is None else threshold
        return [c for c in candidates if float(c[score_key]) >= thr]
    raise ValueError(f"Unsupported stage1_filter={filter_name!r}; expected one of {STAGE1_FILTER_CHOICES}")


VALID_HYGIENE_MODES: tuple[str, ...] = ("none", "L1", "L2")


def classify_hygiene_issue(text: str, start: int, end: int) -> str | None:
    """
    Classify whether a candidate char span `[start, end)` violates whole-word/punctuation hygiene.
    Returns:
      - `"punctuation"` if span contains zero alphanumeric characters (dropped by L1 & L2)
      - `"mid_word_left"` / `"mid_word_right"` / `"mid_word_both"` if adjacent to alphanumeric char (dropped by L2)
      - `None` if clean (preserves hyphenated compounds like `breast-feeding` and acronyms next to punctuation)
    """
    s, e = max(0, int(start)), min(len(text), int(end))
    if e <= s:
        return "punctuation"
    seg = text[s:e]
    if not any(ch.isalnum() for ch in seg):
        return "punctuation"
    cut_left = s > 0 and text[s - 1].isalnum()
    cut_right = e < len(text) and text[e].isalnum()
    if cut_left and cut_right:
        return "mid_word_both"
    if cut_left:
        return "mid_word_left"
    if cut_right:
        return "mid_word_right"
    return None


def hygiene_filter_candidates(
    candidates: list[dict[str, Any]],
    text: str,
    mode: str = "none",
) -> list[dict[str, Any]]:
    """
    Apply SpanNER-inspired candidate hygiene filter without altering valid span offsets.

    Modes (`HygieneFilterMode`):
      - `"none"`: No filtering (baseline).
      - `"L1"`: Drop standalone non-alphanumeric punctuation spans only.
      - `"L2"`: `L1` + drop mid-word subword splits (`text[s-1]` or `text[e]` alphanumeric),
                preserving hyphenated compounds and acronyms adjacent to punctuation.
    """
    if mode not in VALID_HYGIENE_MODES:
        raise ValueError(f"Unsupported hygiene mode={mode!r}; expected one of {VALID_HYGIENE_MODES}")
    if mode == "none":
        return list(candidates)
    out: list[dict[str, Any]] = []
    for c in candidates:
        issue = classify_hygiene_issue(text, int(c["start"]), int(c["end"]))
        if mode == "L1" and issue == "punctuation":
            continue
        if mode == "L2" and issue is not None:
            continue
        out.append(c)
    return out
