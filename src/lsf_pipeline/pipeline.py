"""End-to-end orchestrator: Stage 1 (SpanNER) -> CRC -> Overlap Ranker -> Stage 2 (10-Card Decider)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .overlap_ranker import (
    RankerBundle,
    cluster_overlapping_candidates,
    greedy_nms,
    load_ranker,
    score_and_select_clusters,
)
from .stage1_filters import DEFAULT_CRC_THRESHOLDS, apply_stage1_filter, greedy_nms_mc5
from .stage1_spanner import extract_candidates_from_text, load_spanner, resolve_device
from .stage2_decider import DEFAULT_CARDS_PATH, Stage2Decider

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class PipelineConfig:
    """Configuration for the full LSF NER pipeline."""

    spanner_dir: str = "HamedAdham/bioclinical-modernbert-large-lsf400-spanner"
    models_dir: Path = DEFAULT_MODELS_DIR
    cards_path: Path = DEFAULT_CARDS_PATH
    device: Optional[str] = None
    max_length: int = 2048

    # Stage 1 filter (Def 1/2/3, MC5, or CRC pools)
    stage1_filter: str = "crc_ov_nono"  # def1|def2|def3|mc5|crc_ov_nono|crc_ex_nono|crc_ov_tau|crc_ex_tau|crc_ov_margin|custom
    crc_threshold: Optional[float] = None  # Override default threshold for CRC/Def2/Def3/custom
    crc_score_key: str = "lsf_total_prob"  # Used when stage1_filter == 'custom'
    mc_passes: int = 5
    context_window: int = 5

    # Stage 1.5 Overlap Ranker (replaces Greedy NMS)
    ranker_mode: str = "pointwise"  # 'pointwise' | 'listwise' | 'rrf' | 'greedy_nms' | 'none'
    selection_mode: str = "top1"  # 'top1' | 'topk_margin' | 'keep_drop'
    topk: int = 2
    margin_threshold: float = 0.15
    keep_drop_threshold: float = 0.50
    rrf_k: int = 60

    # Stage 2 (10-Card or Plain-O Decision Model)
    run_stage2: bool = True
    stage2_model: str = "perplexity/pplx-decider-v1.3:free"
    stage2_prompt: str = "10card"  # '10card' (9 cards + O card) | 'plain_O' (9 cards + plain O)
    stage2_workers: int = 4
    stage2_max_retries: int = 2
    stage2_enable_fallback: bool = False


class LSFPipeline:
    """Unified two-stage LSF NER pipeline."""

    def __init__(self, config: PipelineConfig) -> None:
        self.cfg = config
        self.device = resolve_device(config.device)
        self.spanner_model, self.tokenizer, self.spanner_cfg = load_spanner(
            config.spanner_dir, device=self.device
        )
        self.max_length = int(self.spanner_cfg.get("max_length", config.max_length))

        models_dir = Path(config.models_dir)
        self.pt_bundle: Optional[RankerBundle] = None
        self.lw_bundle: Optional[RankerBundle] = None
        if config.ranker_mode not in ("greedy_nms", "none"):
            pt_path = models_dir / "best_pointwise_mlp.pt"
            lw_path = models_dir / "best_listwise_mlp.pt"
            if config.ranker_mode in ("pointwise", "rrf") or config.selection_mode == "keep_drop":
                self.pt_bundle = load_ranker(pt_path, device=self.device)
            if config.ranker_mode in ("listwise", "rrf"):
                self.lw_bundle = load_ranker(lw_path, device=self.device)

        self.stage2: Optional[Stage2Decider] = None
        if config.run_stage2:
            self.stage2 = Stage2Decider(
                model_name=config.stage2_model,
                cards_path=config.cards_path,
                prompt_mode=config.stage2_prompt,
                max_workers=config.stage2_workers,
                max_retries=config.stage2_max_retries,
                enable_fallback=config.stage2_enable_fallback,
            )

    def _extraction_floor(self) -> Tuple[str, float]:
        """Choose a safe low pre-filter floor for Stage-1 extraction before applying stage1_filter."""
        f = self.cfg.stage1_filter
        if f in DEFAULT_CRC_THRESHOLDS:
            key, default_thr = DEFAULT_CRC_THRESHOLDS[f]
            thr = default_thr if self.cfg.crc_threshold is None else self.cfg.crc_threshold
            st = "nono" if key == "lsf_total_prob" else ("margin" if key == "lsf_margin" else "lsf_max")
            return st, float(thr)
        if f == "custom":
            thr = 0.1082 if self.cfg.crc_threshold is None else self.cfg.crc_threshold
            st = "nono" if self.cfg.crc_score_key == "lsf_total_prob" else "lsf_max"
            return st, float(thr)
        if f in ("def1", "def2", "def3"):
            return "nono", 0.10
        # mc5 can fire on low deterministic P(non-O) if MC pass > 0.50; use 0.01 floor
        return "nono", 0.01

    def run_stage1_and_ranker(
        self,
        text_by_doc: Dict[str, str],
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
        """Run Stage-1 SpanNER -> Stage-1 Filter -> Overlap Ranker (or Greedy NMS / none)."""
        selected_by_doc: Dict[str, List[Dict[str, Any]]] = {}
        groups_by_doc: Dict[str, List[Dict[str, Any]]] = {}

        score_type, floor_val = self._extraction_floor()
        for did, text in text_by_doc.items():
            raw_cands = extract_candidates_from_text(
                self.spanner_model,
                self.tokenizer,
                text,
                max_length=self.max_length,
                min_score=floor_val,
                score_type=score_type,
                mc_passes=self.cfg.mc_passes,
                context_window=self.cfg.context_window,
            )
            filtered_cands = apply_stage1_filter(
                raw_cands,
                filter_name=self.cfg.stage1_filter,
                threshold=self.cfg.crc_threshold,
                score_key=self.cfg.crc_score_key,
            )

            if self.cfg.ranker_mode == "none":
                selected_by_doc[did] = filtered_cands
                groups_by_doc[did] = []
            elif self.cfg.ranker_mode == "greedy_nms":
                if self.cfg.stage1_filter == "mc5":
                    selected_by_doc[did] = greedy_nms_mc5(filtered_cands)
                else:
                    nms_key = "lsf_total_prob" if self.cfg.stage1_filter in ("def2", "crc_ov_nono", "crc_ex_nono") else "prob"
                    selected_by_doc[did] = greedy_nms(filtered_cands, score_key=nms_key)
                groups_by_doc[did] = []
            else:
                groups = cluster_overlapping_candidates(did, filtered_cands)
                selected, scored = score_and_select_clusters(
                    groups,
                    pt_bundle=self.pt_bundle,
                    lw_bundle=self.lw_bundle,
                    ranker_mode=self.cfg.ranker_mode,
                    selection_mode=self.cfg.selection_mode,
                    topk=self.cfg.topk,
                    margin_threshold=self.cfg.margin_threshold,
                    keep_drop_threshold=self.cfg.keep_drop_threshold,
                    rrf_k=self.cfg.rrf_k,
                    device=self.device,
                )
                selected_by_doc[did] = selected
                groups_by_doc[did] = scored

        return selected_by_doc, groups_by_doc

    def run(self, text_by_doc: Dict[str, str]) -> Dict[str, Any]:
        """Run full pipeline over `text_by_doc` and return structured predictions + Stage-1.5/2 details."""
        selected_by_doc, groups_by_doc = self.run_stage1_and_ranker(text_by_doc)
        stage1_preds = {
            did: [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in cands]
            for did, cands in selected_by_doc.items()
        }

        if not self.cfg.run_stage2 or self.stage2 is None:
            return {
                "predictions": stage1_preds,
                "stage1_selected": selected_by_doc,
                "scored_groups": groups_by_doc,
                "stage2_details": {},
            }

        stage2_preds, stage2_details = self.stage2.decide_documents(text_by_doc, selected_by_doc)
        return {
            "predictions": stage2_preds,
            "stage1_predictions": stage1_preds,
            "stage1_selected": selected_by_doc,
            "scored_groups": groups_by_doc,
            "stage2_details": stage2_details,
        }
