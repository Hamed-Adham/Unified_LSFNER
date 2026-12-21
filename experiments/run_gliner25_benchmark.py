#!/usr/bin/env python3
"""
GLiNER 2.5 (`fastino/gliner2.5-base-v1`) Zero-Shot Context Ablation + `train240` Fine-Tuning Benchmark.

Follows strict project rules:
  - Engineered LSF schema & descriptions distilled from `configs/lsf_category_cards.json`
  - Exact BRAT character offsets via `gliner2` `SurfaceSpan` (`{"text", "start", "end"}`)
  - Step A: Zero-shot context ablation (`bare_labels` vs `engineered_descriptions`) on `val400` & `lsf200_test`
            Winner selected strictly on `val400` (zero test leakage)
  - Step B: Fine-tune `fastino/gliner2.5-base-v1` on strict `train240` (`240` docs) using winning context
  - Step C: Fresh evaluation of Fine-Tuned GLiNER 2.5 (`tau in 0.10, 0.20, 0.30, 0.50`) AND fresh
            `ModernBertSpanNER` baseline (`Def 3` `0.50` + `NMS nono>=0.0361`) for apples-to-apples
            5-way NER, normalized per-span IoU credit (`Net/Span`, `Soft/Span`), overlap/hygiene counts,
            and Tri-Partite (`Wins / Inert / Hurt`) comparison
  - `test400` strictly locked; `0` Stage-2 API calls; `0` cached predictions
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from gliner2 import AutoExtractor
from gliner2.training.config import TrainingConfig
from gliner2.training.data import InputExample
from gliner2.training.trainer import ExtractorTrainer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    classify_hygiene_issue,
    compute_5way_ner,
    compute_iou_credit,
    compute_tripartite,
    extract_candidates_from_text,
    greedy_nms,
    load_brat_dataset,
    load_spanner,
)
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402

MODEL_ID = "fastino/gliner2.5-base-v1"
THRESHOLDS = (0.10, 0.20, 0.30, 0.50)

SPLIT_DIRS: Dict[str, Path] = {
    "train240": REPO_ROOT / "data/400Abstracts/reviewed_balanced/train",
    "val400": REPO_ROOT / "data/400Abstracts/reviewed_balanced/val",
    "lsf200_test": REPO_ROOT / "data/200Abstracts/test",
}

# Bijective natural-language label map <-> canonical 9 BRAT IDs
LABEL_TO_CANON: Dict[str, str] = {
    "personal care and cosmetic procedures": "Personal_care_products_and_cosmetic_procedures",
    "substance use": "Substance_use",
    "environmental exposures": "Environmental_exposures",
    "mental health practices": "Mental_health_practices",
    "non-physical leisure activities": "Non_physical_leisure_time_activities",
    "nutrition": "Nutrition",
    "physical activities": "Physical_activities",
    "sleep": "Sleep",
    "socioeconomic factors": "Socioeconomic_factors",
}
CANON_TO_LABEL: Dict[str, str] = {v: k for k, v in LABEL_TO_CANON.items()}
BARE_LABELS: List[str] = list(LABEL_TO_CANON.keys())

# Distilled strictly from Paper-refactored/configs/lsf_category_cards.json (~28-38 words each)
ENGINEERED_DESCRIPTIONS: Dict[str, str] = {
    "personal care and cosmetic procedures": (
        "Personal hygiene routines (oral/dental care, bathing, toothbrushing), everyday cosmetics, "
        "skin/hair/sun-care grooming, household cleaning products, and cosmetic or orthodontic procedures. "
        "Exclude clinical surgeries, dental diseases, implants, and questionnaire titles."
    ),
    "substance use": (
        "Active or passive tobacco smoking, secondhand smoke (ETS), vaping, alcohol and alcoholic beverages "
        "(e.g. wine, beer), illicit or recreational drugs, cessation, and consumption metrics. "
        "Exclude prescribed medicines, user labels like smokers, and disorder names."
    ),
    "environmental exposures": (
        "Human exposure to air pollutants (PM2.5, smoke, dust), pesticides, heavy metals, chemicals, "
        "UV/ionizing radiation risk, noise, heat, vibration, residential/indoor hazards, or hazardous shift schedules. "
        "Exclude unexposed chemicals, active radiotherapy, infections, generic carcinogen, and secondhand tobacco smoke."
    ),
    "mental health practices": (
        "Intentional psychological, contemplative, or counseling behaviors: psychotherapy, CBT, DBT, mindfulness, "
        "MBSR, meditation, hypnosis, music therapy, and counseling. Exclude drug/medical therapy, generic therapy "
        "without psychotherapy context, psychiatric diagnoses, cognitive scales, physical yoga, and therapist titles."
    ),
    "non-physical leisure activities": (
        "Discretionary sedentary hobbies and recreational pastimes: reading, TV/screen viewing, internet or social media use, "
        "gaming, music listening, painting, pet ownership, social outings, gambling, and travelling lifestyle. "
        "Exclude sports, bare hardware or data-source mentions, and daily driving."
    ),
    "nutrition": (
        "Foods, non-alcoholic beverages, dietary patterns/indices, eating habits, cooking methods, infant feeding, "
        "supplements, probiotics, and exogenous calories/nutrients. Exclude alcohol, endogenous blood/serum biomarkers "
        "(glucose, cholesterol, serum vitamin D), deficiency states, medical diets, Latin species names, and bare adjectives."
    ),
    "physical activities": (
        "Bodily movement, exercise, sports, walking, running, active commuting, sedentary behavior/inactivity, "
        "household chores, manual labor, and non-sedentary occupational exertion (e.g. LTPA, MVPA). "
        "Exclude athlete labels, school subjects, sporting events, clinical rehab, and travelling lifestyle."
    ),
    "sleep": (
        "Sleep duration, quality, timing, latency, habits, naps, sleep stages (REM, NREM), disturbances, insomnia, "
        "nocturnal awakenings, sleeping conditions, and standardized sleep scores (e.g. PSQI). "
        "Exclude CPAP devices, sleep medications, involuntary clinical symptoms, and physiological sleep mechanisms."
    ),
    "socioeconomic factors": (
        "Social, economic, educational, occupational, residential, religious, and interpersonal conditions: "
        "income, SES, education level, employment, job strain, marital/family structure, rural/urban residence, "
        "sanitation access, religious beliefs/practices, and bullying. Exclude age, gender, race, worker/student labels, "
        "venues, pregnancy, and bare adjectives."
    ),
}


def assert_no_test400(dirs: Dict[str, Path]) -> None:
    for name, path in dirs.items():
        norm = str(path.resolve()).replace("\\", "/")
        if "400Abstracts/reviewed_balanced/test" in norm:
            raise RuntimeError(f"Locked split violation: {name} points to test400 ({norm})")


def git_short_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or "unknown"
    except Exception:
        return "unknown"


def clear_mem(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def build_gliner_examples(
    split_dir: Path,
    use_descriptions: bool,
    word_splitter: Any | None = None,
) -> Tuple[List[InputExample], Dict[str, Any]]:
    """Convert BRAT `.txt`/`.ann` files into exact-offset GLiNER2 `InputExample` records."""
    doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(split_dir)
    examples: List[InputExample] = []
    audit: Dict[str, Any] = {
        "docs": len(doc_ids),
        "total_gold": 0,
        "aligned_gold": 0,
        "dropped_invalid_gold": 0,
        "dropped_unalignable_splitter": 0,
        "unalignable_examples": [],
        "nested_pairs_in_doc": 0,
        "invalid_docs": 0,
        "sample_errors": [],
    }

    for did in doc_ids:
        text = text_by_doc[did]
        golds = sorted(gold_by_doc[did])
        audit["total_gold"] += len(golds)

        tok_starts = tok_ends = None
        if word_splitter is not None:
            toks = list(word_splitter(text))
            tok_starts = {int(s) for _, s, _ in toks}
            tok_ends = {int(e) for _, _, e in toks}

        for i in range(len(golds)):
            for j in range(i + 1, len(golds)):
                if golds[j][0] < golds[i][1]:
                    audit["nested_pairs_in_doc"] += 1

        # Declare ALL 9 entity labels so negative classes are explicitly supervised
        entities: Dict[str, List[Dict[str, Any]]] = {lbl: [] for lbl in BARE_LABELS}
        for gs, ge, gl in golds:
            nl_lbl = CANON_TO_LABEL.get(gl)
            if nl_lbl is None or ge <= gs or gs < 0 or ge > len(text):
                audit["dropped_invalid_gold"] += 1
                continue
            span_txt = text[int(gs) : int(ge)]
            if not span_txt.strip():
                audit["dropped_invalid_gold"] += 1
                continue
            if tok_starts is not None and (int(gs) not in tok_starts or int(ge) not in tok_ends):
                audit["dropped_unalignable_splitter"] += 1
                if len(audit["unalignable_examples"]) < 12:
                    audit["unalignable_examples"].append({
                        "doc_id": did,
                        "text": span_txt,
                        "ctx": text[max(0, int(gs) - 6) : min(len(text), int(ge) + 6)],
                    })
                continue
            entities[nl_lbl].append({"text": span_txt, "start": int(gs), "end": int(ge)})
            audit["aligned_gold"] += 1

        ex = InputExample(
            text=text,
            entities=entities,
            entity_descriptions=ENGINEERED_DESCRIPTIONS if use_descriptions else None,
        )
        errs = ex.validate()
        if errs:
            audit["invalid_docs"] += 1
            if len(audit["sample_errors"]) < 5:
                audit["sample_errors"].append({"doc_id": did, "errors": errs[:3]})
            continue
        examples.append(ex)
    return examples, audit


def _count_gold_cov(
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]],
    doc_ids: Sequence[str],
) -> Tuple[int, int]:
    ex = ov = 0
    for did in doc_ids:
        ps = [(p[0], p[1]) for p in pred_by_doc.get(did, [])]
        for gs, ge, _ in gold_by_doc.get(did, []):
            if any(a == gs and b == ge for a, b in ps):
                ex += 1
                ov += 1
            elif any(max(a, gs) < min(b, ge) for a, b in ps):
                ov += 1
    return ex, ov


def _count_overlaps_and_illegal(
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]],
    text_by_doc: Dict[str, str],
) -> Tuple[int, int]:
    ov_pairs = illegal = 0
    for did, preds in pred_by_doc.items():
        txt = text_by_doc[did]
        ps = sorted(preds)
        for i in range(len(ps)):
            if classify_hygiene_issue(txt, ps[i][0], ps[i][1]) is not None:
                illegal += 1
            for j in range(i + 1, len(ps)):
                if ps[j][0] < ps[i][1]:
                    ov_pairs += 1
    return ov_pairs, illegal


def evaluate_gliner_split(
    model: Any,
    doc_ids: Sequence[str],
    text_by_doc: Dict[str, str],
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    schema: Any,
    thresholds: Sequence[float] = THRESHOLDS,
    base_d3_preds: Dict[str, List[Tuple[int, int, str]]] | None = None,
    base_nms_preds: Dict[str, List[Tuple[int, int, str]]] | None = None,
) -> Dict[str, Any]:
    """Run fresh extraction at min threshold once per doc, then slice cleanly across thresholds."""
    min_thr = float(min(thresholds))
    raw_by_doc: Dict[str, List[Tuple[int, int, str, float]]] = {}
    offset_mismatches = 0

    for did in doc_ids:
        txt = text_by_doc[did]
        res = model.extract_entities(
            txt,
            schema,
            threshold=min_thr,
            include_spans=True,
            include_confidence=True,
            overlap_policy="flat",
        )
        items: List[Tuple[int, int, str, float]] = []
        for nl_lbl, spans in (res.get("entities") or {}).items():
            canon = LABEL_TO_CANON.get(nl_lbl)
            if canon is None:
                continue
            for sp in spans:
                s, e = int(sp["start"]), int(sp["end"])
                if txt[s:e] != sp["text"]:
                    offset_mismatches += 1
                items.append((s, e, canon, float(sp["confidence"])))
        raw_by_doc[did] = items

    out: Dict[str, Any] = {
        "dataset_gt_total": sum(len(gold_by_doc.get(d, [])) for d in doc_ids),
        "offset_mismatches": offset_mismatches,
        "by_threshold": {},
    }
    for thr in thresholds:
        pred_by_doc: Dict[str, List[Tuple[int, int, str]]] = {
            did: [(s, e, c) for s, e, c, cf in raw_by_doc[did] if cf >= thr]
            for did in doc_ids
        }
        ex, ov = _count_gold_cov(gold_by_doc, pred_by_doc, doc_ids)
        ov_pairs, illegal = _count_overlaps_and_illegal(pred_by_doc, text_by_doc)
        entry: Dict[str, Any] = {
            "exact_gold": ex,
            "overlap_gold": ov,
            "overlap_pairs_pred": ov_pairs,
            "illegal_cuts": illegal,
            "ner_5way": compute_5way_ner(gold_by_doc, pred_by_doc, doc_ids),
            "iou_credit": compute_iou_credit(gold_by_doc, pred_by_doc, doc_ids),
        }
        if base_d3_preds is not None:
            entry["tripartite_vs_spanner_def3"] = compute_tripartite(gold_by_doc, base_d3_preds, pred_by_doc, doc_ids)
        if base_nms_preds is not None:
            entry["tripartite_vs_spanner_nms0361"] = compute_tripartite(gold_by_doc, base_nms_preds, pred_by_doc, doc_ids)
        out["by_threshold"][f"thr_{thr:.2f}"] = entry
    return out


def _print_table(title: str, sp_dict: Dict[str, Any]) -> None:
    print(f"  [{title}] GT={sp_dict['dataset_gt_total']} offset_mismatches={sp_dict.get('offset_mismatches', 0)}", flush=True)
    for tk, e in sp_dict["by_threshold"].items():
        ic = e["iou_credit"]
        m = e["ner_5way"]
        tri_d3 = e.get("tripartite_vs_spanner_def3")
        tstr = f" TriD3={tri_d3['true_causal_wins']}W/{tri_d3['neutral_inert']}I/{tri_d3['regressions_hurt']}H" if tri_d3 else ""
        print(
            f"    {tk}: n={ic['total_pred']:4d} Ex={e['exact_gold']:3d} Ov={e['overlap_gold']:3d} "
            f"FP={ic['n_pure_fp']:4d} ovP={e['overlap_pairs_pred']:2d} ill={e['illegal_cuts']:2d} "
            f"Net/Sp={ic['net_credit_per_pred']:+.3f} | "
            f"S={m['strict_exact']['P']:.1f}/{m['strict_exact']['R']:.1f}/{m['strict_exact']['F1']:.2f} "
            f"M={m['partial_muc7']['F1']:.2f} C={m['candidate_mention']['F1']:.2f} "
            f"B={m['boundary_mention']['F1']:.2f} N={m['neutral_mention']['F1']:.2f}{tstr}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="GLiNER 2.5 zero-shot & train240 fine-tune benchmark")
    parser.add_argument("--model_id", type=str, default=MODEL_ID)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--encoder_lr", type=float, default=1e-5)
    parser.add_argument("--task_lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "models/gliner25_base_train240"))
    parser.add_argument("--out_report", type=str, default=str(REPO_ROOT / "reports/STAGE1_GLINER25_BENCHMARK.json"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    assert_no_test400(SPLIT_DIRS)
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    datasets = {sn: load_brat_dataset(sd) for sn, sd in SPLIT_DIRS.items()}

    # --- Fresh ModernBertSpanNER baseline (zero cached predictions!) ---
    print("=== [0/3] Fresh ModernBertSpanNER baseline extraction ===", flush=True)
    sp_m, sp_tok, sp_cfg = load_spanner("HamedAdham/bioclinical-modernbert-large-lsf400-spanner", device=device)
    baseline_rep: Dict[str, Any] = {}
    base_d3_map: Dict[str, Dict[str, List[Tuple[int, int, str]]]] = {}
    base_nms_map: Dict[str, Dict[str, List[Tuple[int, int, str]]]] = {}

    for sn in ("val400", "lsf200_test"):
        doc_ids, text_by_doc, gold_by_doc = datasets[sn]
        raw_p: Dict[str, List[Tuple[int, int, str]]] = {}
        nms_p: Dict[str, List[Tuple[int, int, str]]] = {}
        d3_p: Dict[str, List[Tuple[int, int, str]]] = {}
        for did in doc_ids:
            cs = extract_candidates_from_text(
                sp_m, sp_tok, text_by_doc[did],
                max_length=int(sp_cfg.get("max_length", 2048)),
                min_score=0.0361, score_type="nono", mc_passes=1, seed=args.seed,
            )
            raw_p[did] = [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in cs]
            nms_c = greedy_nms(cs, score_key="lsf_total_prob")
            nms_p[did] = [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in nms_c]
            d3_c = greedy_nms([c for c in cs if c["is_argmax_lsf"] == 1 and c["prob"] >= 0.50], score_key="prob")
            d3_p[did] = [(int(c["start"]), int(c["end"]), str(c["predicted_label"])) for c in d3_c]

        base_d3_map[sn] = d3_p
        base_nms_map[sn] = nms_p
        baseline_rep[sn] = {
            "dataset_gt_total": sum(len(gold_by_doc[d]) for d in doc_ids),
            "raw_nono_0361": {
                "exact_gold": _count_gold_cov(gold_by_doc, raw_p, doc_ids)[0],
                "overlap_gold": _count_gold_cov(gold_by_doc, raw_p, doc_ids)[1],
                "illegal_cuts": _count_overlaps_and_illegal(raw_p, text_by_doc)[1],
                "ner_5way": compute_5way_ner(gold_by_doc, raw_p, doc_ids),
                "iou_credit": compute_iou_credit(gold_by_doc, raw_p, doc_ids),
            },
            "nms_nono_0361": {
                "exact_gold": _count_gold_cov(gold_by_doc, nms_p, doc_ids)[0],
                "overlap_gold": _count_gold_cov(gold_by_doc, nms_p, doc_ids)[1],
                "illegal_cuts": _count_overlaps_and_illegal(nms_p, text_by_doc)[1],
                "ner_5way": compute_5way_ner(gold_by_doc, nms_p, doc_ids),
                "iou_credit": compute_iou_credit(gold_by_doc, nms_p, doc_ids),
            },
            "def3_tau050_nms": {
                "exact_gold": _count_gold_cov(gold_by_doc, d3_p, doc_ids)[0],
                "overlap_gold": _count_gold_cov(gold_by_doc, d3_p, doc_ids)[1],
                "illegal_cuts": _count_overlaps_and_illegal(d3_p, text_by_doc)[1],
                "ner_5way": compute_5way_ner(gold_by_doc, d3_p, doc_ids),
                "iou_credit": compute_iou_credit(gold_by_doc, d3_p, doc_ids),
            },
        }
        for key in ("raw_nono_0361", "nms_nono_0361", "def3_tau050_nms"):
            e = baseline_rep[sn][key]
            ic, m = e["iou_credit"], e["ner_5way"]
            print(
                f"  [SPANNER {sn:<11} {key:<15}] n={ic['total_pred']:4d} Ex={e['exact_gold']:3d} Ov={e['overlap_gold']:3d} "
                f"FP={ic['n_pure_fp']:4d} ill={e['illegal_cuts']:3d} Net/Sp={ic['net_credit_per_pred']:+.3f} "
                f"S={m['strict_exact']['F1']:.2f} M={m['partial_muc7']['F1']:.2f} N={m['neutral_mention']['F1']:.2f}",
                flush=True,
            )
    del sp_m
    clear_mem(device)

    # --- Step A: Zero-Shot Context Ablation ---
    print(f"\n=== [1/3] GLiNER 2.5 Zero-Shot Context Ablation ({args.model_id}, device={device}) ===", flush=True)
    model = AutoExtractor.from_pretrained(args.model_id).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded {type(model).__name__} | params={total_params:,}", flush=True)

    zs_results: Dict[str, Any] = {}
    for ctx_name, schema in [("bare_labels", BARE_LABELS), ("engineered_descriptions", ENGINEERED_DESCRIPTIONS)]:
        t_ctx = time.perf_counter()
        print(f"\n  -- Zero-Shot context: {ctx_name} --", flush=True)
        ctx_entry: Dict[str, Any] = {}
        for sn in ("val400", "lsf200_test"):
            doc_ids, text_by_doc, gold_by_doc = datasets[sn]
            sp_rep = evaluate_gliner_split(
                model, doc_ids, text_by_doc, gold_by_doc, schema,
                thresholds=THRESHOLDS,
                base_d3_preds=base_d3_map[sn],
                base_nms_preds=base_nms_map[sn],
            )
            ctx_entry[sn] = sp_rep
            _print_table(f"ZS {ctx_name} | {sn}", sp_rep)
        ctx_entry["runtime_sec"] = round(time.perf_counter() - t_ctx, 2)
        zs_results[ctx_name] = ctx_entry

    # Select winning context STRICTLY on val400 at threshold=0.50 (Strict + Neutral F1 avg)
    def _val_score(ctx: str) -> float:
        m = zs_results[ctx]["val400"]["by_threshold"]["thr_0.50"]["ner_5way"]
        return 0.5 * (m["strict_exact"]["F1"] + m["neutral_mention"]["F1"])

    winning_context = "engineered_descriptions" if _val_score("engineered_descriptions") >= _val_score("bare_labels") else "bare_labels"
    use_descs = winning_context == "engineered_descriptions"
    winning_schema = ENGINEERED_DESCRIPTIONS if use_descs else BARE_LABELS
    print(
        f"\n  --> Winning context (selected strictly on val400@0.50): {winning_context} "
        f"(bare={_val_score('bare_labels'):.2f}, engineered={_val_score('engineered_descriptions'):.2f})",
        flush=True,
    )

    # --- Step B: Careful Data Prep & train240 Fine-Tuning ---
    print(f"\n=== [2/3] Preparing exact-offset train240/val400 datasets & fine-tuning ({winning_context}) ===", flush=True)
    # Ensure max_gold_per_query covers our densest train240 abstract (36 aligned gold spans in one class)
    bh_cfg = getattr(model.config, "boundary_head", None)
    if isinstance(bh_cfg, dict):
        bh_cfg["max_gold_per_query"] = max(int(bh_cfg.get("max_gold_per_query", 32)), 64)
        bh_cfg["training_candidate_budget"] = max(int(bh_cfg.get("training_candidate_budget", 192)), 256)
    elif bh_cfg is not None:
        if getattr(bh_cfg, "max_gold_per_query", 32) < 64:
            setattr(bh_cfg, "max_gold_per_query", 64)
            setattr(bh_cfg, "training_candidate_budget", max(int(getattr(bh_cfg, "training_candidate_budget", 192)), 256))
    if hasattr(model.processor, "boundary_config") and model.processor.boundary_config is not None:
        if getattr(model.processor.boundary_config, "max_gold_per_query", 32) < 64:
            setattr(model.processor.boundary_config, "max_gold_per_query", 64)
    splitter = model.processor.word_splitter
    tr_examples, tr_audit = build_gliner_examples(SPLIT_DIRS["train240"], use_descriptions=use_descs, word_splitter=splitter)
    va_examples, va_audit = build_gliner_examples(SPLIT_DIRS["val400"], use_descriptions=use_descs, word_splitter=splitter)
    # Pre-flight check: verify 100% of filtered docs collate cleanly under boundary architecture
    for sname, ex_list in [("train240", tr_examples), ("val400", va_examples)]:
        for i, ex in enumerate(ex_list):
            d = ex.to_dict()
            model.processor.collate_fn_train(
                [(d["input"], d["output"])],
                architecture="boundary",
                max_gold_per_query=64,
            )
        print(f"  Pre-flight boundary collation PASS: {sname} ({len(ex_list)} docs)", flush=True)
    tok = model.processor.tokenizer
    tr_lens = [len(tok.encode(ex.text)) for ex in tr_examples]
    tr_audit["max_text_tokens"] = int(max(tr_lens)) if tr_lens else 0
    tr_audit["median_text_tokens"] = int(np.median(tr_lens)) if tr_lens else 0
    print(f"  train240 audit: {json.dumps(tr_audit)}", flush=True)
    print(f"  val400   audit: {json.dumps(va_audit)}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Move back to CPU before ExtractorTrainer places it cleanly on device
    model = model.to("cpu")
    clear_mem(device)

    t_ft = time.perf_counter()
    train_cfg = TrainingConfig(
        output_dir=str(out_dir),
        experiment_name="gliner25_base_train240",
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        encoder_lr=args.encoder_lr,
        task_lr=args.task_lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        fp16=False,
        bf16=False,  # fp32 for rock-solid DeBERTa-v3/MPS numerical stability
        eval_strategy="epoch",
        save_best=True,
        metric_for_best="eval_loss",
        greater_is_better=False,
        early_stopping=True,
        early_stopping_patience=3,
        num_workers=0,
        pin_memory=False,
        fused_optimizer=False,
        seed=args.seed,
        validate_data=True,
        dedupe_contained_entity_spans=True,
        on_capacity_exceeded="truncate_with_warning",
        max_len=4096,
        logging_steps=10,
    )
    trainer = ExtractorTrainer(model, train_cfg)
    train_stats = trainer.train(train_data=tr_examples, eval_data=va_examples)
    ft_runtime = round(time.perf_counter() - t_ft, 2)
    print(f"  Fine-tune finished in {ft_runtime:.1f}s | stats keys={list((train_stats or {}).keys())}", flush=True)

    del model, trainer
    clear_mem(device)

    # Locate best saved checkpoint directory
    best_ckpt_dir = out_dir / "best"
    if not best_ckpt_dir.exists():
        best_ckpt_dir = out_dir / "final"
    if not best_ckpt_dir.exists():
        best_ckpt_dir = out_dir
    print(f"\n=== [3/3] Fresh evaluation of fine-tuned GLiNER 2.5 from {best_ckpt_dir} ===", flush=True)
    ft_model = AutoExtractor.from_pretrained(str(best_ckpt_dir)).to(device)

    ft_results: Dict[str, Any] = {}
    for sn in ("val400", "lsf200_test"):
        doc_ids, text_by_doc, gold_by_doc = datasets[sn]
        sp_rep = evaluate_gliner_split(
            ft_model, doc_ids, text_by_doc, gold_by_doc, winning_schema,
            thresholds=THRESHOLDS,
            base_d3_preds=base_d3_map[sn],
            base_nms_preds=base_nms_map[sn],
        )
        ft_results[sn] = sp_rep
        _print_table(f"FT {winning_context} | {sn}", sp_rep)

    # Also test inference-only schema consistency check: fine-tuned w/ bare labels if trained w/ descriptions
    ft_alt_results: Dict[str, Any] | None = None
    if use_descs:
        ft_alt_results = {}
        print("\n  -- Sanity check: Fine-tuned model queried with bare_labels --", flush=True)
        for sn in ("val400", "lsf200_test"):
            doc_ids, text_by_doc, gold_by_doc = datasets[sn]
            sp_rep = evaluate_gliner_split(
                ft_model, doc_ids, text_by_doc, gold_by_doc, BARE_LABELS,
                thresholds=(0.30, 0.50),
                base_d3_preds=base_d3_map[sn],
            )
            ft_alt_results[sn] = sp_rep
            _print_table(f"FT->bare | {sn}", sp_rep)

    report: Dict[str, Any] = {
        "experiment": "STAGE1_GLINER25_BENCHMARK",
        "git_commit": git_short_commit(),
        "model_id": args.model_id,
        "total_params": total_params,
        "device": device,
        "seed": args.seed,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "finetune_runtime_sec": ft_runtime,
        "best_ckpt_dir": str(best_ckpt_dir),
        "winning_context_selected_on_val400": winning_context,
        "bare_labels": BARE_LABELS,
        "engineered_descriptions": ENGINEERED_DESCRIPTIONS,
        "data_audits": {"train240": tr_audit, "val400": va_audit},
        "train_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "encoder_lr": args.encoder_lr,
            "task_lr": args.task_lr,
            "max_len": 4096,
            "fp16": False,
            "bf16": False,
        },
        "modernbert_spanner_baseline": baseline_rep,
        "zero_shot": zs_results,
        "finetuned_train240": ft_results,
        "finetuned_queried_bare_sanity": ft_alt_results,
    }
    out_p = Path(args.out_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_p} | total_runtime={report['runtime_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
