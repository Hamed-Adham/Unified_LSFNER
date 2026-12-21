#!/usr/bin/env python3
"""
Stage-1 Paper-Backed Retrain Script: `ModernBertSpanNERV2`.

Implements literature-backed Stage-1 upgrades as clean CLI toggles:
  - Whole-word span enumeration (`--word_level`, default ON) [SpanNER / SwaGNER]
  - Joint Start + End token boundary heads (`--boundary_mode start_and_end`, `--boundary_lambda 0.2`) [SmartSpanNER / SwaGNER]
  - Negative sampling (`--neg_sampling length_downsample`, `--long_span_width 5`, `--long_neg_keep_prob 0.25`) [SwaGNER]
    or `--neg_sampling smartspanner_sp005` [SmartSpanNER]
  - Vectorized learned internal span attention pooling (`--use_attn_pool`, default ON) [SpanBERT / SwaGNER]
  - Padding-safe span masking (`ends_t < valid_lens`) & fp32-stable Focal/CE loss

Default split isolation (user confirmed):
  - Train         : `train240` (`data/400Abstracts/reviewed_balanced/train`)
  - Optional extra: `--extra_train_dir` (e.g. `data/200Abstracts/train` for cross-domain run)
  - Early-stop    : `val400` (`data/400Abstracts/reviewed_balanced/val`, 1,021 GT)
  - Zero-shot OOD : `lsf200_test` (`data/200Abstracts/test`, 251 GT)
  - Locked        : `test400` (`data/400Abstracts/reviewed_balanced/test`) — NEVER touched
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lsf_pipeline import (  # noqa: E402
    LABEL2ID_10,
    VALID_NEG_SAMPLING_MODES,
    VALID_V2_BOUNDARY_MODES,
    ModernBertSpanNERV2,
    MultiClassFocalLoss,
    build_word_span_mask,
    compute_5way_ner,
    compute_clean_offsets,
    compute_iou_credit,
    decode_spanner_v2_candidates,
    greedy_nms,
    load_brat_dataset,
    save_spanner_v2,
)
from lsf_pipeline.stage1_spanner import resolve_device  # noqa: E402
from lsf_pipeline.stage1_spanner_v2 import resolve_encoder_path  # noqa: E402

DEFAULT_ENCODER = "thomas-sounack/BioClinical-ModernBERT-large"
DEFAULT_TRAIN_DIR = REPO_ROOT / "data/400Abstracts/reviewed_balanced/train"
DEFAULT_VAL_DIR = REPO_ROOT / "data/400Abstracts/reviewed_balanced/val"
DEFAULT_OOD_TEST_DIR = REPO_ROOT / "data/200Abstracts/test"


def assert_no_test400(paths: Dict[str, Path | None]) -> None:
    for name, p in paths.items():
        if p is None:
            continue
        norm = str(p.resolve()).replace("\\", "/")
        if "400Abstracts/reviewed_balanced/test" in norm:
            raise RuntimeError(f"Locked split violation: {name} points to test400 ({norm})")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_mem(device: str) -> str:
    if device == "mps":
        alloc = torch.mps.current_allocated_memory() / 1e9
        drv = torch.mps.driver_allocated_memory() / 1e9
        return f"mps={alloc:.2f}G/{drv:.2f}G"
    if device.startswith("cuda"):
        return f"cuda={torch.cuda.memory_allocated()/1e9:.2f}G"
    return "cpu"


def clear_cache(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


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


class SpanNERV2Dataset(Dataset):
    """Tokenized BRAT dataset with clean BPE offsets, word-boundary masks, and token start/end labels."""

    def __init__(
        self,
        data_dir: Path,
        tokenizer: Any,
        max_length: int = 2048,
        max_span_width: int = 8,
        word_level: bool = True,
    ):
        self.samples: List[Dict[str, Any]] = []
        self.audit: Dict[str, Any] = {
            "docs": 0,
            "total_gold": 0,
            "gold_in_width": 0,
            "gold_word_clean": 0,
            "gold_word_dropped_examples": [],
            "raw_all_spans": 0,
            "raw_word_spans": 0,
        }
        doc_ids, text_by_doc, gold_by_doc = load_brat_dataset(data_dir)
        self.doc_ids = doc_ids
        self.gold_by_doc = gold_by_doc

        for did in doc_ids:
            text = text_by_doc[did]
            golds = gold_by_doc[did]
            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=max_length,
            )
            clean_offs = compute_clean_offsets(text, enc["offset_mapping"])
            seq_len = len(enc["input_ids"])
            tok_valid = torch.tensor(
                [0 if is_spec else 1 for _, _, is_spec in clean_offs], dtype=torch.bool
            )
            gold_start = torch.zeros(seq_len, dtype=torch.float32)
            gold_end = torch.zeros(seq_len, dtype=torch.float32)

            # Build full candidate span list for word-level mask & audit
            cand_spans = [
                (st, st + length - 1, length)
                for length in range(1, min(max_span_width + 1, seq_len + 1))
                for st in range(0, seq_len - length + 1)
            ]
            w_mask = build_word_span_mask(text, clean_offs, cand_spans, seq_len=seq_len) if word_level else None
            span_idx = {(s[0], s[1]): i for i, s in enumerate(cand_spans)}

            target_spans: List[Dict[str, int]] = []
            self.audit["docs"] += 1
            self.audit["total_gold"] += len(golds)
            self.audit["raw_all_spans"] += len(cand_spans)
            self.audit["raw_word_spans"] += int(w_mask.sum().item()) if w_mask is not None else len(cand_spans)

            for gs, ge, gl in golds:
                if gl not in LABEL2ID_10 or gl == "O":
                    continue
                matched = [
                    i
                    for i, (ts, te, is_spec) in enumerate(clean_offs)
                    if not is_spec and ts < te and max(ts, int(gs)) < min(te, int(ge))
                ]
                if not matched:
                    continue
                st, et = matched[0], matched[-1]
                gold_start[st] = 1.0
                gold_end[et] = 1.0
                if (et - st + 1) <= max_span_width:
                    self.audit["gold_in_width"] += 1
                    idx = span_idx.get((st, et))
                    if w_mask is not None and idx is not None and not bool(w_mask[idx].item()):
                        if len(self.audit["gold_word_dropped_examples"]) < 8:
                            self.audit["gold_word_dropped_examples"].append({
                                "doc_id": did,
                                "text": text[int(gs) : int(ge)],
                                "ctx": text[max(0, int(gs) - 5) : min(len(text), int(ge) + 5)],
                            })
                    else:
                        self.audit["gold_word_clean"] += 1
                    target_spans.append({"start": st, "end": et, "label_id": LABEL2ID_10[gl]})

            self.samples.append({
                "doc_id": did,
                "text": text,
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "clean_offsets": clean_offs,
                "tok_valid_mask": tok_valid,
                "gold_start_mask": gold_start,
                "gold_end_mask": gold_end,
                "word_span_mask": w_mask,
                "spans": target_spans,
                "golds": golds,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def collate_single(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Batch-size 1 collation keeps dynamic MPS sequence lengths exact with zero wasted [PAD]."""
    assert len(batch) == 1
    s = batch[0]
    seq_len = len(s["input_ids"])
    return {
        "input_ids": torch.tensor([s["input_ids"]], dtype=torch.long),
        "attention_mask": torch.tensor([s["attention_mask"]], dtype=torch.long),
        "valid_lens": torch.tensor([seq_len], dtype=torch.long),
        "tok_valid_mask": s["tok_valid_mask"].unsqueeze(0),
        "gold_start_mask": s["gold_start_mask"].unsqueeze(0),
        "gold_end_mask": s["gold_end_mask"].unsqueeze(0),
        "word_span_mask": s["word_span_mask"].unsqueeze(0) if s["word_span_mask"] is not None else None,
        "spans": [s["spans"]],
        "raw": s,
    }


def _count_gold_cov(
    gold_by_doc: Dict[str, List[Tuple[int, int, str]]],
    pred_by_doc: Dict[str, List[Tuple[int, int, str]]],
    doc_ids: Sequence[str],
) -> Tuple[int, int]:
    ex = ov = 0
    for did in doc_ids:
        preds = [(ps, pe) for ps, pe, _ in pred_by_doc.get(did, [])]
        for gs, ge, _ in gold_by_doc.get(did, []):
            if any(ps == gs and pe == ge for ps, pe in preds):
                ex += 1
                ov += 1
            elif any(max(ps, gs) < min(pe, ge) for ps, pe in preds):
                ov += 1
    return ex, ov


@torch.no_grad()
def evaluate_split(
    model: ModernBertSpanNERV2,
    ds: SpanNERV2Dataset,
    device: str,
    dtype: torch.dtype,
    min_nono: float = 0.0361,
    tau_def3: float = 0.50,
    start_gate_thr: float | None = None,
) -> Dict[str, Any]:
    model.eval()
    raw_preds: Dict[str, List[Tuple[int, int, str]]] = {}
    nms_nono_preds: Dict[str, List[Tuple[int, int, str]]] = {}
    def3_preds: Dict[str, List[Tuple[int, int, str]]] = {}

    for s in ds.samples:
        did = s["doc_id"]
        input_ids = torch.tensor([s["input_ids"]], dtype=torch.long, device=device)
        attn = torch.tensor([s["attention_mask"]], dtype=torch.long, device=device)
        out = model(input_ids=input_ids, attention_mask=attn)
        logits = out["logits"][0]
        st_probs = (
            torch.sigmoid(out["start_logits"][0].float()).cpu().tolist()
            if (out["start_logits"] is not None and start_gate_thr is not None)
            else None
        )
        cands = decode_spanner_v2_candidates(
            logits=logits,
            candidate_spans=out["candidate_spans"],
            clean_offsets=s["clean_offsets"],
            text=s["text"],
            word_span_mask=s["word_span_mask"],
            min_nono=min_nono,
            start_probs=st_probs,
            start_gate_thr=start_gate_thr,
        )
        raw_preds[did] = [(c["start"], c["end"], c["predicted_label"]) for c in cands]
        nms_c = greedy_nms(cands, score_key="lsf_total_prob")
        nms_nono_preds[did] = [(c["start"], c["end"], c["predicted_label"]) for c in nms_c]

        d3_pool = [c for c in cands if c["is_argmax_lsf"] == 1 and c["prob"] >= tau_def3]
        d3_nms = greedy_nms(d3_pool, score_key="prob")
        def3_preds[did] = [(c["start"], c["end"], c["predicted_label"]) for c in d3_nms]

    clear_cache(device)

    def _pack(p_map: Dict[str, List[Tuple[int, int, str]]]) -> Dict[str, Any]:
        ex, ov = _count_gold_cov(ds.gold_by_doc, p_map, ds.doc_ids)
        return {
            "exact_gold": ex,
            "overlap_gold": ov,
            "ner_5way": compute_5way_ner(ds.gold_by_doc, p_map, ds.doc_ids),
            "iou_credit": compute_iou_credit(ds.gold_by_doc, p_map, ds.doc_ids),
        }

    return {
        "dataset_gt_total": sum(len(ds.gold_by_doc.get(d, [])) for d in ds.doc_ids),
        "raw_nono_0361": _pack(raw_preds),
        "nms_nono_0361": _pack(nms_nono_preds),
        "def3_tau050_nms": _pack(def3_preds),
    }


def _print_audit(name: str, audit: Dict[str, Any], word_level: bool) -> None:
    pct = 100.0 * (1.0 - audit["raw_word_spans"] / max(1, audit["raw_all_spans"]))
    print(
        f"[AUDIT {name:<11}] docs={audit['docs']:3d} | GT={audit['total_gold']:4d} "
        f"in_w={audit['gold_in_width']:4d} clean_word={audit['gold_word_clean']:4d} | "
        f"spans={audit['raw_all_spans']:,} -> {audit['raw_word_spans']:,} "
        f"({'-' + f'{pct:.1f}%' if word_level else 'word_level=OFF'})",
        flush=True,
    )
    if audit["gold_word_dropped_examples"]:
        print(f"   disclosed non-word gold edge cases ({len(audit['gold_word_dropped_examples'])} shown): {audit['gold_word_dropped_examples'][:4]}", flush=True)


def run_phase(
    phase_tag: str,
    model: ModernBertSpanNERV2,
    train_samples: List[Dict[str, Any]],
    val_ds: SpanNERV2Dataset,
    epochs: int,
    lr_enc: float,
    lr_head: float,
    freeze_encoder: bool,
    args: argparse.Namespace,
    loss_fn: nn.Module,
    device: str,
    dtype: torch.dtype,
    tokenizer: Any,
    out_dir: Path,
    best_tracker: Dict[str, Any],
) -> None:
    for p in model.encoder.parameters():
        p.requires_grad = not freeze_encoder

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    param_groups = []
    if enc_params:
        param_groups.append({"params": enc_params, "lr": lr_enc, "weight_decay": args.weight_decay})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr_head, "weight_decay": args.weight_decay})

    opt = torch.optim.AdamW(param_groups)
    steps_per_ep = len(train_samples)
    opt_steps_per_ep = max(1, (steps_per_ep + args.grad_accum - 1) // args.grad_accum)
    total_opt_steps = opt_steps_per_ep * epochs
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.1 * total_opt_steps)), total_opt_steps)

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        if freeze_encoder:
            model.encoder.eval()
        perm = np.random.permutation(len(train_samples))
        opt.zero_grad(set_to_none=True)
        tot_loss = tot_sp = tot_bnd = 0.0
        n_pos_sum = n_neg_sum = 0
        last_gnorm = 0.0

        for step, idx in enumerate(perm, 1):
            batch = collate_single([train_samples[int(idx)]])
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                valid_lens=batch["valid_lens"],
                word_span_mask=batch["word_span_mask"],
                target_spans_list=batch["spans"],
                gold_start_mask=batch["gold_start_mask"],
                gold_end_mask=batch["gold_end_mask"],
                tok_valid_mask=batch["tok_valid_mask"],
                loss_fn=loss_fn,
                neg_sampling=args.neg_sampling,
                long_span_width=args.long_span_width,
                long_neg_keep_prob=args.long_neg_keep_prob,
                smart_sp=args.smart_sp,
                boundary_lambda=args.boundary_lambda,
            )
            loss = out["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {phase_tag} E{ep} step {step}: {loss.item()}")
            (loss / float(args.grad_accum)).backward()

            tot_loss += float(loss.item())
            tot_sp += float(out["span_loss"].item())
            tot_bnd += float(out["boundary_loss"].item())
            n_pos_sum += out["n_pos"]
            n_neg_sum += out["n_neg_kept"]

            if step % args.grad_accum == 0 or step == len(perm):
                trainable = [p for p in model.parameters() if p.requires_grad]
                last_gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        clear_cache(device)
        val_rep = evaluate_split(model, val_ds, device=device, dtype=dtype, min_nono=0.0361, tau_def3=0.50)
        d3_f1 = val_rep["def3_tau050_nms"]["ner_5way"]["strict_exact"]["F1"]
        n_cov_ex = val_rep["raw_nono_0361"]["exact_gold"]
        n_raw = val_rep["raw_nono_0361"]["iou_credit"]["total_pred"]
        n_nms_net = val_rep["nms_nono_0361"]["iou_credit"]["net_credit_per_pred"]
        print(
            f"[{phase_tag} E{ep:02d}/{epochs:02d}] loss={tot_loss/steps_per_ep:.4f} "
            f"(sp={tot_sp/steps_per_ep:.4f}, bnd={tot_bnd/steps_per_ep:.4f}) | "
            f"pos/neg={n_pos_sum}/{n_neg_sum:,} | gnorm={last_gnorm:.2f} | "
            f"val Def3_S={d3_f1:.2f} raw={n_raw}(Ex={n_cov_ex}) nms_Net/Sp={n_nms_net:+.3f} | "
            f"{format_mem(device)} | {time.perf_counter()-t_ep:.1f}s",
            flush=True,
        )

        # Save best checkpoint by Def3 Strict F1 (tie-break by raw Exact recall)
        score = (d3_f1, n_cov_ex)
        if score > best_tracker["best_score"]:
            best_tracker["best_score"] = score
            best_tracker["best_epoch"] = f"{phase_tag}_E{ep}"
            best_tracker["best_val_rep"] = val_rep
            save_spanner_v2(
                model,
                tokenizer,
                out_dir,
                metadata={
                    "phase": phase_tag,
                    "epoch": ep,
                    "val_def3_strict_f1": d3_f1,
                    "val_raw_exact": n_cov_ex,
                    "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                },
            )
            print(f"  --> [BEST] saved {out_dir} (Def3 Strict={d3_f1:.2f}, raw Ex={n_cov_ex})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train paper-backed Stage-1 ModernBertSpanNERV2")
    parser.add_argument("--train_dir", type=str, default=str(DEFAULT_TRAIN_DIR))
    parser.add_argument("--extra_train_dir", type=str, default=None, help="Optional e.g. data/200Abstracts/train")
    parser.add_argument("--val_dir", type=str, default=str(DEFAULT_VAL_DIR))
    parser.add_argument("--ood_test_dir", type=str, default=str(DEFAULT_OOD_TEST_DIR))
    parser.add_argument("--encoder_path", type=str, default=DEFAULT_ENCODER)
    parser.add_argument("--word_level", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--boundary_mode", type=str, default="start_and_end", choices=VALID_V2_BOUNDARY_MODES)
    parser.add_argument("--boundary_lambda", type=float, default=0.2)
    parser.add_argument("--neg_sampling", type=str, default="length_downsample", choices=VALID_NEG_SAMPLING_MODES)
    parser.add_argument("--long_span_width", type=int, default=5)
    parser.add_argument("--long_neg_keep_prob", type=float, default=0.25)
    parser.add_argument("--smart_sp", type=float, default=0.05)
    parser.add_argument("--use_attn_pool", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--loss_type", type=str, default="focal", choices=("focal", "ce"))
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--bg_weight", type=float, default=0.10)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--finetune_epochs", type=int, default=17)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr_warmup", type=float, default=1e-3)
    parser.add_argument("--lr_enc", type=float, default=2e-5)
    parser.add_argument("--lr_head", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_span_width", type=int, default=8)
    parser.add_argument("--dtype", type=str, default="auto", choices=("auto", "fp32", "bf16"))
    parser.add_argument("--grad_ckpt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "models/stage1_spanner_v2_train240"))
    parser.add_argument("--out_report", type=str, default=str(REPO_ROOT / "reports/STAGE1_SPANNERV2_TRAIN240.json"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    set_seed(args.seed)
    device = resolve_device(args.device)
    if args.dtype == "auto":
        dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    else:
        dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    train_p = Path(args.train_dir)
    extra_p = Path(args.extra_train_dir) if args.extra_train_dir else None
    val_p = Path(args.val_dir)
    ood_p = Path(args.ood_test_dir)
    assert_no_test400({"train": train_p, "extra_train": extra_p, "val": val_p, "ood_test": ood_p})

    resolved_enc, is_local = resolve_encoder_path(args.encoder_path)
    print(
        f"Stage-1 ModernBertSpanNERV2 | device={device} dtype={dtype} | enc={resolved_enc} (local={is_local})\n"
        f"  upgrades: word_level={args.word_level} boundary={args.boundary_mode}(lam={args.boundary_lambda}) "
        f"neg={args.neg_sampling} attn_pool={args.use_attn_pool} loss={args.loss_type}(g={args.focal_gamma},bg={args.bg_weight}) "
        f"smoke={args.smoke_test}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(resolved_enc, local_files_only=is_local)
    tr_ds = SpanNERV2Dataset(train_p, tokenizer, args.max_length, args.max_span_width, args.word_level)
    _print_audit("train240", tr_ds.audit, args.word_level)
    train_samples = list(tr_ds.samples)

    if extra_p is not None:
        ex_ds = SpanNERV2Dataset(extra_p, tokenizer, args.max_length, args.max_span_width, args.word_level)
        _print_audit("extra_train", ex_ds.audit, args.word_level)
        train_samples.extend(ex_ds.samples)

    val_ds = SpanNERV2Dataset(val_p, tokenizer, args.max_length, args.max_span_width, args.word_level)
    _print_audit("val400", val_ds.audit, args.word_level)
    ood_ds = SpanNERV2Dataset(ood_p, tokenizer, args.max_length, args.max_span_width, args.word_level)
    _print_audit("lsf200_test", ood_ds.audit, args.word_level)

    if args.smoke_test:
        train_samples = train_samples[:24]
        warm_ep, ft_ep = 1, 1
        out_dir = REPO_ROOT / "models/_smoke_stage1_spanner_v2"
        out_report = REPO_ROOT / "reports/_SMOKE_STAGE1_SPANNERV2.json"
    else:
        warm_ep, ft_ep = args.warmup_epochs, args.finetune_epochs
        out_dir = Path(args.out_dir)
        out_report = Path(args.out_report)

    model = ModernBertSpanNERV2(
        encoder_path=resolved_enc,
        num_classes=len(LABEL2ID_10),
        max_span_width=args.max_span_width,
        use_attn_pool=args.use_attn_pool,
        boundary_mode=args.boundary_mode,
        dtype=dtype,
        local_files_only=is_local,
    ).to(device=device, dtype=dtype)
    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    weights = torch.ones(len(LABEL2ID_10), dtype=torch.float32)
    weights[0] = float(args.bg_weight)
    if args.loss_type == "focal":
        loss_fn: nn.Module = MultiClassFocalLoss(gamma=args.focal_gamma, weight=weights).to(device)
    else:
        loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))

    total_params = sum(p.numel() for p in model.parameters())
    head_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("encoder."))
    print(f"Params: total={total_params:,} | head+aux={head_params:,} | {format_mem(device)}", flush=True)

    best_tracker: Dict[str, Any] = {"best_score": (-1.0, -1), "best_epoch": None, "best_val_rep": None}
    if warm_ep > 0:
        run_phase(
            "P1_WARM", model, train_samples, val_ds, warm_ep,
            lr_enc=0.0, lr_head=args.lr_warmup, freeze_encoder=True,
            args=args, loss_fn=loss_fn, device=device, dtype=dtype,
            tokenizer=tokenizer, out_dir=out_dir, best_tracker=best_tracker,
        )
    if ft_ep > 0:
        run_phase(
            "P2_E2E", model, train_samples, val_ds, ft_ep,
            lr_enc=args.lr_enc, lr_head=args.lr_head, freeze_encoder=False,
            args=args, loss_fn=loss_fn, device=device, dtype=dtype,
            tokenizer=tokenizer, out_dir=out_dir, best_tracker=best_tracker,
        )

    # Reload best saved checkpoint for clean fresh evaluation on both val400 & lsf200_test
    del model
    clear_cache(device)
    from lsf_pipeline import load_spanner_v2  # noqa: E402
    best_model, _, _ = load_spanner_v2(out_dir, device=device)
    best_model = best_model.to(dtype=dtype)

    val_eval = evaluate_split(best_model, val_ds, device=device, dtype=dtype, min_nono=0.0361, tau_def3=0.50)
    ood_eval = evaluate_split(best_model, ood_ds, device=device, dtype=dtype, min_nono=0.0361, tau_def3=0.50)

    report = {
        "experiment": "STAGE1_SPANNERV2_SMOKE" if args.smoke_test else "STAGE1_SPANNERV2_TRAIN240",
        "git_commit": git_short_commit(),
        "seed": args.seed,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "best_epoch": best_tracker["best_epoch"],
        "out_dir": str(out_dir),
        "config": {
            "encoder_path": resolved_enc,
            "train_dir": str(train_p),
            "extra_train_dir": str(extra_p) if extra_p else None,
            "val_dir": str(val_p),
            "ood_test_dir": str(ood_p),
            "word_level": args.word_level,
            "boundary_mode": args.boundary_mode,
            "boundary_lambda": args.boundary_lambda,
            "neg_sampling": args.neg_sampling,
            "long_span_width": args.long_span_width,
            "long_neg_keep_prob": args.long_neg_keep_prob,
            "smart_sp": args.smart_sp,
            "use_attn_pool": args.use_attn_pool,
            "loss_type": args.loss_type,
            "focal_gamma": args.focal_gamma,
            "bg_weight": args.bg_weight,
            "warmup_epochs": warm_ep,
            "finetune_epochs": ft_ep,
            "grad_accum": args.grad_accum,
            "lr_warmup": args.lr_warmup,
            "lr_enc": args.lr_enc,
            "lr_head": args.lr_head,
            "dtype": str(dtype),
            "total_params": total_params,
            "head_aux_params": head_params,
        },
        "audits": {"train": tr_ds.audit, "val400": val_ds.audit, "lsf200_test": ood_ds.audit},
        "splits": {"val400": val_eval, "lsf200_test": ood_eval},
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== Stage-1 V2 Final Eval ({best_tracker['best_epoch']}) | runtime={report['runtime_sec']:.1f}s ===", flush=True)
    for sn, sr in [("val400", val_eval), ("lsf200_test", ood_eval)]:
        for key in ("raw_nono_0361", "nms_nono_0361", "def3_tau050_nms"):
            e = sr[key]
            ic = e["iou_credit"]
            s5 = e["ner_5way"]["strict_exact"]
            n5 = e["ner_5way"]["neutral_mention"]
            print(
                f"  {sn:<11} {key:<16} | n={ic['total_pred']:4d} Ex={e['exact_gold']:3d} Ov={e['overlap_gold']:3d} "
                f"FP={ic['n_pure_fp']:4d} Net/Sp={ic['net_credit_per_pred']:+.3f} "
                f"S={s5['F1']:.2f} N={n5['F1']:.2f}",
                flush=True,
            )
    print(f"Saved report: {out_report}", flush=True)


if __name__ == "__main__":
    main()
