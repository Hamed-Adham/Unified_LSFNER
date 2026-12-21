"""Stage 1: BioClinical-ModernBERT-large SpanNER loader and candidate extractor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

ID2LABEL_10: list[str] = [
    "O",
    "Personal_care_products_and_cosmetic_procedures",
    "Substance_use",
    "Environmental_exposures",
    "Mental_health_practices",
    "Non_physical_leisure_time_activities",
    "Nutrition",
    "Physical_activities",
    "Sleep",
    "Socioeconomic_factors",
]


def resolve_device(device: str | None = None) -> str:
    """Resolve best available torch device (cuda -> mps -> cpu)."""
    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ModernBertSpanNER(nn.Module):
    """SpanNER head on top of BioClinical-ModernBERT-large with O(1) prefix-sum mean pooling."""

    def __init__(
        self,
        config_or_dir: str,
        num_classes: int = 10,
        max_span_width: int = 8,
        len_emb_dim: int = 64,
        use_span_pooling: bool = True,
    ):
        super().__init__()
        enc_cfg = AutoConfig.from_pretrained(config_or_dir)
        enc_cfg.reference_compile = False
        self.encoder = AutoModel.from_config(enc_cfg)
        self.hidden_dim = self.encoder.config.hidden_size
        self.max_span_width = max_span_width
        self.num_classes = num_classes
        self.use_span_pooling = use_span_pooling

        self.span_len_embedding = nn.Embedding(max_span_width + 1, len_emb_dim)
        span_dim = self.hidden_dim * (3 if use_span_pooling else 2) + len_emb_dim
        self.classifier = nn.Sequential(
            nn.Linear(span_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )
        self._span_cache: dict[tuple[int, str], tuple[Any, ...]] = {}

    def get_candidate_span_tensors(self, seq_len: int, device: torch.device):
        key = (seq_len, str(device))
        if key not in self._span_cache:
            spans = [
                (start, start + length - 1, length)
                for length in range(1, min(self.max_span_width + 1, seq_len + 1))
                for start in range(0, seq_len - length + 1)
            ]
            starts = torch.tensor([s[0] for s in spans], dtype=torch.long, device=device)
            ends = torch.tensor([s[1] for s in spans], dtype=torch.long, device=device)
            lengths = torch.tensor([s[2] for s in spans], dtype=torch.long, device=device)
            self._span_cache[key] = (spans, starts, ends, lengths)
        return self._span_cache[key]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        seq_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cand_spans, starts_t, ends_t, lengths_t = self.get_candidate_span_tensors(seq_len, device)

        h_start = seq_out[:, starts_t, :]
        h_end = seq_out[:, ends_t, :]
        len_emb = self.span_len_embedding(lengths_t).to(seq_out.dtype).unsqueeze(0).expand(batch_size, -1, -1)
        if self.use_span_pooling:
            prefix_sum = torch.cumsum(seq_out, dim=1)
            prefix_padded = F.pad(prefix_sum, (0, 0, 1, 0))
            span_sums = prefix_padded[:, ends_t + 1, :] - prefix_padded[:, starts_t, :]
            h_mean = span_sums / lengths_t.view(1, -1, 1).to(seq_out.dtype)
            span_reps = torch.cat([h_start, h_end, h_mean, len_emb], dim=-1)
        else:
            span_reps = torch.cat([h_start, h_end, len_emb], dim=-1)

        return {"logits": self.classifier(span_reps), "candidate_spans": cand_spans}


def load_spanner(
    repo_or_dir: str = "HamedAdham/bioclinical-modernbert-large-lsf400-spanner",
    device: str | None = None,
) -> tuple[ModernBertSpanNER, Any, dict[str, Any]]:
    """Load tokenizer + ModernBertSpanNER from a local folder or Hugging Face repo ID."""
    dev = resolve_device(device)
    local_dir = Path(repo_or_dir)
    if local_dir.is_dir():
        cfg_path = local_dir / "spanner_config.json"
        ckpt_path = local_dir / "best_spanner.pt"
        model_dir = str(local_dir)
    else:
        from huggingface_hub import hf_hub_download, snapshot_download

        snap = snapshot_download(repo_id=repo_or_dir)
        model_dir = snap
        cfg_path = Path(snap) / "spanner_config.json"
        ckpt_path = Path(hf_hub_download(repo_id=repo_or_dir, filename="best_spanner.pt"))

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = ModernBertSpanNER(
        model_dir,
        num_classes=cfg.get("num_classes", 10),
        max_span_width=cfg.get("max_span_width", 8),
        use_span_pooling=cfg.get("use_span_pooling", True),
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev).eval()
    return model, tokenizer, cfg


@torch.no_grad()
def extract_candidates_from_text(
    spanner_model: ModernBertSpanNER,
    tokenizer: Any,
    text: str,
    max_length: int = 2048,
    min_score: float = 0.05,
    score_type: str = "lsf_max",
    mc_passes: int = 5,
    context_window: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Run ModernBertSpanNER without NMS, returning LSF candidates with embeddings & MC5 stats.

    Args:
        min_score: Minimum threshold on `score_type`.
        score_type: 'lsf_max' (max_{c != O} P(c)), 'nono' (1 - P(O)), or 'margin' (max_LSF - P(O)).
    """
    if score_type not in ("lsf_max", "nono", "margin"):
        raise ValueError(f"Unsupported score_type={score_type!r}; expected 'lsf_max', 'nono', or 'margin'")

    torch.manual_seed(seed)
    device = next(spanner_model.parameters()).device
    enc = tokenizer(
        text,
        return_offsets_mapping=True,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}

    input_ids = enc["input_ids"]
    attention_mask = enc.get("attention_mask")
    batch_size, seq_len = input_ids.shape

    seq_out = spanner_model.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    cand_spans, starts_t, ends_t, lengths_t = spanner_model.get_candidate_span_tensors(seq_len, device)

    h_start = seq_out[:, starts_t, :]
    h_end = seq_out[:, ends_t, :]
    len_emb = spanner_model.span_len_embedding(lengths_t).to(seq_out.dtype).unsqueeze(0).expand(batch_size, -1, -1)
    if spanner_model.use_span_pooling:
        prefix_sum = torch.cumsum(seq_out, dim=1)
        prefix_padded = F.pad(prefix_sum, (0, 0, 1, 0))
        span_sums = prefix_padded[:, ends_t + 1, :] - prefix_padded[:, starts_t, :]
        h_mean = span_sums / lengths_t.view(1, -1, 1).to(seq_out.dtype)
        span_reps = torch.cat([h_start, h_end, h_mean, len_emb], dim=-1)
    else:
        span_reps = torch.cat([h_start, h_end, len_emb], dim=-1)

    span_hidden_512 = spanner_model.classifier[1](spanner_model.classifier[0](span_reps))
    logits = spanner_model.classifier[3](spanner_model.classifier[2](span_hidden_512))

    # Last-layer MC-Dropout uncertainty estimation
    dropout_layer = spanner_model.classifier[2]
    out_linear = spanner_model.classifier[3]
    was_training = dropout_layer.training
    dropout_layer.train()
    mc_probs_list = []
    try:
        for _ in range(mc_passes):
            mc_logits = out_linear(dropout_layer(span_hidden_512))
            mc_probs_list.append(F.softmax(mc_logits[0].float(), dim=-1).cpu())
    finally:
        dropout_layer.train(was_training)

    mc_stack = torch.stack(mc_probs_list, dim=0)
    mc_mean_probs = mc_stack.mean(dim=0)
    mc_std_probs = mc_stack.std(dim=0, unbiased=False)
    mc_pred_ent = -(mc_mean_probs * torch.clamp(mc_mean_probs, min=1e-12).log()).sum(dim=-1)
    mc_exp_ent = -(mc_stack * torch.clamp(mc_stack, min=1e-12).log()).sum(dim=-1).mean(dim=0)
    mc_epist = torch.clamp(mc_pred_ent - mc_exp_ent, min=0.0)
    mc_votes = torch.argmax(mc_stack[:, :, 1:], dim=-1) + 1
    mc_nono = 1.0 - mc_stack[:, :, 0]
    mc_nono_pass_count = (mc_nono > 0.50).sum(dim=0)
    mc_nono_max = mc_nono.max(dim=0).values

    logits_0 = logits[0].float().cpu()
    probs_0 = F.softmax(logits_0, dim=-1)
    argmax_all = torch.argmax(logits_0, dim=-1).tolist()
    lsf_max_probs, lsf_argmax_rel = torch.max(probs_0[:, 1:], dim=-1)
    lsf_max_list = lsf_max_probs.tolist()
    lsf_argmax_list = (lsf_argmax_rel + 1).tolist()
    nono_list = (1.0 - probs_0[:, 0]).tolist()

    seq_out_cpu = seq_out[0].float().cpu()
    span_hidden_cpu = span_hidden_512[0].float().cpu()
    zero_ctx = torch.zeros(seq_out_cpu.shape[-1], dtype=torch.float32)
    doc_len = max(1, len(text))

    best_by_span: dict[tuple[int, int], dict[str, Any]] = {}
    for s_idx in range(len(cand_spans)):
        prob = float(lsf_max_list[s_idx])
        nono = float(nono_list[s_idx])
        lsf_margin = prob - float(probs_0[s_idx, 0].item())
        if score_type == "lsf_max":
            gate_val = prob
        elif score_type == "nono":
            gate_val = nono
        else:
            gate_val = lsf_margin
        if gate_val < min_score:
            continue

        lbl_id = lsf_argmax_list[s_idx]
        st, et, tok_len = cand_spans[s_idx]
        if st >= len(offsets) or et >= len(offsets):
            continue
        sc, ec = offsets[st][0], offsets[et][1]
        if sc == 0 and ec == 0:
            continue
        while sc < ec and text[sc].isspace():
            sc += 1
        while ec > sc and text[ec - 1].isspace():
            ec -= 1
        if sc >= ec:
            continue

        key = (sc, ec)
        if key in best_by_span and best_by_span[key]["prob"] >= prob:
            continue

        left_start, left_end = max(1, st - context_window), st
        left_ctx = seq_out_cpu[left_start:left_end].mean(dim=0) if left_end > left_start else zero_ctx.clone()
        right_start, right_end = et + 1, min(seq_len - 1, et + 1 + context_window)
        right_ctx = seq_out_cpu[right_start:right_end].mean(dim=0) if right_end > right_start else zero_ctx.clone()

        prob_vec = probs_0[s_idx]
        top2 = torch.topk(prob_vec, k=2).values
        prob_o = float(prob_vec[0].item())
        mc5_m = float(mc_mean_probs[s_idx, lbl_id].item())
        mc5_s = float(mc_std_probs[s_idx, lbl_id].item())

        best_by_span[key] = {
            "start": sc,
            "end": ec,
            "start_char": sc,
            "end_char": ec,
            "token_start": st,
            "token_end": et,
            "token_len": tok_len,
            "char_len": ec - sc,
            "rel_start": sc / doc_len,
            "rel_end": ec / doc_len,
            "span_text": text[sc:ec],
            "predicted_label_id": int(lbl_id),
            "predicted_label": ID2LABEL_10[lbl_id],
            "prob": round(prob, 6),
            "prob_O": round(prob_o, 6),
            "lsf_total_prob": round(nono, 6),
            "lsf_margin": round(prob - prob_o, 6),
            "is_argmax_lsf": int(argmax_all[s_idx] > 0),
            "prob_margin": round(float((top2[0] - top2[1]).item()), 6),
            "entropy": round(float(-(prob_vec * torch.clamp(prob_vec, min=1e-12).log()).sum().item()), 6),
            "mc5_mean_prob": round(mc5_m, 6),
            "mc5_std_prob": round(mc5_s, 6),
            "mc5_confidence": round(mc5_m * (1.0 - mc5_s), 6),
            "mc5_predictive_entropy": round(float(mc_pred_ent[s_idx].item()), 6),
            "mc5_epistemic_uncertainty": round(float(mc_epist[s_idx].item()), 6),
            "mc5_vote_agreement": round(float((mc_votes[:, s_idx] == lbl_id).float().mean().item()), 6),
            "mc5_nono_pass_count": int(mc_nono_pass_count[s_idx].item()),
            "mc5_nono_max": round(float(mc_nono_max[s_idx].item()), 6),
            "class_probs": [round(float(x), 6) for x in prob_vec.tolist()],
            "span_embedding": span_hidden_cpu[s_idx].to(torch.float16),
            "left_context_embedding": left_ctx.to(torch.float16),
            "right_context_embedding": right_ctx.to(torch.float16),
        }

    cands = list(best_by_span.values())
    cands.sort(key=lambda x: (x["start"], x["end"]))
    return cands
