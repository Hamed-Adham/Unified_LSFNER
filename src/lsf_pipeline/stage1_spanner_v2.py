"""Stage 1 V2: Paper-backed ModernBertSpanNERV2 (word-level spans, joint start/end heads, attention pool, negative sampling)."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .stage1_spanner import ID2LABEL_10, resolve_device

LABEL2ID_10: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(ID2LABEL_10)}
VALID_V2_BOUNDARY_MODES: tuple[str, ...] = ("none", "start_only", "start_and_end")
VALID_NEG_SAMPLING_MODES: tuple[str, ...] = ("none", "length_downsample", "smartspanner_sp005")


def resolve_encoder_path(encoder_path: str) -> Tuple[str, bool]:
    """Resolve local folder or cached Hugging Face snapshot for offline loading."""
    local_p = Path(encoder_path)
    if local_p.exists():
        return str(local_p.resolve()), True
    cache_glob = os.path.expanduser(
        f"~/.cache/huggingface/hub/models--{encoder_path.replace('/', '--')}/snapshots/*"
    )
    snapshots = sorted(glob.glob(cache_glob))
    if snapshots:
        return snapshots[-1], True
    return encoder_path, False


def compute_clean_offsets(
    text: str,
    offset_mapping: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int, bool]]:
    """
    Trim leading/trailing whitespace from ModernBERT BPE offsets.
    Returns `(ts_clean, te_clean, is_special)` tuples.
    Special tokens have raw `ts == te -> (0, 0, True)`.
    """
    text_len = len(text)
    clean_offs: List[Tuple[int, int, bool]] = []
    for raw_ts, raw_te in offset_mapping:
        if raw_ts == raw_te:
            clean_offs.append((0, 0, True))
            continue
        ts = max(0, int(raw_ts))
        te = min(text_len, int(raw_te))
        while ts < te and text[ts].isspace():
            ts += 1
        while te > ts and text[te - 1].isspace():
            te -= 1
        clean_offs.append((ts, te, False))
    return clean_offs


def build_word_span_mask(
    text: str,
    clean_offsets: Sequence[Tuple[int, int, bool]],
    candidate_spans: Sequence[Tuple[int, int, int]],
    seq_len: int | None = None,
) -> torch.Tensor:
    """
    Build boolean mask `[num_spans]` keeping only valid whole-word, alphanumeric-containing spans.
    Preserves hyphenated terms (`breast-feeding`) and acronyms next to punctuation (`(BMI)`, `sleep,`).
    """
    n_tok = len(clean_offsets) if seq_len is None else min(seq_len, len(clean_offsets))
    text_len = len(text)

    tok_valid_start = [False] * n_tok
    tok_valid_end = [False] * n_tok
    tok_has_alnum = [0] * n_tok

    for i in range(n_tok):
        ts, te, is_spec = clean_offsets[i]
        if is_spec or te <= ts:
            continue
        if not (ts > 0 and text[ts - 1].isalnum()):
            tok_valid_start[i] = True
        if not (te < text_len and text[te].isalnum()):
            tok_valid_end[i] = True
        if any(ch.isalnum() for ch in text[ts:te]):
            tok_has_alnum[i] = 1

    # O(1) prefix sum for span alphanumeric content check
    prefix_alnum = [0] * (n_tok + 1)
    for i in range(n_tok):
        prefix_alnum[i + 1] = prefix_alnum[i] + tok_has_alnum[i]

    keep = [False] * len(candidate_spans)
    for idx, (st, et, _) in enumerate(candidate_spans):
        if st < n_tok and et < n_tok and tok_valid_start[st] and tok_valid_end[et]:
            if (prefix_alnum[et + 1] - prefix_alnum[st]) > 0:
                keep[idx] = True
    return torch.tensor(keep, dtype=torch.bool)


class MultiClassFocalLoss(nn.Module):
    """Multi-class Focal Loss computed in fp32 for stability under bf16/mps."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = float(gamma)
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return logits.sum() * 0.0
        log_p = F.log_softmax(logits.float(), dim=-1)
        p = torch.exp(log_p)
        log_pt = log_p.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        pt = p.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.weight is not None:
            w = self.weight.to(logits.device).gather(dim=-1, index=targets)
            loss = loss * w
        return loss.mean()


class ModernBertSpanNERV2(nn.Module):
    """
    Paper-backed Stage-1 SpanNER V2:
      - SpanBERT / SwaGNER optional vectorized internal attention pooling (`use_attn_pool`)
      - SmartSpanNER / SwaGNER optional token-level `start_head` & `end_head` (`boundary_mode`)
      - Padding-safe & whole-word span masking (`valid_lens`, `word_span_mask`)
      - SwaGNER `length_downsample` or SmartSpanNER `smartspanner_sp005` negative selection
    """

    def __init__(
        self,
        encoder_path: str | None = None,
        encoder_config: Any | None = None,
        num_classes: int = 10,
        max_span_width: int = 8,
        len_emb_dim: int = 64,
        use_attn_pool: bool = True,
        boundary_mode: str = "start_and_end",
        dropout: float = 0.2,
        dtype: torch.dtype = torch.float32,
        local_files_only: bool = True,
    ):
        super().__init__()
        if boundary_mode not in VALID_V2_BOUNDARY_MODES:
            raise ValueError(f"Unsupported boundary_mode={boundary_mode!r}; expected {VALID_V2_BOUNDARY_MODES}")

        if encoder_path is not None:
            enc_cfg = AutoConfig.from_pretrained(encoder_path, local_files_only=local_files_only)
            enc_cfg.reference_compile = False
            self.encoder = AutoModel.from_pretrained(
                encoder_path,
                config=enc_cfg,
                local_files_only=local_files_only,
                dtype=dtype,
            )
        elif encoder_config is not None:
            encoder_config.reference_compile = False
            self.encoder = AutoModel.from_config(encoder_config)
        else:
            raise ValueError("Provide either encoder_path or encoder_config")

        self.hidden_dim = int(self.encoder.config.hidden_size)
        self.num_classes = int(num_classes)
        self.max_span_width = int(max_span_width)
        self.len_emb_dim = int(len_emb_dim)
        self.use_attn_pool = bool(use_attn_pool)
        self.boundary_mode = boundary_mode
        self.dropout = float(dropout)

        self.span_len_embedding = nn.Embedding(self.max_span_width + 1, self.len_emb_dim)
        self.attn_pool_scorer: nn.Linear | None = nn.Linear(self.hidden_dim, 1) if self.use_attn_pool else None

        span_dim = self.hidden_dim * 3 + self.len_emb_dim
        self.classifier = nn.Sequential(
            nn.Linear(span_dim, 512),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(512, self.num_classes),
        )

        self.start_head: nn.Linear | None = (
            nn.Linear(self.hidden_dim, 1) if self.boundary_mode in ("start_only", "start_and_end") else None
        )
        self.end_head: nn.Linear | None = (
            nn.Linear(self.hidden_dim, 1) if self.boundary_mode == "start_and_end" else None
        )
        self._span_cache: Dict[Tuple[int, str], Tuple[Any, ...]] = {}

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

    def _pool_internal_spans(
        self,
        seq_out: torch.Tensor,
        starts_t: torch.Tensor,
        ends_t: torch.Tensor,
        lengths_t: torch.Tensor,
    ) -> torch.Tensor:
        """Return `[B, num_spans, H]` using vectorized unfold attention pool or prefix-sum mean pool."""
        seq_len = seq_out.shape[1]
        if self.use_attn_pool and self.attn_pool_scorer is not None:
            attn_logits = self.attn_pool_scorer(seq_out).squeeze(-1)  # [B, L]
            chunks = []
            max_w = min(self.max_span_width, seq_len)
            for w in range(1, max_w + 1):
                if w == 1:
                    chunks.append(seq_out)
                else:
                    # [B, L - w + 1, w]
                    win_logits = attn_logits.unfold(1, w, 1)
                    weights = F.softmax(win_logits.float(), dim=-1).to(seq_out.dtype)
                    # [B, L - w + 1, H, w]
                    win_h = seq_out.unfold(1, w, 1)
                    pooled = torch.einsum("bsw,bshw->bsh", weights, win_h)
                    chunks.append(pooled)
            return torch.cat(chunks, dim=1)

        prefix_sum = torch.cumsum(seq_out, dim=1)
        prefix_padded = F.pad(prefix_sum, (0, 0, 1, 0))
        span_sums = prefix_padded[:, ends_t + 1, :] - prefix_padded[:, starts_t, :]
        return span_sums / lengths_t.view(1, -1, 1).to(seq_out.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        valid_lens: torch.Tensor | None = None,
        word_span_mask: torch.Tensor | None = None,
        target_spans_list: Sequence[Sequence[Dict[str, Any]]] | None = None,
        gold_start_mask: torch.Tensor | None = None,
        gold_end_mask: torch.Tensor | None = None,
        tok_valid_mask: torch.Tensor | None = None,
        loss_fn: nn.Module | None = None,
        neg_sampling: str = "length_downsample",
        long_span_width: int = 5,
        long_neg_keep_prob: float = 0.25,
        smart_sp: float = 0.05,
        boundary_lambda: float = 0.2,
    ) -> Dict[str, Any]:
        if neg_sampling not in VALID_NEG_SAMPLING_MODES:
            raise ValueError(f"Unsupported neg_sampling={neg_sampling!r}; expected {VALID_NEG_SAMPLING_MODES}")

        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        seq_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cand_spans, starts_t, ends_t, lengths_t = self.get_candidate_span_tensors(seq_len, device)
        num_spans = len(cand_spans)

        start_logits = self.start_head(seq_out).squeeze(-1) if self.start_head is not None else None
        end_logits = self.end_head(seq_out).squeeze(-1) if self.end_head is not None else None

        h_start = seq_out[:, starts_t, :]
        h_end = seq_out[:, ends_t, :]
        h_pool = self._pool_internal_spans(seq_out, starts_t, ends_t, lengths_t)
        len_emb = self.span_len_embedding(lengths_t).to(seq_out.dtype).unsqueeze(0).expand(batch_size, -1, -1)
        span_reps = torch.cat([h_start, h_end, h_pool, len_emb], dim=-1)
        logits = self.classifier(span_reps)

        out: Dict[str, Any] = {
            "loss": None,
            "span_loss": None,
            "boundary_loss": None,
            "logits": logits,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "candidate_spans": cand_spans,
            "n_pos": 0,
            "n_neg_kept": 0,
        }
        if target_spans_list is None:
            return out

        targets = torch.zeros((batch_size, num_spans), dtype=torch.long, device=device)
        span_index = {(s[0], s[1]): idx for idx, s in enumerate(cand_spans)}
        for b in range(batch_size):
            for t in target_spans_list[b]:
                s_idx = span_index.get((int(t["start"]), int(t["end"])))
                if s_idx is not None:
                    targets[b, s_idx] = int(t["label_id"])

        pos_mask = targets > 0
        if valid_lens is not None:
            valid_mask = ends_t.unsqueeze(0) < valid_lens.to(device).unsqueeze(1)
        else:
            valid_mask = torch.ones((batch_size, num_spans), dtype=torch.bool, device=device)

        if word_span_mask is not None:
            valid_mask = valid_mask & (word_span_mask.to(device) | pos_mask)

        neg_candidates = valid_mask & (~pos_mask)
        if neg_sampling == "none":
            neg_keep = neg_candidates
        elif neg_sampling == "length_downsample":
            short_mask = (lengths_t < int(long_span_width)).unsqueeze(0).expand(batch_size, -1)
            long_rand = torch.rand((batch_size, num_spans), device=device) < float(long_neg_keep_prob)
            neg_keep = neg_candidates & (short_mask | long_rand)
        else:  # smartspanner_sp005
            with torch.no_grad():
                is_hard_start = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
                if gold_start_mask is not None:
                    is_hard_start |= gold_start_mask.to(device) > 0.5
                if start_logits is not None:
                    is_hard_start |= torch.sigmoid(start_logits.float()) >= 0.20
                span_hard = is_hard_start[:, starts_t]
            rand_sp = torch.rand((batch_size, num_spans), device=device) < float(smart_sp)
            neg_keep = neg_candidates & (span_hard | rand_sp)

        keep_mask = pos_mask | neg_keep
        flat_logits = logits[keep_mask]
        flat_targets = targets[keep_mask]
        span_loss = (
            loss_fn(flat_logits, flat_targets)
            if loss_fn is not None
            else F.cross_entropy(flat_logits.float(), flat_targets)
        )

        boundary_loss = span_loss.new_tensor(0.0)
        if self.boundary_mode != "none" and (gold_start_mask is not None or gold_end_mask is not None):
            t_mask = (
                tok_valid_mask.to(device).bool()
                if tok_valid_mask is not None
                else (attention_mask.to(device).bool() if attention_mask is not None else torch.ones((batch_size, seq_len), dtype=torch.bool, device=device))
            )
            if start_logits is not None and gold_start_mask is not None:
                st_y = gold_start_mask.to(device=device, dtype=torch.float32)
                boundary_loss = boundary_loss + F.binary_cross_entropy_with_logits(
                    start_logits.float()[t_mask], st_y[t_mask]
                )
            if end_logits is not None and gold_end_mask is not None:
                en_y = gold_end_mask.to(device=device, dtype=torch.float32)
                boundary_loss = boundary_loss + F.binary_cross_entropy_with_logits(
                    end_logits.float()[t_mask], en_y[t_mask]
                )

        total_loss = span_loss + float(boundary_lambda) * boundary_loss
        out["loss"] = total_loss
        out["span_loss"] = span_loss.detach()
        out["boundary_loss"] = boundary_loss.detach()
        out["n_pos"] = int(pos_mask.sum().item())
        out["n_neg_kept"] = int(neg_keep.sum().item())
        return out


def decode_spanner_v2_candidates(
    logits: torch.Tensor,
    candidate_spans: Sequence[Tuple[int, int, int]],
    clean_offsets: Sequence[Tuple[int, int, bool]],
    text: str,
    word_span_mask: torch.Tensor | None = None,
    min_nono: float = 0.0361,
    start_probs: Sequence[float] | None = None,
    start_gate_thr: float | None = None,
) -> List[Dict[str, Any]]:
    """Decode non-NMS LSF candidate pool matching the canonical `stage1_filters.py` schema."""
    probs = F.softmax(logits.float(), dim=-1).cpu()
    p_o = probs[:, 0]
    nono_p = 1.0 - p_o
    lsf_probs = probs[:, 1:]
    max_lsf_p, rel_idx = lsf_probs.max(dim=-1)
    argmax_ids = probs.argmax(dim=-1)

    mask_list = word_span_mask.cpu().tolist() if word_span_mask is not None else None
    keep_idxs = (nono_p >= float(min_nono)).nonzero(as_tuple=True)[0].tolist()
    n_tok = len(clean_offsets)

    out: List[Dict[str, Any]] = []
    for s_idx in keep_idxs:
        if mask_list is not None and not mask_list[s_idx]:
            continue
        st, et, _ = candidate_spans[s_idx]
        if st >= n_tok or et >= n_tok:
            continue
        if clean_offsets[st][2] or clean_offsets[et][2]:
            continue
        if start_probs is not None and start_gate_thr is not None:
            if float(start_probs[st]) < float(start_gate_thr):
                continue
        sc, ec = clean_offsets[st][0], clean_offsets[et][1]
        while sc < ec and text[sc].isspace():
            sc += 1
        while ec > sc and text[ec - 1].isspace():
            ec -= 1
        if ec <= sc:
            continue
        lbl_id = int(rel_idx[s_idx].item()) + 1
        p_top = float(max_lsf_p[s_idx].item())
        p_bg = float(p_o[s_idx].item())
        out.append(
            {
                "start": sc,
                "end": ec,
                "token_start": st,
                "token_end": et,
                "text": text[sc:ec],
                "predicted_label": ID2LABEL_10[lbl_id],
                "prob": p_top,
                "lsf_total_prob": float(nono_p[s_idx].item()),
                "lsf_margin": p_top - p_bg,
                "is_argmax_lsf": int(int(argmax_ids[s_idx].item()) > 0),
            }
        )
    return out


def save_spanner_v2(
    model: ModernBertSpanNERV2,
    tokenizer: Any,
    out_dir: str | Path,
    metadata: Dict[str, Any] | None = None,
) -> Path:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    enc_dir = out_p / "encoder_hf"
    enc_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(enc_dir)
    tokenizer.save_pretrained(out_p)
    tokenizer.save_pretrained(enc_dir)

    cfg = {
        "architecture": "ModernBertSpanNERV2",
        "num_classes": model.num_classes,
        "max_span_width": model.max_span_width,
        "len_emb_dim": model.len_emb_dim,
        "use_attn_pool": model.use_attn_pool,
        "boundary_mode": model.boundary_mode,
        "dropout": model.dropout,
        "labels": ID2LABEL_10,
        "metadata": metadata or {},
    }
    (out_p / "spanner_v2_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": cfg, "model_state_dict": state_cpu}, out_p / "best_spanner_v2.pt")
    return out_p


def load_spanner_v2(
    model_dir: str | Path,
    device: str | None = None,
) -> Tuple[ModernBertSpanNERV2, Any, Dict[str, Any]]:
    dev = resolve_device(device)
    mdir = Path(model_dir)
    cfg = json.loads((mdir / "spanner_v2_config.json").read_text(encoding="utf-8"))
    enc_cfg = AutoConfig.from_pretrained(str(mdir / "encoder_hf"), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(mdir))
    model = ModernBertSpanNERV2(
        encoder_path=None,
        encoder_config=enc_cfg,
        num_classes=int(cfg["num_classes"]),
        max_span_width=int(cfg["max_span_width"]),
        len_emb_dim=int(cfg["len_emb_dim"]),
        use_attn_pool=bool(cfg["use_attn_pool"]),
        boundary_mode=str(cfg["boundary_mode"]),
        dropout=float(cfg.get("dropout", 0.2)),
    )
    ckpt = torch.load(mdir / "best_spanner_v2.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev).eval()
    return model, tokenizer, cfg
