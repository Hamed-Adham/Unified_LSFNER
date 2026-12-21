"""Stage 1.5 LoRA Entityness (`A3_LoRA_SpanOnly`): Top-4-layer LoRA + [h_start, h_end, h_mean] binary head."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.modernbert.modeling_modernbert import (
    create_bidirectional_mask,
    create_bidirectional_sliding_window_mask,
)


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper around a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.1):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale


VALID_HEAD_ARCHS = ("linear_1", "spanner_512", "baseline_256_128", "gradual_768_256")
VALID_BOUNDARY_MODES = ("none", "start_only", "start_and_end")


def asymmetric_margin_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    margin: float = 0.0,
    lambda_pos: float = 0.0,
    lambda_neg: float = 0.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    AGPNer-inspired A2SL hard-negative margin asymmetric BCE loss with batch-dynamic focusing.
    Falls back exactly to `F.binary_cross_entropy_with_logits` when margin == lambda_pos == lambda_neg == 0.
    """
    if logits.numel() == 0:
        return logits.sum() * 0.0
    targets = targets.to(device=logits.device, dtype=logits.dtype)
    if margin == 0.0 and lambda_pos == 0.0 and lambda_neg == 0.0:
        return F.binary_cross_entropy_with_logits(logits, targets)

    p = torch.sigmoid(logits).clamp(eps, 1.0 - eps)
    n_tot = float(max(1, targets.numel()))
    n_pos = float(targets.sum().item())
    n_neg = n_tot - n_pos
    tau_pos = float(lambda_pos) * (n_pos / n_tot) if n_pos > 0.0 else 0.0
    tau_neg = float(lambda_neg) * (n_neg / n_tot) if n_neg > 0.0 else 0.0

    pos_weight = (1.0 - p).clamp_min(eps).pow(tau_pos) if tau_pos > 0.0 else 1.0
    loss_pos = -pos_weight * torch.log(p)

    # Exact zero loss AND zero gradient on trivial negatives where p <= margin
    active_neg = (p > float(margin)).to(logits.dtype)
    p_m = (p - float(margin)).clamp(min=eps, max=1.0 - eps)
    neg_weight = p_m.pow(tau_neg) if tau_neg > 0.0 else 1.0
    loss_neg = -active_neg * neg_weight * torch.log((1.0 - p_m).clamp_min(eps))

    return (targets * loss_pos + (1.0 - targets) * loss_neg).mean()


def build_entityness_head(in_dim: int, head_arch: str = "baseline_256_128") -> nn.Module:
    """Build configurable projection head from [h_start, h_end, h_mean] (3 * hidden_dim) -> 1 logit."""
    if head_arch == "linear_1":
        return nn.Linear(in_dim, 1)
    if head_arch == "spanner_512":
        return nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(512, 1),
        )
    if head_arch == "baseline_256_128":
        return nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )
    if head_arch == "gradual_768_256":
        return nn.Sequential(
            nn.Linear(in_dim, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(768, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 1),
        )
    raise ValueError(f"Unsupported head_arch={head_arch!r}; expected one of {VALID_HEAD_ARCHS}")


class LoRAEntitynessSpanOnly(nn.Module):
    """
    LoRA Entityness adapter (`A3_LoRA_SpanOnly` baseline + Spec 011 V2 extensions):
      - Frozen ModernBERT layers 0..(N - n_top_layers - 1)
      - LoRA (r=8, alpha=16) on attn.Wqkv & attn.Wo of top `n_top_layers` layers
      - Default V1 flags reproduce `best_lora_entityness_spanonly.pt` identically
      - Optional V2 extensions:
          * `boundary_mode` ("none" | "start_only" | "start_and_end") with `boundary_lambda`
          * `use_ext_boundaries`: append immediate external tokens [h_{s-1}, h_{e+1}] (5 * hidden_dim)
          * `use_attn_pool`: 1-layer learned internal token attention pooling (1,025 params)
    """

    def __init__(
        self,
        encoder: nn.Module,
        n_top_layers: int = 4,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.1,
        hidden_dim: int = 1024,
        head_arch: str = "baseline_256_128",
        boundary_mode: str = "none",
        boundary_lambda: float = 0.2,
        use_ext_boundaries: bool = False,
        use_attn_pool: bool = False,
    ):
        super().__init__()
        if boundary_mode not in VALID_BOUNDARY_MODES:
            raise ValueError(f"Unsupported boundary_mode={boundary_mode!r}; expected one of {VALID_BOUNDARY_MODES}")
        self.config = encoder.config
        self.n_top_layers = n_top_layers
        self.r = r
        self.alpha = alpha
        self.hidden_dim = hidden_dim
        self.head_arch = head_arch
        self.boundary_mode = boundary_mode
        self.boundary_lambda = float(boundary_lambda)
        self.use_ext_boundaries = bool(use_ext_boundaries)
        self.use_attn_pool = bool(use_attn_pool)
        self.start_layer = len(encoder.layers) - n_top_layers

        self.top_layers = nn.ModuleList(
            [copy.deepcopy(encoder.layers[i]) for i in range(self.start_layer, len(encoder.layers))]
        )
        self.final_norm = copy.deepcopy(encoder.final_norm)
        self.rotary_emb = copy.deepcopy(encoder.rotary_emb)
        for mod in (self.top_layers, self.final_norm, self.rotary_emb):
            for p in mod.parameters():
                p.requires_grad = False

        for layer in self.top_layers:
            layer.attn.Wqkv = LoRALinear(layer.attn.Wqkv, r=r, alpha=alpha, dropout=dropout)
            layer.attn.Wo = LoRALinear(layer.attn.Wo, r=r, alpha=alpha, dropout=dropout)

        in_dim = hidden_dim * (5 if self.use_ext_boundaries else 3)
        self.head = build_entityness_head(in_dim, head_arch=head_arch)

        self.start_head: nn.Linear | None = None
        self.end_head: nn.Linear | None = None
        if self.boundary_mode in ("start_only", "start_and_end"):
            self.start_head = nn.Linear(hidden_dim, 1)
        if self.boundary_mode == "start_and_end":
            self.end_head = nn.Linear(hidden_dim, 1)

        self.attn_pool_scorer: nn.Linear | None = None
        if self.use_attn_pool:
            self.attn_pool_scorer = nn.Linear(hidden_dim, 1)

    def forward_top_layers(self, h_in: torch.Tensor, attn_1d: torch.Tensor) -> torch.Tensor:
        seq_len = h_in.shape[1]
        pos_ids = torch.arange(seq_len, device=h_in.device).unsqueeze(0)
        mask_kwargs = {"config": self.config, "inputs_embeds": h_in, "attention_mask": attn_1d}
        mask_map = {
            "full_attention": create_bidirectional_mask(**mask_kwargs),
            "sliding_attention": create_bidirectional_sliding_window_mask(**mask_kwargs),
        }
        pos_embs = {lt: self.rotary_emb(h_in, pos_ids, lt) for lt in set(self.config.layer_types)}
        h = h_in
        for layer in self.top_layers:
            h = layer(h, attention_mask=mask_map[layer.attention_type], position_embeddings=pos_embs[layer.attention_type])
        return self.final_norm(h)[0]

    def extract_span_features(self, seq_h: torch.Tensor, token_spans: Sequence[Tuple[int, int]]) -> torch.Tensor:
        """Build `[num_spans, 3*H or 5*H]` span representations cleanly with edge clamping."""
        seq_len = seq_h.shape[0]
        if not token_spans:
            in_dim = self.hidden_dim * (5 if self.use_ext_boundaries else 3)
            return seq_h.new_empty((0, in_dim))

        starts = [max(0, min(seq_len - 1, int(st))) for st, _ in token_spans]
        ends = [max(st, min(seq_len - 1, int(et))) for st, (_, et) in zip(starts, token_spans)]
        starts_t = torch.tensor(starts, dtype=torch.long, device=seq_h.device)
        ends_t = torch.tensor(ends, dtype=torch.long, device=seq_h.device)

        h_start = seq_h.index_select(0, starts_t)
        h_end = seq_h.index_select(0, ends_t)

        if self.use_attn_pool and self.attn_pool_scorer is not None:
            tok_scores = self.attn_pool_scorer(seq_h).squeeze(-1)  # [L]
            pooled = []
            for st, et in zip(starts, ends):
                if st == et:
                    pooled.append(seq_h[st])
                else:
                    w = F.softmax(tok_scores[st : et + 1], dim=0)
                    pooled.append((w.unsqueeze(-1) * seq_h[st : et + 1]).sum(dim=0))
            h_pool = torch.stack(pooled, dim=0)
        else:
            prefix = F.pad(torch.cumsum(seq_h, dim=0), (0, 0, 1, 0))
            lengths = (ends_t - starts_t + 1).to(seq_h.dtype).unsqueeze(-1)
            h_pool = (prefix.index_select(0, ends_t + 1) - prefix.index_select(0, starts_t)) / lengths

        parts = [h_start, h_end, h_pool]
        if self.use_ext_boundaries:
            left_idx = (starts_t - 1).clamp_min(0)
            right_idx = (ends_t + 1).clamp_max(seq_len - 1)
            parts.append(seq_h.index_select(0, left_idx))
            parts.append(seq_h.index_select(0, right_idx))
        return torch.cat(parts, dim=-1)

    def score_token_spans(self, seq_h: torch.Tensor, token_spans: Sequence[Tuple[int, int]]) -> torch.Tensor:
        feats = self.extract_span_features(seq_h, token_spans)
        if feats.shape[0] == 0:
            return seq_h.new_empty((0,))
        return self.head(feats).squeeze(-1)

    def score_token_boundaries(
        self, seq_h: torch.Tensor
    ) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return `(start_logits, end_logits)` of shape `[seq_len]`, or `None` when disabled."""
        st_logits = self.start_head(seq_h).squeeze(-1) if self.start_head is not None else None
        en_logits = self.end_head(seq_h).squeeze(-1) if self.end_head is not None else None
        return st_logits, en_logits

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return ONLY trainable LoRA + head weights (~4 MB instead of full encoder)."""
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, weights: Dict[str, torch.Tensor]) -> None:
        own = dict(self.named_parameters())
        missing = [k for k in own if own[k].requires_grad and k not in weights]
        if missing:
            raise ValueError(f"Missing trainable keys in LoRA checkpoint: {missing[:5]}")
        with torch.no_grad():
            for k, v in weights.items():
                own[k].copy_(v.to(own[k].device, dtype=own[k].dtype))


def dpo_iou_pairwise_loss(
    s_lora: torch.Tensor,
    s_ref: torch.Tensor,
    ious: Sequence[float] | torch.Tensor,
    beta: float = 1.0,
    min_iou_gap: float = 0.05,
) -> torch.Tensor:
    """
    IoU-weighted DPO-style reference-anchored pairwise ranking loss:
      L = -(IoU_w - IoU_l) * log sigmoid(beta * [(s_lora(w) - s_ref(w)) - (s_lora(l) - s_ref(l))])
    where s_lora(x) = s_ref(x) + delta_lora(x) is initialized at s_ref (frozen Stage-1 lsf_margin).
    Larger beta imposes a stronger KL-style anchor toward s_ref (smaller delta needed to saturate).
    """
    n = s_lora.shape[0]
    if n < 2:
        return s_lora.sum() * 0.0
    iou_t = ious if isinstance(ious, torch.Tensor) else torch.tensor(ious, dtype=s_lora.dtype, device=s_lora.device)
    diff = iou_t.unsqueeze(1) - iou_t.unsqueeze(0)  # [n, n]: iou[i] - iou[j]
    mask = diff > min_iou_gap
    if not bool(mask.any()):
        return s_lora.sum() * 0.0

    log_ratio = s_lora - s_ref  # [n]
    margin = beta * (log_ratio.unsqueeze(1) - log_ratio.unsqueeze(0))  # [n, n]
    weights = diff[mask]
    losses = -weights * F.logsigmoid(margin[mask])
    return losses.sum() / weights.sum().clamp_min(1e-6)


class LoRADualDPO(LoRAEntitynessSpanOnly):
    """
    Dual-head LoRA adapter sharing top-4 LoRA layers:
      - `self.head`     : binary Entityness head (Keep-0 Pure-FP pruning)
      - `self.bnd_head` : DPO reference-anchored boundary delta head (`s_lora = s_ref + bnd_head(h)`)
    """

    def __init__(
        self,
        encoder: nn.Module,
        n_top_layers: int = 4,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.1,
        hidden_dim: int = 1024,
        head_arch: str = "baseline_256_128",
        dpo_beta: float = 1.0,
    ):
        super().__init__(
            encoder=encoder,
            n_top_layers=n_top_layers,
            r=r,
            alpha=alpha,
            dropout=dropout,
            hidden_dim=hidden_dim,
            head_arch=head_arch,
        )
        self.dpo_beta = float(dpo_beta)
        self.bnd_head = build_entityness_head(hidden_dim * 3, head_arch=head_arch)
        # Zero-init final linear layer of bnd_head so s_lora == s_ref at initialization (true DPO init)
        last_linear = self.bnd_head if isinstance(self.bnd_head, nn.Linear) else self.bnd_head[-1]
        if isinstance(last_linear, nn.Linear):
            nn.init.zeros_(last_linear.weight)
            if last_linear.bias is not None:
                nn.init.zeros_(last_linear.bias)

    def score_both_heads(
        self,
        seq_h: torch.Tensor,
        token_spans: Sequence[Tuple[int, int]],
        ref_scores: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (entityness_logits, s_lora_boundary_scores) where s_lora = ref_scores + bnd_head(h)."""
        feats = torch.stack(
            [torch.cat([seq_h[st], seq_h[et], seq_h[st : et + 1].mean(dim=0)], dim=-1) for st, et in token_spans],
            dim=0,
        )
        ent_logits = self.head(feats).squeeze(-1)
        bnd_delta = self.bnd_head(feats).squeeze(-1)
        s_lora = ref_scores + bnd_delta
        return ent_logits, s_lora


@torch.no_grad()
def extract_bottom_hidden(
    spanner_model: nn.Module,
    tokenizer: Any,
    text: str,
    n_top_layers: int = 4,
    max_length: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run frozen bottom ModernBERT layers 0..(N - n_top_layers - 1) once."""
    device = next(spanner_model.parameters()).device
    enc = tokenizer(text, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=max_length)
    enc.pop("offset_mapping")
    input_ids, attn_1d = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    pos_ids = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)

    m = spanner_model.encoder
    stop_layer = len(m.layers) - n_top_layers
    h = m.embeddings(input_ids=input_ids)
    mask_kwargs = {"config": m.config, "inputs_embeds": h, "attention_mask": attn_1d}
    mask_map = {
        "full_attention": create_bidirectional_mask(**mask_kwargs),
        "sliding_attention": create_bidirectional_sliding_window_mask(**mask_kwargs),
    }
    pos_embs = {lt: m.rotary_emb(h, pos_ids, lt) for lt in set(m.config.layer_types)}
    for i in range(stop_layer):
        layer = m.layers[i]
        h = layer(h, attention_mask=mask_map[layer.attention_type], position_embeddings=pos_embs[layer.attention_type])
    return h, attn_1d


def save_lora_entityness(
    model: LoRAEntitynessSpanOnly,
    out_path: str | Path,
    thresholds: Dict[str, float],
    metadata: Dict[str, Any] | None = None,
    extra_config: Dict[str, Any] | None = None,
) -> Path:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "n_top_layers": model.n_top_layers,
        "r": model.r,
        "alpha": model.alpha,
        "hidden_dim": model.hidden_dim,
        "head_arch": model.head_arch,
        "boundary_mode": model.boundary_mode,
        "boundary_lambda": model.boundary_lambda,
        "use_ext_boundaries": model.use_ext_boundaries,
        "use_attn_pool": model.use_attn_pool,
    }
    if extra_config:
        cfg.update(extra_config)
    payload = {
        "adapter_type": "A3_LoRA_SpanOnly",
        "config": cfg,
        "thresholds": thresholds,
        "trainable_state_dict": model.trainable_state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, out_p)
    return out_p


def load_lora_entityness(
    ckpt_path: str | Path,
    spanner_model: nn.Module,
    device: str = "cpu",
) -> Tuple[LoRAEntitynessSpanOnly, Dict[str, float], Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = LoRAEntitynessSpanOnly(
        spanner_model.encoder,
        n_top_layers=cfg["n_top_layers"],
        r=cfg["r"],
        alpha=cfg["alpha"],
        hidden_dim=cfg["hidden_dim"],
        head_arch=cfg.get("head_arch", "baseline_256_128"),
        boundary_mode=cfg.get("boundary_mode", "none"),
        boundary_lambda=cfg.get("boundary_lambda", 0.2),
        use_ext_boundaries=cfg.get("use_ext_boundaries", False),
        use_attn_pool=cfg.get("use_attn_pool", False),
    ).to(device)
    model.load_trainable_state_dict(ckpt["trainable_state_dict"])
    model.eval()
    return model, ckpt["thresholds"], ckpt


class IntraClusterAxialRanker(nn.Module):
    """
    SwaGNER-adapted mini intra-cluster axial cross-span attention ranker (US5).
    Operates strictly on the `K` competing spans inside a single blind anchor cluster:
      - Pass 1 (Start-Axis): masked self-attention across spans sharing `token_start`
      - Pass 2 (End-Axis):   masked self-attention across spans sharing `token_end`
      - Residual scoring:    `s_ax = s_ref + out_proj(h)` with zero-init `out_proj`
      - Single-span clusters (`K <= 1`) act as exact pass-through (`return s_ref`).
    """

    def __init__(
        self,
        in_dim: int,
        d_axial: int = 128,
        n_heads: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_axial = int(d_axial)
        self.n_heads = int(n_heads)
        self.in_proj = nn.Linear(in_dim, d_axial)
        self.in_norm = nn.LayerNorm(d_axial)
        self.start_attn = nn.MultiheadAttention(d_axial, n_heads, dropout=dropout, batch_first=True)
        self.start_norm = nn.LayerNorm(d_axial)
        self.end_attn = nn.MultiheadAttention(d_axial, n_heads, dropout=dropout, batch_first=True)
        self.end_norm = nn.LayerNorm(d_axial)
        self.ffn = nn.Sequential(
            nn.Linear(d_axial, d_axial * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_axial * 2, d_axial),
        )
        self.ffn_norm = nn.LayerNorm(d_axial)
        self.out_proj = nn.Linear(d_axial, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        span_feats: torch.Tensor,
        tok_starts: torch.Tensor,
        tok_ends: torch.Tensor,
        s_ref: torch.Tensor,
    ) -> torch.Tensor:
        k = span_feats.shape[0]
        if k <= 1:
            return s_ref

        x = self.in_norm(F.gelu(self.in_proj(span_feats)))  # [K, d_axial]
        eye = torch.eye(k, dtype=torch.bool, device=span_feats.device)

        # Start-Axis: attend strictly to spans sharing token_start (plus self)
        same_start = (tok_starts.unsqueeze(1) == tok_starts.unsqueeze(0)) | eye
        mask_start = ~same_start  # True => masked out
        q_in = x.unsqueeze(0)
        st_out, _ = self.start_attn(q_in, q_in, q_in, attn_mask=mask_start, need_weights=False)
        x = self.start_norm(x + st_out.squeeze(0))

        # End-Axis: attend strictly to spans sharing token_end (plus self)
        same_end = (tok_ends.unsqueeze(1) == tok_ends.unsqueeze(0)) | eye
        mask_end = ~same_end
        q_in = x.unsqueeze(0)
        en_out, _ = self.end_attn(q_in, q_in, q_in, attn_mask=mask_end, need_weights=False)
        x = self.end_norm(x + en_out.squeeze(0))

        x = self.ffn_norm(x + self.ffn(x))
        delta = self.out_proj(x).squeeze(-1)
        return s_ref + delta
