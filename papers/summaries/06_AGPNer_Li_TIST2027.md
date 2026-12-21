# 06. AGPNer: Addressing Span Imbalance and Semantic Complexity in Nested Medical NER

- **Authors:** Yuling Li, Yangjuan Hu, Yiming Bao, Zi Wang, Ji Chang, Zerui Li, Kui Yu, Fei Yang
- **Venue:** ACM TIST, Vol. 18, No. 1, Article 30, Feb 2027 (23 pages, DOI: `10.1145/3848503`)
- **Reference PDF:** `AGPNer_Li_TIST2027.pdf` (stored outside share bundle in `papers_reference/`)

## Short Summary

AGPNer builds on RoPE Global Pointer for nested medical NER using two components: a Heterogeneous Dependency Fusion Encoder (entity-masked SBO pre-training + BiLSTM + MHSA) and an Imbalance-Aware Asymmetric Loss (`A2SL`) that adapts focusing powers per batch and ignores easy negatives below a margin `m`. It beats reproduced BERT-GlobalPointer significantly (`p < 0.01`, 5 seeds) across CMeEE-V1 (`67.42`), CMeEE-V2 (`75.55`), GENIA (`80.18`), and CLUENER (`82.36`).

## Problems Addressed

- **Complex medical semantics & distant modifiers:** General-domain encoders miss long-range medical dependencies and subtle modifier boundaries.
- **Extreme span imbalance:** In medical sentences (e.g., `10` positive vs. `693` negative spans), easy non-entity spans dominate gradients and drown out real entities.

## What They Propose & Method Details

```text
1. HDFE (§3.1):
   - 5-epoch pre-training (lr=3e-5): mask 15% entity spans -> L_mem + L_sbo
     SBO uses external boundaries [e_{start-1} ; e_{end+1} ; p_{i-start+1}]
   - Hybrid dependency block: BiLSTM (local) + MHSA (global), r_i = LayerNorm(h_i + z_i)
2. IASD (§3.2):
   - RoPE Global Pointer: S_alpha(i, j) = (r_{i,s} * R_i)^T * (r_{j,e} * R_j)
   - A2SL loss (Eqs. 16-18, optimal lambda_1=1, lambda_2=4; lambda_1=0 also strong):
       tau_pos = 2 * lambda_1 * |P_alpha| / (N * (N + 1))
       tau_neg = 2 * lambda_2 * |Q_alpha| / (N * (N + 1))
       M(S)    = max(sigmoid(S) - m, 0)    (zero gradient on trivial negatives < m)
       L_pos   = (1 - sigmoid(S))^tau_pos * log(sigmoid(S))
       L_neg   = M(S)^tau_neg * log(1 - M(S))
```

- **GENIA ablations (Table 6, full = `80.18` F1):**
  - `Fixed-ASL-GPNer` (non-adaptive ASL): `78.42` (**`-1.76` F1**)
  - `MLC-GPNer` / `w/o hybrid deps`: `79.16` (`-1.02` F1)
  - `MCE-GPNer`: `79.28` (`-0.90` F1)
  - `w/o RoPE`: `79.43` (`-0.75` F1)
  - `w/o pre-training`: `79.58` (`-0.60` F1; `w/o SBO`: `79.69`, `w/o MEM`: `79.66`)
- **Limit:** Note that SwaGNER (CIKM 2025) still scored higher on biomedical GENIA (`82.31` vs. `80.18`).

## How It Connects to Our LSF NER Pipeline

- **Directly targets our hard Pure FPs:** After `A3_LoRA_SpanOnly` cleans trivial junk, our remaining `160` OOD / `364` ID Pure FPs are **hard real-word distractors**. Plain BCE wastes gradient on easy negatives (`"."`, `"the"`).
- **What to borrow vs. skip:**
  - **Borrow:** Swap plain BCE in `train_lora_entityness.py` for `A2SL`'s **hard-negative margin shift `M(p) = max(p - m, 0)`** and batch-dynamic focusing exponents — a 3-line change with zero extra parameters.
  - **Skip:** Do **not** add AGPNer's `BiLSTM + MHSA` stack on top of `BioClinical-ModernBERT-large`, which already has 28 domain-pretrained RoPE attention layers.
