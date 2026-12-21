# Span-Based NER Literature Deep Dive

Verified technical reference for 6 span-based NER papers (full PDFs stored outside the shareable folder in `papers_reference/`; concise summaries are in `summaries/`).

## Index of Papers

| # | Short Name | Summary | Venue | Pages | Core Contribution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | SpanNER | [01_SpanNER_Fu_ACL2021.md](summaries/01_SpanNER_Fu_ACL2021.md) | ACL-IJCNLP 2021 | 13 | Span prediction framework, length embeddings, heuristic NMS, SeqLab complementarity, system combiner |
| 2 | SpanBERT | [02_SpanBERT_Joshi_TACL2020.md](summaries/02_SpanBERT_Joshi_TACL2020.md) | TACL 2020 (arXiv:1907.10529v3) | 13 | Contiguous span masking, Span Boundary Objective (external boundaries), single-sequence pre-training |
| 3 | FastSpanNER | [03_FastSpanNER_Zhang_ICNLP2023.md](summaries/03_FastSpanNER_Zhang_ICNLP2023.md) | IEEE ICNLP 2023 | 5 | NEH (entity start word) factorization + hard-negative training selection (`sp = 0.05`) for speed |
| 4 | SmartSpanNER | [04_SmartSpanNER_Zhang_EMNLP2023.md](summaries/04_SmartSpanNER_Zhang_EMNLP2023.md) | EMNLP Findings 2023 | 13 | Low-resource study proving NEH multi-tasking prevents SpanNER collapse (`1K–5K` sentences) |
| 5 | SwaGNER | [05_SwaGNER_Lee_CIKM2025.md](summaries/05_SwaGNER_Lee_CIKM2025.md) | ACM CIKM 2025 | 10 | Dynamic start/end boundary filtering, length-aware negative sampling, 2D span grid axial Transformer |
| 6 | AGPNer | [06_AGPNer_Li_TIST2027.md](summaries/06_AGPNer_Li_TIST2027.md) | ACM TIST 2027 | 23 | MEM + SBO entity-aware pre-training, BiLSTM + MHSA fusion, RoPE Global Pointer, dynamic `A2SL` loss |

## 1. SpanNER (Fu, Huang & Liu, ACL-IJCNLP 2021)

### Architecture & Formulation
Three layers operating over word-level tokens `x_1..x_n`:
1. **Token representation layer:** Pre-trained embeddings (GloVe, Flair, or BERT) passed through a BiLSTM to produce `h_1..h_n`.
2. **Span representation layer:** Enumerates all contiguous word spans `s_i = (b_i, e_i)` (`1 <= b_i <= e_i <= n`) and builds:
   ```text
   z_i^b = [h_{b_i} ; h_{e_i}]        (start and end token embeddings)
   z_i^l = length_emb(e_i - b_i + 1)  (learnable span-length lookup vector)
   s_i   = [z_i^b ; z_i^l]            (no mean pooling inside the span)
   ```
3. **Span prediction layer:** Computes class compatibility and softmax over all entity labels plus `O`:
   ```text
   score(s_i, y_k) = exp(s_i^T * y_k)
   P(y | s_i)      = score(s_i, y) / sum_{y' in Y} score(s_i, y')
   ```
4. **Heuristic decoding (flat NER):** For overlapping predicted spans, keep only the span with the highest prediction probability and discard the rest (Greedy NMS).

Note on negative sampling: The ACL 2021 SpanNER PDF itself does **not** propose negative sampling. Its four core elements are span-length embeddings, heuristic decoding, SeqLab-vs-SpanNER complementarity analysis, and using SpanNER as a system combiner.

### Verified Experimental Results (Table 1)
Adding span-length embeddings and heuristic decoding significantly improved F1 (`p < 0.01`) on all 11 datasets:

| Variant | CoNLL EN | CoNLL ES | CoNLL NL | OntoNotes BN | OntoNotes TC | WNUT-17 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| generic | 91.57 | 84.58 | 88.79 | 89.66 | 66.67 | 52.05 |
| + decode | 91.89 | 85.34 | 89.56 | 90.55 | 68.54 | 52.59 |
| + length | 92.22 | 84.82 | 89.81 | 90.60 | 68.96 | 52.58 |
| + both | 92.28 | 87.54 | 91.04 | 90.93 | 69.91 | 52.97 |

### Complementarity vs. Sequence Labeling (§3.3)
Comparing SpanNER against five equal-strength SeqLab (BiLSTM/CNN-CRF) systems on CoNLL-2003 EN:
- **SeqLab is stronger on:** long entities (`eLen`), low label-consistency entities (`eCon`), long sentences (`sLen`), and sentences with fewer OOV words (`oDen`).
- **SpanNER is stronger on:** medium-length entities and sentences with higher OOV density (`oDen`).

### SpanNER as a System Combiner (§4)
Given candidate spans and predicted labels `L_hat` from `m` base models (mixing SeqLab and SpanNER), the same SpanNER model scores each `(span, label)` pair with no extra combiner training:
```text
P(s, l) = sum_{l_hat in L_hat, l_hat == l} score(s, l_hat)
final_label = argmax_{l in L} P(s, l)
```
On CoNLL-2003 EN (`all` 12 base models), SpanNER combiner reached `93.80` F1 vs. best single model `93.02` and beat voting/stacking baselines (`p < 0.05`) on 7 of 9 additional datasets in Table 5.

## 2. SpanBERT (Joshi et al., TACL 2020)

### Three Changes Over BERT
1. **Span masking (§3.1):** Masks contiguous **whole-word** spans instead of isolated subwords until `15%` of tokens are selected.
   - Span length sampled from geometric distribution `l ~ Geo(p = 0.2)`, clipped at `l_max = 10` (mean `3.8` words).
   - Replacement (`80%` `[MASK]`, `10%` random token, `10%` unchanged) happens at the **span level**, not per token.
2. **Span Boundary Objective / SBO (§3.2):** Predicts each internal masked token `x_i` inside span `(s, e)` using **only the external boundary tokens** `x_{s-1}` and `x_{e+1}` plus a `200-dim` relative position embedding `p_{i-s+1}`:
   ```text
   h_0 = [x_{s-1} ; x_{e+1} ; p_{i-s+1}]
   h_1 = LayerNorm(GeLU(W_1 * h_0))
   y_i = LayerNorm(GeLU(W_2 * h_1))
   L(x_i) = -log P(x_i | x_i_enc) - log P(x_i | y_i)
   ```
   This forces the encoder to pack span content into its neighboring boundary tokens.
3. **Single-sequence training (§3.3):** Drops Next Sentence Prediction (NSP) and packs single contiguous sequences up to `512` tokens.

Downstream span representation in coreference resolution (§4.1) concatenates the two span endpoint states with an attention-pooled vector over internal tokens.

### Verified Results & Ablations
- **SQuAD 1.1 / 2.0 (Table 1):** `94.6` / `88.7` F1 (vs. tuned `Our BERT-1seq`: `93.3` / `86.6`).
- **OntoNotes Coreference (Table 3):** `79.6` avg F1 (`+6.6` over previous SOTA `73.0`; `+0.8` over `Our BERT-1seq`).
- **Masking ablation (Table 6, dev):** Geometric random spans beat subword tokens, whole words, named entities, and noun phrases on QA (`SQuAD 2.0`: `85.4` vs. `85.0` NP, `84.8` NE, `84.3` whole words, `83.8` subwords).
- **SBO ablation (Table 7, dev, 1.2M steps):**

| Configuration | SQuAD 2.0 | NewsQA | TriviaQA | Coref | MNLI-m | QNLI |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Span Masking (2seq) + NSP | 85.4 | 73.0 | 78.8 | 76.4 | 87.0 | 93.3 |
| Span Masking (1seq) | 86.7 | 73.4 | 80.0 | 76.3 | 87.3 | 93.8 |
| Span Masking (1seq) + SBO | 86.8 | 74.1 | 80.3 | **79.0** | 87.6 | 93.9 |

Adding SBO delivered **+2.7% F1 on coreference** with zero regressions across any task.

## 3. FastSpanNER (Zhang et al., IEEE ICNLP 2023)

### Core Idea: NEH Factorization
Defines a **Named Entity Head (NEH)** as the **first word** `w_i` of a named entity. Factors span probability into two steps:
```text
P(span (i, j) = tag) = P_h(w_i is NEH) AND P_s((w_i, w_j) = tag)
```
If `w_i` is not predicted to be an NEH, every span starting at `w_i` is assigned `O` without running the span classifier.

### Architecture, Loss & Negative Selection
- **Encoder:** Shared `bert-base-uncased` (English) / `bert-base-chinese` (Chinese).
- **Span classification:** `s(i, j) = [h_i; h_j; z_{len}]` (`len_emb_dim = 50`, `max_span_width = 20` words) fed to a **2-layer MLP** + softmax.
- **NEH prediction:** Treats single word `(i, i)` as a binary 2-class task (`NEH` vs. not) using a **1-layer MLP**.
- **Joint loss:** `L = w * L_h + (1 - w) * L_s`, with `w = 0.2`.
- **Training negative selection (§III.B.5):** Keeps **100% of gold spans**, **100% of negative spans starting at a true NEH word** (the hard boundary negatives sharing the same start), and randomly keeps only **5%** (`selection threshold = 0.05`) of remaining non-NEH background spans.
- **Inference:** Only enumerates and classifies spans starting at words predicted as NEHs.
- **Hyperparameters:** AdamW, `lr = 1e-5`, linear warmup, `10` epochs, batch size `16`.

### Verified Results & Critical Biomedical Caveat (Tables II & III)

| Dataset | Model | P | R | F1 | Train Samples Cut | Infer Samples Cut |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CoNLL2003 (EN) | SpanNER | 90.84 | 91.37 | 91.11 | — | — |
| CoNLL2003 (EN) | FastSpanNER | 91.24 | 91.69 | 91.46 (+0.35) | -75% (`2.17M -> 547K`) | -72% (`478K -> 136K`) |
| MSRA (ZH) | FastSpanNER | — | — | `94.57 -> 95.04` (+0.47) | -85% (`30.7M -> 4.75M`) | -85% (`2.77M -> 424K`) |
| CNERTA (ZH) | SpanNER | 80.34 | 81.12 | 80.72 | — | — |
| CNERTA (ZH) | FastSpanNER | 81.71 | 80.64 | 81.17 (+0.45) | -83% (`6.97M -> 1.21M`) | -81% (`915K -> 169K`) |
| **GENIA (Bio)** | SpanNER | 72.05 | 82.56 | 76.95 | — | — |
| **GENIA (Bio)** | FastSpanNER | **76.19 (+4.14)** | **78.89 (-3.67)** | 77.52 (+0.57) | -63% (`5.18M -> 1.90M`) | -61% (`616K -> 242K`) |

*(MSRA P/R columns were ambiguously aligned in PDF text extraction, so only the unambiguous F1 delta `+0.47` is listed.)*

**Key caveat for our pipeline:** On biomedical GENIA, hard NEH gating boosted Precision by `+4.14` but **dropped Recall by `-3.67`**. Hard argmax NEH pruning risks permanently discarding entities before Stage 2.

## 4. SmartSpanNER (Zhang et al., EMNLP Findings 2023)

Same authors and architecture as FastSpanNER (`w = 0.2`, `sp = 0.05`, `max_span_width = 20` words, `len_emb_dim = 50`, 1-layer NEH MLP + 2-layer Span MLP, `bert-base-uncased`, `lr = 1e-5`, `10` epochs), rigorously benchmarked on **low-resource regimes** (`1,000 / 2,000 / 5,000` sentences, averaged over 10 seeds).

### Verified Low-Resource Collapse of Vanilla SpanNER (Tables 1 & 3)
On CoNLL03 (seed 42, Table 1), reducing training sentences causes SpanNER to collapse far worse than SeqLab:

| CoNLL03 % (Sents) | SeqLab F1 | Vanilla SpanNER F1 |
| :--- | :--- | :--- |
| 10% (1,498) | 82.26 | **26.93** |
| 15% (2,248) | 83.90 | **46.13** |
| 20% (2,997) | 85.78 | 76.61 |
| 50% (7,493) | 87.81 | 88.98 |
| 100% (14,987) | 91.01 | 90.72 |

Across 10 independent runs (Table 3), SmartSpanNER prevents this collapse:

| # Sents | Dataset | SpanNER (P / R / F1) | SmartSpanNER (P / R / F1) | F1 Gain |
| :--- | :--- | :--- | :--- | :--- |
| 1,000 | CoNLL03 | 45.33 / 10.92 / 17.28 | 77.85 / 67.75 / 72.45 | **+55.17** |
| 1,000 | FEW-NERD | 0.00 / 0.00 / 0.00 | 49.74 / 12.19 / 19.57 | **+19.57** |
| 1,000 | **GENIA (Bio)** | 42.73 / 17.28 / 23.06 | 41.36 / 65.46 / 50.66 | **+27.60** |
| 1,000 | ACE05 | 66.58 / 12.46 / 20.44 | 51.03 / 60.60 / 55.38 | **+34.94** |
| 2,000 | **GENIA (Bio)** | 38.26 / 45.67 / 41.54 | 54.50 / 77.35 / 63.94 | **+22.40** |
| 5,000 | **GENIA (Bio)** | 57.00 / 73.72 / 64.28 | 65.67 / 81.20 / 72.61 | **+8.33** |
| ALL | **GENIA (Bio)** | 70.26 / 81.94 / 75.65 | 71.61 / 82.22 / 76.54 | +0.89 |
| ALL | ACE05 | 73.11 / 85.83 / 78.96 | 77.51 / 87.05 / 82.00 | +3.04 |

Our LSF training set (240–360 abstracts) sits squarely in the `1,000–3,000` sentence low-resource regime where SmartSpanNER delivers `+22` to `+28` F1 on biomedical GENIA.

### Why It Works (Tables 6 & 8, ACE05)
- **Class imbalance reduction (Table 6, `1,000` sents):** Vanilla SpanNER faces Pos:Neg = `1 : 62.0` (`3,341` pos vs. `207,281` neg). SmartSpanNER decomposes into:
  - NEH task (`2` classes): Pos:Neg = **`1 : 5.1`** (`3,072` pos vs. `15,553` neg).
  - Span task (`8` classes, `sp = 0.05`): Pos:Neg = **`1 : 13.1`** (`3,341` pos vs. `47,168` neg).
- **Mandatory train/test consistency warning (Table 8):**

| # Sents | NEH Only (P / R / F1) | SP on ALL Spans (P / R / F1) | NEH + SP (P / R / F1) |
| :--- | :--- | :--- | :--- |
| 1,000 | 78.03 / 91.84 / 84.33 | 39.33 / 62.12 / 48.13 | 51.03 / 60.60 / 55.38 (+7.25) |
| 2,000 | 84.44 / 94.86 / 89.34 | 48.60 / 77.98 / 59.87 | 62.64 / 76.37 / 68.82 (+8.95) |
| 5,000 | 87.66 / 95.91 / 91.60 | 60.68 / 85.92 / 71.12 | 70.49 / 84.33 / 76.79 (+5.67) |
| ALL | 89.76 / 95.91 / 92.73 | 65.04 / 88.51 / 73.71 | 77.51 / 87.05 / 82.00 (+8.29) |

Running the `sp = 0.05` span classifier on *all* candidate spans without NEH gating hurts Precision by `-11.7` to `-12.5` points because of the train/inference distribution mismatch.
- **Hyperparameter sweeps (Figs. 5 & 6):** `sp = 0.05` is optimal in low-resource settings (raising `sp` degrades F1 due to train/test mismatch). Joint loss weight `w in [0.2, 0.4]` is optimal.
- **Explicit limitation (p. 9):** Above `10,000` sentences, gains vanish on CoNLL03/GENIA and slightly drop on `100K+` FEW-NERD.

## 5. SwaGNER (Lee, Park & Kang, ACM CIKM 2025)

### Three Modules (Word-Level, Joint Training)
Subword embeddings are merged to **word level** (`max_len = 50` words, `max_span_width = 20` words). Backbone for GENIA is `biobert-v1.1` (uncased); for ACE2004/2005 is `roberta-base`.

1. **Dynamic Boundary Detection (§3.2.1):**
   ```text
   p(start | x_k) = w_s^T * h_k
   p(end   | x_k) = w_e^T * h_k
   L_boundary     = BCE_start + BCE_end
   L_total        = L_span + lambda * L_boundary     (lambda = 0.2)
   ```
   Candidate spans `(s, e)` with `s <= e` are generated only when `p(start | x_s) >= tau` and `p(end | x_e) >= tau` (`tau = 0.2`).
2. **Length-Based Negative Down-Sampling (§3.2.2):**
   Examines corpus entity length statistics to pick a threshold (`5` tokens for ACE2004/2005/CoNLL03/OntoNotes, `6` for GENIA). Keeps **all** candidate spans below the threshold and randomly samples a fixed fraction of longer negative spans.
   *(Note: the paper's prose briefly calls short candidates "positive" and long ones "negative" for candidate-retention labeling, while classification still uses true gold labels.)*
3. **2D Span Grid + Two-Pass Axial Transformer (§3.3):**
   - Computes each span vector `v(s, e)` via **attention pooling** over internal tokens `{h_s..h_e}`.
   - Places `v(s, e)` into an upper-triangular grid `G[s, e]` (`L x L x d`), zeros elsewhere.
   - Adds `20-dim` 2D sinusoidal positional encoding `PE_{s,e}` (half for row `s`, half for column `e`) via linear projection.
   - **Row-wise pass (`G[s, :]`):** Self-attention over all spans **sharing the same start index `s`**, with `-inf` mask on empty cells.
   - **Column-wise pass (`R[:, e]`):** Self-attention over all spans **sharing the same end index `e`**, with `-inf` mask on empty cells.
   - Linear classifier on globally contextualized cell `C[s, e]`.

### Verified Results & Ablations (Tables 3, 4, 5, 6)
- **Overall F1:** ACE2004 `88.92`, ACE2005 `87.83`, **GENIA `82.31`** (`P=80.83, R=83.85`), CoNLL03 `93.54`, OntoNotes `91.60`. Up to `5.8x` faster inference than exhaustive baselines (DEM, Triaffine).
- **Boundary detection F1 (Table 5):** ACE2004 `94.5`, ACE2005 `93.4`, GENIA `85.0` (vs. HTMapper `91.1 / 90.6 / 83.2`).
- **Component ablations (Table 6):**

| Variant | ACE2005 (P / R / F1) | GENIA (P / R / F1) | GENIA Drop |
| :--- | :--- | :--- | :--- |
| Full SwaGNER | 88.40 / 87.28 / 87.83 | 80.83 / 83.85 / 82.31 | — |
| - Boundary Detection | 85.78 / 87.76 / 86.76 | 78.48 / 79.74 / 79.08 | -3.23 F1 |
| - Down Sampling | 86.84 / 86.55 / 86.70 | 81.01 / 75.69 / 78.26 | -4.05 F1 (`-8.16 R`) |
| - Axial Transformer | 86.60 / 87.28 / 86.94 | 76.33 / 78.28 / 77.29 | **-5.02 F1** |

**Caveat for our pipeline:** SwaGNER trains on `15,038` short sentences (`<= 50` words). Running a full `L x L` grid over 400-token abstracts (`160,000` cells) with only 240–360 training abstracts would overfit and blow up memory. However, its **core axial idea** (comparing spans sharing the same start `s` or end `e`) can be applied locally **inside each candidate cluster** (`3–8` spans).

## 6. AGPNer (Li et al., ACM TIST 2027)

### Module 1 — Heterogeneous Dependency Fusion Encoder / HDFE (§3.1)
1. **Entity-aware pre-training (5 epochs, `lr = 3e-5`):** Masks `15%` of tokens by sampling **medical entity spans**, then optimizes `L_mem + L_sbo`:
   - `L_mem` (Masked Entity Modeling): reconstruct masked entity tokens from sequence context.
   - `L_sbo` (SpanBERT SBO): reconstruct masked entity tokens from **external boundary tokens** `[e_{start-1}; e_{end+1}; p_{i-start+1}]` through a 2-layer GeLU + LayerNorm FFN.
2. **Hybrid Dependency Modeling Block:** Runs a `BiLSTM` (local sequential dependencies) followed by Multi-Head Self-Attention `MHSA` (global dependencies), fused via residual `r_i = LayerNorm(h_i + z_i)`.

### Module 2 — Imbalance-Aware Span Decoder / IASD (§3.2)
1. **Global Pointer with RoPE:** Two independent FFNs produce `r_{i,s}` and `r_{j,e}` per entity type `alpha`, scored with RoPE relative rotations:
   ```text
   S_alpha(i, j) = (r_{i,s} * R_i)^T * (r_{j,e} * R_j)
   ```
2. **Imbalance-Aware Asymmetric Loss / `A2SL` (Eqs. 16–18):**
   Instead of fixed focusing powers, estimates positive and negative focusing exponents dynamically per mini-batch from the empirical span ratio (`N(N+1)/2` total upper-triangular spans):
   ```text
   tau_pos = 2 * lambda_1 * |P_alpha| / (N * (N + 1))
   tau_neg = 2 * lambda_2 * |Q_alpha| / (N * (N + 1))

   M(S)    = max(sigmoid(S) - m, 0)         (hard-negative margin shift: zero loss below m)
   L_pos   = (1 - sigmoid(S))^tau_pos * log(sigmoid(S))
   L_neg   = M(S)^tau_neg * log(1 - M(S))
   L_A2SL  = -sum_{alpha} [ sum_{P_alpha} L_pos + sum_{Q_alpha} L_neg ]
   ```
   Optimal scaling from sensitivity sweep (Fig. 3): `lambda_2 = 4, lambda_1 = 1` (`lambda_1 = 0` also beats most other settings because hard-negative suppression stays active).

### Verified Results & Ablations (Tables 3, 4, 5, 6)
- **Overall F1 (5-seed, `p < 0.01` vs. BERT-GlobalPointer):**
  - CMeEE-V1: `67.42` (`+0.90` over FLR-MRC `66.52`)
  - CMeEE-V2: `75.55` (`+1.02` over CMR-NER `74.53`)
  - **GENIA (Bio):** `80.18` (`P=80.14, R=80.22`; `+0.47` over CeER `79.71`; note SwaGNER reached `82.31`)
  - CLUENER: `82.36` (`+0.75` over SEN `81.61`)
- **Ablation study (Table 6):**

| Variant | CMeEE-V1 | CMeEE-V2 | GENIA | CLUENER |
| :--- | :--- | :--- | :--- | :--- |
| Full AGPNer | 67.42 | 75.55 | 80.18 | 82.36 |
| w/o hybrid dependencies | 66.19 | 74.77 | 79.16 (-1.02) | 80.70 |
| w/o RoPE | 65.93 | 74.52 | 79.43 (-0.75) | 81.30 |
| w/o pre-training | 66.23 | 74.98 | 79.58 (-0.60) | 81.41 |
| w/o SBO pre-training | 66.82 | 75.30 | 79.69 (-0.49) | 81.15 |
| w/o MEM pre-training | 66.41 | 74.64 | 79.66 (-0.52) | 81.69 |
| MCE-GPNer (multi-label CE) | 66.07 | 74.36 | 79.28 (-0.90) | 80.11 |
| MLC-GPNer | 65.98 | 74.30 | 79.16 (-1.02) | 80.15 |
| Fixed-ASL-GPNer | 65.04 | 73.30 | 78.42 (-1.76) | 81.22 |

**Key caveat for our pipeline:** Our `BioClinical-ModernBERT-large` already uses RoPE and 28 domain-pretrained attention layers, so AGPNer's extra BiLSTM + MHSA stack is redundant and risky on 240–360 docs. The transferable gem is the **`A2SL` hard-negative margin shift (`M(p) = max(p - m, 0)`)** and batch-dynamic focusing exponents.

## 7. Exact Comparison vs. Our Current Pipeline

Our current Stage 1 (`stage1_spanner.py`, `train_modernbert_spanner.py`) and Stage 1.5 (`lora_entityness.py`):

| Design Dimension | Current Pipeline | Literature Consensus (6 Papers) | Gap / Impact |
| :--- | :--- | :--- | :--- |
| Span unit | Subword pieces (`max_width = 8` subwords) | Word-level spans (SpanNER, FastSpanNER, SmartSpanNER, SwaGNER) | Creates `15.9%–17.7%` illegal mid-word/punct cuts in raw CRC (LoRA cleans 98% for Top-1, but hurts Top-2/WholeCl) |
| `[PAD]` masking in loss | Unmasked padded spans counted as `O` | Masked (`-inf` / excluded from loss) | Training bug in `train_modernbert_spanner.py` |
| Span representation | `[h_start, h_end, h_mean, len_emb]` (internal only) | SBO adds external `[h_{start-1}, h_{end+1}]` (SpanBERT, AGPNer); SwaGNER adds attention pool | Missing immediate left/right modifier tokens |
| Class imbalance handling | All spans + `bg_weight = 0.1` + Focal Loss (`gamma = 2.0`) | Fast/SmartSpanNER: 100% NEH-start negatives + `sp = 0.05`; SwaGNER: length down-sampling; AGPNer: `A2SL` (`M(p) = max(p - m, 0)`) | `bg_weight = 0.1` inflates `P(non-O)` on background tokens (`"."` scores `0.086`) |
| Auxiliary boundary task | None | NEH `L_h` (`w = 0.2`) in Fast/SmartSpanNER; `L_start + L_end` (`lambda = 0.2`) in SwaGNER | Biggest low-resource regularizer (`+22.4` F1 on 2K GENIA sentences) |
| Inter-span interaction | Independent span scoring + Greedy NMS | SwaGNER 2D axial attention (same start `s` / same end `e`) | Directly addresses our 95% sub-span vs. super-span modifier disagreements |

## 8. Prioritized Action Plan for Cleaner Stage-2 Input

1. **Priority 1 — Stage-1.5 LoRA v2 (Zero Stage-1 Retrain):**
   - Add SwaGNER / SmartSpanNER token-level `P_start` + `P_end` auxiliary heads (`lambda = 0.2`, **never** hard argmax gating at inference — calibrate on `lsf200_val40` to avoid FastSpanNER's `-3.67` GENIA Recall drop).
   - Swap plain BCE for AGPNer's `A2SL` hard-negative margin shift `M(p) = max(p - m, 0)` to focus gradients on the remaining `160` OOD / `364` ID hard real-word Pure FPs.
   - Ablate adding SpanBERT's immediate external boundary tokens `[h_{start-1}, h_{end+1}]` (exact neighbors, not `±4` averages).
2. **Priority 2 — Local Intra-Cluster Axial Comparison:**
   - Adapt SwaGNER's shared-start / shared-end attention strictly inside each blind anchor cluster (`3–8` spans, not a full `L x L` grid), evaluated on Top-1 and Selective Top-2.
3. **Priority 3 — Stage-1 Retrain (Only If Needed After Priorities 1–2):**
   - Fix `[PAD]` span masking in `train_modernbert_spanner.py`.
   - Move to word-level spans (avoiding subword fragments).
   - Replace `bg_weight = 0.1` with FastSpanNER/SmartSpanNER negative selection (`sp = 0.05`) + NEH joint loss (`w = 0.2`), keeping NEH gating soft/calibrated for high-recall CRC pools.
4. **Skip:**
   - Full `L x L` 2D grid Transformer (SwaGNER) and extra `BiLSTM + MHSA` stack (AGPNer) — excessive overfitting risk on 240–360 abstracts and redundant with ModernBERT's 28 RoPE layers.
   - Raising `max_span_width` beyond 8 subwords — only blocks `0.8%` OOD / `1.2%` ID gold spans.
