# 05. SwaGNER: Leveraging Span-aware Grid Transformers for Accurate Nested NER

- **Authors:** SeungJoo Lee, Yong-chan Park, U Kang (Seoul National University)
- **Venue:** ACM CIKM 2025 (10 pages, DOI: `10.1145/3746252.3761145`)
- **Reference PDF:** `SwaGNER_Lee_CIKM2025.pdf` (stored outside share bundle in `papers_reference/`)

## Short Summary

SwaGNER replaces exhaustive span classification with dynamic start/end boundary filtering, length-based negative down-sampling, and a 2D span grid processed by a two-pass axial Transformer. It achieves SOTA results across both nested and flat NER, reaching **`82.31` F1 on biomedical GENIA** (`P=80.83, R=83.85`) and `5.8x` faster inference than exhaustive baselines.

## Problems Addressed

- **Exhaustive span overhead:** Generating all `O(L^2)` spans wastes compute and slows inference.
- **Severe negative imbalance:** Most enumerated spans are non-entities, degrading accuracy.
- **Independent span scoring:** Classifying each span alone ignores global interactions among overlapping or nested spans sharing boundaries.

## What They Propose & Method Details

```text
Word-level encoder (BioBERT-v1.1 for GENIA, RoBERTa-base for ACE; max_len=50, max_width=20)
1. Boundary detection:   p(start|x_k), p(end|x_k) -> keep tokens >= tau (0.2)
                         L_total = L_span + 0.2 * (BCE_start + BCE_end)
2. Length down-sampling: Keep all short spans (< 6 tokens GENIA, < 5 ACE/CoNLL/OntoNotes);
                         randomly down-sample longer negative spans
3. Span Grid + Axial:    Attention-pooled v(s,e) in upper-triangular grid G[s,e] + 20-dim 2D PE
                         Row pass G[s,:] (same start s) -> Col pass R[:,e] (same end e)
                         Mask empty cells with -inf -> Linear classifier on C[s,e]
```

- **Verified overall F1 (Tables 3 & 4):** ACE2004 `88.92`, ACE2005 `87.83`, **GENIA `82.31`**, CoNLL03 `93.54`, OntoNotes `91.60`. Boundary detection F1 on GENIA: `85.0` (vs. HTMapper `83.2`).
- **GENIA ablations (Table 6):**
  - Full SwaGNER: `82.31` (`P=80.83, R=83.85`)
  - `- Boundary Detection`: `79.08` (**`-3.23` F1**)
  - `- Down Sampling`: `78.26` (**`-4.05` F1**, Recall drops `83.85 -> 75.69`)
  - `- Axial Transformer`: `77.29` (**`-5.02` F1** — biggest single drop)
- **Limit for our data:** Trained on `15,038` short sentences (`<= 50` words). A full `L x L` grid over our 400-token abstracts (`160,000` cells) on `240–360` docs is too heavy and will overfit.

## How It Connects to Our LSF NER Pipeline

- **Best match to our boundary error mode:** Our `95%` Greedy NMS Exact losses are sub-span vs. super-span pairs that share a start (`"smoking"` vs. `"smoking abstinence"`) or share an end (`"air quality"` vs. `"ambient air quality"`). That is *literally* what SwaGNER's row-wise and column-wise passes compare.
- **What to borrow vs. skip:**
  - **Borrow:** Add joint `P_start` + `P_end` BCE loss (`lambda = 0.2`) to Stage-1.5 LoRA, and test **mini intra-cluster self-attention** over only the `3–8` competing spans in one anchor cluster.
  - **Skip:** Do **not** build a full-document `L x L` 2D grid Transformer on 240–360 abstracts.
