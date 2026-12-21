# 02. SpanBERT: Improving Pre-training by Representing and Predicting Spans

- **Authors:** Mandar Joshi, Danqi Chen, Yinhan Liu, Daniel S. Weld, Luke Zettlemoyer, Omer Levy
- **Venue:** TACL 2020 / arXiv:1907.10529v3 (13 pages)
- **Reference PDF:** `SpanBERT_Joshi_TACL2020.pdf` (stored outside share bundle in `papers_reference/`)

## Short Summary

SpanBERT upgrades BERT pre-training for span-centric tasks by masking contiguous whole-word spans and adding a Span Boundary Objective (SBO) that predicts every masked internal token from its two **external** neighbor tokens. Combined with single-sequence training (no NSP), it lifts SQuAD 1.1/2.0 to `94.6` / `88.7` F1 and OntoNotes coreference to `79.6` F1 (`+6.6` over prior SOTA).

## Problems Addressed

- **Token masking is too easy:** Random subword masking lets models cheat using adjacent visible tokens inside the same phrase.
- **Weak span boundary vectors:** Standard MLM does not explicitly force boundary tokens to encode the full meaning of neighboring spans.
- **Noisy bi-sequence training:** Splitting inputs into two half-length segments with NSP hurts long-range context.

## What They Propose & Method Details

```text
1. Span masking (§3.1):    Whole-word spans, len ~ Geo(p = 0.2) clipped at 10 (mean 3.8 words)
                           15% token budget; 80% [MASK] / 10% random / 10% unchanged per span
2. SBO loss (§3.2):        h_0 = [x_{s-1} ; x_{e+1} ; p_{i-s+1}]   (200-dim rel position emb)
                           y_i = 2-layer FFN (GeLU + LayerNorm)(h_0)
                           L(x_i) = -log P(x_i | x_i_enc) - log P(x_i | y_i)
3. Single sequence (§3.3): Drop NSP; train on contiguous sequences up to 512 tokens
```

- **Downstream span vector (§4.1 Coref):** Concatenates span endpoints with an attention-pooled vector over internal tokens.
- **Masking ablation (Table 6, dev):** Geometric random spans (`85.4` SQuAD 2.0) beat noun phrases (`85.0`), named entities (`84.8`), whole words (`84.3`), and subwords (`83.8`).
- **SBO ablation (Table 7, dev):** Adding SBO to single-sequence span masking adds **+2.7% F1 on coreference** (`76.3 -> 79.0`) and `+0.7` on NewsQA with zero regressions across any task.
- **Limit:** Full SBO pre-training requires massive compute (32 V100s for 15 days in the paper); it is mainly useful as a design lesson or light domain-adaptation objective.

## How It Connects to Our LSF NER Pipeline

- **Gap it exposes:** Our Stage 1 and `A3_LoRA_SpanOnly` (`[h_start, h_end, h_mean]`) only inspect **internal** tokens. About `95%` of Greedy NMS Exact losses are modifier disagreements (`"breast-feeding"` vs. `"exclusively breast-feeding"`, `"air quality"` vs. `"ambient air quality"`), where the deciding word sits right outside the span boundary.
- **What to borrow vs. skip:** Test adding the exact immediate **external** boundary vectors `[h_{start-1}, h_{end+1}]` (not blurred `±4` averages, which hurt earlier) to Stage-1.5 LoRA. Skip pre-training a full backbone from scratch.
