# 04. SmartSpanNER: Making SpanNER Robust in Low Resource Scenarios

- **Authors:** Min Zhang, Xiaosong Qiao, Yanqing Zhao, Shimin Tao, Hao Yang
- **Venue:** Findings of EMNLP 2023 (13 pages)
- **Reference PDF:** `SmartSpanNER_Zhang_EMNLP2023.pdf` (stored outside share bundle in `papers_reference/`)

## Short Summary

SmartSpanNER applies the same Named Entity Head (NEH) multi-tasking and `sp = 0.05` selection as FastSpanNER specifically to **low-resource NER (`1,000–5,000` sentences)**. Across 10 random seeds, it prevents vanilla SpanNER's severe collapse — jumping **`+22.40` F1 on 2,000 GENIA sentences** (`41.54 -> 63.94`) and **`+27.60` F1 on 1,000 GENIA sentences** (`23.06 -> 50.66`).

## Problems Addressed

- **Low-resource collapse of SpanNER:** On CoNLL03 `10%` (`1,498` sentences), SeqLab stays at `82.26` F1 while vanilla SpanNER crashes to `26.93` F1 (Table 1).
- **Extreme span class imbalance:** On ACE05 (`1,000` sentences), vanilla SpanNER faces Pos:Neg = `1 : 62.0` across 8 classes (Table 6).
- **Slow training/inference:** Exhaustive span evaluation wastes compute even when data is scarce.

## What They Propose & Method Details

```text
NEH head (1-layer MLP):   Binary first-word prediction (2 classes, Pos:Neg ~ 1 : 5.1)
Span head (2-layer MLP):  [h_i ; h_j ; length_emb] (max_width=20 words, len_emb=50)
Joint loss:               L = w * L_h + (1 - w) * L_s   (optimal w in [0.2, 0.4]; default 0.2)
Train span selector:      1 if w_i is true NEH OR rand < sp (sp = 0.05), else 0
                          -> Cuts span Pos:Neg from 1 : 62.0 down to 1 : 13.1
Inference:                Score spans starting ONLY at predicted NEHs
```

- **Verified low-resource results (Table 3, 10-seed mean):**
  - GENIA `1,000` sents: SpanNER `23.06` (`R=17.28`) -> SmartSpanNER `50.66` (`R=65.46`, **`+27.60`**).
  - GENIA `2,000` sents: SpanNER `41.54` (`P=38.26, R=45.67`) -> SmartSpanNER `63.94` (`P=54.50, R=77.35`, **`+22.40`**).
  - GENIA `5,000` sents: SpanNER `64.28` -> SmartSpanNER `72.61` (`+8.33`).
  - CoNLL03 `1,000` sents: `17.28 -> 72.45` (`+55.17`); ACE05 `1,000` sents: `20.44 -> 55.38` (`+34.94`).
- **Train/test consistency warning (Table 8, ACE05):** Running the `sp = 0.05` span classifier on **all** spans without NEH gating drops Precision by `-11.7` to `-12.5` (`51.03 -> 39.33` at `1K` sents).
- **Explicit limitation (p. 9):** Above `10,000` sentences, gains vanish on CoNLL03/GENIA and slightly drop on `100K+` Few-NERD.

## How It Connects to Our LSF NER Pipeline

- **Direct regime match:** Our LSF training split (`240–360` abstracts, roughly `1,500–3,000` sentences) sits right inside SmartSpanNER's sweet spot where vanilla SpanNER suffers most from data scarcity and class imbalance.
- **What to borrow vs. skip:**
  - **Borrow:** Adding a tiny `1-layer` NEH / `P_start` auxiliary head (`w = 0.2`) to our Stage-1.5 LoRA adapter is the highest-evidence low-resource regularizer we can test without retraining Stage 1.
  - **Watch the caveat:** If we ever retrain Stage 1 with `sp = 0.05`, we must keep NEH gating aligned at inference (using a recall-safe calibrated threshold, not raw `0.5`).
