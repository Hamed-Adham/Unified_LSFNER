# 03. FastSpanNER: Speeding up SpanNER by Named Entity Head Prediction

- **Authors:** Min Zhang, Shimin Tao, Yanqing Zhao, Hao Yang, Xiaosong Qiao, Ying Qin, Song Peng, Yanfei Jiang
- **Venue:** IEEE ICNLP 2023 (5 pages)
- **Reference PDF:** `FastSpanNER_Zhang_ICNLP2023.pdf` (stored outside share bundle in `papers_reference/`)

## Short Summary

FastSpanNER speeds up both training and inference of SpanNER by adding a binary Named Entity Head (NEH) task that predicts whether each word is the **first word** of an entity. By training on all spans starting at true NEHs plus only `5%` of other background spans, it cuts training samples by `63%–85%` and inference spans by `61%–85%` while slightly improving F1 on all 4 benchmarks.

## Problems Addressed

- **Exhaustive `O(N * W)` cost:** Scoring every possible sub-sequence wastes compute on non-entity spans during both training and inference.
- **Training imbalance:** Standard SpanNER floods the classifier with background spans that never start a real entity.
- **Incomplete prior speedups:** Earlier boundary-filtering methods (e.g., BENSC) reduced inference compute but left training compute unchanged.

## What They Propose & Method Details

```text
Factorization:   P(span (i, j) = tag) = P_h(w_i is NEH) AND P_s((w_i, w_j) = tag)
NEH head:        Binary 1-layer MLP on single-word span (i, i)
Span head:       2-layer MLP on [h_i ; h_j ; length_emb] (max_width=20 words, len_emb=50)
Joint loss:      L = 0.2 * L_h + 0.8 * L_s   (AdamW, lr=1e-5, 10 epochs, batch=16)
Neg selection:   Keep 100% of spans starting at a true NEH word (gold + hard boundary negs)
                 Keep only 5% (threshold = 0.05) of all other negative spans
Inference:       Classify spans ONLY if their start word is predicted as an NEH
```

- **Verified results (Table II & III):**
  - CoNLL2003 (EN): `91.11 -> 91.46` F1 (`+0.35`); train `-75%`, infer `-72%`.
  - MSRA (ZH): `94.57 -> 95.04` F1 (`+0.47`); train `-85%`, infer `-85%`.
  - CNERTA (ZH): `80.72 -> 81.17` F1 (`+0.45`); train `-83%`, infer `-81%`.
  - **GENIA (biomedical):** `P 72.05 -> 76.19 (+4.14)`, **`R 82.56 -> 78.89 (-3.67)`**, `F1 76.95 -> 77.52 (+0.57)`; train `-63%`, infer `-61%`.
- **Key caveat / trade-off:** Hard NEH pruning raises biomedical Precision sharply but drops Recall by **`-3.67`** because any entity whose first word is missed can never be recovered downstream.

## How It Connects to Our LSF NER Pipeline

- **What it exposes:** Our Stage-1 training uses `bg_weight = 0.1` over all subword spans instead of hard-head negative selection, which inflates `1 - P(O)` on background junk (`"."` and `","` score `0.085–0.088`).
- **What to borrow vs. skip:**
  - **Borrow (Stage-1.5 LoRA & future Stage-1 retrain):** Add `L_h` (`w = 0.2`) as a multi-task regularizer, and use FastSpanNER's negative selection (`100%` same-start hard boundary negatives + `5%` random background) if retraining Stage 1.
  - **Skip / do not hard-gate:** Never apply a hard `P_NEH >= 0.5` cutoff before Stage 2 — calibrate any pruning threshold on `lsf200_val40` (`cal <= 1%`) to avoid GENIA's `-3.67` Recall loss.
