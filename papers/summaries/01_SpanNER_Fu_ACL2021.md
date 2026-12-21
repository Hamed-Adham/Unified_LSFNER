# 01. SpanNER: Named Entity Re-/Recognition as Span Prediction

- **Authors:** Jinlan Fu, Xuanjing Huang, Pengfei Liu
- **Venue:** ACL-IJCNLP 2021 (13 pages)
- **Reference PDF:** `SpanNER_Fu_ACL2021.pdf` (stored outside share bundle in `papers_reference/`)

## Short Summary

SpanNER analyzes span-based NER against traditional sequence labeling (SeqLab) across 154 systems and 11 datasets, finding clear complementary strengths between the two paradigms. It also shows that the same span classifier can act as a zero-extra-training system combiner that re-scores candidate spans proposed by multiple diverse NER models.

## Problems Addressed

- **Unclear architectural bias:** Researchers lacked a fine-grained breakdown of where span prediction beats or trails BIO sequence labeling.
- **Overlapping flat predictions:** Raw span enumeration produces conflicting overlapping candidates for the same mention.
- **Costly ensembling:** Traditional stacking combiners (SVM, RF, XGB) require extra k-fold training data and feature engineering.

## What They Propose & Method Details

```text
Word tokens x_1..x_n -> EMB + BiLSTM -> h_1..h_n
Enumerate all word spans (b_i, e_i), 1 <= b_i <= e_i <= n
Span vector:   s_i = [h_{b_i} ; h_{e_i} ; length_emb(e_i - b_i + 1)]
Label score:   score(s_i, y_k) = exp(s_i^T * y_k) -> Softmax over Y
Flat decoding: Heuristic Decoding (keep highest-prob span, drop overlaps = Greedy NMS)
```

- **Key results (Table 1):** Combining span-length embeddings and heuristic decoding significantly improves all 11 datasets (`p < 0.01`): CoNLL EN `91.57 -> 92.28`, CoNLL ES `84.58 -> 87.54`, CoNLL NL `88.79 -> 91.04`, OntoNotes TC `66.67 -> 69.91`, WNUT-17 `52.05 -> 52.97`.
- **SeqLab vs. SpanNER (§3.3):** SeqLab wins on long entities, low label-consistency entities, and long sentences; SpanNER wins on OOV-dense sentences and medium-length entities.
- **System combiner (§4):** Sums `score(s, l_hat)` across base models per label `l` and takes `argmax`. Reached `93.80` F1 on CoNLL EN vs. `93.02` best single model, beating voting/stacking (`p < 0.05`) on 7 of 9 datasets.
- **Important correction / limit:** The ACL 2021 PDF does **not** use negative sampling — it enumerates all spans. It also does not use internal mean pooling.

## How It Connects to Our LSF NER Pipeline

- **What we already match:** Our Stage 1 (`ModernBertSpanNER` in [stage1_spanner.py](../../src/lsf_pipeline/stage1_spanner.py)) uses `[h_start, h_end, h_mean, len_emb]` and Greedy NMS for flat decoding.
- **Gap it exposes:** SpanNER enumerates **word-level** spans, whereas ours enumerates **subword** pieces. That causes `15.9%` (`173 / 1,087`) OOD and `17.7%` (`838 / 4,731`) ID raw `crc_ex_nono` candidates to be illegal mid-word or punctuation cuts (with `0` Exact matches).
- **What to borrow vs. skip:** Keep Greedy NMS for `Top-1` anchors; apply a word-boundary/non-punctuation filter before clustering if you pass `Top-2` or whole clusters to Stage 2 (for `Top-1`, `A3_LoRA_SpanOnly` already removes 98%+ of illegal cuts).
