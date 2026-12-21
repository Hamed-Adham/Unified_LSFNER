# Experiment Takeaways Log

Living summary of every research wave and ablation run in `Paper-refactored/`. Update this file after every completed experiment so we never repeat dead ends and always see what remains untried.

Reference dataset sizes (bundled inside `data/`):
- `val400` (in-domain, `data/400Abstracts/reviewed_balanced/val`): **1,021** GT spans
- `lsf200_test` (zero-shot out-of-domain, `data/200Abstracts/test`): **251** GT spans
- `test400` (`data/400Abstracts/reviewed_balanced/test`): **strictly locked** (never evaluated)
- 5-way NER F1 order used below: `Strict / MUC-7 / Candidate / Boundary / Neutral`
- `Net/Span`: `(+1 Exact, +IoU Partial, -1 Pure FP) / total_pred`

## How to Log Future Experiments

Append a short entry (6-12 lines) under Wave-by-Wave Summaries, add one row to the Master Matrix, and update the Graveyard or Untried Backlog:

```text
### Wave N: <Short Title> (YYYY-MM-DD)
- Scope: <Hypothesis and pool/splits>
- What We Ran: <Models, loss, calibration, runtime>
- Key Numbers & Price Paid: <ID + OOD metrics, GT total, pool ceiling, Net/Span, losses/regressions>
- Verdict & Takeaway: <KEEP | REJECT | MIXED — one-sentence reason>
- Artifacts: <Kept | Deleted (reason)>
```

## Current Best Stack (As of 2026-12-21)

| Stage | Current Winner | Key Strength | Honest Limitation |
| :--- | :--- | :--- | :--- |
| Stage 1 (ID) | `ModernBertSpanNER` (`Def 3@0.50` or `crc_ex_nono@0.0361`) | `68.54` Strict F1 on `val400`; `955 / 1,021` raw Exact (`crc_ex_nono`) | `838` ID / `173` OOD illegal cuts raw; `47.17` OOD Strict F1 (`Def 3@0.50`) |
| Stage 1 (OOD) | `GLiNER 2.5` (`fastino/gliner2.5-base-v1`, `train240` FT, `engineered_descriptions`) | `56.69 / 67.57 / 68.28 / 68.99 / 68.33` on `lsf200_test@0.50` (`+9.52` Strict vs Baseline); `0` overlaps, `0` illegal cuts | `65.07` Strict F1 on `val400@0.50` (`-3.47` vs Baseline `Def 3@0.50`) |
| Stage 1.5 | `L2` Hygiene + `best_lora_entityness_v2.pt` (`0` extra params) | `100%` illegal cuts removed, `0` Exact lost; best default `NMS -> LoRA` filter (`cal<=1%`) | Single-span only; does not resolve multi-exact cluster choice |
| Stage 1.5 (Order) | `P1_span_filter` (LoRA before NMS) + optional DP-NMS (`nono * ent`) | Pre-filtering beats `NMS -> LoRA` (`+0.038` ID / `+0.029` OOD `Net/Span`); DP-NMS boosts `Net/Span` further | DP-NMS trades Exact recall (`-7` OOD / `-30` ID at `p=0.40`) for fewer FPs |
| Stage 2 | `10-Card` Decision Model (`stage2_decider.py`) | Strong precision boost (`crc_ov_nono` GreedyNMS -> `10card`: `52.93` OOD, `69.91` ID Strict F1) | API latency & token cost per candidate; multi-candidate Top-3 hurts ID |

## Master Experiment Matrix

| Wave | Focus | Verdict | Core Takeaway | Artifacts |
| :--- | :--- | :--- | :--- | :--- |
| 0 | Stage-1 Raw vs GreedyNMS Ceiling Audit | BASELINE | Raw pools hold high Exact recall, but GreedyNMS drops `152` ID / `38` OOD Exact spans on `crc_ex_nono`. | Kept (`STAGE1_RAW_VS_GREEDYNMS_AUDIT.json`) |
| 1 | Overlap Rankers & Top-3 vs GreedyNMS | REJECT | Pointwise Top-1, Top-3, and Ranker-NMS hurt `val400` Stage-2 Strict F1 (`-2.9` to `-8.8`). | Deleted (`outputs/`) |
| 2 | Spec 010: LoRA Entityness, Head Width & DPO | MIXED | `A3_LoRA_SpanOnly` (`256->128`) worked across all pools; other head widths and `LoRADualDPO` rejected. | Superseded by v2; ablations deleted |
| 3 | Blind-Cluster Neural NMS MLPs (P1/P2, Synth, 3x) | MIXED | `P1_span_filter` ordering won; Neural NMS MLPs, synthetic hard negs, and 3x exact priority failed. | Deleted (`neural_nms.py`, 3 `.pt`, JSONs) |
| 4 | Advanced/Zero-Train Decoders & QFL IoU | MIXED | DP-NMS/MWIS gave strong `Net/Span` Pareto gains; MBR, Harnessed Greedy, and QFL continuous IoU rejected. | Kept `advanced_nms.py` & DP JSON; QFL/ZT JSONs deleted |
| 5 | Literature Deep-Dive (6 SpanNER Papers) | KEPT | Extracted `L2` hygiene, `A2SL`, boundary heads, external boundaries, attn pooling, and axial ranking ideas. | Kept (`papers/`) |
| 6 | Spec 011: Stage-1.5 Paper Upgrades (US1-US5) | MIXED | `L2` hygiene + `LoRA v2` WON; `A2SL`, boundary heads, SpanBERT repr, and Axial Top-1 ALL rejected. | Kept `best_lora_entityness_v2.pt` & US4 JSON; others deleted |
| 7 | Stage-1 `ModernBertSpanNERV2` Retraining | REJECT | Cold-start exploded raw volume (`-9.21` ID F1); Run 1 Word-Level hit `0` illegal cuts but lost `Def 3` F1 (`-1.87` ID / `-6.34` OOD). | Kept code harness; deleted 4.5 GB checkpoints & JSONs |
| 8 | GLiNER 2.5 (`fastino/gliner2.5-base-v1`) | KEEP (OOD) | Engineered descriptions crushed bare labels; `train240` FT beat Baseline by `+9.52` Strict OOD with `0` overlaps (`-3.47` ID). | Kept `best/` (746 MB) & JSON; deleted 2.98 GB extra copies |

## Wave-by-Wave Summaries

### Wave 0: Baseline Pipeline & Stage-1 Pool Ceiling Audit
- Scope: Separate Stage-1 misses from GreedyNMS drops across all 5 filters (`def3`, `def2`, `mc5`, `crc_ov_nono`, `crc_ex_nono`).
- Key Numbers (GT: `val400 = 1,021`, `lsf200_test = 251`):
  - `val400` (`crc_ex_nono`): Raw `n=4,731` (`955` Exact / `976` IoU>=0.70 / `1,009` Overlap) -> GreedyNMS `n=2,006` (`803` Exact, **-152** dropped).
  - `val400` (`crc_ov_nono`): Raw `n=2,799` (`933` Exact / `1,003` Overlap) -> GreedyNMS `n=1,369` (`799` Exact, **-134** dropped).
  - `lsf200_test` (`crc_ex_nono`): Raw `n=1,087` (`202` Exact / `223` Overlap) -> GreedyNMS `n=555` (`164` Exact, **-38** dropped).
  - `lsf200_test` (`crc_ov_nono`): Raw `n=544` (`175` Exact / `196` Overlap) -> GreedyNMS `n=328` (`143` Exact, **-32** dropped).
  - `def3`: `val400` `1,290 -> 1,039` (`766 -> 714` Exact); `lsf200_test` `187 -> 156` (`106 -> 96` Exact).
- Verdict & Takeaway: BASELINE. Most exact recall is already in the raw CRC pool; GreedyNMS is the main early bottleneck.
- Artifacts: Kept (`STAGE1_RAW_VS_GREEDYNMS_AUDIT.json`).

### Wave 1: Overlap Rankers & Top-3 vs GreedyNMS
- Scope: Test whether `PointwiseSpanMLP` Top-1, Top-3, or Ranker-NMS beats GreedyNMS on `crc_ov_nono` feeding Stage-2 `10-Card`.
- Key Numbers (5-way F1; Tri-Partite = `Wins / Neutral / Regressions`):
  - `crc_ov_nono` Stage-2 `val400`: GreedyNMS `69.91 / 84.93 / 85.93 / 88.00 / 86.00` (`n=1,056`) vs Pointwise Top-1 `61.08 / 75.14 / 76.54 / 78.05 / 76.71` (`n=829`; Tri `95W / 553N / 190R`).
  - `crc_ov_nono` Stage-2 `lsf200_test`: GreedyNMS `52.93 / 68.85 / 70.81 / 70.81 / 70.86` (`n=176`) vs Pointwise Top-1 `48.65 / 64.37 / 66.16 / 66.16 / 66.34` (`n=156`; Tri `12W / 96N / 20R`).
  - Top-3 & Ranker-NMS vs GreedyNMS (`val400` Stage-2 `68.40` base): Top-3 `63.23` (`193W / 533N / 242R`), Ranker-NMS `65.48` (`76W / 612N / 111R`). On `lsf200_test` (`52.93` base): Top-3 `53.05` (`34W / 99N / 33R`), Ranker-NMS `47.15` (`22W / 91N / 25R`).
- Verdict & Takeaway: REJECT (for replacing GreedyNMS). Sending extra candidates or ranking by pointwise MLP regressed in-domain precision/recall heavily.
- Artifacts: Deleted (`outputs/`).

### Wave 2: Spec 010 — LoRA Entityness, Cross-Pool, Head Width & DPO
- Scope: Train a lightweight LoRA Entityness adapter (`A3_LoRA_SpanOnly`, `1.02M` trainable params, real `crc_ex_nono` blind anchor clusters) to prune pure FPs while keeping Exact spans; ablate head width and DPO boundary ranking.
- Key Numbers (`cal<=1%` on `lsf200_val40`):
  - Baseline `crc_ex_nono`: `val400` AUC `0.9352`, Strict F1 `51.80 -> 65.68` (`n=2,006 -> 1,348`); `lsf200_test` AUC `0.8936`, Strict F1 `36.72 -> 46.55` (`n=555 -> 372`).
  - Cross-pool (`cal<=1%`): `crc_ov_nono` AUC `0.8442` ID / `0.8185` OOD (Strict `67.40` ID / `49.35` OOD); `mc5` `0.8028 / 0.7368` (`67.73 / 49.34`); `def2` `0.7799 / 0.7261` (`68.70 / 47.85`); `def3` `0.7773 / 0.6997` (`68.59 / 45.61`).
  - Head Width (`mean_net_credit_per_gold`, `mean_auc`): `baseline_256_128` (`1.02M`, **0.3042**, `0.9140`) beat `gradual_768_256` (`2.76M`, `0.2993`, `0.9162`), `linear_1` (`200K`, `0.2441`, `0.9064`), and `spanner_512` (`1.77M`, `0.2343`, `0.9118`).
  - `LoRADualDPO` (`+820K` params, `beta in {0.5, 1.0, 2.0}` vs Entityness-only `65.88` ID / `45.91` OOD Strict, AUC `0.9349 / 0.8931`): `beta=0.5` dropped Strict (`64.38 / 45.53`, slight MUC/Net uptick `547.7 / 28.6` vs `538.2 / 20.4`); `beta=1.0, 2.0` hurt both F1 (`61.82-61.94` ID, `44.27-44.41` OOD) and Net credit (`443-452` ID, `12.3-13.4` OOD).
- Verdict & Takeaway: MIXED. Keep `A3_LoRA_SpanOnly` (`256->128`, later superseded by `L2` v2); reject alternate head widths and `LoRADualDPO`.
- Artifacts: Kept `LORA_ENTITYNESS_CROSS_POOL.json` & `lora_entityness.py`; deleted v1 `.pt`, head-width & DPO scripts/JSONs, baseline JSON.

### Wave 3: Blind-Cluster Neural NMS MLPs (P1/P2, Synthetic Phase 2, Exact-Priority 3x)
- Scope: Test whether filtering before clustering (`P1_span_filter` vs `P2_cluster_gate`) and scoring clusters with Residual/Scratch MLPs beats `GreedyNMS` on `crc_ex_nono`.
- Key Numbers (`crc_ex_nono`, `cal<=1%`):
  - **Key Ordering Win**: `P1_span_filter + GreedyNMS` beat `NMS -> LoRA`: `val400` `Net +557.85` (`+0.4291/sp`, `Ex=789, FP=325, n=1,300`) vs `NMS -> LoRA` (`+526.94`, `+0.3909/sp`, `Ex=796, FP=364, n=1,348`); `lsf200_test` `Net +35.30` (`+0.0992/sp`, `Ex=157, FP=147, n=356`) vs `+26.01` (`+0.0699/sp`).
  - `P2_cluster_gate + GreedyNMS`: much worse (`val400` `Net +407.17`, `+0.2783/sp`; `lsf200_test` `Net +7.88`, `+0.0208/sp`).
  - Neural NMS MLPs vs `P1 + GreedyNMS`: best (`ResidualMLP overlap_pairwise_bce`) barely moved (`lsf200_test` `Net +38.02`, `+0.1074/sp`, `Ex=158`; `val400` `Net +561.78`, `+0.4338/sp`, `Ex=782`, **-7 Exact**).
  - Synthetic Phase 2 (`S2_synth_natural`, `S3_synth_hard_neg`): identical/worse than `S1_real_only` (`+35.30` OOD / `+557.85` ID).
  - Exact-Priority 3x (`S4` vs `S1`): multi-exact `Exact@1` mixed (`val400` `80.7% -> 81.2%`; `lsf200_test` `71.4% -> 70.5%`). Both trailed raw GreedyNMS on `val400` (`82.4%`).
- Verdict & Takeaway: MIXED. Keep the `P1_span_filter` pre-filtering utility (moved to `advanced_nms.py`); delete all Neural NMS MLPs, synthetic runs, and exact-priority variants.
- Artifacts: Deleted (`neural_nms.py`, 3 `.pt`, 4 scripts, 4 JSONs).

### Wave 4: Zero-Train & Global Decoders + QFL Continuous IoU
- Scope: Compare MBR-NMS, Harnessed Greedy, Global DP-NMS (`nono * ent`, Weighted Interval Scheduling), Soft-NMS, MWIS, and QFL continuous-IoU Entityness loss.
- Key Numbers (`crc_ex_nono`, `P1_span_filter` base):
  - `ADVANCED_GREEDY_NMS_BENCHMARK`: MBR-Pure dropped Exact sharply (`val400` `789 -> 655`, `Net 557.85 -> 476.83`); Harnessed Greedy was flat/slightly worse (`val400` `789 -> 782`, `Net 555.07`).
  - `DP_NMS_PARETO_SWEEP` (`crc_ex_nono`): `p=0.30` raised `val400` `Net +557.85 -> +601.56` (`+0.4963/sp`, Strict `66.35 -> 67.26`, `Ex=789 -> 770`, `FP=325 -> 261`) and `lsf200_test` `Net +35.30 -> +42.70` (`+0.1286/sp`, Strict `47.12 -> 47.34`, `Ex=157 -> 151`, `FP=147 -> 132`). On `crc_ov_nono` `p=0.30`: `val400` `+0.5087/sp` (Strict `67.77`, `Ex=772`), `lsf200_test` `+0.2064/sp` (Strict `48.97`, `Ex=138`).
  - `ZERO_TRAIN_DECODERS_EARLY_CHECK`: `soft_nms_best_net` (`val400` `+0.5700/sp`, `Ex=743`, `-46` vs P1; `lsf200_test` `+0.4466/sp`, `Ex=105`, `-52`) and `mwis_s1_cal` (`val400` `+0.5567/sp`, `Ex=755`; `lsf200_test` `+0.4334/sp`, `Ex=120`) slash FPs aggressively at substantial Exact recall cost.
  - `QFL_IOU_EARLY_CHECK`: continuous-IoU entityness AUC dropped to `0.8414` ID / `0.8230` OOD (vs `0.9352 / 0.8936` binary BCE) and dropped `-10` ID / `-4` OOD Exact vs NMS ceiling at `cal<=1%`.
- Verdict & Takeaway: MIXED. Keep `advanced_nms.py` & DP-NMS sweep JSON (high `Net/Span` lever); reject MBR, Harnessed Greedy, and QFL continuous IoU.
- Artifacts: Kept `advanced_nms.py`, `run_advanced_nms_ablation.py`, `run_dp_nms_pareto_sweep.py`, and their 2 JSONs; deleted QFL & zero-train stub/JSONs.

### Wave 5: Literature Deep-Dive (6 SpanNER-Family Papers)
- Scope: Read and summarize `SpanNER` (ACL 2021), `SpanBERT` (TACL 2020), `FastSpanNER` (ICNLP 2023), `SmartSpanNER` (EMNLP 2023), `SwaGNER` (CIKM 2025), and `AGPNer` (TIST 2027) into actionable Stage-1.5 / Stage-1 hypotheses.
- Verdict & Takeaway: KEPT. Grounded Waves 6 and 7. Nesting-specific and head-only shortcuts were noted as lower fit for flat LSF spans.
- Artifacts: Kept `Paper-refactored/papers/` (`LITERATURE_DEEP_DIVE.md`, `summaries/01..06_*.md`); moved the 6 publisher PDFs out to parent workspace `papers_reference/` for clean sharing.

### Wave 6: Spec 011 — Stage-1.5 Paper-Backed Upgrades (US1–US5)
- Scope: Fresh MPS ablations (`33.16 min`, `0` API calls) testing 5 literature upgrades on top of `crc_ex_nono` (`cal<=1%`).
- Key Numbers (`val400 = 1,021` GT, Raw `955` / NMS `803`; `lsf200_test = 251` GT, Raw `202` / NMS `164`):
  - **US4 Hygiene (`none` vs `L1` vs `L2`)**: `L2` removed `100%` of illegal cuts (`838 -> 0` ID, `173 -> 0` OOD) with **0 Exact lost**. On `Top-2` (`cal<=1%`), `L2` cut `68` ID / `25` OOD FPs and improved `Net/Span` (`-0.1738 -> -0.1489` ID, `-0.3109 -> -0.2828` OOD).
  - **US1 `A2SL` (AGPNer), US2 Boundary Heads (SmartSpanNER/SwaGNER), US3 External Boundaries & Attn Pool (SpanBERT)**: ALL returned `winners_by_mode: {post_nms: null, raw_prenms: null}` — failed strict dual-split acceptance gates.
  - **US5 `L2` + Retrained `LoRA v2` vs `IntraClusterAxialRanker` (`+1.61M` params)**: `L2` `LoRA v2` alone beat v1 (`val400`: `n=1,333`, `Ex=792`, `FP=353`, `Net +534.21`, `+0.4008/sp`, Strict `65.76`; `lsf200_test`: `n=366`, `Ex=161`, `FP=154`, `Net +31.41`, `+0.0858/sp`, Strict `47.33`). Adding `Axial Top-1` hurt BOTH splits (`val400`: `Ex=780` [-12], `Net +528.67`, Strict `64.23`; `lsf200_test`: `Ex=157` [-4], `Net +30.12`, Strict `46.03`).
- Verdict & Takeaway: MIXED. **Adopted `L2` hygiene + `best_lora_entityness_v2.pt` (`0` extra params)**; rejected US1/US2/US3/US5 additions.
- Artifacts: Kept `best_lora_entityness_v2.pt`, `run_stage15_hygiene_benchmark.py`, `_stage15_common.py`, `STAGE15_US4_HYGIENE.json`; deleted US1/US2/US3/US5 scripts & JSONs.

### Wave 7: Stage-1 `ModernBertSpanNERV2` Retraining
- Scope: Retrain Stage-1 BioClinical-ModernBERT-large with paper-backed upgrades (`train240`, `20` epochs).
- Key Numbers:
  - Cold-start full-combo (`word_level + start_and_end + length_downsample + attn_pool + focal`): exploded raw volume (`4,653` OOD / `14,834` ID) and crashed `Def 3@0.50` Strict F1 (`59.33` ID [**-9.21** vs `68.54`], `45.87` OOD [**-1.30** vs `47.17`]).
  - Run 1 (`Word-Level Only`, BIO warm-start, `38.2 min`): hit `0` illegal cuts (vs `838` ID / `173` OOD) and cleaner matched-volume NMS clusters, but lost `Def 3@0.50` F1 on BOTH splits: `val400` `66.67 / 82.44 / 83.34 / 84.39 / 83.42` (`-1.87` Strict, `Ex=674` vs `714`); `lsf200_test` `40.83 / 54.78 / 56.66 / 56.66 / 56.70` (`-6.34` Strict, `Ex=79` vs `96`).
- Verdict & Takeaway: REJECT (for Stage-1 replacement). `L2` hygiene already removes illegal cuts for free without sacrificing `Def 3` recall.
- Artifacts: Kept reusable harness (`stage1_spanner_v2.py`, `train_stage1_spanner_v2.py`); deleted all 3 model dirs (`4.5 GB`) & 3 JSONs.

### Wave 8: GLiNER 2.5 Benchmark (`fastino/gliner2.5-base-v1`, `193.6M`)
- Scope: Test whether a span-free pre-trained extractor with guideline-engineered descriptions beats `ModernBertSpanNER` (`Def 3@0.50`) zero-shot and after `train240` fine-tuning (`41.2 min` total MPS; `70/3,056` train and `26/1,021` val unalignable BRAT spans excluded from loss only, evaluated on 100% unmodified gold).
- Key Numbers (5-way F1):
  - Zero-shot (`@0.50`): Engineered descriptions beat bare labels strongly — `val400` `36.75 / 51.69 / 52.65 / 58.65 / 52.72` vs `31.66` Strict (`+5.09`); `lsf200_test` `28.90 / 41.28 / 41.94 / 45.80 / 41.84` vs `25.56` (`+3.34`).
  - Fine-tuned `train240` **`lsf200_test` (OOD)**: `@0.50` `56.69 / 67.57 / 68.28 / 68.99 / 68.33` (`n=190`, `Ex=125`, `ov=0`, `ill=0`) — **+9.52 Strict / +5.65 MUC-7 / +5.25 Neutral** vs `ModernBertSpanNER` (`47.17`). At `@0.20`: `57.09 / 70.08 / 70.87 / 71.26 / 70.87` (`n=257`, `Ex=145`).
  - Fine-tuned `train240` **`val400` (ID)**: `@0.50` `65.07 / 79.18 / 80.29 / 82.64 / 80.42` (`n=977`, `Ex=668`, `ov=1`, `ill=0`) — **-3.47 Strict** vs `ModernBertSpanNER` (`68.54`, `Ex=714`). At `@0.20`: `63.17` Strict (`n=1,135`, `Ex=703`).
- Verdict & Takeaway: KEEP (OOD Champion). Best out-of-domain Stage-1 extractor so far with zero illegal cuts and virtually zero overlaps; honest ID gap remains.
- Artifacts: Kept `run_gliner25_benchmark.py` and `STAGE1_GLINER25_BENCHMARK.json`; moved `models/gliner25_base_train240/best/` (`746 MB`) to parent workspace `models/gliner25_base_train240/` to keep `Paper-refactored/` lightweight & shareable; deleted 4 duplicate epoch/final checkpoints (`2.98 GB`).

## Do-Not-Repeat Graveyard

- Replacing GreedyNMS with `PointwiseSpanMLP` Top-1, Top-3, or Ranker-NMS (Wave 1)
- Alternate LoRA head widths (`linear_1`, `spanner_512`, `gradual_768_256`) over `baseline_256_128` (Wave 2)
- `LoRADualDPO` boundary ranking on top of Entityness (Wave 2)
- `P2_cluster_gate` (cluster-level gating instead of per-span `P1_span_filter`) (Wave 3)
- Learned Neural NMS MLPs, synthetic hard-negative augmentation, and 3x exact-priority weighting (Wave 3)
- Pure MBR-NMS, Harnessed GreedyNMS, and QFL continuous-IoU Entityness loss (Wave 4)
- Spec 011 `A2SL` loss, joint start/end boundary heads, SpanBERT external boundaries/attn-pooling, and `IntraClusterAxialRanker` Top-1 (Wave 6)
- Cold-start `ModernBertSpanNERV2` with focal loss + length downsampling, or Word-Level-Only retraining to fix illegal cuts (Wave 7)
- Zero-shot GLiNER 2.5 with bare category names instead of guideline descriptions (Wave 8)

## Untried / Open Next Candidates

1. **GLiNER 2.5 -> Stage-2 `10-Card` end-to-end eval** (both `lsf200_test` and `val400`) to test whether clean zero-overlap OOD spans boost final pipeline F1 and lower Stage-2 API cost.
2. **Stage-1 Ensemble / Hybrid (`GLiNER 2.5` + `ModernBertSpanNER` + `L2` hygiene)** to combine GLiNER's OOD generalization (`56.69`) with ModernBERT's ID strength (`68.54`).
3. **GLiNER 2.5 training/data tuning** (longer/different schedule, `label_descriptions` tweaks, fixing/aligning the `70` BRAT whitespace-splitter edge spans, or larger `gliner2.5` backbone if available).
4. **End-to-end Stage-2 evaluation of `L2` + `P1_span_filter` + DP-NMS (`p=0.10..0.30`)** to measure whether higher Stage-1.5 `Net/Span` translates to better final Stage-2 F1 and fewer wasted LLM calls.
5. **Final locked `test400` evaluation** once a single Stage 1 + 1.5 + 2 recipe is frozen.

## Cleanup Ledger (2026-12-21)

Before cleanup: `8.1 GB`. Deleted after writing and verifying this file:
- Root duplicate PDFs (3), `.DS_Store` (2), 0-byte stub scripts (2): `~3.8 MB`
- Redundant GLiNER 2.5 checkpoints (`checkpoint-epoch-{8,9,10}`, `final`, `logs`): `~2.98 GB`
- Non-winning `ModernBertSpanNERV2` checkpoints (`stage1_spanner_v2_train240`, `stage1_spanner_v2_sp005_train240`, `stage1_v2_run1_wordlevel_train240`): `~4.5 GB`
- Superseded `best_lora_entityness_spanonly.pt` + early `outputs/`: `~3.9 MB`
- Deleted `neural_nms.py`, 3 `best_neural_nms_*.pt`, 10 rejected ablation scripts, and 16 distilled JSON reports: `~5.5 MB`
- Shareability cleanup (`2026-12-21`): Moved `gliner25_base_train240/best/` (`746 MB`) to workspace `models/` and 6 PDFs (`10 MB`) to workspace `papers_reference/`; bundled 6 BRAT splits inside `data/` (`4.7 MB`); added `.env.example` & `.gitignore`; removed all local absolute machine paths.
