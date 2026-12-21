# LSF NER Pipeline: SpanNER + CRC + LoRA Entityness + 10-Card Decision Model

End-to-end, self-contained two-stage biomedical Lifestyle Factor (LSF) NER pipeline.
See [EXPERIMENT_TAKEAWAYS.md](EXPERIMENT_TAKEAWAYS.md) for the living log of every experiment, winning stack, do-not-repeat graveyard, and untried next steps.

```text
Stage 1: BioClinical-ModernBERT-large SpanNER (HF: HamedAdham/bioclinical-modernbert-large-lsf400-spanner)
  -> Stage-1 Filter: Def 1/2/3 | MC5 | CRC (crc_ov_nono, crc_ex_nono, crc_ov_tau, crc_ex_tau, crc_ov_margin)
  -> Stage 1.5: L2 Word-Boundary Hygiene + LoRA Entityness v2 (P1_span_filter) + GreedyNMS / DP-NMS
  -> Stage 2: Decision Model via OpenRouter (default: perplexity/pplx-decider-v1.3:free)
       Prompt modes: 10card (9 LSF cards + O card) | plain_O (9 LSF cards + plain O)
  -> 5-Way NER Evaluation (Strict, MUC-7, Candidate, Boundary, Neutral-Overlap)
```

## Setup & Environment

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=<your key>
```

The default Stage-2 decision model is `perplexity/pplx-decider-v1.3:free` (`https://openrouter.ai/api/alpha/decisions`), called automatically with `OPENROUTER_API_KEY` from `.env` or your environment.

## Repository Layout

- `data/`: Bundled BRAT splits (`.txt` + `.ann`)
  - `data/200Abstracts/{train,val,test}` (out-of-domain LSF-200; `test` = `251` GT spans)
  - `data/400Abstracts/reviewed_balanced/{train,val,test}` (in-domain LSF-400; `val` = `1,021` GT spans; **`test` is strictly locked and never evaluated by scripts**)
- `src/lsf_pipeline/`: Core library modules
  - `stage1_spanner.py`: `ModernBertSpanNER` loader & candidate extractor (with MC5 stats & context embeddings)
  - `stage1_spanner_v2.py`: Reusable V2 SpanNER training harness (`ModernBertSpanNERV2`)
  - `stage1_filters.py`: Stage-1 filters (`def1`, `def2`, `def3`, `mc5`, `crc_*`), `greedy_nms_mc5`, and hygiene filter (`hygiene_filter_candidates`: `none` | `L1` | `L2`)
  - `crc.py`: Finite-sample CRC solver (`calibrate_crc_lambda`), FNR loss matrix, and Conformal Label Shortlists
  - `overlap_ranker.py`: Connected-component clustering, `PointwiseSpanMLP`, `pointwise` / `listwise` / `rrf` scoring, and `greedy_nms`
  - `lora_entityness.py`: Stage-1.5 `A3_LoRA_SpanOnly` (`L2` + `best_lora_entityness_v2.pt`)
  - `advanced_nms.py`: `P1_span_filter`, `dp_weighted_interval_nms`, `compute_mbr_scores`, `compute_harnessed_scores`, and `greedy_select_by_scores`
  - `stage2_decider.py`: OpenRouter / SubQ Decision API client (`perplexity/pplx-decider-v1.3:free` default) + `10card` and `plain_O` payloads
  - `eval_5way.py`: BRAT `.ann` loader, 5-way NER suite, `compute_iou_credit` (`Net/Span` & `Soft/Span`), and Tri-Partite audit
  - `pipeline.py`: End-to-end `LSFPipeline` orchestrator
- `scripts/`: Main pipeline entrypoints (`run_pipeline.py`, `calibrate_crc.py`, `train_lora_entityness.py`, `train_stage1_spanner_v2.py`)
- `experiments/`: Active benchmark & audit scripts (`audit_stage1_raw_vs_greedynms.py`, `run_stage1_filters_benchmark.py`, `run_ranker_vs_nms_ablation.py`, `run_crc_budget_sweep.py`, `run_stage2_prompt_ablation.py`, `run_lora_entityness_cross_pool.py`, `run_stage15_hygiene_benchmark.py`, `_stage15_common.py`, `run_advanced_nms_ablation.py`, `run_dp_nms_pareto_sweep.py`, `run_gliner25_benchmark.py`, `score_preextracted_groups.py`)
- `configs/`: `lsf_category_cards.json` (9 LSF category cards)
- `models/`: `best_pointwise_mlp.pt`, `best_listwise_mlp.pt`, `best_lora_entityness_v2.pt` *(746 MB `gliner25_base_train240` benchmark weights excluded from share bundle)*
- `papers/`: `LITERATURE_DEEP_DIVE.md` + `summaries/01..06_*.md` *(copyrighted PDFs excluded from share bundle)*
- `reports/`: Original `.txt` summaries + 6 surviving-winner JSON reports
- `predictions_test/`: Saved ranker outputs on `val400` (`reviewed_balanced/val`)
- `notebooks/`: `lsf_pipeline_walkthrough.ipynb`

## Usage

### Main Pipeline (`scripts/`)

```bash
# Full pipeline: CRC Overlap -> Greedy NMS -> 10-Card Stage 2 (perplexity/pplx-decider-v1.3:free)
python scripts/run_pipeline.py \
  --txt_dir data/200Abstracts/test \
  --stage1_filter crc_ov_nono \
  --ranker_mode pointwise \
  --selection_mode top1 \
  --stage2_prompt 10card \
  --out_json outputs/predictions.json

# Calibrate CRC threshold on a calibration split
python scripts/calibrate_crc.py \
  --cal_dir data/200Abstracts/val \
  --mode overlap \
  --alpha 0.20
```

### Key Active Experiments (`experiments/`)

```bash
# Stage-1 pool ceiling audit (Raw vs GreedyNMS)
python experiments/audit_stage1_raw_vs_greedynms.py

# L2 Word-Boundary Hygiene benchmark
python experiments/run_stage15_hygiene_benchmark.py

# Global DP-NMS Pareto sweep across crc_ex_nono & crc_ov_nono
python experiments/run_dp_nms_pareto_sweep.py

# GLiNER 2.5 zero-shot + train240 fine-tuning benchmark (requires gliner2)
python experiments/run_gliner25_benchmark.py
```

Note: Stage-1 inference defaults to `HamedAdham/bioclinical-modernbert-large-lsf400-spanner` on Hugging Face Hub (pass `--spanner_dir <local_path>` to use a local copy).
