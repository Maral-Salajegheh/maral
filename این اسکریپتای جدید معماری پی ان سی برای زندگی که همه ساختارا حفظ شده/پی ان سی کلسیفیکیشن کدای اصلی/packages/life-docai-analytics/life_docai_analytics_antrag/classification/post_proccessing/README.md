# post_processing

SST assignment for special Antrag SSTs (E00, A01, AMB, AMU, AME, AMD, AOR, AMW) on top of the PnC model.
New batches are **prediction only** – nothing here trains a model.

The decision unit is the **stack**: a stack of a special SST is almost always one document.
A stack gets an SST from Data Matrix fields (Technikblatt) and OCR regex signals; without a matching rule it stays `A00`.
All rules and the full regex text: [`sst_rules_and_signals.md`](sst_rules_and_signals.md).

## Files

| File | Purpose |
|---|---|
| `datamatrix.py` | Shared core: read Data Matrix codes, split a stack into Technikblätter, decode each, `tb_status`, contract fields. No `main`. |
| `datamatrix_signals.py` | Data Matrix result per stack (TB status, `kzbAV`, `mandantId`, …) |
| `email_pages.py` | Email page selection (email, letter, continuation with evidence), used by `sst_signals.py`; also writes it per page with the reason |
| `sst_signals.py` | OCR regex signals per stack; E00/A01 phrases on the email pages |
| `sst_rules.py` | Rules → predicted SST per stack, scores against the Snowflake SST |
| `special_sst_check.py` | Model check: page classes, document boundaries, stack types per SST |
| `tb_datamatrix_check.py` | Validation of the decoder per document against `sfdoc_class` |

## Requirements

Before these steps the batch must have gone through mapping, download/render, OCR/CLIP and the model run in
`training` (`prepare --no-splits`, `precompute_features --predict-only`, `predict_stage2 --predict-only`).

## Run (from the project root, in this order)

**1. Data Matrix per stack**
```
pixi run -e dev python -m life_docai_analytics_antrag.classification.post_processing.datamatrix_signals --batch-id <batch_id> --workers 64
```

**2. OCR signals per stack**
```
pixi run -e dev python -m life_docai_analytics_antrag.classification.post_processing.sst_signals --batch-id <batch_id> --samples 0
```

**3. Rules → SST per stack** (needs 1 and 2)
```
pixi run -e dev python -m life_docai_analytics_antrag.classification.post_processing.sst_rules --batch-id <batch_id>
```

**Optional – model check**
```
pixi run -e dev python -m life_docai_analytics_antrag.classification.post_processing.special_sst_check --batch-id <batch_id> --predictions <predict_stage2 CSV>
```

**Optional – email pages per page with the reason (to check them)**
```
pixi run -e dev python -m life_docai_analytics_antrag.classification.post_processing.email_pages --batch-id <batch_id>
```

**Optional – decoder validation**
```
pixi run -e dev python -m life_docai_analytics_antrag.classification.post_processing.tb_datamatrix_check --batch-id <batch_id>
```

Long runs: start with `nohup … > <log> 2>&1 &`. Steps 1 and 2 cache per page and continue after an interruption.

## Options

| Option | Script | Meaning |
|---|---|---|
| `--workers` | `datamatrix_signals` | Processes for reading (default 32) |
| `--limit-stacks N` | `datamatrix_signals`, `sst_signals` | First N stacks only (smoke test) |
| `--save-payloads` | `datamatrix_signals`, `tb_datamatrix_check` | Writes decoded XML to `tb_payloads/` |
| `--label-fixes <csv>` | `sst_rules` | CSV with `stack_id`, `fixed_sst` (labels the business corrected): a second score table, `sst_scores_fixed_labels.json` |
| `--max-continuation N` | `email_pages` | Continuation pages in a row (default 2; still only with evidence) |
| `--samples N` | `sst_signals` | Writes N email texts per group to `email_samples.csv` (default 30, `0` = off) |

⚠️ `tb_payloads/` and `email_samples.csv` contain **personal data**. Keep them in the batch folder; do not commit or share.

## Outputs (`results/<batch_id>/`)

| Folder | File |
|---|---|
| `datamatrix/` | `tb_stack_status.csv` |
| `email_pages/` | `email_pages.csv` (selected pages), `email_page_audit.csv` (all pages with `kind`, `selected`, `reason`) |
| `sst_signals/` | `stack_signals.csv` (with `email_pages`: email pages as `MID:pdf_page`) |
| `sst_rules/` | `stack_sst.csv` (`mids`, `stack_id`, `sst`, `true_sst`, `predicted_sst`, `rule`) |
| `special_sst_check/` | metrics and stack types |

Caches (in `classification_output/`): `datamatrix_texts.jsonl`, `datamatrix_fallback.jsonl`, `ocr_text.jsonl`.

## Planned

An LLM fallback for the intent of the email (E00 / A01), only for stacks with an email page where no rule decided,
after the rules are final with the business. Design: [`sst_rules_and_signals.md`](sst_rules_and_signals.md), section 7.