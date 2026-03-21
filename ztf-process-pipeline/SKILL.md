---
name: ztf-process-pipeline
description: End-to-end ZTF light-curve processing across this project: feature extraction from CSV or parquet, multi-model classification, period refinement, diagnostic plotting, Gaia crossmatch, and local autoresearch. Use when working on the 0260quarter, 0533quarter, 0881quarter, feature_extract, cross-match-gaia, Period_test_0302, or local_autoresearch workflows.
---

# ZTF Process Pipeline

## Purpose

Use this skill when the user wants to work with this repository as a whole rather than a single script.

This skill helps the agent understand:

- the major directories in the project
- which scripts are the main entrypoints
- how feature extraction, classification, period refinement, plotting, and autoresearch fit together
- which environment variables and resume conventions should be preserved

## Project map

The most important directories are:

- `0260quarter/`
  Main field-260 pipeline for feature extraction, classification, period refinement, and plotting.
- `0533quarter/`
  Field-533 pipeline with a similar structure.
- `0881quarter/`
  Field-881 pipeline with similar structure and period-testing utilities.
- `models/`
  Bundled classifiers and ensemble logic: `All_XGB`, `periodic_XGB`, `All_ResNet`, `1vall_RF`, and `ensemble_predict.py`.
- `feature_extract/`
  Broader feature-extraction workflow, including field scanning and parquet-driven processing.
- `cross-match-gaia/`
  Gaia crossmatch and source-selection utilities.
- `Period_test_0302/`
  Period-method comparison, evaluation, and report scripts.
- `local_autoresearch/`
  Local autoresearch workflow that runs existing classify-and-plot pipelines and evaluates outputs.

## Primary entrypoints

Use these scripts first when the user asks for the corresponding task:

- `0260quarter/extract_features_multi_band.py`
  Extract multi-band features from light-curve CSV data.
- `0260quarter/classify_and_plot.py`
  Run classification, period refinement, status assignment, and plotting.
- `0260quarter/run_predict.py`
  Run prediction only from a feature table.
- `feature_extract/main_entry.py`
  Run the broader field-processing and feature-extraction pipeline.
- `process_field_features.py`
  Process field features from parquet-oriented workflows.
- `local_autoresearch/ztf_local_autoresearch.py`
  Run local autoresearch on top of existing classify-and-plot outputs.

## Core workflow

When the user wants end-to-end processing, think in this order:

1. Acquire or locate light-curve data.
2. Convert or organize raw field data if needed.
3. Extract features.
4. Run classifier inference and ensemble fusion.
5. Refine periods for periodic classes.
6. Backfill required filter features only when needed.
7. Generate plots and summary tables.
8. Run evaluation, comparison, or autoresearch if requested.

## Task routing

Map user requests to the right part of the repository:

- Light-curve CSV to features:
  Prefer `0260quarter/extract_features_multi_band.py`.
- Feature CSV to predictions:
  Prefer `0260quarter/run_predict.py` or the prediction stage inside `0260quarter/classify_and_plot.py`.
- Full classify plus refine plus plot:
  Prefer `0260quarter/classify_and_plot.py`.
- Multi-field or parquet-driven extraction:
  Prefer `feature_extract/` and `process_field_features.py`.
- Gaia crossmatch, source filtering, or metadata preparation:
  Prefer `cross-match-gaia/` and `0260quarter/crossmatch/`.
- Period-method comparison or benchmarking:
  Prefer `Period_test_0302/` and related `period_test` scripts in field directories.
- Local automated evaluation or repeated experiments:
  Prefer `local_autoresearch/ztf_local_autoresearch.py`.

## Important conventions

Preserve these repository conventions unless the user explicitly asks to change them.

### Parallelism

- Default to roughly `3/4` of CPU resources.
- Prefer `ZTF_N_JOBS` and `ZTF_CPU_FRACTION` over hard-coded worker counts.
- When using dynamic task queues in new or refactored code, keep `chunksize=1`.
- Respect the existing BLAS and OpenMP controls such as `ZTF_RESPECT_THREAD_ENV` and `ZTF_BLAS_THREADS`.

### Resume behavior

- Do not recompute completed rows if existing outputs can be resumed.
- Feature extraction should skip `objectid` values already present in the output CSV.
- Classification should resume from lightweight result CSVs or catalog CSVs when available.
- Plotting should skip sources whose PNG outputs already exist unless overwrite behavior is explicitly requested.

### Output handling

- Prefer append-safe or resume-safe writes for large batch runs.
- Keep classification catalogs and lightweight prediction resume files.
- Do not purge old outputs unless the user explicitly requests overwrite or reclassification behavior.

## Important environment variables

Prefer environment-variable control before rewriting pipeline logic.

Common variables in this project include:

- `ZTF_N_JOBS`
- `ZTF_CPU_FRACTION`
- `ZTF_REPLOT_ONLY`
- `ZTF_RECLASSIFY_FILTERS_ONLY`
- `ZTF_OVERWRITE_PNG`
- `ZTF_RESUME_PRED`
- `ZTF_FORCE_PREDICT`
- `ZTF_INCLUDE_CLASSES`
- `ZTF_EXCLUDE_CLASSES`
- `ZTF_STREAM_REFINE_PLOT`
- `ZTF_SKIP_REFINE`
- `ZTF_FORCE_REFINE`
- `ZTF_DEBUG_PLOT`

## Data layout assumptions

Many scripts assume ZTF light-curve files are organized in directories like:

- `ztf_<field>_c<ccdid>_q<qid>_dr23/*.csv`

Common path-resolution patterns:

- `objectid` is often derived from the first token in the CSV filename.
- If no explicit `path` column exists, lookup often depends on `objectid`, `field`, `ccdid`, and `qid`.
- Many field-specific scripts assume server-style data roots under `/data/...`, so prefer configurable paths or environment-variable overrides when adapting code.

## Working style for this project

When modifying or running code in this repository:

- keep changes localized to the relevant field or workflow
- prefer reusing existing helper functions over rewriting major pipeline pieces
- preserve resume logic
- preserve plotting and catalog side effects unless the user requests a dry run or analysis-only path
- keep the specialized field pipelines aligned rather than introducing one-off behavior without reason

## Relationship to the bundled specialized skill

This repository also includes a more focused skill for the main end-to-end light-curve workflow.

Use that specialized skill when the task is specifically:

- raw light-curve CSV to features
- classification
- period refinement
- plot generation

Use this project-level skill when the task is broader and involves:

- choosing among multiple project workflows
- field-to-field pipeline differences
- Gaia crossmatch or upstream source preparation
- benchmarking period methods
- local autoresearch
- repository-wide conventions

## What to return to the user

When helping with this project, summarize results in terms of:

- which workflow or script was used
- which field or dataset was targeted
- whether resume behavior was used
- which outputs were produced
- which environment variables or paths controlled the run
