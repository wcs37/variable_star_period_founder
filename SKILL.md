---
name: lightcurve-feature-classify-refine-plot
description: Extract features from astronomical light-curve CSV files, classify sources with trained models, refine periodic candidates, and generate diagnostic plots. Use when the user wants end-to-end processing from raw light curves to features, class predictions, period results, resumeable batch outputs, and plot images.
---

# Lightcurve Feature Classify Refine Plot

## Purpose

Use this skill for an end-to-end astronomy light-curve workflow:

- input one or more light-curve CSV files
- extract multi-band features
- run model classification
- refine periodic candidates
- backfill missing filter features when needed
- write structured result tables
- return one or more diagnostic plots

This skill is written to be public-facing and reusable, but it also documents the current implementation that already exists in this repository.

## Current implementation in this repo

The current implementation is split across two scripts:

- `0260quarter/extract_features_multi_band.py`
- `0260quarter/classify_and_plot.py`

Treat them as two stages of one pipeline:

1. `extract_features_multi_band.py`
   - raw light-curve CSV -> feature table
2. `classify_and_plot.py`
   - feature table -> classification, period refinement, status, plots

## When to use

Use this skill when the user asks for any of the following:

- classify ZTF or similar astronomical light curves
- extract features from raw light-curve CSV files
- compute period-related features
- refine periodic candidates after coarse classification
- generate light-curve or phase-folded plots
- resume an interrupted batch run
- replot existing classification outputs without rerunning the entire pipeline

## Input contract

The preferred raw input is one or more light-curve CSV files.

Minimum required columns per light-curve file:

- `hmjd` or `mjd`
- `mag`
- `magerr`

Optional but strongly preferred columns:

- `band`
- `catflags`
- `ra` / `dec`
- `objectid`
- `field`
- `ccdid`
- `qid`

If `ra` and `dec` are missing, the feature extraction stage can fall back to parsing coordinates from the filename. The current implementation expects one of these filename styles:

- `...raXXX_decYYY...`
- `..._ra_dec_xxx` where the third and second tokens from the end are `ra` and `dec`

## Output contract

The workflow should produce all or most of the following:

- a feature table
- a classification result table
- a catalog with refined period and plotting status fields
- one or more PNG plots

Typical result content:

- `objectid`
- per-band statistical features
- color features
- galactic coordinates `l` and `b`
- predicted class
- per-class probabilities
- refined period metrics
- final status such as `confirmed`, `candidate`, or `ambiguous`
- plot path and plot success flags

## Stage 1: Feature extraction

Primary implementation entrypoints in `0260quarter/extract_features_multi_band.py`:

- `extract_features_from_lightcurve(lightcurve_path)`
- `extract_features_for_selected_sources(index_file, output_csv_path, n_jobs=None)`
- `extract_features_from_sources_csv(sources_csv_path, output_csv_path, lightcurve_root=None, n_jobs=None)`

### Feature extraction behavior

For each available band in `zg`, `zr`, and `zi`, extract these features:

- `nepochs`
- `nFineObs`
- `max_mag`
- `min_mag`
- `amplitude`
- `median_mag`
- `q25_mag`
- `q75_mag`
- `p90_mag`
- `p10_mag`
- `p97.5_mag`
- `p2.5_mag`
- `mean_mag`
- `std_mag`
- `mean_magerr`
- `duration`
- `skew_mag`
- `kurtosis_mag`
- `super_variance_count`
- `peak_count`
- `j_mag`
- `k_mag`
- `abbe`
- `sfi`
- `period_1`
- `power_1`
- `fap_1`
- `ls_sde_top`
- `ls_amplitude_top`

Then add:

- `color_zg_zr`
- `color_zr_zi`
- `color_zg_zi`
- `l`
- `b`

### Feature extraction notes

- `catflags == 0` is treated as the preferred clean subset when available.
- Basic statistics, J/K, Abbe, SFI, and Lomb-Scargle outputs are extracted per band.
- Single-band input is still supported; missing bands are filled with `NaN`.
- If valid `l` and `b` cannot be computed, feature extraction should fail loudly instead of silently writing incomplete rows.

### Feature extraction resume behavior

The current implementation already supports append-style resume:

- if the output CSV already exists, loaded `objectid` values are skipped
- results are appended in batches
- failed rows are not allowed to silently overwrite prior completed rows

This behavior should be preserved in any public or refactored version.

## Stage 2: Classification and plotting

Primary implementation entrypoints in `0260quarter/classify_and_plot.py`:

- `run_prediction_pipeline(df_feat)`
- `precise_period(filepath, class_hint=None)`
- `backfill_missing_filter_features(df, path_map, catalog_path=None)`
- `main()`

### Classification behavior

The current pipeline:

1. loads the feature CSV
2. runs multiple classifiers
3. performs ensemble fusion
4. writes a lightweight prediction resume CSV
5. resumes from prior prediction outputs when possible

The current implementation uses these classifier families:

- `All_XGB`
- `periodic_XGB`
- `1vall_RF`
- `All_ResNet`

The public skill should describe this as "trained classifiers plus ensemble fusion". Do not hard-code a specific model family unless the repo actually requires it.

### Classification outputs

The classification stage should return:

- `ensemble_pred`
- `ensemble_prob_pred`
- per-class probability columns such as `ensemble_prob_*`

If the workflow is interrupted, these columns should be sufficient to resume model prediction without recomputing all rows.

## Stage 3: Period refinement

Use period refinement mainly for periodic classes.

The current implementation in `precise_period()` performs:

- Lomb-Scargle period search
- candidate filtering
- false alarm probability checks
- Fourier fit quality checks
- alias handling
- eclipsing binary `P` versus `2P` disambiguation

Typical refined outputs include:

- `period_precise`
- `phi21_precise`
- `phi12_precise`
- `R21_precise`
- `R2_adj_precise`

The workflow should prefer reusing prior refined values from the existing catalog before recomputing them.

## Stage 4: Backfill missing filter features

Before final status assignment, the workflow may need to backfill missing fields by reopening the original light-curve files.

Current behavior includes recomputing missing values such as:

- `j` / `abbe` / `sfi`-related criteria
- `b`
- `fractional_variability_g`
- periodic support fields needed for class-specific filters

Backfill should only run for rows that truly need it and have a valid light-curve path.

## Stage 5: Plotting

The final stage should generate diagnostic PNG outputs.

Typical plots may include:

- raw light-curve views
- phase-folded plots
- class-oriented diagnostic plots

The current implementation also tracks:

- `class_dir`
- `final_status`
- `png_path`
- `plot_ok`

## Recommended end-to-end workflow

When using this skill, follow this sequence:

1. Confirm whether the input is a raw light-curve CSV, an index CSV, or a source catalog.
2. If the input is raw light curves, run feature extraction first.
3. Save or locate the feature CSV.
4. Run classification and ensemble fusion.
5. Resume previous predictions if resume artifacts already exist.
6. Refine periods only for classes that need it.
7. Backfill only missing features required by downstream filters.
8. Generate plots and write final catalog fields.
9. Return the output paths and at least one representative plot to the user.

## Resume and overwrite rules

Prefer resume-capable execution over full recomputation.

The current repo already supports resume from:

- feature output CSV
- lightweight classification result CSV
- full classification catalog CSV
- existing PNG outputs

Follow these rules:

- reuse existing successful rows whenever possible
- do not purge prior outputs unless the user explicitly wants overwrite behavior
- when replotting only, skip prediction and refinement
- when filter-only reclassification is requested, reuse prior computed fields instead of recomputing all upstream stages

## Parallelism rules

This workflow processes large batches and should keep parallel execution stable and resumable.

Default policy:

- use dynamic load balancing
- use `chunksize=1` when parallelizing task queues in new or refactored code
- default to about `3/4` of CPU resources unless the user requests otherwise
- prefer resumable batch writes over holding all results in memory

Repo-specific note:

- `classify_and_plot.py` already follows the desired dynamic scheduling rule in its refine/backfill pipeline
- `extract_features_multi_band.py` already supports resume and batched writes, but if its multiprocessing is refactored for public reuse, align it to the same `chunksize=1` rule unless there is a measured reason not to

## Important controls in the current repo

These environment variables are important when operating the current implementation:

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
- `ZTF_FORCE_REFINE`
- `ZTF_SKIP_REFINE`
- `ZTF_DEBUG_PLOT`
- `ZTF_FAP_THRESHOLD`

If asked to adjust behavior, prefer environment-variable control before rewriting pipeline logic.

## Public-skill guidance

This skill is intended to be reusable outside this repository.

For public use:

- describe the workflow in terms of "light-curve input -> features -> classification -> refinement -> plots"
- keep model paths, input paths, and output paths configurable
- do not assume a fixed repository layout
- do not assume a single field, quarter, or local filesystem structure
- preserve resume behavior as a first-class feature, not an afterthought

## What to report back to the user

After running this workflow, return a concise result summary containing:

- number of input sources
- number of successfully extracted feature rows
- number of classified rows
- number of periodic rows refined
- whether resume was used
- feature CSV path
- classification result path
- final catalog path
- representative plot path or output plot directory

## Current repo mapping

If operating directly in this repository, the mapping is:

- raw light curves -> `0260quarter/extract_features_multi_band.py`
- features to predictions/refinement/plots -> `0260quarter/classify_and_plot.py`

Use this mapping unless the user explicitly asks to generalize or refactor it.
