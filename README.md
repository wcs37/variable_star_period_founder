# Lightcurve Feature Classify Refine Plot

An end-to-end pipeline for astronomical light-curve processing:

- extract multi-band features from raw light-curve CSV files
- classify sources with bundled trained models
- refine periodic candidates
- generate diagnostic plots
- expose the workflow as a Cursor skill

This repository bundles both the `SKILL.md` definition for Cursor and the runtime code and model assets needed to run the pipeline directly.

## Repository Layout

```text
.
├── README.md
├── SKILL.md
└── runtime
    ├── 0260quarter
    │   ├── classify_and_plot.py
    │   └── extract_features_multi_band.py
    └── models
        ├── ensemble_predict.py
        ├── All_XGB
        ├── All_ResNet
        ├── periodic_XGB
        └── 1vall_RF
```

## What Is Included

This repo includes:

- the Cursor skill definition in `SKILL.md`
- feature extraction code in `runtime/0260quarter/extract_features_multi_band.py`
- classification, refinement, and plotting code in `runtime/0260quarter/classify_and_plot.py`
- trained model assets under `runtime/models/`

Large model files are tracked with Git LFS. Make sure Git LFS is installed before cloning or pulling.

## Requirements

Recommended Python version:

- Python 3.10+

Main Python dependencies:

- `numpy`
- `pandas`
- `scipy`
- `matplotlib`
- `astropy`
- `xgboost`
- `torch`
- `joblib`
- `tqdm`

Example installation:

```bash
pip install numpy pandas scipy matplotlib astropy xgboost torch joblib tqdm
```

## Git LFS

This repository stores model weights and large model artifacts with Git LFS.

Install and initialize Git LFS before cloning:

```bash
git lfs install
git clone https://github.com/wcs37/variable_star_period_founder.git
cd variable_star_period_founder
git lfs pull
```

If the repository was already cloned without LFS objects, run:

```bash
git lfs pull
```

## Input Data

The preferred raw input is one or more light-curve CSV files.

Minimum required columns:

- `hmjd` or `mjd`
- `mag`
- `magerr`

Optional but recommended columns:

- `band`
- `catflags`
- `ra`
- `dec`
- `objectid`
- `field`
- `ccdid`
- `qid`

If `ra` and `dec` are not present in the CSV, the feature extraction code can also parse coordinates from supported filename patterns.

## Step 1: Extract Features

The feature extractor supports two modes:

- `sources`: read a source catalog CSV
- `index`: read an objectid/path index CSV

### Mode A: source catalog

```bash
python runtime/0260quarter/extract_features_multi_band.py \
  --mode sources \
  --sources-csv /path/to/sources.csv \
  --lightcurve-root /path/to/lightcurves \
  --output-csv /path/to/features.csv \
  --n-jobs 8
```

Use this mode when your source table contains either:

- a `path` column

or

- `objectid`, `field`, `ccdid`, and `qid`

### Mode B: index CSV

```bash
python runtime/0260quarter/extract_features_multi_band.py \
  --mode index \
  --index-file /path/to/multi_band_index.csv \
  --output-csv /path/to/features.csv \
  --n-jobs 8
```

The extractor supports resume behavior:

- if the output CSV already exists, completed `objectid` rows are skipped
- results are appended in batches

## Step 2: Classify, Refine, and Plot

The bundled classification script still follows the original pipeline structure and expects feature inputs, a model directory, a light-curve root, and an output directory.

At minimum, set these environment variables before running:

```bash
export ZTF_CPU_FRACTION=0.75
export ZTF_N_JOBS=8
```

Current runtime code in this repository:

- feature extraction entrypoint: `runtime/0260quarter/extract_features_multi_band.py`
- classify/refine/plot entrypoint: `runtime/0260quarter/classify_and_plot.py`
- model directory: `runtime/models`

Important note:

- the classification runtime was copied from a project-specific pipeline and still carries assumptions from the original environment
- if you want fully portable command-line execution on another machine, adapt `runtime/0260quarter/classify_and_plot.py` to your local paths and dataset layout before running production jobs

## Output Artifacts

Typical outputs include:

- a feature CSV
- a classification result CSV
- a final catalog CSV with refined period and plotting status columns
- per-class PNG plots

Typical fields include:

- `ensemble_pred`
- `ensemble_prob_pred`
- `ensemble_prob_*`
- `period_precise`
- `phi21_precise`
- `phi12_precise`
- `R21_precise`
- `R2_adj_precise`
- `final_status`
- `png_path`
- `plot_ok`

## Cursor Skill Usage

If you want to use this as a Cursor skill, place this repository's skill definition where Cursor can discover it.

Project-level usage:

- copy `SKILL.md` and the `runtime/` directory into your project's skill folder

Personal usage:

- place the skill in your local Cursor skills directory

The skill is designed around the workflow:

```text
lightcurve CSV -> features -> classification -> period refinement -> plots
```

## Parallelism and Resume Policy

This pipeline is intended for large batch jobs.

Default conventions used in this repository:

- dynamic load balancing
- `chunksize=1` for new or refactored parallel task queues
- roughly `3/4` CPU usage by default
- resume existing outputs whenever possible

## Notes

- This repo focuses on practical reproducibility rather than a polished CLI package.
- The bundled models are repository assets, not dynamically downloaded dependencies.
- For large public releases, check your Git LFS quota before distributing widely.
