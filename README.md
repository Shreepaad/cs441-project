# AppealAssist

## Project overview

AppealAssist is a binary-classification project using Cook County
property-tax assessment appeal records. The goal is to estimate, from
information available when an appeal is filed, whether the final
certified total assessed value is lower than the initially mailed total
assessed value.

**Target definition**

-   `1` --- `certified_tot < mailed_tot` (a reduction)
-   `0` --- `certified_tot >= mailed_tot` (no reduction)

This is a prediction of a historical outcome among properties that were
appealed. It does **not** estimate what would have happened if a
property owner had not filed an appeal, and it is not a guarantee of
savings or a recommendation to appeal. A reduction in assessed value
also does not automatically imply an equivalent reduction in property
taxes.

## Data source and retrieval

The project uses the public Cook County Assessor Appeals dataset:

-   Dataset: Cook County Assessor Appeals
-   Socrata dataset ID: `y282-6ig3`
-   API endpoint:
    <https://datacatalog.cookcountyil.gov/resource/y282-6ig3.json>
-   Download script: `src/data_download.py`

The downloader requests records one tax year at a time and writes
Parquet files under `data/cache/`. It retrieves records in batches of
10,000, retries failed requests, and stores intermediate batch files so
an interrupted year can resume. If a completed yearly Parquet file
already exists, the script skips that year unless `--force` is supplied.

### Current download status

The team has downloaded:

-   **2021--2023:** training data
-   **2024:** validation data
-   **2025:** reserved as the final held-out test set; do not use it for
    feature selection, model tuning, threshold selection, or other
    development decisions.

Expected cached files after the current downloads:

``` text
data/cache/
├── appeals_2021.parquet
├── appeals_2022.parquet
├── appeals_2023.parquet
└── appeals_2024.parquet
```

The 2025 file should be downloaded only when the team is ready for the
final evaluation:

``` bash
python -u src/data_download.py --years 2025
```

### Re-running downloads

Run commands from the repository root (`AppealAssist/`):

``` bash
# Install project dependencies
python -m pip install -r requirements.txt

# On Mac, install this for XGBoost
brew install libomp

# Download training years
python -u src/data_download.py --years 2021 2022 2023

# Download validation year
python -u src/data_download.py --years 2024

# Download the final test year only at final evaluation
python -u src/data_download.py --years 2025

# Inspect cached files
ls -lh data/cache/
```

To intentionally redownload a year and discard its partial batch cache:

``` bash
python -u src/data_download.py --years 2024 --force
```

Do not use `--force` unless a fresh download is intended. The script's
cache is local to each team member; teammates should run the downloader
themselves rather than expect the Parquet files to be present in the
repository.

## What the downloaded records contain

The downloader selects the following fields from the public dataset:

  Field                                              Meaning / role in the project
  -------------------------------------------------- -----------------------------------
  `pin`                                              Property identification number
  `year`                                             Tax year
  `class`                                            Property class
  `township_code`                                    Township code
  `case_no`                                          Appeal case number
  `hearing_type`                                     Hearing type
  `subkey`                                           Appeal subkey
  `appeal_type`                                      Appeal type
  `status`                                           Record / appeal status
  `mailed_bldg`                                      Mailed building assessed value
  `mailed_land`                                      Mailed land assessed value
  `mailed_tot`                                       Mailed total assessed value
  `certified_bldg`                                   Certified building assessed value
  `certified_land`                                   Certified land assessed value
  `certified_tot`                                    Certified total assessed value
  `change`                                           Dataset-provided change indicator
  `reason_code1` / `reason_code2` / `reason_code3`   Reason codes
  `reason_desc1`                                     First reason description
  `agent_code`                                       Agent code
  `agent_name`                                       Agent name
  `row_id`                                           Dataset row identifier

The raw API response is stored as Parquet, not CSV. Parquet is a
columnar format that is generally smaller and faster to load for this
workflow. The downloader converts returned values to strings so the raw
cached records preserve the API values consistently; preprocessing
should explicitly convert numeric fields before calculations or
modeling.

The dataset also contains fields that should not be used as model inputs
because they are unavailable at filing time or reveal information from
after the appeal outcome.

## Data handling, privacy, and repository rules

The source dataset is publicly available, but public availability does
not mean every field belongs in a model or should be copied into every
shared artifact.

1.  **Do not commit downloaded data.** Keep `data/raw/`, `data/cache/`,
    and `data/processed/` out of Git. The `.gitignore` should include
    these directories.
2.  **Do not commit generated models or outputs** unless the team
    explicitly decides a particular deliverable belongs in version
    control. Keep `models/` and generated `outputs/` ignored by default.
3.  **Do not publish row-level records in the README, slides,
    screenshots, or issue trackers.** Share aggregate counts, metrics,
    and appropriately summarized plots instead.
4.  **Treat identifiers and names carefully.** `pin`, `case_no`,
    `subkey`, `agent_name`, and similar fields can identify properties,
    appeals, or individuals/organizations. Do not use them as predictive
    features in the initial model. Avoid exposing them in examples or
    logs.
5.  **Keep credentials out of the repository.** The current public
    Socrata endpoint does not require a project secret in this script.
    If credentials are added later, store them in environment variables
    or a local ignored `.env` file; never hard-code or commit them.
6.  **Use only the fields needed for the project.** Keep raw source data
    unchanged in the cache; perform cleaning and feature construction in
    separate preprocessing code.
7.  **Check repository status before committing.** Run
    `git status --short` and confirm no downloaded data, temporary
    files, or row-level exports are staged.

Suggested `.gitignore` entries:

``` gitignore
__pycache__/
*.py[cod]
.venv/
venv/
.DS_Store

# Local datasets and intermediate downloads
data/raw/
data/cache/
data/processed/

# Generated artifacts
models/
outputs/

# Local editor settings and secrets
.vscode/
.env
```

## Modeling protocol

The project follows a chronological split to test whether models trained
on earlier years generalize to later years.

  ------------------------------------------------------------------------
  Partition                                Tax years Use
  --------------------- ---------------------------- ---------------------
  Training                                2021--2023 Fit preprocessing and
                                                     models

  Validation                                    2024 Compare models, tune
                                                     settings, and select
                                                     a classification
                                                     threshold

  Final test                                    2025 One final evaluation
                                                     after development
                                                     decisions are
                                                     complete
  ------------------------------------------------------------------------

Do not randomly mix years for the primary evaluation. Do not inspect
2025 model performance while making development choices. Where
applicable, check for parcel/appeal groups that could cross partitions
and keep related records together.

### Random split

As a secondary comparison, records from 2021 to 2025 can be pooled and
split at random into 60 percent train, 20 percent validation and 20
percent test. Parcels and appeal cases that appear together stay in the
same split, so no property or case is in both train and test. This needs
all five years downloaded.

``` bash
python src/preprocessing_random.py
python src/boosted_trees.py --random
python src/boosted_trees.py --random --test
```

The split is saved in data/processed/random and the model is saved
separately, so the yearly results are not affected.

### Target and leakage prevention

Create the target from the numeric values:

``` python
df["target"] = (
    pd.to_numeric(df["certified_tot"], errors="coerce")
    < pd.to_numeric(df["mailed_tot"], errors="coerce")
).astype("int8")
```

Before creating the target, remove records without usable `mailed_tot`
or `certified_tot` values and apply the agreed resolved-record criteria.

Do **not** include these fields as predictors:

-   `certified_bldg`, `certified_land`, `certified_tot`
-   `change`
-   `reason_code1`, `reason_code2`, `reason_code3`
-   `reason_desc1`
-   `status` if it reflects resolution or post-filing status
-   `case_no`, `subkey`, `row_id`
-   `agent_code`, `agent_name`

These fields either reveal the outcome, may be determined after filing,
or act as identifiers rather than defensible filing-time predictors. Use
only variables that are available at the point the prediction is meant
to be made. In particular, include `appeal_type` only if the team
confirms it is known at that point.

Initial candidate predictors from the proposal:

-   `mailed_bldg`
-   `mailed_land`
-   `mailed_tot`
-   `class`
-   `township_code`
-   `appeal_type` (only if known at filing)
-   `year`

The dataset's `change` field does not perfectly agree with the numeric
comparison in every record. Therefore, the project target is defined by
`certified_tot < mailed_tot`; do not use `change` as the target or a
predictor.

### Models and evaluation

The planned models are:

-   Regularized Logistic Regression as the baseline model
-   Random Forest as a non-linear comparison
-   XGBoost gradient boosted trees as another non-linear comparison

Use preprocessing pipelines so imputers, encoders, and scalers are
fitted on training data only. Apply the fitted pipeline to validation
and test data without refitting on those partitions.

Primary metric:

-   **Average Precision (AP), also called PR-AUC in the project
    proposal**

Supporting metrics:

-   Precision
-   Recall
-   F1
-   Confusion matrix

Compare model performance against a majority-class baseline. Accuracy
alone is not sufficient, especially when the outcome classes are
imbalanced. Select any decision threshold using the 2024 validation set,
then freeze it before evaluating on 2025.

## Team workflow

1.  Clone or pull the repository.
2.  Create and activate a Python environment if desired.
3.  Install dependencies with
    `python -m pip install -r requirements.txt`.
4.  Run the downloader for 2021--2023 and 2024 using the commands above.
5.  Confirm the four Parquet files exist in `data/cache/`.
6.  Run preprocessing and modeling scripts from the repository root.
7.  Commit code, documentation, and approved aggregate outputs---not
    local data files.
8.  Keep 2025 untouched until the final evaluation.

## Repository layout

``` text
AppealAssist/
├── data/
│   ├── raw/          # Optional raw files; do not commit
│   ├── cache/        # Yearly Parquet downloads; do not commit
│   └── processed/    # Cleaned/model-ready data; do not commit
├── models/           # Saved models; ignored by default
├── outputs/
│   ├── figures/      # Generated figures; ignored by default
│   └── metrics/      # Generated metrics; ignored by default
├── src/
│   ├── data_download.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── requirements.txt
├── .gitignore
├── main.py
└── README.md
```

Some scripts in this layout may still be under development. Check the
repository before assuming every listed script is implemented.

## Important limitations

-   The data contains appealed properties only. The model cannot
    estimate the causal effect of filing an appeal compared with not
    filing.
-   A predicted reduction in assessed value is not a prediction of the
    exact tax-bill reduction.
-   Historical patterns can change across tax years. The chronological
    2025 test is intended to measure performance on a later year, not
    guarantee future performance.
-   Group appeals and repeated parcel records require care when
    splitting data and interpreting metrics.
-   A model's probability is an estimate based on historical data, not a
    guarantee for an individual appeal.