# AppealAssist

Predicts whether a Cook County property-tax appeal ends in a reduction (`certified_tot < mailed_tot`) using information available when the appeal is filed. Results are in [RESULTS.md](RESULTS.md).

## Data

Public Cook County Assessor datasets, downloaded through the Socrata API:

- Appeals (`y282-6ig3`): one row per appeal, 2021 to 2025
- Assessed values (`uzyt-m557`): used for value history and neighborhood features
- Parcel sales (`wvhk-k5uv`): used for sale price features

Downloaded data and trained models are not committed (`data/` and `models/` are ignored).

## Splits

- **Temporal (main):** train 2021 to 2023, validate 2024, test 2025
- **Random:** 2021 to 2024 split 75/25, keeping each property and appeal case on one side; test 2025

Models are tuned and their cutoffs are chosen on validation. 2025 is used once for the final test.

## Running

Run from the repo root:

```bash
pip install -r requirements.txt
brew install libomp   # Mac only, for XGBoost

# Download data
python src/data_download.py --years 2021 2022 2023 2024 2025
python src/download_assessed_values.py
python src/download_sales.py

# Build splits
python src/preprocessing.py --split temporal
python src/preprocessing.py --split random

# Train on validation (add --test to evaluate the saved model on 2025)
python src/logistic_regression.py --split temporal
python src/logistic_regression.py --split random
python src/boosted_trees.py --split temporal
python src/boosted_trees.py --split random
python src/random_forest.py --split temporal
python src/random_forest.py --split random

# Significance test and figures
python src/evaluate.py
python src/plot_ap_intervals.py
python src/plot_pr_curves.py
```

Add `--original` to any model script to use only the original 6 features.

## Limitations

- The data only covers appealed properties, so the model can't say what would happen without an appeal.
- A lower assessed value doesn't mean an equal drop in the tax bill.
- Patterns shift between years, so the cutoff should be re-tuned each year.
