# Results

Models predict whether an appeal ends in a reduction. The main metric is average precision (AP). Random guessing scores the share of appeals that got a reduction, which is 0.162 on the 2025 test. Temporal means training on 2021 to 2023 and validating on 2024. Random means mixing 2021 to 2024 and splitting 75/25, keeping each property and appeal case on one side. Every model picked its settings and cutoff on validation and was then tested once on 2025.

## 2025 test

All models use the 16 features (the original 6 plus history and sales).

| Model | Split | Test AP | 95% interval | Precision | Recall | Error |
|---|---|---|---|---|---|---|
| Logistic regression | Temporal | **0.275** | 0.263 to 0.289 | 0.411 | 0.113 | 17.0% |
| Logistic regression | Random | **0.277** | 0.266 to 0.290 | 0.306 | 0.270 | 21.7% |
| XGBoost | Temporal | 0.258 | 0.238 to 0.284 | 0.278 | 0.313 | 24.3% |
| XGBoost | Random | 0.262 | 0.240 to 0.289 | 0.303 | 0.208 | 20.6% |
| Random forest | Temporal | 0.273 | 0.253 to 0.298 | 0.292 | 0.240 | 21.7% |
| Random forest | Random | 0.270 | 0.250 to 0.294 | 0.283 | 0.284 | 23.2% |

## Validation

Baseline AP is 0.211 for temporal validation and 0.246 for random validation, so compare models within a split.

| Model | Split | Validation AP | Cutoff | Precision | Recall | Error |
|---|---|---|---|---|---|---|
| Logistic regression | Temporal | 0.278 | 0.395 | 0.336 | 0.255 | 26.4% |
| Logistic regression | Random | 0.374 | 0.299 | 0.385 | 0.376 | 30.2% |
| XGBoost | Temporal | 0.346 | 0.386 | 0.385 | 0.285 | 24.7% |
| XGBoost | Random | 0.508 | 0.452 | 0.578 | 0.307 | 22.6% |
| Random forest | Temporal | 0.319 | 0.415 | 0.349 | 0.290 | 26.5% |
| Random forest | Random | 0.499 | 0.378 | 0.545 | 0.370 | 23.1% |

## Significance

From `src/evaluate.py`, a paired bootstrap on the 2025 test with 1000 samples. Each sample redraws groups of linked appeals with replacement and scores every model on the same sample. A gap is significant when its 95% interval stays above 0.

| Comparison | Gap | 95% interval | Significant |
|---|---|---|---|
| Logistic regression (random) vs Logistic regression (temporal) | +0.002 | -0.006 to +0.010 | No |
| Logistic regression (random) vs Random forest (temporal) | +0.004 | -0.015 to +0.021 | No |
| Logistic regression (random) vs Random forest (random) | +0.007 | -0.011 to +0.023 | No |
| Logistic regression (random) vs XGBoost (random) | +0.015 | -0.007 to +0.033 | No |
| Logistic regression (random) vs XGBoost (temporal) | +0.019 | -0.001 to +0.036 | No |
| Logistic regression (temporal) vs Random forest (temporal) | +0.001 | -0.019 to +0.021 | No |
| Logistic regression (temporal) vs Random forest (random) | +0.005 | -0.016 to +0.024 | No |
| Logistic regression (temporal) vs XGBoost (random) | +0.013 | -0.013 to +0.035 | No |
| Logistic regression (temporal) vs XGBoost (temporal) | +0.017 | -0.005 to +0.036 | No |
| Random forest (temporal) vs Random forest (random) | +0.003 | -0.004 to +0.011 | No |
| Random forest (temporal) vs XGBoost (random) | +0.011 | -0.002 to +0.022 | No |
| Random forest (temporal) vs XGBoost (temporal) | +0.015 | +0.005 to +0.024 | **Yes** |
| Random forest (random) vs XGBoost (random) | +0.008 | -0.003 to +0.016 | No |
| Random forest (random) vs XGBoost (temporal) | +0.012 | -0.001 to +0.023 | No |
| XGBoost (random) vs XGBoost (temporal) | +0.004 | -0.011 to +0.018 | No |

## Key takeaways

All models beat random guessing, but modestly, with the best test AP about 1.7 times the baseline. Every model's 95% interval is well above the 0.162 baseline, so all six are significantly better than random. XGBoost led on temporal validation, but on 2025 logistic regression and random forest both scored higher and logistic regression barely dropped from validation to test. Most of the gaps between models are not statistically significant. The only significant one is random forest over XGBoost on the temporal split, and with 15 comparisons that result should be treated with some caution. Temporal and random training also made no significant difference for any model. The new features raised logistic regression's test AP from 0.204 to 0.275 and XGBoost's from 0.248 to 0.258. Random validation overstated every model's real performance on 2025. An earlier random split that only grouped by property leaked shared appeal cases and inflated validation AP to 0.534, which keeping whole cases together fixed.

The cutoff is the score above which a model flags an appeal, chosen on validation to favor precision (F0.5). Precision is how often a flag is right and recall is the share of real reductions flagged. Always guessing "no reduction" gives 16.2 percent error on 2025, so error is not a useful comparison here.

## Original 6 features

Results from before the history and sales features. The XGBoost rows are from our runs of `src/boosted_trees.py`. The logistic regression row is from a teammate's run of an earlier version, with validation and test from separate runs (test cutoff 0.329).

**2025 test**

| Model | Split | Test AP | Precision | Recall | Error |
|---|---|---|---|---|---|
| Logistic regression | Temporal | 0.204 | 0.368 | 0.154 | 18.0% |
| XGBoost | Temporal | 0.248 | 0.304 | 0.253 | 21.5% |
| XGBoost | Random | 0.258 | 0.280 | 0.367 | 25.5% |

**Validation**

| Model | Split | Validation AP | Cutoff | Precision | Recall | Error |
|---|---|---|---|---|---|---|
| Logistic regression | Temporal | 0.277 | 0.341 | 0.425 | 0.173 | not reported |
| XGBoost | Temporal | 0.289 | 0.368 | 0.321 | 0.254 | 27.1% |
| XGBoost | Random | 0.397 | 0.323 | 0.419 | 0.363 | 28.1% |
