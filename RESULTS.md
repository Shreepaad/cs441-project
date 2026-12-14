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

## Validation

Baseline AP is 0.211 for temporal validation and 0.246 for random validation, so compare models within a split.

We picked which models to keep from validation AP. XGBoost scored higher than random forest on both splits (0.346 vs 0.319 temporal, 0.508 vs 0.499 random), so we kept XGBoost as the tree model and dropped random forest from the test results. Logistic regression stays as the baseline.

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
| Logistic regression (random) vs XGBoost (random) | +0.015 | -0.007 to +0.033 | No |
| Logistic regression (random) vs XGBoost (temporal) | +0.019 | -0.001 to +0.036 | No |
| Logistic regression (temporal) vs XGBoost (random) | +0.013 | -0.013 to +0.035 | No |
| Logistic regression (temporal) vs XGBoost (temporal) | +0.017 | -0.005 to +0.036 | No |
| XGBoost (random) vs XGBoost (temporal) | +0.004 | -0.011 to +0.018 | No |

## Key takeaways

All models beat random guessing, but modestly, with the best test AP about 1.7 times the baseline. Every model's 95% interval is well above the 0.162 baseline, so all four are significantly better than random. XGBoost led on validation, but on 2025 logistic regression scored higher and barely dropped from validation to test. None of the gaps between models are statistically significant, and temporal and random training made no significant difference for either model. Since AP is tied, we give two options on the temporal split. Logistic regression favors precision (0.411 precision, 0.113 recall) and XGBoost favors recall (0.278 precision, 0.313 recall). We recommend logistic regression since we prioritize precision. The new features raised logistic regression's test AP from 0.204 to 0.275 on temporal, though its temporal validation AP was 0.278 either way, and XGBoost's from 0.258 to 0.262 on random. Random validation overstated the tree models' real performance on 2025. An earlier random split that only grouped by property leaked shared appeal cases and inflated validation AP to 0.534, which keeping whole cases together fixed.

The cutoff is the score above which a model flags an appeal, chosen on validation to favor precision (F0.5). Precision is how often a flag is right and recall is the share of real reductions flagged. Always guessing "no reduction" gives 16.2 percent error on 2025, so error is not a useful comparison here.

## Original 6 features

Results from before the history and sales features, from `--original` runs of each model script on the same data. As with 16 features, the tree model kept for testing is the one with the higher validation AP on each split, which is random forest for temporal (0.292 vs 0.289) and XGBoost for random (0.397 vs 0.396). Logistic regression is tested on both splits as the baseline.

**2025 test**

| Model | Split | Test AP | Precision | Recall | Error |
|---|---|---|---|---|---|
| Logistic regression | Temporal | 0.204 | 0.368 | 0.154 | 18.0% |
| Logistic regression | Random | 0.225 | 0.277 | 0.173 | 20.7% |
| Random forest | Temporal | 0.248 | 0.292 | 0.230 | 21.5% |
| XGBoost | Random | 0.258 | 0.280 | 0.367 | 25.5% |

**Validation**

| Model | Split | Validation AP | Cutoff | Precision | Recall | Error |
|---|---|---|---|---|---|---|
| Logistic regression | Temporal | 0.278 | 0.329 | 0.418 | 0.178 | 22.6% |
| Logistic regression | Random | 0.340 | 0.303 | 0.370 | 0.276 | 29.4% |
| XGBoost | Temporal | 0.289 | 0.368 | 0.321 | 0.254 | 27.1% |
| XGBoost | Random | 0.397 | 0.323 | 0.419 | 0.363 | 28.1% |
| Random forest | Temporal | 0.292 | 0.370 | 0.315 | 0.240 | 27.1% |
| Random forest | Random | 0.396 | 0.331 | 0.447 | 0.318 | 26.5% |
