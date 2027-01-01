# Model Components Trial — Only the Model Changes

## What changed versus the first prototype

Two components are already fixed by decision: the **hashing**
transformation and the **13 hand-built features**. In this folder, only
the **model** component is tried.

![Changed code](changed_code.png)

**Replaced:** `LogisticRegression(solver="liblinear")` — it trains once
and then freezes. It cannot learn anything new after deployment.

**With:** `SGDClassifier(loss="log_loss")` — the same logistic model,
trained by stochastic gradient steps. The decisive difference is
`partial_fit`: this model can keep learning from confirmed labels after
deployment, which is the direction we have chosen.

## Experiments and results

Group split (new domains), threshold 0.50, unless stated otherwise.
Each experiment is one notebook, executed, with its own verdict.

### 01 — Text model vs feature model

`01_text_model_vs_feature_model.ipynb`

| Model | F1 |
|---|---|
| TF-IDF + LogisticRegression | 0.8917 |
| Gradient boosting, 13 features | 0.6242 |

The URL text carries far more signal than our 13 features; the feature
model misses about half of the phishing rows.

### 02 — Feature model alternatives

`02_feature_model_alternatives.ipynb`

| Model (same 13 features) | F1 |
|---|---|
| MLP | 0.6309 |
| HistGradientBoosting (tuned) | 0.6304 |
| RandomForest | 0.6258 |
| HistGradientBoosting | 0.6242 |

Every model lands at the same ceiling. The limit is the features, not
the model, so we do not chase this direction.

### 03 — Combining text and features

`03_combining_text_and_features.ipynb`

| Combination | F1 |
|---|---|
| TF-IDF alone | 0.8917 |
| Weighted probability average (text weight 0.9) | 0.8915 |
| TF-IDF + 13 features, concatenated | 0.9033 |

Concatenation wins because the model weighs each feature itself.
Probability averaging adds nothing and is rejected.

### 04 — Online learning model

`04_online_learning_model.ipynb`

Warm start on 409,157 old URLs, then a stream of 300 modern labelled
URLs in 10 batches — predict first, then learn — against a frozen twin.
Another 100 modern URLs were held out and never trained on. The whole
simulation was repeated over 10 seeds.

| Evaluation | Frozen F1 (mean) | Online F1 (mean) |
|---|---|---|
| Stream | 0.674 | 0.690 — online wins 10/10 seeds |
| Held-out | 0.694 | 0.719 — online wins 8/10, ties 2/10 |

The mechanism works: small, consistent gains from confirmed labels. It
is not production-ready yet — false alarms were still 22 of 50
legitimate URLs in the single run, and the simulation used a shuffled
snapshot rather than a true time-ordered stream with delayed labels.

### 05 — SGD vs logistic regression on hashing + 13 features

`05_sgd_vs_logistic_regression.ipynb`

| Setting | LogisticRegression F1 | SGD F1 | Difference |
|---|---|---|---|
| random, text only | 0.9189 | 0.8972 | −0.0217 |
| random, +13 features | 0.9268 | 0.9062 | −0.0206 |
| group, text only | 0.8690 | 0.8559 | −0.0131 |
| group, +13 features | 0.8856 | 0.8704 | −0.0152 |

SGD settings: `loss="log_loss"`, `alpha=1e-5`, `max_iter=1000`,
`tol=1e-3`. Fit time on group +13 fell from 81.3s to 2.2s. The loss is
mostly missed phishing (FN 4,163 → 5,018), not false alarms. Both
models optimise the same logistic loss, so this gap points at
optimisation and regularisation settings, not at the model family —
which is exactly what the next experiment searches.

### 06 — SGD model optimization

`06_sgd_model_optimization.ipynb`

A parameter search on the fixed hashing + 13 features matrices: alpha
(regularisation strength), learning-rate schedule and initial step,
weight averaging, class weighting, penalty type, and training length.

The default alpha was simply too strong. Weakening it and training
longer closed the gap and passed logistic regression:

| Setting | Group F1 | Random F1 |
|---|---|---|
| SGD default (`alpha=1e-5`) | 0.8704 | 0.9062 |
| SGD best (`alpha=3e-7`, 100 epochs, `tol=None`) | **0.8972** | **0.9389** |
| Logistic regression, same matrices | 0.8856 | 0.9268 |

Best setting: `SGDClassifier(loss="log_loss", alpha=3e-7,
learning_rate="optimal", max_iter=100, tol=None)`. Group split:
precision 0.9228, recall 0.8729, FP 1,904, FN 3,314, fit 25.7s.
It also passes the first prototype's random-split score (0.9339) and
comes close to its group score (0.9033), while keeping online learning.

### 07 — SGD optimisation with cross-validation only

`07_sgd_cv_optimization.ipynb`

One clean method: every alpha is judged by 5-fold group cross-validation
by registered domain (zero domain overlap in every fold), then the winner
is measured once on the held-out group test split.

| alpha | CV F1 mean ± std |
|---|---|
| 1e-7 | 0.8882 ± 0.0260 |
| 3e-7 | 0.8957 ± 0.0203 |
| **1e-6** | **0.8996 ± 0.0141** |
| 3e-6 | 0.8987 ± 0.0094 |
| 1e-5 | 0.8876 ± 0.0065 |

Cross-validation changes the answer: `alpha=1e-6` wins on mean and is
more stable than the single-split winner `3e-7`. Final test measurement:
precision 0.93, recall 0.86, F1 0.89, FP 1,707, FN 3,698.
This tuned SGD is our current model.
