# Phishing URL Detection — Component Experiments

We improve this detector one component at a time. Every experiment
changes **exactly one component** from the first prototype, measures the
effect on the same data and the same splits, and records a decision.
That way, every score movement has exactly one possible cause.

Each folder follows the same structure:

1. What changed versus the first prototype, with a picture of the changed
   code.
2. The experiments we ran.
3. What was replaced, and the results.

```text
experiments/
.
.   first_prototype/          the reference — nothing changed
.   data_transformation/      TF-IDF replaced by hashing
.   model_components_trial/   model trials; SGD for online learning
```

## How we evaluate

- **Group split** is our headline number: whole registered domains are
  kept on one side, so the test sites are genuinely new.
- **Random split** is reported beside it; it is easier, because the same
  sites can appear on both sides.
- Threshold is fixed at **0.50** in every experiment.
- We report precision, recall, F1 and both error counts — false alarms
  (FP) and missed phishing (FN) — because F1 alone hides which error we
  are paying for.

## Decisions so far

### 1. Data transformation: hashing + 13 features (fixed)

Hashing scored lower than TF-IDF (group split, text + 13 features:
F1 0.9033 → 0.8856). We continue with hashing anyway, deliberately:
it has no fixed vocabulary, it accepts URL fragments it has never seen,
and it is the transformation that online learning requires.

### 2. Model: an online-capable model (fixed direction)

We continue with `SGDClassifier`, because it accepts `partial_fit` and
can keep learning from confirmed labels after deployment. Logistic
regression scored higher at default SGD settings (group F1 0.8856 vs
0.8704), but after parameter optimisation and group cross-validation
confirmation, tuned SGD passes it: group F1 **0.8972**, random F1
**0.9389**, CV F1 mean 0.8957. Tuned SGD is our current model —
experiments 06–07 in `model_components_trial/`; cross-validation-only
selection (experiment 07) sets `alpha=1e-6`, CV F1 mean 0.8996.

### 3. What remains open

The final comparison and the final decision will be written here when
the component trials settle. No application is built before that.
