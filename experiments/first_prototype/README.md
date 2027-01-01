# First Prototype — The Reference

This is the starting point. Nothing is changed in this folder; every
other folder is compared against it.

Notebook: `phishing_urls_patterns_features_evaluation.ipynb`
Published: https://www.kaggle.com/code/badr2211/phishing-urls-patterns-features-evaluation

## The pipeline

![Pipeline code](pipeline_code.png)

The prototype has three parts:

1. **Data transformation.** `TfidfVectorizer` cuts each URL into
   character 3-grams (`analyzer="char_wb"`, `ngram_range=(3, 3)`),
   filters the vocabulary with `min_df=10`, caps it at
   `max_features=100000`, and weights fragments with TF-IDF
   (`sublinear_tf=True`).
2. **13 hand-built features.** Structural signals extracted from the URL
   (IP host, security keywords, hyphens, lengths, dots, digits, `@`,
   brand names, encoding, ports, shorteners, double scheme). They are
   scaled with `StandardScaler`, multiplied by 0.5, and concatenated
   onto the text matrix.
3. **Model.** `LogisticRegression(solver="liblinear", C=1.0)`, trained
   once and then frozen. Decision threshold 0.50.

## Results

| Setting | Split | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|
| TF-IDF, text only | random | 0.9612 | 0.8977 | 0.9284 | 828 | 2,338 |
| TF-IDF, text only | group | 0.9257 | 0.8602 | 0.8917 | 1,800 | 3,647 |
| TF-IDF + 13 features | random | — | — | 0.9339 | — | — |
| TF-IDF + 13 features | group | 0.9473 | 0.8632 | 0.9033 | 1,249 | 3,572 |
| Gradient boosting, 13 features only | group | 0.8906 | 0.4804 | 0.6242 | 1,539 | 13,549 |

The group split keeps whole domains on one side, so its test sites are
new. It is the number we trust; the random split is easier because the
same sites can appear in train and test.

## Known weakness

Strong in-dataset scores are not the whole story. Live tests on modern
URLs showed the prototype is not real-world ready: the training data
mostly lacks the URL scheme, so the model partly learned that "https
means phishing" — 79% of 200 legitimate modern URLs were false-flagged.
That weakness is why we keep experimenting, one component at a time,
instead of shipping this prototype as it is.
