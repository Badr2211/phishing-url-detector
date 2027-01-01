# Data Transformation — TF-IDF Replaced by Hashing

## What changed versus the first prototype

Only the data transformation component changed. The data, the splits,
the 13 hand-built features, the scaling, the model and the threshold
(0.50) stayed exactly as they were in the first prototype.

![Changed code](changed_code.png)

**Replaced:** `TfidfVectorizer` — a learned vocabulary, filtered with
`min_df=10`, capped at 100,000 fragments, weighted by TF-IDF.

**With:** `HashingVectorizer` — the same character 3-grams hashed into
100,000 fixed buckets (`alternate_sign=False`, `norm="l2"`). No learned
vocabulary, no `min_df` filter, no IDF weighting.

Notebook: `hashing_vs_tfidf.ipynb`

## Results

| Split | Features | TF-IDF F1 | Hashing F1 | Difference |
|---|---|---|---|---|
| random | text only | 0.9284 | 0.9189 | −0.0095 |
| group | text only | 0.8917 | 0.8690 | −0.0227 |
| random | text + 13 features | 0.9338 | 0.9268 | −0.0070 |
| group | text + 13 features | 0.9033 | 0.8856 | −0.0177 |

Error counts on the group split with text + 13 features:

| Transformation | False alarms (FP) | Missed phishing (FN) |
|---|---|---|
| TF-IDF | 1,249 | 3,572 |
| Hashing | 1,497 | 4,163 |

Hashing also encoded faster (13.0s → 9.6s) but trained slower, because
its matrix has more columns (53,475 → 100,013).

## Reading the result

The loss is larger on the group split (new domains) than on the random
split, so what hashing costs is mostly generalisation. The likely causes
are the two things hashing removes: IDF weighting, which up-weights
rare, telling fragments, and the `min_df` filter, which throws away
noise. Bucket collisions are probably the smallest effect at this width.

## Decision

TF-IDF scores higher in batch training, but we **continue with hashing
plus the 13 features**, deliberately. Hashing has no fixed vocabulary,
it accepts fragments it has never seen, its input size never changes,
and it is the transformation that online learning requires. The score
gap is the price of that capability, and we record it honestly instead
of hiding it.
