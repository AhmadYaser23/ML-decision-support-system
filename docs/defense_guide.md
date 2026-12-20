# Defense Guide

In the practical defense the instructor picks a change (K, tree depth, removing a feature, the threshold, ...). You **predict** what will happen, **change and run** the code, and **explain** the result. You may also be asked to **trace one prediction by hand**. This guide covers how to do each of these with this project.

## 0. Before the defense

The experiments need the dataset; the app does not.

1. Download the dataset from Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Put the 9 CSV files directly in `data/raw/`.
3. Check, from the project folder with the environment active:

```bash
python check_data.py
```

```bash
python what_if.py tree --depth 2 8
```

If the second command prints a table, everything is ready. Run each command below once before the defense so you know how long it takes (from a few seconds for trees to about a minute for KNN).

## 1. Numbers to know

| What | Value |
|---|---|
| Orders | 96,470 delivered; 77,176 training, 19,294 test; 6.77% late in both |
| Target | late = delivered on a calendar day after the promised day (raw timestamps would give 8.1%, wrong) |
| Inputs | 22 known at checkout; 80 columns after preprocessing |
| Cost of errors | flag = 1, missed late order = 5, so threshold 0.2 (1 / 5) for calibrated scores |
| Final model | Logistic Regression: PR-AUC 0.165 on the test set (random 0.068), ROC-AUC 0.731 |
| At threshold 0.2 (test) | flags 3.5%; precision 0.249; recall 0.129; F1 0.169; saves 2.5% vs flagging nothing |
| Why not the Random Forest | better on the random test set (0.193) but worse on later orders in 5 of 5 quarters |
| Riskiest 10% of orders | contain 30% of the late orders |

## 2. Predict, change, run, explain

All `what_if.py` commands run 5-fold cross-validation on the **training set** only (the test set stays untouched) and print training PR-AUC, validation PR-AUC, validation ROC-AUC and the gap between training and validation. Add `--time` before the command to validate on later orders instead of random folds, for example `python what_if.py --time knn --k 50`.

### K in KNN

```bash
python what_if.py knn --k 1 50 400
```

- **Prediction:** small k memorises the training data (high training score, low validation score: overfitting). Larger k averages more neighbours, so it is smoother; too large would underfit.
- **Our result:** k = 1: training 0.565, validation 0.078. k = 50: 0.220 / 0.143. k = 400: 0.204 / 0.153. Validation keeps improving up to several hundred neighbours because late orders are rare and noisy, so a vote over many neighbours estimates the late rate better. The tuned KNN uses 1,000 neighbours weighted by distance.
- **To change it in the code:** `n_neighbors=50` in `build_models()` in `src/models.py`.

### Tree depth

```bash
python what_if.py tree --depth 2 8 none
```

```bash
python what_if.py tree --depth 2 8 --scratch
```

- **Prediction:** a shallow tree underfits (both scores low); a very deep tree overfits (training up, validation down).
- **Our result:** depth 2: training 0.115, validation 0.093. Depth 8: 0.222 / 0.137. No limit: 0.315 / 0.118. Validation peaks around depth 6–8. `--scratch` runs our own NumPy tree; its scores match scikit-learn's almost exactly (at depth 8: 0.138 vs 0.137).
- **To change it in the code:** `tree = dict(max_depth=8, min_samples_leaf=20)` in `build_models()` in `src/models.py`.

### Removing a feature or a group of features

```bash
python what_if.py drop promised_days customer_state
```

```bash
python what_if.py drop geography "delivery promise" payment
```

- **Prediction:** removing a strong input (promised days, customer state) lowers the score a lot; removing a weak one (payment, product) changes almost nothing.
- **Our result:** all inputs 0.162. Without promised days 0.132, without customer state 0.138. These two are also the most important in the permutation test.
- **Names you can use:** any input (`distance_km`, `seller_id`, `category`, ...) or a group: `geography`, `delivery promise`, `purchase time`, `order size and value`, `product`, `payment`, `seller history`.
- **To change it in the code:** pass `exclude=("promised_days",)` to `build_pipeline(...)`.

### The decision threshold

```bash
python what_if.py threshold 0.1 0.2 0.3 0.5
```

```bash
python what_if.py threshold 0.105 0.14 0.2 --cost 10
```

- **Prediction:** a lower threshold flags more orders: recall goes up, precision goes down, and there are more false positives. A higher threshold does the opposite.
- **Our result (out-of-fold, 5:1):**

| Threshold | Flagged | Precision | Recall | F1 | Saved vs flag nothing |
|---|---|---|---|---|---|
| 0.1 | 18.8% | 0.158 | 0.440 | 0.233 | −11.7% |
| 0.2 | 3.5% | 0.243 | 0.127 | 0.167 | 2.2% |
| 0.3 | 0.6% | 0.248 | 0.021 | 0.039 | 0.4% |
| 0.5 | 0.1% | 0.282 | 0.004 | 0.008 | 0.1% |

  The command also prints the confusion matrix (TP, FP, FN, TN) at each threshold. When a missed late order costs more (`--cost 10`), the best threshold drops (to about 0.105) and flagging saves more.
- **Why 0.2:** flag when 5 × p > 1, so when p > 0.2. Our scores are calibrated, so theory and the out-of-fold search agree.
- **To change it in the code:** `COST_MISSED = 5` in `src/decision.py`; the app reads the threshold from `models/model_card.json`.

### Scaling (experiment 1)

```bash
python what_if.py scaling
```

- **Prediction:** KNN uses distances, so without scaling the column with the largest numbers (package volume) dominates.
- **Our result:** raw 0.087, scaled 0.128, log + scaled 0.125. Raw volume was 97.5% of the squared distance.

## 3. Tracing a prediction by hand

### A small decision tree

```bash
python what_if.py trace --depth 2 --order 0
```

It fits our from-scratch tree to 2,000 training orders and prints the tree, then the path of one order:

```
|--- customer_state_RJ <= 0.5
|   |--- customer_state_BA <= 0.5
|   |   |--- leaf 2: 1,682 training rows | on time 0.943, late 0.057
|   |--- customer_state_BA >  0.5
|   |   |--- leaf 3: 59 training rows | on time 0.780, late 0.220
|--- customer_state_RJ >  0.5
|   |--- seller_state_SP <= 0.5
|   |   |--- leaf 5: 91 training rows | on time 0.978, late 0.022
|   |--- seller_state_SP >  0.5
|   |   |--- leaf 6: 168 training rows | on time 0.786, late 0.214
```

**Checking the first split by hand.** The root has 2,000 orders, 147 of them late.

- Root: p(late) = 147 / 2,000 = 0.0735, Gini = 1 − (0.9265² + 0.0735²) = **0.1362**
- Left (not Rio): 1,741 orders, 109 late, p = 0.0626, Gini = 1 − (0.9374² + 0.0626²) = **0.1174**
- Right (Rio): 259 orders, 38 late, p = 0.1467, Gini = 1 − (0.8533² + 0.1467²) = **0.2504**
- Weighted Gini of the split = (1,741 × 0.1174 + 259 × 0.2504) / 2,000 = **0.1346**, a decrease of 0.0016.

The tree tries every column and every threshold and keeps the split with the lowest weighted Gini; here that is "customer in Rio de Janeiro".

**The order's path.** Order 0 is not in Rio (0 ≤ 0.5, go left) and not in Bahia (go left), so it ends in leaf 2. Its score is that leaf's late share, **0.057**. It is below 0.5, so the tree predicts "on time" (the order was actually late: a miss). Change `--order` to trace another order, or `--depth 3` for a bigger tree.

### The final model (logistic regression)

This uses the saved model and the app's sample orders, so it works without the dataset:

```python
import numpy as np, pandas as pd
from src.model_io import load_model
from src.pipeline import output_features

model, card = load_model()
order = pd.read_csv("app/sample_orders.csv").iloc[[0]]
x = model[:-1].transform(order)[0]                 # the 80 preprocessed columns
w, b = model[-1].coef_[0], model[-1].intercept_[0]
terms = pd.Series(x * w, index=output_features(model))
z = b + terms.sum()
print(f"z = {z:.3f}, p = {1 / (1 + np.exp(-z)):.3f}")
print(terms.reindex(terms.abs().sort_values(ascending=False).index).head(5))
print(model.predict_proba(order)[0, 1])            # the same p
```

For the first sample order (customer in SP, seller in DF, 8 promised days, 875 km): intercept −2.044, sum of the terms +0.164, so **z = −1.881** and **p = 1 / (1 + e^1.881) = 0.132**. The biggest term is promised days (+1.617): 8 days is far below the average promise, and a short promise raises the risk. Being in São Paulo lowers it (−0.766). At 0.132 the order is not flagged at threshold 0.2.

## 4. Questions you may be asked

**Why PR-AUC and not accuracy?** Only 6.8% of orders are late. Predicting "on time" for everything gives 93.2% accuracy and catches nothing. PR-AUC focuses on the late class; a random ranking scores 0.068.

**How did you prevent leakage?** We split before exploring the data, kept all preprocessing inside a pipeline fitted on training folds, used only information known at checkout, and learned the seller's late rate with a cross-fitted target encoder. Computing it before cross-validation raised ROC-AUC by 0.12, and adding the carrier pickup date nearly doubled PR-AUC: both were excluded.

**Why time-ordered folds?** The late rate moves in waves over time. Random folds put orders from the same week in training and validation, which flatters flexible models. Time-ordered folds train on the past and validate on the future, like real use.

**Why logistic regression if the random forest scored higher on the test set?** The test set is a random sample of the same period. On later orders logistic regression won in all 5 time-ordered folds and in all 5 quarters of the robustness test, where the forest even fell to random in the last quarter. It is also faster, calibrated and explainable.

**How did you verify the from-scratch tree?** Against scikit-learn's `DecisionTreeClassifier(criterion="gini")` on the same inputs: 0 mismatches once exact ties are allowed (two splits with the same Gini), and the same scores inside the full pipeline (PR-AUC 0.138 vs 0.137).

**Are the scores probabilities?** For logistic regression, yes, for the training period: each calibration bin is within 0.01 of its real late rate. They are not calibrated for later months, which is why the app shows the training period and the limitations. The random forest's scores are not probabilities.

**What is the biggest limitation?** The model sees the order, not the carriers. It cannot predict waves of late deliveries (Black Friday, early 2018), and most late orders look like on-time ones.
