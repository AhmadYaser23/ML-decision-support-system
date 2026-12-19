# Problem Statement

## 1. Context

Olist is a Brazilian platform that connects small sellers to large online marketplaces. When a customer places an order, the store shows an **estimated delivery date**. When the order arrives after that date, the customer is disappointed: late orders receive much worse reviews, and unhappy customers are less likely to buy again.

The store learns that an order is late only when it is too late to act. A model that flags risky orders **at the moment they are placed** gives the store time to act.

## 2. Decision supported

For each new order, the system answers: **"How likely is this order to arrive late?"**

Orders above a chosen risk threshold are flagged, and the store can then:
- warn the customer early, or give a more realistic delivery date;
- prioritise the order with the seller, or use faster shipping;
- review sellers and routes that are often late.

The system supports a human decision; it does not act on its own.

**Intended user:** the marketplace's customer-operations (logistics) team. These are analysts who review new orders every day and decide which ones need proactive action. They are not data scientists, so the system shows a flag, a risk score and the main reasons behind it, rather than raw model output.

## 3. Prediction task

| Item | Definition |
|---|---|
| Unit of prediction | One order |
| Moment of prediction | When the order is placed (checkout) |
| Type | Binary classification |
| Target `is_late` | 1 if the order was delivered on a calendar day **after** the estimated delivery day, otherwise 0 |
| Population | Orders with status `delivered` and a recorded delivery date |

**Why compare calendar days:** the estimated delivery date is stored as a date (midnight), while the actual delivery has a time. Comparing raw timestamps would wrongly call an order delivered at 15:00 on the promised day "late". In this dataset that mistake would mislabel **1,292 orders**: raw timestamps give 7,826 late orders (8.1%, the figure many published analyses report), while calendar days give **6,534 (6.8%)**.

**Why only delivered orders:** cancelled or unavailable orders never arrived, so "late" is undefined for them. The model therefore applies to orders that will be shipped; this is a limitation (section 8).

**Population, as found in the data:**

| Orders | Count |
|---|---|
| All orders | 99,441 |
| Excluded: not delivered (shipped 1,107, canceled 625, unavailable 609, invoiced 314, processing 301, created 5, approved 2) | 2,963 |
| Excluded: status "delivered" but no delivery date recorded | 8 |
| **Population used** | **96,470** |
| of which late (`is_late` = 1) | 6,534 (6.8%) |
| of which on time (`is_late` = 0) | 89,936 (93.2%) |

## 4. Cost of errors

| Outcome | Meaning | Consequence |
|---|---|---|
| True positive | Late order, flagged | The store acts in time; damage is reduced |
| **False negative** | Late order, **missed** | Customer is surprised; bad review, possible lost customer |
| False positive | On-time order, flagged | Unnecessary action: a needless message or paid faster shipping |
| True negative | On-time order, not flagged | Nothing happens |

A missed late order (false negative) costs more than a false alarm (false positive), so **recall on the late class matters most**. Precision still matters: flagging every order would catch all late ones but make the system useless.

**Cost matrix (an assumption, used to choose the decision threshold):**

| | Predicted on time | Predicted late (flagged) |
|---|---|---|
| **Actually on time** | 0 | 1 (action taken for nothing) |
| **Actually late** | 5 (late surprise) | 1 (action taken, damage avoided) |

Every flagged order costs one unit of action (a message, priority handling). A late order that was *not* flagged costs 5 units: a bad review, a support contact and possibly a lost repeat customer. So the total cost is `1 × (orders flagged) + 5 × (late orders missed)`.

If the model's scores were true probabilities, the best rule would be to flag an order when `5 × p > 1`, that is when **p > 0.2**. The scores are not guaranteed to be calibrated, so the threshold is chosen empirically instead (section 5).

The 5:1 ratio is **assumed, not measured**, because no business cost data is available. We therefore also report how the best threshold changes for ratios from 2:1 to 10:1, and the app lets the user change the ratio.

## 5. Evaluation metrics

Only 6.8% of delivered orders are late, so **accuracy is misleading**: a model that always predicts "on time" scores 93.2% accuracy while catching no late order at all.

| Metric | Role | Why |
|---|---|---|
| **PR-AUC** (average precision) | **Main metric**: comparing models and tuning hyperparameters | Does not depend on a threshold, and focuses on the rare late class. A random guess scores about the late rate (≈ 0.068), which makes improvements easy to read |
| **Precision, recall, F1** on the late class | Comparing models, at the default threshold and at the chosen one | Required by the project brief; shows the trade-off between false alarms and missed late orders |
| **ROC-AUC** | Comparing models | Required by the project brief. It can look good on imbalanced data because of the many easy on-time orders, so it is read alongside PR-AUC |
| **Confusion matrix** | Comparing models and the final report | Shows the actual counts of each kind of error |
| **Expected cost** (section 4) | Choosing the decision threshold | Turns the error costs into a single number to minimise |
| Accuracy, balanced accuracy | Reported only for completeness | See above |

**Baseline:** a dummy model that always predicts "on time". Every model must clearly beat it on PR-AUC and recall.

**Choosing the threshold:** on **validation data only**, never the test set. We use the out-of-fold predictions from cross-validation on the training set, and pick the threshold with the lowest expected cost.

**Scores are not probabilities by default.** Scores from SVM, Naive Bayes or Random Forest are not reliable probabilities. We check calibration with reliability curves and calibrate on training folds where needed. Uncalibrated output is shown in the app as a *risk score*, not as a probability.

## 6. Data

- **Source:** Brazilian E-Commerce Public Dataset by Olist, on Kaggle.
- **Licence:** CC BY-NC-SA 4.0, which allows academic, non-commercial use.
- **Content:** 99,441 real, anonymised orders purchased between 4 September 2016 and 17 October 2018, in 9 linked tables:

| Table | Rows |
|---|---|
| Orders | 99,441 |
| Order items | 112,650 |
| Customers | 99,441 |
| Sellers | 3,095 |
| Products | 32,951 |
| Payments | 103,886 |
| Reviews | 99,224 |
| Geolocation | 1,000,163 |
| Category name translations | 71 |

## 7. Data leakage rules

The model may use **only information known when the order is placed**. Anything recorded later would let the model "see the future" and give misleadingly good results that collapse in real use.

| Allowed (known at checkout) | Forbidden (known only later) |
|---|---|
| Purchase date and time | Actual delivery date (it defines the target) |
| Estimated delivery date (the promise) | Date the carrier picked the order up |
| Seller's shipping deadline | Payment approval time |
| Items, prices and shipping cost | Order status |
| Product category, weight, size, photos | Everything in the reviews table |
| Seller and customer locations, distance between them | |
| Payment method and number of instalments | |
| Seller's late rate and order count, **learned from training data only** | Seller statistics computed from validation or test orders |

**Seller reliability without leakage.** A seller's past late rate is useful, but it is computed from the target, so it is a classic source of leakage. It is therefore learned *inside* the preprocessing pipeline, which is fitted on training folds only. It uses scikit-learn's `TargetEncoder`, which also cross-fits within the training data, so an order's own label never contributes to its own encoded value.

## 8. Known limitations

- **Missing causes:** the data does not record the shipping carrier, weather or traffic, which are major causes of delays. Expect moderate rather than very high scores.
- **Only delivered orders:** the model learns nothing from the 2,971 excluded orders, including 1,107 still in transit when the data was collected, whose outcome is unknown.
- **One market and period:** Brazil, 2016 to 2018. The late rate swings strongly by month: from about 1% to 19% in the training set, with peaks in November 2017 (Black Friday) and February–March 2018. These come from disruptions that are not recorded in the data. A split by date (train on earlier orders, test on later ones) will check whether the model still holds for future orders. Step 5 already showed that the purchase month helps only when training and validation orders share months, so it was removed (experiment log E15).
- **Anonymised products:** no product names or brands, only categories.

## 9. Experimental setup

- **Data split:** 80% training (77,176 orders) and 20% test (19,294), stratified so both keep the same late rate (6.77%). The split is made at the start of the exploratory analysis and saved to `data/processed/split.csv`, so relationships with the target are explored on training data only and the test set is used once, at the very end.
- **Model selection:** 5-fold stratified cross-validation on the training set only. All preprocessing and feature selection sit inside a scikit-learn `Pipeline`, so they are re-fitted on the training folds of every split.
- **Models:** a dummy baseline and six classifiers from the brief's list: KNN, Naive Bayes, Decision Tree, Random Forest, Logistic Regression and SVM. A **Gini decision tree is also implemented from scratch** in NumPy and verified against scikit-learn's on the same inputs.
- **Reproducibility:** fixed random seed of 42 and pinned library versions (`src/config.py`, `requirements.txt`).
