# Requirements Checklist

Every requirement in the [project brief](project_brief.pdf), where it is met, and its status.
Status: **Done**, **Step N** (planned), or **Partly** (started, finished in a later step).

## 1. Engineering objective

| Requirement | Where | Status |
|---|---|---|
| Real binary classification problem | Late delivery (`is_late`), [problem statement](../reports/problem_statement.md) §3 | Done |
| Define the decision | Problem statement §2 | Done |
| Define the cost of errors | Problem statement §4 (cost matrix 5:1) | Done |
| Define the intended user | Problem statement §2 (customer-operations team) | Done |
| Not judged on accuracy alone | Problem statement §5 (PR-AUC, recall, cost) | Done |

## 2. Mandatory technical requirements

| Requirement | Where | Status |
|---|---|---|
| Documented real dataset, ≥ 2,000 records | Olist on Kaggle: 96,470 labelled orders | Done |
| ≥ 10 meaningful input features | 22 checkout-time features used by the models (`reports/data_dictionary.md`), 80 model columns after preprocessing | Done |
| Investigate missing values | `notebooks/01_eda.ipynb` §2.1, §5 | Done |
| Investigate outliers | `notebooks/01_eda.ipynb` §2.3 | Done |
| Investigate class imbalance | `notebooks/01_eda.ipynb` §3 (6.8% late) | Done |
| Investigate leakage | Problem statement §7; calendar-day target check; leakage experiments in `notebooks/02_preprocessing.ipynb` | Done |
| Fixed stratified holdout test set | `data/processed/split.csv` (80/20, seed 42) | Done |
| Preprocessing and feature selection fitted on training folds only | `Pipeline` in `src/pipeline.py` (preprocessor → selector → model); leakage checks in `notebooks/02_preprocessing.ipynb` | Done |
| Test set untouched until final evaluation | `load_test()` in `src/dataset.py` refuses to run without `final=True`; loaded once, in `notebooks/08_final_evaluation.ipynb` §2, after the threshold and calibration decisions | Done |
| ≥ 5 classifiers from KNN, NB, DT, RF, LR, SVM | All six in `src/models.py`, compared in `notebooks/05_model_comparison.ipynb` (random and time-ordered CV) | Done |
| Compare against a simple baseline | Dummy classifier that always predicts the training late rate (PR-AUC 0.068), `notebooks/05_model_comparison.ipynb` | Done |
| KNN or Gini decision tree from scratch (NumPy) | `GiniDecisionTree` in `src/scratch/decision_tree.py` | Done |
| Verify it against a library implementation on the same inputs | vs `sklearn.tree.DecisionTreeClassifier(criterion="gini")`: `src/scratch/verify.py`, `tests/test_decision_tree.py`, `notebooks/04_scratch_decision_tree.ipynb` (no mismatches; differences only at exact ties) | Done |
| Streamlit or Flask interface for unseen inputs | Streamlit app, `app/app.py`: one order through a form, or many through a CSV upload; inputs checked by `src/order_inputs.py` (required values, numbers, state codes, training ranges) | Done |
| Show predictions and confidence scores | App: chance of late delivery (calibrated probability) against the average order and the threshold, the decision at the chosen cost ratio, and the inputs that drive the estimate (`src/explain.py`) | Done |
| Explain limitations; don't present uncalibrated scores as probabilities | Calibration checked on out-of-fold and test predictions (`notebooks/08_final_evaluation.ipynb` §1.3, §2.1: calibrated for the training period, not for later months); limits in notebook 08 §3 and `notebooks/09_robustness.ipynb` (missing inputs, later orders, unseen regions, out-of-range values); the app shows the training period, notes new sellers, rare states and values outside the training range, and lists the limits in its *About the model* tab. Only the final model's calibrated scores are shown as chances; the forest's scores are not probabilities and are not shown | Done |

## 3. Controlled experiments

| # | Experiment | Where | Status |
|---|---|---|---|
| 1 | Raw vs scaled features for distance-based models (KNN, SVM), explaining the difference | `notebooks/05_model_comparison.ipynb` §3: share of the squared distance per column, raw vs scaled vs log + scaled for KNN and the SVM; experiment log E30 | Done |
| 2 | All features vs a selected subset or PCA, with method and performance change | `notebooks/03_feature_selection.ipynb`: feature-group ablation, `purchase_month` under time-ordered validation, ANOVA / mutual information / L1 / RFE / PCA for 4 models, number-of-columns curve; experiment log E14–E22 | Done |
| 3 | Tune hyperparameters with cross-validation; show under- and overfitting (training vs validation) | `notebooks/06_fit_curves.ipynb`: training vs validation for six models, validation curves (random and time-ordered), learning curves; `notebooks/07_tuning.ipynb`: grid search with time-ordered CV (`src/tuning.py`), adoption rule, training vs validation of the tuned models, final model; experiment log E33–E43 | Done |
| 4 | Precision, recall, F1, ROC-AUC, confusion matrices; threshold from validation data and the cost of errors | `notebooks/08_final_evaluation.ipynb`: threshold from out-of-fold predictions and the 5:1 cost (`src/decision.py`), cost ratios 2:1–10:1, calibration; one test-set evaluation with bootstrap intervals, confusion matrices at 0.2 and 0.5, PR and ROC curves, references, error analysis; experiment log E44–E51 | Done |
| 5 | Robustness to missing values, noise and distribution change on copies of evaluation data; failure cases | `notebooks/09_robustness.ipynb` (`src/robustness.py`): missing values and noise on copies of the test set, permutation importance, time-based splits by quarter, unseen regions, single-order failure cases (two crashes found and fixed); experiment log E52–E58 | Done |

## 4. Deliverables

| Deliverable | Where | Status |
|---|---|---|
| Original dataset or stable source link | `data/raw/` and the Kaggle link in the README | Done |
| Data dictionary | `reports/data_dictionary.md` | Done |
| Preprocessing pipeline | `src/preprocessing.py` | Done |
| Reproducible code, dependencies, fixed seeds | `requirements.txt`, `src/config.py` | Done |
| Technical report (6–10 pages) | `reports/technical_report.pdf` (cover + 9 pages): problem, data, methods, experiment tables, plots, error analysis, model selection, robustness, app, limitations | Done |
| Working application | `app/app.py` (`streamlit run app/app.py`), tested in `tests/test_app.py` | Done |
| Experiment log, including unsuccessful trials | `reports/experiment_log.md` (E01–E59) | Done |
| Git history | This repository (feature branches, merge commits) | Done |
| Individual contribution statement | `docs/contribution_statement.md`, and §12 of the report | Done |
| AI-assistance disclosure | README, report §12, contribution statement | Done |

## 5. Individual practical defense

| What may be asked | Preparation | Status |
|---|---|---|
| Predict, change and run: K, tree depth, feature removal, threshold | `what_if.py` re-runs cross-validation with one change (K, depth, removed inputs, threshold, scaling); `docs/defense_guide.md` gives the expected results and where each setting lives in the code | Done |
| Manually trace a prediction on a small sample | Hand-worked 10-order example and `explain()` path with a manual check of the leaf (`notebooks/04_scratch_decision_tree.ipynb` §1, §4); `python what_if.py trace` and a worked Gini and logistic regression calculation in `docs/defense_guide.md` §3 | Done |

## Plan (updated after reading the brief)

| Step | Work |
|---|---|
| 1–3 | Setup, problem definition, exploratory analysis (done) |
| 4 | Preprocessing pipeline, data-error fixes, seller encoding, data dictionary (done) |
| 5 | Feature selection: all features vs selected subset vs PCA (experiment 2) (done) |
| 6 | Gini decision tree from scratch, verified against scikit-learn (done) |
| 7 | Baseline + 6 classifiers with cross-validation (random and time-ordered); raw vs scaled (experiment 1) (done) |
| 8 | Under- and overfitting: validation and learning curves (done) |
| 9 | Hyperparameter tuning (experiment 3) (done) |
| 10 | Final evaluation: metrics, confusion matrices, cost-based threshold, calibration, error analysis (experiment 4) (done) |
| 11 | Robustness: missing values, noise, distribution change, time-based split (experiment 5) (done) |
| 12 | Streamlit app (done) |
| 13 | Report, contribution statement, defense preparation (done) |
