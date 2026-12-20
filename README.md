# Machine Learning Decision Support System

Semester project for Data Mining & Machine Learning.

**Problem:** predict, at the moment an order is placed, whether it will be delivered late, so the store can act before the customer is let down. Full definition, error costs and metrics: [reports/problem_statement.md](reports/problem_statement.md).

**Dataset:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): about 100,000 real orders (2016–2018) in 9 linked tables. Licence CC BY-NC-SA 4.0.

## Project structure

```
ml-decision-support-system/
├── data/
│   ├── raw/             original dataset, never modified
│   └── processed/       data produced by the notebooks (split.csv: train/test assignment)
├── notebooks/           EDA, experiments and final evaluation, in order
│   ├── 01_eda.ipynb             exploratory data analysis and data-quality checks
│   ├── 02_preprocessing.ipynb   the pipeline and leakage checks
│   ├── 03_feature_selection.ipynb   feature groups, the month check, selection methods (experiment 2)
│   ├── 04_scratch_decision_tree.ipynb   the from-scratch tree: worked example, verification, tracing
│   ├── 05_model_comparison.ipynb   baseline and six classifiers, random vs time-ordered CV, raw vs scaled (experiment 1)
│   ├── 06_fit_curves.ipynb         under- and overfitting: training vs validation, validation and learning curves
│   ├── 07_tuning.ipynb             hyperparameter search (experiment 3) and the choice of the final model
│   ├── 08_final_evaluation.ipynb   threshold, calibration, the one test-set evaluation, error analysis (experiment 4)
│   └── 09_robustness.ipynb         missing values, noise, later orders, unseen regions, failure cases (experiment 5)
├── src/
│   ├── config.py        paths, random seed, split sizes (shared everywhere)
│   ├── data.py          loads the raw tables, defines the target, makes the train/test split
│   ├── features.py      builds one row per order from information known at checkout
│   ├── dataset.py       training/test loaders (the test set is guarded)
│   ├── preprocessing.py leakage-safe preprocessing pipeline
│   ├── selection.py     feature selection methods and feature groups
│   ├── pipeline.py      full pipeline: preprocessor → selector → model
│   ├── models.py        the baseline and classifiers compared, each in its full pipeline, with the tuned settings
│   ├── tuning.py        search spaces and the grid search helper
│   ├── evaluation.py    shared cross-validation folds (random and time-ordered), metrics, validation and learning curves
│   ├── decision.py      cost of errors, cost-based threshold, out-of-fold scores, bootstrap intervals
│   ├── model_io.py      saves and loads the final pipeline with its model card
│   ├── robustness.py    perturbed copies (missing values, noise, swapped categories) and time-based splits
│   ├── order_inputs.py  the app's input checks: one order from what a user enters, problems, range warnings, plain-language wording
│   ├── explain.py       splits the final model's score into one contribution per input
│   ├── plotting.py      shared chart style for all figures
│   └── scratch/         Gini decision tree written with NumPy, and its check against scikit-learn
├── models/              final pipeline used by the app (late_delivery_model.joblib), its model card, and the app's reference data (app_reference.json)
├── app/
│   ├── app.py           Streamlit decision support app
│   └── sample_orders.csv   300 unseen test orders (inputs only) to try the app with
├── .streamlit/config.toml   app settings and its light and dark themes
├── reports/
│   ├── problem_statement.md   decision, user, target, error costs, metrics, leakage rules
│   ├── data_dictionary.md     every feature: meaning, source, missing values, preprocessing
│   ├── experiment_log.md      every experiment, including unsuccessful ones
│   ├── technical_report.pdf   the technical report (source and build scripts in report_source/)
│   ├── results/               fold-by-fold scores of every experiment (CSV)
│   └── figures/               plots used in the technical report
├── docs/
│   ├── project_brief.pdf      the course project brief
│   ├── requirements_checklist.md   each brief requirement and where it is met
│   ├── contribution_statement.md   who did what, and the use of AI tools
│   └── defense_guide.md       what-if experiments, tracing a prediction by hand, likely questions
├── tests/               tests for the data, features, pipeline, selection, evaluation, models, tuning, decisions, model saving, robustness helpers, app inputs and explanations, the app, the what-if helper and the from-scratch tree
├── check_env.py         checks the environment is set up correctly
├── check_data.py        checks the dataset is in place and shows the late rate
├── what_if.py           quick what-if experiments for the defense (K, tree depth, removing features, threshold, scaling, tracing)
└── requirements.txt     pinned library versions
```

## Setup (macOS on Apple Silicon)

Requires Python 3.12:

```bash
brew install python@3.12
```

From the project folder, create and activate a virtual environment, install the libraries, and check everything works:

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

```bash
python check_env.py
```

Run `source .venv/bin/activate` again in every new terminal before working on the project.

## Dataset

Download the dataset from Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Put the 9 CSV files directly in `data/raw/` (no subfolder). To check they are in place:

```bash
python check_data.py
```

## The app

From the project folder, with the virtual environment active:

```bash
streamlit run app/app.py
```

It opens at http://localhost:8501 and needs only the files in `models/`, not the raw dataset.

- **Check an order**: enter an order as it is placed (the customer's and seller's states and the promised delivery days are required). The app shows the chance that it arrives late, whether to contact the customer at the chosen cost ratio, and which inputs raise or lower the chance. Two buttons fill in a real ordinary order and a real risky one.
- **Check many orders**: upload a CSV with the columns of `app/sample_orders.csv`. The orders are ranked by risk, the riskiest share you choose is marked for contact, and orders the model cannot score are listed with the reason.
- **About the model**: test results and the situations where the model is unreliable.

The cost ratio in the sidebar sets the threshold (5×: 20%, 7×: 14%, 10×: 10%). After saving a new model, rebuild the app's reference data:

```bash
python -m src.order_inputs
```

## Report and defense

- Technical report: [`reports/technical_report.pdf`](reports/technical_report.pdf)
- Contribution statement: [`docs/contribution_statement.md`](docs/contribution_statement.md)
- Defense guide: [`docs/defense_guide.md`](docs/defense_guide.md). For example, to see how the tree depth changes training and validation scores (needs the dataset):

```bash
python what_if.py tree --depth 2 8 none
```

## Tests

```bash
python -m pytest
```

## Development workflow

Each piece of work is done on its own branch (`feat/...`, `fix/...`, `docs/...`, `chore/...`, `test/...`) with focused commits, and merged into `main` with a merge commit, so the history shows what each change was for.

## Reproducibility

All randomness (data splits, cross-validation folds, models, hyperparameter searches) uses the seed in `src/config.py`, and library versions are pinned in `requirements.txt`, so results can be reproduced exactly.

## AI assistance

An AI assistant (Claude, by Anthropic) helped with the code, analyses and documentation. The author directed the project, chose the problem and dataset, and reviewed and approved every step before the work moved on. The author can reproduce, explain and modify all of the code, as the project brief requires.
