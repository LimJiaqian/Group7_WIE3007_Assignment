# Contributions

GitHub contribution summary for Group 7 (WIE3007 Data Mining, 2026/27 Semester 1).

Counts are **non-merge commits on GitHub** (`git log --remotes=origin --no-merges`) as of 1 January 2027. All commits are dated 15 November 2026 to 1 January 2027, inside Weeks 5–13.

## Summary

| Member | Name | GitHub | Branch | Commits | Notebook sections | Modelling task | PRs opened | PRs reviewed |
|---|---|---|---|---|---|---|---|---|
| A | Kan Penny | `pennythewise` | `24004556_KanPenny` | 10 | `03_decision_tree`, `11_business_insights` | Decision Tree (baseline) | #1, #11 | #3, #7 |
| B | Tan Yi Jing | `yijing0138` | `24004568_TanYiJing` | 9 | `04_random_forest`, `10_llm_summary` | Random Forest | #4, #9, #13 | #1, #11 |
| C | Valencien Seow Yun Sun | `Valencienseow` | `24004618_ValencienSeowYunSun` | 17 | `01_eda`, `02_preprocessing`, `05_xgboost`, `09_feature_importance` | XGBoost | #5, #8, #10, #14 | #4, #9, #12, #13 |
| D | Lim Jia Qian | `LimJiaqian` | `24004619_LimJiaQian` | 9 | `06_logreg`, `07_mlp`, `08_model_comparison` | Logistic Regression, MLP | #2, #3, #6, #7, #12, #15 | #5, #11, #13, #14 |

"PRs reviewed" counts submitted GitHub reviews (approve, comment or request changes) on another member's pull request.

## Requirement check

Requirements from the project specification: at least 6 commits in Weeks 5–13, own branch, meaningful commit messages, at least one notebook section and one modelling task, and at least one pull request review or comment.

| Requirement | A | B | C | D |
|---|---|---|---|---|
| 6+ commits (Weeks 5–13) | Yes (10) | Yes (9) | Yes (17) | Yes (9) |
| Own branch | Yes | Yes | Yes | Yes |
| Notebook section | Yes | Yes | Yes | Yes |
| Modelling task | Yes | Yes | Yes | Yes |
| PR review or comment | Yes | Yes | Yes | Yes |

## Work by member

### A: Kan Penny

- Set up the repository: folder structure, README, `.gitignore`, `requirements.txt`
- Wrote the data simulation script `src/simulate_data.py` and generated the 1,200-row dataset `data/raw/bnpl_simulated.csv`
- Built and tuned the Decision Tree baseline (`notebooks/03_decision_tree.ipynb`, `results/dt_metrics.csv`)
- Wrote the business insights notebook (`notebooks/11_business_insights.ipynb`) and updated the README with results

| Date | Commit |
|---|---|
| 2026-11-15 | Initialise repo structure and README |
| 2026-11-15 | Add gitignore and project requirements |
| 2026-11-15 | Add numeric data simulation script |
| 2026-11-15 | Generate 1200-row simulated dataset |
| 2026-11-15 | Document dataset columns and reference in README (2 commits) |
| 2026-12-19 | Add Decision Tree baseline notebook and metrics |
| 2026-12-19 | Add Decision Tree tuning with GridSearchCV |
| 2027-01-01 | Add business insights notebook |
| 2027-01-01 | Update README with results, LLM features and notebook order |

### B: Tan Yi Jing

- Designed and tested the LLM prompts on sample rows (`src/llm_text_sample.py`, `data/processed/sample_*`)
- Generated a customer note for every record and extracted `sentiment_score`, `risk_category` and `financial_stress` with local LLMs (`src/llm_features.py`, `data/processed/bnpl_with_text_features.csv`)
- Built and tuned the Random Forest (`notebooks/04_random_forest.ipynb`, `results/rf_metrics.csv`)
- Produced the LLM summary of results with number checks and started the AI usage log (`notebooks/10_llm_summary.ipynb`, `docs/llm_summary.md`, `docs/ai_usage_log.csv`)

| Date | Commit |
|---|---|
| 2026-11-15 | Add LLM prompts and sample text |
| 2026-11-16 | Update LLM prompt for BNPL provider and regenerate sample text |
| 2026-11-23 | Generate customer notes for all records with local LLM |
| 2026-11-23 | Extract sentiment, risk category and financial stress with LLM |
| 2026-12-18 | Add Random Forest classifier |
| 2026-12-19 | Rename notebook from 07 to 03 for consistency |
| 2026-12-24 | Add LLM-generated summary of model results |
| 2026-12-24 | Add AI usage log for disclosure |
| 2026-12-24 | Add LLM summary notebook with number checks |

### C: Valencien Seow Yun Sun

- Carried out the EDA (`notebooks/01_eda.ipynb`)
- Wrote the preprocessing pipeline `load_and_split()`: encoding, log transform, stratified 80/20 split, scaling (`src/preprocessing.py`, `notebooks/02_preprocessing.ipynb`)
- Built and tuned XGBoost (`notebooks/05_xgboost.ipynb`, `results/xgb_metrics.csv`)
- Produced the feature importance analysis with LLM interpretation (`notebooks/09_feature_importance.ipynb`, `results/feature_importance.csv`, `docs/llm_importance.md`)
- Split the LLM dependencies into `requirements-llm.txt`

| Date | Commit |
|---|---|
| 2026-11-28 | Add EDA notebook: load data, column types, missing values and summary stats |
| 2026-11-28 | EDA: class balance, numeric distributions, skewness and medians by target |
| 2026-11-28 | EDA: correlation heatmap and late-payment rate by category |
| 2026-11-28 | Move LLM dependencies to separate requirements-llm.txt |
| 2026-11-29 | EDA: LLM feature analysis and key findings |
| 2026-11-30 | Add preprocessing: load, clean and encode features |
| 2026-11-30 | Preprocessing: add load_and_split() with stratified split and scaling |
| 2026-12-03 | Add preprocessing notebook: encoding, skew, split and scaling checks |
| 2026-12-03 | Preprocessing: log1p skewed features and optional correlated-feature drop |
| 2026-12-03 | add small changes in eda header |
| 2026-12-18 | Add XGBoost notebook: baseline, grid search tuning, threshold check and feature importance |
| 2026-12-18 | Save XGBoost test metrics to results/xgb_metrics.csv |
| 2026-12-19 | Improve XGBoost with randomized search |
| 2026-12-19 | Update XGBoost metrics with randomized search |
| 2026-12-19 | Rename XGBoost notebook to 05 |
| 2026-12-26 | Add feature importance notebook and results |
| 2026-12-26 | Add LLM interpretation of feature importance and log AI usage |

### D: Lim Jia Qian

- Wrote the shared evaluation functions used by every model: `evaluate_model()`, `results_table()`, `plot_roc()`, `plot_confusion()` (`src/evaluate.py`)
- Made the simulated data more realistic: BNPL provider column (SPayLater, Atome, Grab PayLater), age-dependent employment, capped order value and debt-to-income (`src/simulate_data.py`)
- Added the engineered feature `late_ratio` to the preprocessing (`src/preprocessing.py`)
- Built and tuned Logistic Regression and the MLP, including decision threshold tuning (`notebooks/06_logreg.ipynb`, `notebooks/07_mlp.ipynb`, `results/logreg_metrics.csv`, `results/mlp_metrics.csv`)
- Compared all five models and recommended the final one (`notebooks/08_model_comparison.ipynb`, `results/model_comparison.csv`, `results/model_summary.csv`)
- Reviewed pull requests #5, #11, #13 and #14
- Numbered the notebooks in run order, logged Member D's AI usage and wrote this file

| Date | Commit |
|---|---|
| 2026-11-15 | Initial commit |
| 2026-11-15 | Add shared evaluation functions (metrics, ROC, confusion matrix) |
| 2026-11-15 | Add BNPL provider column and make simulated data more realistic |
| 2026-12-10 | add features 'late_ratio' |
| 2026-12-13 | training & turning for Logistics Regression model |
| 2026-12-18 | training & tuning for mlp model |
| 2026-12-24 | Add model comparison notebook and move preprocessing notebook to src |
| 2026-12-24 | Rename preprocessing notebook to preprocessing.ipynb |
| 2026-12-26 | move 02_preprocessing.ipynb back from src/ to notebooks/ |

## Pull requests

All pull requests were merged into `main`.

| PR | Title | Branch | Opened by | Reviewed by | Merged by |
|---|---|---|---|---|---|
| #1 | Feature/data simulation | `feature/data-simulation` | A | B (approved) | B |
| #2 | Add model evaluation functions | `24004619_LimJiaQian` | D | – | D |
| #3 | Add BNPL provider column and make simulated data more realistic | `24004619_LimJiaQian` | D | A (approved) | A |
| #4 | LLM text generation + feature extraction | `24004568_TanYiJing` | B | C (approved) | C |
| #5 | Data Preprocessing with train/test split | `24004618_ValencienSeowYunSun` | C | D (commented) | D |
| #6 | add features 'late_ratio' | `24004619_LimJiaQian` | D | – | D |
| #7 | rl and mlp model | `24004619_LimJiaQian` | D | A (approved) | A |
| #8 | XGBoost model training and hyperparameter tuning | `24004618_ValencienSeowYunSun` | C | – | D |
| #9 | Add Random Forest classifier | `24004568_TanYiJing` | B | C (approved) | C |
| #10 | Improve XGBoost tuning | `24004618_ValencienSeowYunSun` | C | – | A |
| #11 | Add Decision Tree baseline and tuning | `24004556_KanPenny` | A | B (approved), D (approved) | B |
| #12 | 24004619 lim jia qian | `24004619_LimJiaQian` | D | C (changes requested, then approved) | C |
| #13 | LLM summary + AI usage log | `24004568_TanYiJing` | B | C (approved), D (commented) | C |
| #14 | Feature importance + LLM explanation | `24004618_ValencienSeowYunSun` | C | D (approved) | D |
| #15 | Add business insights & update README | `24004556_KanPenny` | D (for A's branch) | – | D |
