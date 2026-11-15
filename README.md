# Group7_WIE3007_Assignment

WIE3007 Data Mining and Warehousing group project (UM, 2026/27 Sem 1). An AI-enhanced analytics pipeline on a GenAI-simulated business dataset: LLM-based feature extraction, a Decision Tree baseline, and comparison with other advanced models.

**Topic:** Buy Now, Pay Later (BNPL) late payment prediction.

## Repository structure

```
.
├── data/
│   ├── raw/          # simulated numeric data + LLM-generated text (CSV)
│   └── processed/    # cleaned, encoded, train/test split data
├── notebooks/        # Jupyter notebook(s), one section per member
├── src/              # helper scripts (data simulation, evaluation functions)
├── report/           # final report, slides, AI usage log
├── requirements.txt
└── README.md
```

## Team and responsibilities

| Member | Data / Notebook | Model(s) |
|---|---|---|
| A (Leader) | Repo setup, numeric data simulation | Decision Tree (baseline) |
| B | LLM text generation, feature extraction | Random Forest |
| C | EDA, cleaning, encoding, train/test split | XGBoost / Gradient Boosting, k-NN |
| D | Shared evaluation functions | Logistic Regression, MLP |

## Git workflow

1. `git checkout main && git pull origin main`
2. `git checkout -b feature/your-task`
3. Commit with a meaningful message, then `git push origin feature/your-task`
4. Open a Pull Request into `main`, assign a reviewer, leave a written review comment
5. Merge after approval

Do not push directly to `main`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
