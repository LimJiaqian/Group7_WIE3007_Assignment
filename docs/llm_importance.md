**What drives the predictions.** Repayment history matters most: shuffling it lowers ROC-AUC by 0.143 on average. Affordability comes second (0.094). The strongest single features are `late_ratio` (0.087) and `debt_to_income` (0.053). Customers with more past late payments, higher debt relative to income and more active loans are predicted as riskier. Higher income and a longer account history go with lower risk.

**Why the two rankings disagree.** XGBoost's gain puts `financial_stress` first (0.193), but gain is an average per use. The feature is used in only 18 of 460 trees, against 178 for `late_ratio`. It helps on the few occasions it is used, but the model hardly depends on it.

**LLM features.** They added almost nothing (0.001). The notes were written from the same numeric profile, so they mostly repeat what the models already know.

**Practical action.** A BNPL provider could check past late payments and debt-to-income before approving a new plan, and offer a lower limit or earlier reminders to customers who are high on both.

**Limitation.** The data is simulated, and `late_ratio` was used to generate the target, so its strength is partly built in. These results show what the models rely on, not what causes late payment.
