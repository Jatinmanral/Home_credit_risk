# Home Credit Default Risk: Applicant Risk Scorer

A decision-support tool that estimates how risky a loan applicant is, built on the Kaggle [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset.

**Live app:** https://homecreditriskapp-tx6tkde3vwmfnn48jvixyx.streamlit.app/

> Class project. Trained on public Kaggle data. It is **not** a real lending tool and must not be used to make credit decisions.

## What it does

Enter an applicant's details (income, credit amount, employment, credit history) and the app returns:

- a **risk tier** (Low / Medium / High)
- an **approximate default probability**
- the historical default rate of that tier
- the main factors raising and lowering the estimate

## How it was built

1. **SQL aggregation (DuckDB):** seven raw tables (bureau, bureau balance, previous applications, installments, POS cash, credit card, application) were summarised to one row per applicant, giving about 150 columns.
2. **Modelling (Python):** LightGBM, XGBoost, Logistic Regression, linear SVM and Random Forest were compared with 3-fold stratified cross-validation (ROC-AUC).
3. **Business view:** applicants were grouped into risk tiers by score percentile and analysed by segment and credit-history warning signs (Power BI dashboard).
4. **Scoring app (Streamlit):** a compact LightGBM model on 15 inputs, so a user can score one applicant without filling in 150 fields.

## Key results

| Model | CV AUC |
|---|---|
| XGBoost (tuned) | 0.778 |
| LightGBM (all features) | 0.772 |
| Logistic Regression / Linear SVM | 0.762 |
| LightGBM (application columns only) | 0.756 |
| Random Forest | 0.750 |

- Adding the SQL-built credit-history features raised LightGBM AUC from 0.756 to 0.772.
- In the full-model tiers, the High tier (top 10% of scores) defaulted at about 29%, against 3% in the Low tier and 8% overall. It contained about 36% of all defaulters.
- Frequent late payers (20%+ of installments late) defaulted at about 12%, against about 7% for applicants with no late payments.

Scores are out-of-fold cross-validated results on the Kaggle training data, not leaderboard scores.

## Repository files

| File | Purpose |
|---|---|
| `scorer_app.py` | Streamlit app |
| `risk_model.joblib` | Trained scoring model |
| `requirements.txt` | Pinned package versions |

## Run locally

```
pip install -r requirements.txt
python -m streamlit run scorer_app.py
```

## Limitations

- Trained on historical Kaggle data, so tiers and probabilities are indicative only.
- The scorer uses a reduced feature set, so its tiers can differ slightly from the full model's.
- Inputs include age and family status, which are sensitive attributes in lending. Real use would need a fairness and compliance review.
- "Credit in defaulted loans" in the dashboard is exposure, not loss: the data has no recovery amounts.

## Data

Raw data is from Kaggle's Home Credit Default Risk competition and is not included in this repository. Download it from Kaggle under its terms.

## Team
Anchal aggarwal,
Akanksha Kamde,
Jatin Manral
