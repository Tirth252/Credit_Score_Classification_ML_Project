# Credit Score Classification

A machine learning project that predicts a customer's **Credit Score** category
(`Poor`, `Standard`, `Good`) from their banking and credit-history data. The full
workflow — data cleaning, feature engineering, and model comparison — lives in a
single Jupyter notebook, [`creditScore.ipynb`](creditScore.ipynb).

## Overview

Given ~100,000 customer records with 27 raw columns (income, loans, payment
behaviour, credit utilization, etc.), the notebook cleans the messy real-world
data, engineers usable numeric features, and trains four classifiers to predict
the `Credit_Score` label. **XGBoost** delivers the best accuracy at **~79%**.

## Dataset

| File | Rows | Description |
|------|------|-------------|
| `datasets/Creditscore/train.csv` | 100,000 | Labeled training data (includes `Credit_Score`) |
| `datasets/Creditscore/test.csv`  | 50,000  | Unlabeled test data |

**Target:** `Credit_Score` — one of `Poor`, `Standard`, `Good`.

**Features (raw):** `Age`, `SSN`, `Occupation`, `Annual_Income`,
`Monthly_Inhand_Salary`, `Num_Bank_Accounts`, `Num_Credit_Card`,
`Interest_Rate`, `Num_of_Loan`, `Type_of_Loan`, `Delay_from_due_date`,
`Num_of_Delayed_Payment`, `Changed_Credit_Limit`, `Num_Credit_Inquiries`,
`Credit_Mix`, `Outstanding_Debt`, `Credit_Utilization_Ratio`,
`Credit_History_Age`, `Total_EMI_per_month`, `Amount_invested_monthly`,
`Payment_Behaviour`, `Monthly_Balance`, and more.

## Workflow

The notebook proceeds through the following stages:

1. **Data loading & inspection** — read the training CSV, review nulls and
   summary statistics.
2. **Dropping unnecessary features** — remove identifier/leakage columns
   (`Customer_ID`, `Month`, `Name`, `ID`, `Payment_of_Min_Amount`).
3. **Encoding categorical data** — `LabelEncoder` on `Occupation`,
   `Payment_Behaviour`, and `Credit_Mix`.
4. **Cleaning garbage values** — strip placeholder/junk values from `SSN` and
   convert it to a numeric type.
5. **Feature transformation** — parse `Credit_History_Age` (e.g. "22 Years and
   1 Months") into a single numeric value.
6. **One-hot encoding loans** — split the multi-valued `Type_of_Loan` column
   into individual binary loan-type features.
7. **Outlier handling** — cap/replace extreme values using the IQR method and
   clip out-of-range ages and interest rates.
8. **Missing value imputation** — fill missing salary, credit limit, and age
   values with sensible defaults/means.
9. **Modeling** — split the data (70/30) and train four classifiers, comparing
   their accuracy with confusion matrices.

## Models & Results

| Model | Test Accuracy |
|-------|:-------------:|
| Logistic Regression | 0.546 |
| Decision Tree | 0.704 |
| Random Forest | 0.754 |
| **XGBoost** | **0.793** |

Hyperparameters for the tree-based models were tuned with `GridSearchCV`
(the search grids are kept as comments in the notebook, with the best
parameters applied directly for reproducibility).

## Tech Stack

- **Python 3.11**
- **pandas** / **numpy** — data manipulation
- **scikit-learn** — preprocessing, Logistic Regression, Decision Tree, Random Forest, metrics
- **xgboost** — gradient-boosted classifier
- **seaborn** / **matplotlib** — visualization
- **Jupyter Notebook**

## Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib jupyter
```

### Run the notebook

```bash
git clone https://github.com/tirth252/credit_score_classification_ml_project.git
cd credit_score_classification_ml_project
jupyter notebook creditScore.ipynb
```

Then run the cells top to bottom. The dataset paths are relative
(`datasets/Creditscore/`), so run the notebook from the repository root.

## Project Structure

```
.
├── creditScore.ipynb              # Main notebook: cleaning, features, modeling
├── datasets/
│   └── Creditscore/
│       ├── train.csv              # Labeled training data
│       └── test.csv               # Unlabeled test data
└── README.md
```

## Notes

- GitHub renders `.ipynb` files directly, so you can read the full analysis and
  view the plots without running anything locally.
- The training data contains intentionally messy values (placeholder strings,
  out-of-range numbers, mixed types); most of the notebook is dedicated to
  cleaning these before modeling.
