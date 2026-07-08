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

## Class Distribution

The target label `Credit_Score` is **imbalanced** — `Standard` accounts for
just over half of the records, while `Good` is the smallest class:

| Class | Count | Share |
|-------|------:|------:|
| Standard | 53,174 | 53.2% |
| Poor | 28,998 | 29.0% |
| Good | 17,828 | 17.8% |

```
Standard  ██████████████████████████  53.2%
Poor      ██████████████              29.0%
Good      █████████                   17.8%
```

The notebook also plots a KDE (density) curve of the encoded `Credit_Score`
labels before modeling to visualize this skew. Because `Standard` dominates,
accuracy alone can be misleading — the confusion matrices in the notebook show
how each model performs per class.

## Preprocessing

The raw data is intentionally messy (placeholder strings, out-of-range numbers,
mixed types, multi-valued fields), so most of the notebook is dedicated to
cleaning it before modeling:

1. **Data loading & inspection** — read the training CSV, review nulls and
   summary statistics.
2. **Dropping unnecessary features** — remove identifier/leakage columns
   (`Customer_ID`, `Month`, `Name`, `ID`, `Payment_of_Min_Amount`).
3. **Encoding categorical data** — `LabelEncoder` applied to `Occupation`,
   `Payment_Behaviour`, and `Credit_Mix`.
4. **Cleaning garbage values** — drop junk `SSN` entries (e.g. `#F%$D@*&8`),
   strip formatting, and cast `SSN` to a numeric type.
5. **Feature transformation** — parse `Credit_History_Age` strings like
   `"22 Years and 1 Months"` into a single numeric value via regex.
6. **One-hot encoding loans** — split the multi-valued `Type_of_Loan` column
   into individual binary loan-type columns (auto loan, credit-builder loan,
   home equity loan, etc.).
7. **Type coercion** — strip stray `_` characters and empty strings from numeric
   columns that were read as objects, then cast them to `float`.
8. **Outlier handling** — cap extreme values with the **IQR method**
   (1.5 × IQR fences), clip out-of-range `Age` (< 0 or > 100) and drop rows with
   `Interest_Rate > 30`, and floor negative counts/amounts at 0.
9. **Missing value imputation** — fill missing `Monthly_Inhand_Salary` with 0,
   replace `_` in `Changed_Credit_Limit`, and impute invalid ages with the mean
   of valid ages.
10. **Train/test split** — split the cleaned data 70/30 with
    `train_test_split` before fitting the models.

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
