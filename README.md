# Credit Risk Prediction

**A soft-voting ensemble reaches 93.6% accuracy and 99.4% precision on a held-out 20% of
32,581 loan applications. Its recall is 71.0%: it catches 883 of 1,244 defaulters and misses
361 of them.**

That second sentence is the one that matters. In credit risk, precision is the cheap metric --
a model can score near-perfect precision simply by predicting "default" only when it is
certain. What a lender loses money on is the defaulter it approved, and that is recall.

## The numbers

Held-out test set, 5,727 loans, 1,244 of them actual defaults (21.7%).

| Model | Accuracy | Precision |
|---|---|---|
| K-Nearest Neighbours | 79.43% | 55.65% |
| XGBoost | 94.27% | 97.31% |
| CatBoost | 94.27% | 97.71% |
| **Soft-voting ensemble** (KNN + CatBoost + LightGBM) | **93.61%** | **99.44%** |

Confusion matrix for the ensemble:

|  | predicted repay | predicted default |
|---|---|---|
| **actually repaid** | 4,478 | 5 |
| **actually defaulted** | 361 | 883 |

- Precision 883 / 888 = **99.44%**
- Recall 883 / 1,244 = **70.98%**
- F1 = **0.828**

Note on provenance: the notebook's `train_classifier` helper returns only accuracy and
precision, so recall was never printed during the run. The confusion matrix above is recovered
from the two reported metrics, which pin it uniquely -- accuracy 0.9360921948664223 and
precision 0.9943693693693694 admit exactly one integer solution whose class balance matches the
21.65% default rate recorded in the LightGBM training log. Re-run the notebook with
`classification_report` to confirm it directly.

## Data

Kaggle Credit Risk Dataset: 32,581 loan applications, 12 columns. Borrower attributes
(age, income, home ownership, employment length), loan attributes (amount, interest rate,
grade, intent) and credit history (prior default on file, credit history length).
Target is `loan_status`, where 1 = default.

Cleaning: applicants over 80 and employment lengths over 60 years were dropped as data-entry
errors (the raw file contains ages up to 144 and employment lengths of 123 years). 28,631 rows
survive, split 80/20 with `random_state=12`.

## Method

Engineered ratio features (`loan_to_income_ratio`, `loan_to_emp_length_ratio`,
`int_rate_to_loan_amt_ratio`), one-hot encoded the categoricals and standard-scaled the numerics.
Compared KNN, XGBoost, CatBoost and LightGBM, tuned LightGBM with Bayesian optimisation over
10-fold cross-validation, then combined KNN, CatBoost and LightGBM in a soft-voting ensemble.
AutoGluon was run as a benchmark.

Preprocessing hygiene is sound: `OneHotEncoder` and `StandardScaler` are both fit on the
training split only and merely applied to the test split, so no distributional information
leaks backwards.

## Honest caveats

1. **Recall is the weak point.** 29% of defaulters are approved. Whether that is acceptable
   depends on the ratio of interest earned on a good loan to principal lost on a bad one; the
   right operating threshold follows from that ratio, not from maximising precision.
2. **A row index leaked into the feature matrix.** `x_train.reset_index(inplace=True)` inserts
   the pre-split row position as a column, and it survives into training with roughly 4.7%
   importance in the feature-importance ranking. Row position is not a property of a borrower.
   It should be dropped and the model re-fit.
3. **Two features are downstream of the credit decision.** `loan_int_rate` (about 15% importance)
   and `loan_grade` are assigned *by the lender* on the basis of assessed risk. Using them to
   predict default is defensible for a portfolio-monitoring model but not for an underwriting
   model, which has to score an applicant before a rate exists.
4. **Feature importances come from a `RandomForestRegressor`** fit on a binary target. It ranks
   features acceptably but a classifier, or permutation importance, would be the correct tool.
5. **No calibration and no cost curve.** Expected loss per loan (PD x LGD x EAD) and a
   profit-versus-cutoff curve would say more to a lender than any accuracy figure.

## Run it

Open `credit_risk_prediction.ipynb`. It expects the Kaggle Credit Risk Dataset at
`/content/Credit Risk Dataset.zip` (the notebook was written in Google Colab).
