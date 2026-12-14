# Customer Churn Prediction Pipeline

A preprocessing and classification pipeline for predicting customer churn. It covers exploration, categorical encoding, feature engineering, outlier handling, scaling, feature selection, and a logistic regression model.

Repository: https://github.com/medhamishra426-cmyk/churn_prediction_pipeline

## Contents

| File | Description |
|---|---|
| `churn_prediction_pipeline.ipynb` | Main notebook. Run top to bottom; each section is labelled by day (1 to 7). |
| `churn_data.csv` | Processed dataset: 500 rows, 13 features plus the `Churn` target. |
| `preprocessing_report.md` | Every preprocessing step, the reason for it, results, and limitations. |
| `feature_engineering_documentation.md` | Formulas and rationale for the seven engineered features. |
| `requirements.txt` | Pinned package versions. |
| `figures/` | Plots referenced in the report: tenure by churn, feature importance, confusion matrix. |

## Setup

The notebook was developed in Google Colab with Python 3.13. It also runs locally.

1. Clone the repository:
   ```bash
   git clone https://github.com/medhamishra426-cmyk/churn_prediction_pipeline.git
   cd churn_prediction_pipeline
   ```

2. Install the pinned packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the raw dataset from the project source, https://bit.ly/customer-churn-data, and save it in the repository folder as `customer_churn.csv`. The raw file is not included in the repository, so the notebook can be checked against the original data.

4. Open the notebook in Jupyter or Colab and run all cells, using Restart and Run All so no stale variables are used.

## Running in Google Colab

1. Upload `churn_prediction_pipeline.ipynb` to Colab (File > Upload notebook).
2. Upload `customer_churn.csv` to the session's file panel, the folder icon on the left.
3. Run all cells. The notebook writes `churn_data.csv` to the same folder.

## Pipeline Overview

1. **Exploration:** data types, missing values, and the target distribution (10.6% churn).
2. **Identifier removal:** `CustomerID` is dropped because it is unique per row.
3. **Feature engineering:** seven features are created before the train/test split (see `feature_engineering_documentation.md`).
4. **Stratified split:** 80/20, `random_state=42`.
5. **Encoding:** label encoding (`PaperlessBilling`), ordinal encoding (`TenureBand`), and one-hot encoding (`Contract`, `PaymentMethod`).
6. **Outliers:** IQR and Z-score rules with bounds learned from the training set. Values are capped, not dropped.
7. **Scaling:** Min-Max and Standard scaling are compared; Standard is selected.
8. **Feature selection:** correlation with the target and random forest importance. Thirteen features are kept.
9. **Model:** logistic regression with balanced class weights.

## Results

On the 100-customer held-out test set:

| Metric | Stayed | Churned |
|---|---|---|
| Precision | 1.000 | 0.647 |
| Recall | 0.933 | 1.000 |
| F1-score | 0.965 | 0.786 |

Accuracy is 0.940 and ROC-AUC is 0.996.

**Interpret these results with care.** In this dataset, every churned customer has a tenure of 12 months or less, and churn is 63% within that first year and 0% after it. The model therefore mostly learns the tenure pattern. The score describes performance on this dataset, not expected performance on other customer data. See `preprocessing_report.md`, section 5.

## Known Limitations

- The scaler was chosen by comparing ROC-AUC on the test set rather than through cross-validation on the training set.
- `HighSpender` and `ChargeZ` use statistics computed before the split.
- `ChargeZ` is a rescaled copy of `MonthlyCharges`, and `IsNewCustomer` duplicates the first band of `TenureBand`.

These are documented in the preprocessing report with their likely effect.

## Testing

The notebook includes six automated checks: data integrity, matching train and test columns, no missing values after transformation, valid `TenureBand` range, probabilities between 0 and 1, and ROC-AUC above chance. All pass.

## Reproducibility

Random seeds are fixed (`random_state=42`) for the split, the random forest, and the model. With the pinned versions in `requirements.txt`, the results above should reproduce exactly.
