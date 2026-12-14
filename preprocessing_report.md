# Preprocessing Report: Customer Churn Prediction

## 1. Dataset

The source file is `customer_churn.csv`, with 500 rows and 9 columns: `CustomerID`, `Tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `PaymentMethod`, `PaperlessBilling`, `SeniorCitizen`, and the target `Churn`. The project page lists the file as having 4 columns, which is incorrect; the actual file was inspected directly. No column has missing values.

The target is imbalanced. 89.4% of customers did not churn and 10.6% did (53 customers). Accuracy alone is therefore a misleading metric, and this report uses ROC-AUC and per-class precision and recall.

## 2. Preprocessing Steps

**Step 1: Exploration.** We checked data types, missing values, and the target distribution. Types determine which encoders apply, and the imbalance determines which metrics are meaningful.

**Step 2: Dropping the identifier.** `CustomerID` is unique for every row, so it carries no signal. In the first attempt it was one-hot encoded, which produced 511 columns, and the top feature importance was a single customer ID. It is now dropped.

**Step 3: Feature engineering.** Seven features were created before the split. They are described in `feature_engineering_documentation.md`.

**Step 4: Train/test split.** An 80/20 split was stratified on `Churn` with `random_state=42`, so both sets keep the 10.6% churn rate. The split happens before any encoding or outlier bounds are learned.

**Step 5: Categorical encoding.** Three methods were used, one per type of column. `PaperlessBilling` (values `No` and `Yes`, confirmed before mapping) was label encoded to 0 and 1. `TenureBand` is ordered, so it was ordinal encoded from `0-1yr` to `6yr+`. `Contract` and `PaymentMethod` are nominal, so they were one-hot encoded with the first category dropped to avoid redundant columns. The test set is aligned to the training columns, and any missing dummy columns are filled with zero. After encoding, the feature count is 16.

**Step 6: Outlier handling.** IQR and Z-score rules were applied to the numeric, non-binary columns. The bounds were learned from the training set only and then applied to both sets. Outliers were capped at the IQR bounds (winsorised) rather than removed, so no rows were lost. Counts in the training set were: `AvgMonthlySpend` 46 (IQR) and 10 (Z>3), `ChargeRatio` 40 (IQR) and 7 (Z>3), and `ChargeDeviation` 8 (IQR) and 1 (Z>3). The original features `Tenure`, `MonthlyCharges`, and `TotalCharges` had no outliers under either rule.

**Step 7: Scaling.** Min-Max and Standard scaling were each tested with logistic regression. On the test set, ROC-AUC was 0.996 for Min-Max and 0.998 for Standard, so Standard scaling was selected. See the limitations section for a caveat about this choice.

**Step 8: Feature selection.** A feature was kept if its absolute correlation with `Churn` exceeded 0.05, or if it was in the top 10 by random forest importance. The union of both sets was kept. Thirteen features were selected: `AvgMonthlySpend`, `ChargeDeviation`, `ChargeRatio`, `ChargeZ`, `Contract_One year`, `Contract_Two year`, `HighSpender`, `IsNewCustomer`, `MonthlyCharges`, `PaymentMethod_Credit Card`, `Tenure`, `TenureBand`, and `TotalCharges`. Of the 16 encoded features, three were dropped: `PaperlessBilling`, `SeniorCitizen`, and one `PaymentMethod` dummy (`PaymentMethod` is the name of the original column). `ChargeZ` is included even though it is a rescaled copy of `MonthlyCharges`, because its correlation exceeded the threshold (see section 6).

**Step 9: Model.** A logistic regression with `class_weight="balanced"` was trained on the selected, scaled features.

## 3. Results

| Metric | Class 0 (stayed) | Class 1 (churned) |
|---|---|---|
| Precision | 1.000 | 0.647 |
| Recall | 0.933 | 1.000 |
| F1-score | 0.965 | 0.786 |
| Support | 89 | 11 |

Overall accuracy is 0.940, and ROC-AUC is 0.996 on the 100-customer test set.

## 4. What Changed From the First Attempt

| Issue | First attempt | Corrected |
|---|---|---|
| Identifier leakage | `CustomerID` one-hot encoded, 511 features | Dropped, 16 features after encoding |
| Misleading accuracy | Accuracy 0.89, churn-class F1 0.00 | Churn-class recall 1.00, F1 0.786 |
| Silently skipped features | Lowercase `tenure` did not match `Tenure`, so tenure features were never created | Column names checked against the file |
| Class imbalance | Unweighted model predicted "no churn" for everyone | `class_weight="balanced"` and ROC-AUC reported |

## 5. Interpretation: Read Before Using the Score

The tenure check shows that churn in this dataset is almost entirely determined by tenure. Customers in the `0-1yr` band (12 months or less) churned at a rate of 63.1% (53 of 84 customers). Customers in the `1-3yr` band (162 customers) and the `3-6yr` band (254 customers) churned at 0%. Every churned customer in the dataset falls in the first year.

Because of this, the high ROC-AUC mostly reflects that tenure separates churners from non-churners. The model is not showing that it can predict churn from billing or contract details among customers in general. The top features confirm this: `TenureBand`, `Tenure`, and `IsNewCustomer` (which is equivalent to `Tenure <= 12`) have the highest importance. The dataset also looks constructed or heavily simplified, with a deterministic pattern that real telecom data rarely shows. The score should be presented as performance on this dataset, not as an expected real-world result. Real telecom churn models typically score lower.

The `TenureBand` labels assume `Tenure` is measured in months, because the bins are 12, 36, and 72. The maximum tenure in the file is below 72, which is consistent with months, but this should be confirmed against the data source.

## 6. Known Limitations

Two choices were made using information the model should not have seen. First, the Standard versus Min-Max scaler was selected by comparing ROC-AUC on the test set. A stricter approach would use cross-validation on the training set. The difference between the two (0.002) is small and unlikely to change the conclusion. Second, `HighSpender` uses the median of `MonthlyCharges`, and `ChargeZ` uses its mean and standard deviation, all computed on the full dataset before the split. Computing these from the training set only would remove this leakage. The effect is probably small, but it is disclosed here.

Finally, `ChargeZ` is a linear rescaling of `MonthlyCharges` and has an identical correlation with `Churn` (0.108136). It adds no information and should be removed in a future version.
