# Feature Engineering Documentation

Seven features were engineered from the original columns. Each is listed with its formula, the reason it was included, and any caveat. All were created before the train/test split, which is a known limitation for `HighSpender` and `ChargeZ` (see the preprocessing report).

## 1. AvgMonthlySpend

Formula: `TotalCharges / (Tenure + 1)`

This estimates the average amount a customer has paid per month over their relationship with the company. The `+ 1` avoids division by zero for customers with a tenure of 0. The feature was included because a customer's historical spending pattern may differ from their current monthly charge. It has 46 IQR outliers and 10 Z-score outliers in the training set, which were capped.

## 2. ChargeRatio

Formula: `MonthlyCharges / (TotalCharges + 1)`

This compares the current monthly charge with the lifetime total. A high ratio suggests a recently increased bill or a short history. The `+ 1` avoids division by zero. It has 40 IQR outliers and 7 Z-score outliers, which were capped.

## 3. ChargeDeviation

Formula: `TotalCharges - MonthlyCharges * Tenure`

This measures how far the lifetime total differs from what the current monthly rate would predict. A negative value suggests the customer paid less in the past than their current rate implies, which could indicate a price increase or a discount that ended. It has 8 IQR outliers and 1 Z-score outlier, which were capped.

## 4. IsNewCustomer

Formula: `1 if Tenure <= 12 else 0`

A binary flag for customers in their first year. Early-tenure customers are commonly the highest churn risk. Note that this feature is equivalent to the `0-1yr` category of `TenureBand`, so the two carry the same information. It is listed among the top features, but its importance reflects the tenure pattern described in the preprocessing report.

## 5. TenureBand

Bins on `Tenure`: `0-1yr` (0 to 12), `1-3yr` (13 to 36), `3-6yr` (37 to 72), and `6yr+` (over 72). The bins assume `Tenure` is measured in months. The band was ordinal encoded from 0 to 3 for the model. This is the highest-importance feature in the final model. The training-set churn rates by band were 63.1% for `0-1yr` and 0% for the other bands, so the band reflects a strong pattern in the data (see the preprocessing report, section 5).

## 6. HighSpender

Formula: `1 if MonthlyCharges > median(MonthlyCharges) else 0`

A binary flag for customers paying above the median monthly charge. The median was computed on the full dataset before the split, which is a known limitation. Recomputing it on the training set only would remove it. It is a threshold of `MonthlyCharges`, so it is partly redundant with that column.

## 7. ChargeZ

Formula: `(MonthlyCharges - mean(MonthlyCharges)) / std(MonthlyCharges)`

The standardised monthly charge. Like `HighSpender`, it uses full-dataset statistics. It is a linear rescaling of `MonthlyCharges`, so it is perfectly redundant with that column for the model and has an identical correlation with `Churn`. It should be removed in a future version. It is retained in the submitted pipeline because it was part of the first full run, and removing it would change the reported results.

## Summary

Of the seven features, `TenureBand`, `IsNewCustomer`, and `AvgMonthlySpend` contributed most to the model. `ChargeZ` and `HighSpender` add no information beyond `MonthlyCharges`. `IsNewCustomer` duplicates the first band of `TenureBand`. These overlaps are documented here so that the feature set is not mistaken for seven independent signals.
