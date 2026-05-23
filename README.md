## Data

This project uses three public datasets:

1. Credit Card Fraud Detection  
   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

2. Simulated Credit Card Transactions Fraud Detection  
   https://www.kaggle.com/datasets/kartik2112/fraud-detection

3. Numenta Anomaly Benchmark  
   https://github.com/numenta/NAB

Large raw data files are not committed to the repository.
Download the datasets manually and place them under `data/raw/`.


## Initial Baseline: Z-Score on Transaction Amount

The first baseline in this project uses the `creditcard.csv` dataset, which contains anonymized credit card transactions. The target label is `Class`, where `0` represents a legitimate transaction and `1` represents a fraudulent transaction.

The baseline is implemented in `scripts/run_zscore_demo.py`.

This script applies univariate z-score anomaly detection to the transaction `Amount` feature. Two versions are evaluated: raw `Amount` z-score and log-transformed `Amount` using `log1p(Amount)`.

The purpose of this baseline is not to build a strong fraud detector, but to test whether unusually large or small transaction amounts are enough to identify fraud.

### Results

The results show that the univariate z-score baseline performs poorly for fraud detection.

Using the raw `Amount` z-score with threshold `|z| > 3.0`:

| Metric | Value |
|---|---:|
| Flagged transactions | 4,076 |
| Flagged rate | 1.43% |
| True positives | 11 |
| False positives | 4,065 |
| False negatives | 481 |
| Precision | 0.27% |
| Recall | 2.24% |
| F1-score | 0.48% |

Lower thresholds increase recall only by flagging an impractically large fraction of the dataset. For example, with raw `Amount` z-score threshold `|z| > 0.2`, the method captures 79.88% of fraud cases, but flags 75.86% of all transactions.

Higher thresholds detect true amount outliers, but these rarely correspond to fraud. For example, with threshold `|z| > 10.0`, the method flags 407 transactions, but none of them are fraud.

The same issue appears after applying `log1p(Amount)`. At threshold `|z| > 3.0`, the method flags 218 transactions, but captures zero fraud cases.

### Interpretation

This shows that extreme transaction amount is not the same as fraud. Many high-amount transactions are legitimate, while many fraudulent transactions have normal-looking amounts.

Therefore, transaction amount alone is not sufficient for fraud detection. This motivates the next stages of the project: empirical p-values by feature, multivariate Mahalanobis / chi-square-style anomaly scoring, and threshold analysis across multiple anomaly scores.


## Empirical P-Values by Feature

The second anomaly detection approach computes empirical p-values for multiple transaction features. Unlike z-scores, empirical p-values do not assume a normal distribution. Instead, each value is compared directly against the observed distribution of the same feature.

For the `Amount` feature, an upper-tail p-value is used, since unusually large transaction amounts may be suspicious. For the anonymized PCA features `V1` to `V28`, two-sided empirical p-values are used, since unusually high or unusually low values may both be anomalous.

For each transaction, the minimum empirical p-value across all selected features is used as an anomaly signal. The anomaly score is defined as:

`score = -log10(min empirical p-value)`

This means that smaller p-values produce larger anomaly scores.

### Multiple-Testing Correction

Because the method checks many features for each transaction, a low minimum p-value can occur simply because many features are being tested. To account for this, the project also applies a Bonferroni correction:

`corrected p-value = min empirical p-value × number of tested features`

The corrected p-value is clipped at 1.0 and converted into a Bonferroni-corrected anomaly score.

### Results

The uncorrected empirical p-value method improves substantially over the univariate z-score baseline, but it is very aggressive. At low thresholds, it flags a large fraction of the dataset because it only requires one feature to appear unusual.

The Bonferroni-corrected version is more conservative and gives a better precision-recall tradeoff.

Example Bonferroni-corrected results:

| Threshold | Flagged Rate | True Positives | False Positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 5.03% | 420 | 13,896 | 2.93% | 85.37% | 5.67% |
| 1.3 | 2.45% | 325 | 6,639 | 4.67% | 66.06% | 8.72% |
| 2.0 | 0.50% | 129 | 1,290 | 9.09% | 26.22% | 13.50% |
| 2.5 | 0.16% | 77 | 371 | 17.19% | 15.65% | 16.38% |
| 3.0 | 0.04% | 26 | 97 | 21.14% | 5.28% | 8.46% |

### Interpretation

Empirical p-values perform better than the z-score baseline because they use all transaction features and avoid the normality assumption. The method is especially useful for identifying which feature made a transaction unusual.

However, using the minimum p-value across many features creates a multiple-testing effect. The Bonferroni correction reduces this issue by making the anomaly score more conservative.

Overall, empirical p-values provide a stronger and more interpretable anomaly detection baseline than univariate z-scores, while also motivating the next step: multivariate anomaly scoring using Mahalanobis / chi-square-style statistics.


## Multivariate Mahalanobis / Chi-Square Anomaly Score

The third anomaly detection approach uses a multivariate Mahalanobis-style statistic. Unlike the previous methods, this approach does not evaluate each feature separately. Instead, it measures how far each transaction is from the normal multivariate transaction pattern.

The method is implemented in `scripts/run_chi_square_demo.py`.

The selected features are the anonymized PCA features `V1` to `V28`, together with `log1p(Amount)`. The reference distribution is estimated using only legitimate transactions, where `Class = 0`. This means the method first estimates the center and covariance structure of normal transactions, and then scores all transactions by their distance from that normal behavior.

The main score is the squared Mahalanobis distance:

`D² = (x - μ)^T Σ⁻¹ (x - μ)`

where `x` is a transaction feature vector, `μ` is the mean vector of normal transactions, and `Σ⁻¹` is the pseudo-inverse covariance matrix estimated from normal transactions.

A larger `D²` value means that the transaction is farther from the normal transaction cloud and is therefore more anomalous.

### Chi-Square Interpretation

Under an approximate multivariate-normal assumption, the squared Mahalanobis distance can be interpreted using a chi-square distribution with degrees of freedom equal to the number of features.

The project therefore also computes:

`mahalanobis_chi2_pvalue`

and

`mahalanobis_chi2_score = -log10(mahalanobis_chi2_pvalue)`

However, in this dataset, the chi-square p-values become extremely small for many high-distance transactions and can numerically underflow to zero. As a result, many extreme transactions receive the same capped chi-square score, which reduces the score's practical resolution.

For this reason, the raw Mahalanobis `D²` statistic is treated as the primary anomaly score, while the chi-square p-value is kept mainly for theoretical interpretation.

### Results

The Mahalanobis method performs better than the previous statistical baselines, especially when using the raw `D²` score.

Example results using raw Mahalanobis `D²`:

| Threshold | Flagged Rate | True Positives | False Positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 19.16% | 460 | 54,112 | 0.84% | 93.50% | 1.67% |
| 50 | 6.17% | 434 | 17,133 | 2.47% | 88.21% | 4.81% |
| 100 | 2.41% | 412 | 6,460 | 6.00% | 83.74% | 11.19% |
| 150 | 1.57% | 410 | 4,064 | 9.16% | 83.33% | 16.51% |
| 200 | 1.18% | 406 | 2,942 | 12.13% | 82.52% | 21.15% |

The best result in this experiment appears around `D² > 200`, where the method captures 406 out of 492 fraud cases while flagging only 1.18% of all transactions.

### Interpretation

The Mahalanobis distance method is a meaningful improvement over the univariate z-score baseline and the feature-wise empirical p-value approach. It uses the full transaction vector and captures transactions that are jointly unusual, even if no single feature alone is enough to explain the anomaly.

However, it is still not a strong standalone fraud detector. At `D² > 200`, the recall is high at 82.52%, but precision is only 12.13%. This means that most flagged transactions are still legitimate.

This result highlights an important distinction:

`anomalous transaction ≠ fraudulent transaction`

Mahalanobis distance detects transactions that are far from the normal transaction distribution. Fraud detection, however, requires identifying transactions that are specifically fraud-like. Some legitimate transactions are unusual, and some fraudulent transactions may still look close to normal behavior.

Therefore, the Mahalanobis score is best understood as a statistical anomaly screening score. It can be useful as a baseline, as an interpretable risk signal, or as an additional feature for a supervised fraud detection model, but it is not sufficient as a final fraud classifier.


## NAB NYC Taxi Dataset
The NAB NYC Taxi dataset demonstrates that anomaly detection in time-series data requires different assumptions than tabular fraud detection. In time series, unusualness depends not only on the value itself, but also on temporal context such as hour-of-day, weekday/weekend effects, holidays, and recent seasonal patterns.

Simple seasonal differences detect some NAB anomaly windows, but they still produce many false positives.

The next step should be:

Implement an event-based evaluation.