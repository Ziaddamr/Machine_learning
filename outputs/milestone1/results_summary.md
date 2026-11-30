# Milestone 1 - baseline results (validation split; test split untouched)

## Regression (target: ADR)

| Model             |   CV MAE |   CV RMSE |   CV R2 |   Val MAE |   Val RMSE |   Val R2 |   Fit (s) |
|:------------------|---------:|----------:|--------:|----------:|-----------:|---------:|----------:|
| dummy_mean        |   31.493 |    41.363 |  -0     |    31.758 |     42.139 |   -0     |     0.495 |
| linear_regression |   15.648 |    22.814 |   0.696 |    15.484 |     22.721 |    0.709 |     0.494 |

## Classification (target: IsCanceled)

| Model               |   CV Acc |   CV F1 |   CV ROC-AUC |   Val Acc |   Val Prec |   Val Recall |   Val F1 |   Val ROC-AUC |   Val PR-AUC |   Fit (s) |
|:--------------------|---------:|--------:|-------------:|----------:|-----------:|-------------:|---------:|--------------:|-------------:|----------:|
| dummy_most_frequent |    0.698 |   0     |        0.5   |     0.698 |      0     |        0     |    0     |         0.5   |        0.302 |     0.484 |
| logistic_regression |    0.746 |   0.479 |        0.797 |     0.744 |      0.628 |        0.375 |    0.469 |         0.803 |        0.616 |     1.18  |

## Clustering (no target)

| Algorithm   |   k |   Rows |   Silhouette |   Davies-Bouldin |   Calinski-Harabasz |   Fit (s) |
|:------------|----:|-------:|-------------:|-----------------:|--------------------:|----------:|
| kmeans      |   4 |  53042 |        0.255 |             1.25 |             16241.2 |     3.862 |

### K-Means baseline cluster profiles

|   cluster |   n_bookings |   mean_lead_time |   mean_nights |   mean_guests |   pct_with_children |   mean_adr |   pct_repeated_guest |   pct_of_bookings | top_MarketSegment   | top_CustomerType   | top_DepositType   |   post_hoc_cancel_rate_pct |
|----------:|-------------:|-----------------:|--------------:|--------------:|--------------------:|-----------:|---------------------:|------------------:|:--------------------|:-------------------|:------------------|---------------------------:|
|         0 |        31922 |            108.1 |           3.8 |           2   |                 0.4 |      109.3 |                  0   |              60.2 | Online TA (71%)     | Transient (83%)    | No Deposit (98%)  |                       35.5 |
|         1 |         1539 |             12.3 |           1.8 |           1.3 |                 1.9 |       71   |                100   |               2.9 | Corporate (57%)     | Transient (88%)    | No Deposit (99%)  |                       12.2 |
|         2 |         4741 |             86.7 |           3.3 |           3.4 |                99.3 |      156.6 |                  0.1 |               8.9 | Online TA (79%)     | Transient (91%)    | No Deposit (100%) |                       35.4 |
|         3 |        14840 |             17.3 |           1.8 |           1.7 |                 0.4 |      106.6 |                  0   |              28   | Online TA (56%)     | Transient (81%)    | No Deposit (99%)  |                       19.1 |

_post_hoc_cancel_rate_pct is computed after clustering for description only._
