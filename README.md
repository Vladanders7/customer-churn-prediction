# Customer Churn Prediction

This project focuses on predicting customer churn for a telecom company using supervised machine learning.

The goal is to estimate the probability that a customer will churn based on demographic information, service usage, contract type and billing features.

## Dataset

The dataset comes from a Kaggle Playground competition.

Raw data files are not included in this repository.

Expected files:

* `train.csv`
* `test.csv`
* `sample_submission.csv`

## Project structure

```text
.
├── 01_eda_and_modeling.ipynb
├── 02_training_and_submission.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Approach

The project includes:

* exploratory data analysis;
* target distribution analysis;
* churn rate analysis by categorical features;
* numerical feature analysis;
* anomaly and outlier checks;
* feature engineering;
* CatBoostClassifier training;
* validation using ROC-AUC;
* Kaggle submission generation.

## Model

The final model is based on `CatBoostClassifier`.

CatBoost was chosen because the dataset contains many categorical features, and CatBoost can handle them directly without manual one-hot encoding.

## Feature engineering

Several additional features were created based on EDA insights:

* `is_month_to_month`
* `is_new_customer`
* `new_monthly_contract`
* `has_internet`
* `num_extra_services`
* `num_total_services`
* `monthly_charge_per_service`
* `avg_charge_per_month`
* `charge_diff`

Feature engineering provided a small improvement in validation ROC-AUC.

| Model                          | Validation ROC-AUC |
| ------------------------------ | -----------------: |
| Baseline CatBoost              |            0.91659 |
| CatBoost + feature engineering |            0.91669 |

Feature engineering improvement: `+0.00009 ROC-AUC`

The improvement was small, which suggests that CatBoost was already able to capture many important relationships from the original features. However, some engineered features, especially `is_month_to_month`, were important for the final model.

## Results

Kaggle scores:

| Score type    | ROC-AUC |
| ------------- | ------: |
| Public Score  | 0.91346 |
| Private Score | 0.91481 |

## Key insights

According to EDA and CatBoost feature importance, the strongest churn-related signals were:

| Rank | Feature                      | Type       | Interpretation                                                                  |
| ---: | ---------------------------- | ---------- | ------------------------------------------------------------------------------- |
|    1 | `is_month_to_month`          | engineered | Whether the customer has a month-to-month contract                              |
|    2 | `tenure`                     | original   | How long the customer has been with the company                                 |
|    3 | `MonthlyCharges`             | original   | Current monthly payment                                                         |
|    4 | `PaymentMethod`              | original   | Selected payment method                                                         |
|    5 | `avg_charge_per_month`       | engineered | Average historical monthly charge                                               |
|    6 | `TotalCharges`               | original   | Total amount charged to the customer                                            |
|    7 | `Contract`                   | original   | Original contract type                                                          |
|    8 | `OnlineSecurity`             | original   | Online security service status                                                  |
|    9 | `PaperlessBilling`           | original   | Whether the customer uses paperless billing                                     |
|   10 | `monthly_charge_per_service` | engineered | Monthly charge per connected service                                            |
|   11 | `InternetService`            | original   | Internet service type                                                           |
|   12 | `MultipleLines`              | original   | Whether the customer has multiple phone lines                                   |
|   13 | `TechSupport`                | original   | Tech support service status                                                     |
|   14 | `StreamingTV`                | original   | Streaming TV service status                                                     |
|   15 | `SeniorCitizen`              | original   | Whether the customer is a senior citizen                                        |
|   16 | `charge_diff`                | engineered | Difference between current monthly charge and historical average monthly charge |

The top overall features were `is_month_to_month`, `tenure`, `MonthlyCharges` and `PaymentMethod`.

Among the engineered features, `is_month_to_month` was the strongest one and also became the most important feature overall according to CatBoost feature importance.

The model showed that contract type, customer tenure and billing-related features played the strongest role in churn prediction. Customers with month-to-month contracts and lower tenure tend to have a higher churn risk.

These insights should be interpreted as model-based associations rather than direct causal effects.

## Business interpretation

The model can help a telecom company identify customers with a high probability of churn and prioritize retention actions.

Possible business actions:

* focus retention efforts on customers with month-to-month contracts;
* pay special attention to new customers during their first months;
* offer incentives for switching to longer-term contracts;
* monitor customers with high monthly charges;
* promote services such as online security or tech support if they are associated with lower churn risk.

## Final workflow

The final training notebook performs the following steps:

1. Loads `train.csv`, `test.csv` and `sample_submission.csv`.
2. Creates additional features using feature engineering.
3. Trains CatBoostClassifier on the full training dataset.
4. Predicts churn probabilities for the test dataset.
5. Creates a Kaggle submission file.

## Requirements

Main libraries used:

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* catboost
* jupyter

## Notes

The repository does not include raw Kaggle data files. To reproduce the results, download the dataset from Kaggle and place the CSV files in the project directory.
