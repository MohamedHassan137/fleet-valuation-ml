Fleet Asset Valuation & Market Analysis

Overview

This project addresses a core fleet management and asset valuation question:

"How much could comparable trucks be advertised for in the used-truck market?"

Using external U.S. commercial truck listings and internal fleet finance records, this repository implements an end-to-end machine learning workflow covering data quality auditing, business-logic cleaning, exploratory data analysis (EDA), 5-model regression benchmarking with Pipeline and GridSearchCV, comparable fleet valuation, and multivariate anomaly detection via IsolationForest.

Data Architecture & Cleaning

Source Datasets

External Marketplace (truck-paper.xlsx, sheet tp_listings): 5,366 raw U.S. used-truck listings across 14 columns.

Internal Fleet (truck-finance.xlsx, sheet truck_finance): 968 raw records (955 unique unit_ids) across 22 columns.

Strict Modeling Rule

The two datasets are never joined on unit_id or id. External market pricing is connected to internal fleet assets strictly through shared vehicle attributes: truck_brand (make), truck_age (year), and truck_mileage (odometer).

Cleaning & Feature Engineering Summary

Marketplace Cleaning (5,366 -> 5,325 rows):

Standardized text casing and whitespace across brand, model, engine, and transmission fields.

Dropped transmission_manufacturer (23.31% missing with redundant aliases).

Converted zero-coded scraper placeholders in truck_horsepower (< 150 HP) and number_of_speed (== 0) to NaN for leakage-safe median imputation inside each Pipeline.

Removed 41 extreme/placeholder rows (0.76%) using transparent business rules: price outside $10,000–$250,000 (8 rows), model year outside 2005–2026 (24 rows), and mileage placeholders (9 rows).

Engineered truck_age relative to the listing reference year (2025), clipped at 0.

Internal Fleet Cleaning (968 -> 955 unique units):

Normalized status and ownership labels, and mapped abbreviated/misspelled make values (e.g., FRHT, VOVLO, KW, PTRB, WSTR) to standard marketplace brands.

Resolved 13 duplicate unit_id records by prioritizing active status, valid odometer readings, positive Fair Market Value (FMV), and latest record ID.

Exploratory Data Analysis

Key market patterns identified during EDA:

Price Distribution: Advertised prices are right-skewed, driven by newer, low-mileage commercial units.

Non-Linear Depreciation: Truck values depreciate steeply in the first 5–7 years before flattening out for older high-mileage rigs.

Primary Numerical Drivers: truck_age and truck_mileage exhibit strong negative relationships with advertised price, while truck_horsepower and number_of_speed correlate positively.

Machine Learning Modeling & Results

Five regression models were trained on an 80/20 train-test split (4,260 train / 1,065 test rows) using 7 features (truck_age, truck_mileage, truck_horsepower, number_of_speed, truck_brand, engine_manufacturer, transmission). Each model was wrapped in a dedicated preprocessing Pipeline (SimpleImputer, StandardScaler, OneHotEncoder) and tuned via 5-fold GridSearchCV optimizing Mean Absolute Error (MAE).

5-Model Leaderboard (Hold-Out Test Set)

Rank

Model

5-Fold CV MAE ($)

Test MAE ($)

Test RMSE ($)

Test R2

1

XGBoost Regressor

$6,666.88

$6,541.53

$10,446.75

0.8840

2

Random Forest Regressor

$6,769.17

$6,833.19

$10,786.23

0.8764

3

Support Vector Regression (SVR)

$6,938.90

$7,155.99

$11,079.97

0.8696

4

Linear Regression

$10,488.76

$10,703.66

$15,320.81

0.7506

5

Lasso Regression (L1)

$10,455.24

$10,707.35

$15,474.80

0.7456

Key Takeaways

Winning Model: XGBoost Regressor achieved the lowest test error (MAE = $6,541.53, R2 = 0.8840), outperforming the runner-up (Random Forest) by $291.66 lower MAE and reducing prediction error by 38.9% compared to Linear Regression.

Feature Importance (Random Forest): truck_age (48.98%), truck_mileage (24.10%), truck_horsepower (12.19%), and number_of_speed (5.68%) account for over 90% of predictive power.

Comparable Fleet Valuation

Because internal fleet records do not track horsepower, transmission, or gear count, a dedicated 3-feature Random Forest model (truck_brand, truck_age, truck_mileage) was trained on the clean marketplace data (Test R2 = 0.7134, MAE = $10,192) to score eligible internal fleet units.

Active Unique Trucks: 322

Eligible for Estimation: 308 (95.7%)

Excluded (Missing Odometer): 14 (4.3%)

Book FMV Benchmark (55 Active Units with Recorded FMV > $0):

Average Recorded Book FMV: $72,611

Average Estimated Advertised Price: $84,672

Average Spread (Estimated - Book FMV): +$12,061

Multivariate Anomaly Detection

Unsupervised IsolationForest pipelines (SimpleImputer + StandardScaler + IsolationForest) were applied to identify unusual pricing or mileage-age combinations:

External Marketplace: Flagged 106 anomalies out of 5,325 clean listings (1.99%, contamination=0.02), highlighting specialty rigs, unusually low-mileage older models, and high-spec outliers.

Internal Active Fleet: Flagged 10 active units out of 308 eligible trucks (contamination=0.03), primarily identifying very high-mileage (>1M miles) or older low-mileage units for manual review.

Getting Started

Prerequisites

Python 3.9+

Jupyter Notebook or JupyterLab

Installation & Usage

git clone https://github.com/<your-username>/fleet-valuation-ml.git
cd fleet-valuation-ml
pip install -r requirements.txt
jupyter notebook notebooks/fleet_asset_valuation.ipynb


Running the notebook end-to-end reproduces all data audits, charts, model tuning results, and exported CSVs in data/processed/.

License

This project is licensed under the MIT License. See the LICENSE file for details.
