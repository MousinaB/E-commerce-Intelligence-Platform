# E-commerce Intelligence Platform

A Python project for analyzing the UCI Online Retail transaction dataset and developing reusable e-commerce analytics and machine-learning workflows.

## Objectives

- Understand transaction, product, customer, and country-level sales data.
- Prepare traceable cleaned datasets while preserving the original source data.
- Analyze sales and customer value with RFM segmentation.
- Recommend related products using item-based collaborative filtering.
- Prepare customer purchase features and evaluate a future-purchase prediction model.
- Provide a foundation for a future business dashboard and customer-facing tools.

## Dataset

The project uses the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online%2Bretail), a transactional dataset for a UK-based online retailer. The original workbook belongs in `data/raw/`; prepared datasets are written separately under `data/processed/`.

Current data counts:

- Original workbook: **541,909 records**.
- General cleaned dataset: **524,878 records**. Valid transactions with missing customer IDs remain available for overall sales analysis.
- Customer-analysis dataset: **392,692 records**, containing transactions with known customer IDs.
- Customer purchase feature dataset: **3,317 customers**.
- RFM analysis: **4,338 customers**.

## Technology stack

- **Python** for the project modules and analysis workflows.
- **Pandas** for reading, preparing, and analyzing tabular data.
- **NumPy** for item-based cosine similarity in the recommendation module.
- **Matplotlib** for saved sales and segmentation charts.
- **Seaborn** is included in the environment for analysis and visualization work.
- **Scikit-learn** for the Random Forest workflow in the prediction notebook.
- **Streamlit** is planned for a future dashboard; the dashboard is not implemented yet.

Install the pinned dependencies from the project root after creating and activating a Python virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell, activate the environment and install dependencies with:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Some Windows environments enforce Application Control policies that block scikit-learn's compiled libraries. In those environments, the Random Forest notebook workflow may not run locally.

## Project structure

```text
data/
  raw/                 Original source data (excluded from Git)
  processed/           Cleaned datasets and analysis outputs (excluded from Git)
notebooks/             Notebook-based prediction workflow
src/
  analytics/           Initial inspection and sales analysis
  preprocessing/       Data validation and cleaning
  segmentation/        RFM metrics and customer segments
  recommendation/      Item-based collaborative filtering
  prediction/          Customer purchase feature preparation
  data/                Reserved for shared data utilities
  chatbot/             Planned
  search/              Planned
models/                Saved model artifacts
dashboard/             Planned Streamlit dashboard
reports/               Generated charts (excluded from Git)
tests/                 Planned automated tests
```

## Implemented analysis modules

### Initial data analysis

`src/analytics/initial_analysis.py` reads the raw workbook and reports its dimensions, columns, data types, missing values, duplicates, descriptive statistics, and basic business metrics. It does not clean or modify the workbook.

### Data cleaning and preprocessing

`src/preprocessing/data_cleaning.py` validates the required fields, reports data-quality findings, removes cancelled invoices, exact duplicate rows, and rows with nonpositive quantities or prices, then adds line revenue. It saves `cleaned_retail.csv`, `customer_analysis.csv`, and a cleaning report under `data/processed/`. The general dataset retains valid transactions with missing customer IDs; the customer-analysis dataset excludes those rows.

### Sales analysis

`src/analytics/sales_analysis.py` calculates revenue by country, displays the top ten countries, and saves a chart under `reports/`.

### RFM customer segmentation

`src/segmentation/rfm_segmentation.py` calculates customer Recency, Frequency, and Monetary values, applies rank-first quartile scores, assigns customer segments, and saves segment results and charts. The current analysis covers **4,338 customers**.

### Item-based collaborative filtering

`src/recommendation/collaborative_filtering.py` builds binary customer-product interactions and uses NumPy cosine similarity between product-customer vectors. It combines similarities across products a customer has purchased, excludes those products from recommendations, and returns the highest-scoring products with their most common descriptions.

### Customer purchase prediction

`src/prediction/customer_purchase_prediction.py` prepares historical customer features and the `PurchasedNext90Days` target, then saves `customer_purchase_features.csv`. The notebook `notebooks/customer_purchase_prediction.ipynb` contains the Random Forest training and evaluation workflow and exports a model and customer prediction table. The feature table contains **3,317 customers**.

The notebook's recorded evaluation results are **ROC-AUC 0.7390** and **PR-AUC 0.8200**. Its model configuration is 200 estimators, `max_depth=8`, `class_weight='balanced'`, `random_state=42`, and `n_jobs=-1`, using an 80/20 stratified train/test split. These are notebook-run results; they are not recalculated when this README is generated.

## Planned work

The following project areas are planned and are not yet implemented:

- Streamlit dashboard
- Chatbot
- Semantic product search
- Automated tests

This repository documents analysis and model-development work. It does not represent a production deployment.
