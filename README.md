# E-commerce Intelligence Platform

A Python analytics project built around the UCI Online Retail transactions. It provides reusable data preparation and analysis modules, item-based product recommendations, a saved Random Forest evaluation workflow, and a five-page Streamlit dashboard.

The platform is intended to help explore sales performance, understand customer value and purchasing patterns, and demonstrate data-driven retail workflows. It is an analytics project, not a production deployment.

## Business objectives

- Prepare reliable transaction datasets while preserving the original workbook.
- Monitor revenue, orders, products, and country-level performance.
- Segment customers using Recency, Frequency, and Monetary (RFM) metrics.
- Recommend products using customer purchase history.
- Evaluate customer purchase likelihood using a saved holdout/test-set model output.
- Present the implemented analyses through a filterable Streamlit dashboard.

## Dataset

The project uses the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online%2Bretail), a transaction-level dataset for a UK-based, registered non-store online retailer. The records cover transactions from 1 December 2010 to 9 December 2011 and include invoice, product, quantity, date, unit price, customer, and country fields. UCI reports 541,909 transactions. The dataset is licensed under CC BY 4.0; retain attribution when redistributing it.

Place the original workbook at `data/raw/Online Retail.xlsx`. Raw and processed data are excluded from Git by `.gitignore` and must be available locally to run the full workflow.

### Current data volumes

| Dataset/output | Current size |
|---|---:|
| Original Online Retail workbook | 541,909 transaction rows |
| General cleaned transactions | 524,878 rows |
| Customer-analysis transactions | 392,692 rows |
| RFM customer segments | 4,338 customers |
| Prepared purchase features and target | 3,317 customers |
| Saved purchase prediction results | 664 holdout/test-set customers |

## Technology

- **Python** for reusable analysis and data preparation modules.
- **Pandas** for tabular data loading, transformation, and analysis.
- **NumPy** for cosine similarity in collaborative filtering.
- **Streamlit** for the interactive dashboard and cached data loading.
- **Altair** for interactive dashboard visualizations.
- **Matplotlib** for saved analysis charts.
- **Scikit-learn / Random Forest** in the notebook's model training and evaluation workflow. The dashboard uses saved CSV outputs and does not import or load the pickle model.

## Project architecture

```text
.
├── data/
│   ├── raw/                     Original UCI files; ignored by Git
│   │   ├── Online Retail.xlsx
│   │   └── online+retail.zip
│   └── processed/               Cleaned and analytical CSV/JSON outputs; ignored by Git
├── dashboard/
│   ├── app.py                   Five-page Streamlit dashboard
│   └── utils/
│       └── data_loader.py       Shared cached processed-data loaders
├── models/
│   └── customer_purchase_model.pkl  Locally saved model; not loaded by the dashboard
├── notebooks/
│   └── customer_purchase_prediction.ipynb
├── reports/                     Generated analysis charts; ignored by Git
├── src/
│   ├── analytics/
│   │   ├── initial_analysis.py
│   │   └── sales_analysis.py
│   ├── preprocessing/
│   │   └── data_cleaning.py
│   ├── segmentation/
│   │   └── rfm_segmentation.py
│   ├── recommendation/
│   │   └── collaborative_filtering.py
│   ├── prediction/
│   │   └── customer_purchase_prediction.py
│   ├── chatbot/                 Reserved for future work
│   ├── data/                    Reserved for shared data utilities
│   └── search/                  Reserved for future work
├── tests/                       Reserved for automated tests
├── .gitignore
├── README.md
└── requirements.txt
```

Generated files in the current project workspace include:

- `data/processed/cleaned_retail.csv`
- `data/processed/customer_analysis.csv`
- `data/processed/customer_rfm_segments.csv`
- `data/processed/customer_purchase_features.csv`
- `data/processed/customer_purchase_predictions.csv`
- `data/processed/data_cleaning_report.json`
- PNG charts in `reports/`

The CSVs are local workflow outputs, not source-controlled project files. The dashboard reads the processed CSVs through the shared data loader. The JSON quality report and PNG charts are produced by analysis modules and are not required to render the dashboard pages.

## Implemented analysis modules

### Initial data analysis

`src/analytics/initial_analysis.py` reads the original workbook without changing it. It reports the dataset shape, columns, data types, missing values, duplicate rows, descriptive statistics, and basic transaction metrics.

### Data cleaning and preprocessing

`src/preprocessing/data_cleaning.py` validates input columns and types, reports data-quality findings, removes cancelled invoices, exact duplicate rows, and transactions with nonpositive quantities or unit prices, and calculates `Revenue = Quantity × UnitPrice`.

It saves two separate datasets and a JSON quality report. The general cleaned dataset retains otherwise valid transactions with missing `CustomerID`; the customer-analysis dataset excludes those transactions. The raw workbook is never modified.

| Output | Rows | Use |
|---|---:|---|
| `cleaned_retail.csv` | 524,878 | General sales analysis and dashboard pages |
| `customer_analysis.csv` | 392,692 | Customer segmentation and recommendations |

### Sales analytics

`src/analytics/sales_analysis.py` calculates country revenue, reports the top ten countries, and saves a country-revenue chart under `reports/`.

### RFM customer segmentation

`src/segmentation/rfm_segmentation.py` calculates customer Recency, Frequency, and Monetary value from customer transactions. It uses the latest invoice date plus one day as the reference date, applies rank-first quartile scoring, reverses Recency scoring, and assigns the implemented RFM segments.

Current segment counts:

| Segment | Customers |
|---|---:|
| Champions | 1,260 |
| Loyal Customers | 843 |
| Potential Loyalists | 940 |
| At Risk | 995 |
| Lost Customers | 300 |
| **Total** | **4,338** |

### Item-based collaborative filtering

`src/recommendation/collaborative_filtering.py` creates a binary customer-product interaction matrix and calculates cosine similarity between product vectors using NumPy. It aggregates similarity across products purchased by the selected customer, excludes already-purchased products, and returns the highest-scoring recommendations with product descriptions.

### Customer purchase prediction

`src/prediction/customer_purchase_prediction.py` prepares historical customer features and the `PurchasedNext90Days` target. It writes `customer_purchase_features.csv` for 3,317 customers; the module prepares data and does not train a model.

The notebook `notebooks/customer_purchase_prediction.ipynb` contains the Random Forest training and evaluation workflow. The recorded configuration is 200 estimators, `max_depth=8`, `class_weight='balanced'`, `random_state=42`, and `n_jobs=-1`, with an 80/20 stratified train/test split.

| Saved notebook evaluation | Result |
|---|---:|
| Accuracy | 68% |
| ROC-AUC | 0.7390 |
| PR-AUC | 0.8200 |

These are recorded holdout/test-set results. The dashboard displays the saved 664-customer prediction CSV; it does not perform live inference, retrain the model, or load `customer_purchase_model.pkl`. The notebook's saved feature-importance values are also displayed in the dashboard.

Some Windows environments block scikit-learn's compiled libraries through Windows Smart App Control. Model training may not run in those environments; the dashboard's prediction page relies on the saved CSV outputs instead.

## Streamlit dashboard

The dashboard is implemented in `dashboard/app.py`. It uses the shared cached CSV loader in `dashboard/utils/data_loader.py` and has five completed pages:

1. **Business Overview** — Date and country filters; revenue, order, customer, product, and quantity KPIs; monthly revenue trend; top countries and products.
2. **Sales Analytics** — Date and country filters; revenue, orders, average order value, and quantity KPIs; monthly and daily trends; revenue by country; top products by quantity and revenue; filtered transaction table.
3. **Customer Segmentation** — Segment filter; customer segment KPIs; customer count and revenue by segment; Recency-versus-Monetary and Frequency visualizations; customer detail table.
4. **Product Recommendations** — Valid CustomerID selection and configurable recommendation count; item-based collaborative filtering results with descriptions and recommendation scores. Recommendation matrices and per-customer results are cached.
5. **Purchase Prediction** — Saved holdout predictions, category filter, CustomerID search, prediction KPIs, probability and category charts, actual-versus-predicted evaluation, saved feature importance, and a customer prediction table.

All dashboard pages read existing processed files. The dashboard does not modify datasets or load the saved pickle model.

## Installation and execution

Use Python 3.12 or a compatible Python version supported by the pinned packages.

```bash
python -m venv .venv
```

Activate the environment and install the project dependencies.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the dashboard from the project root:

```bash
python -m streamlit run dashboard/app.py
```

The dashboard needs the processed CSVs listed above. On a fresh checkout, obtain the UCI workbook and place it in `data/raw/Online Retail.xlsx`, then prepare the data and analysis outputs with the modules:

```bash
python -m src.analytics.initial_analysis
python -m src.preprocessing.data_cleaning
python -m src.analytics.sales_analysis
python -m src.segmentation.rfm_segmentation
python -m src.recommendation.collaborative_filtering
python -m src.prediction.customer_purchase_prediction
```

The prediction preparation module creates the feature CSV, not the holdout prediction CSV. The latter is an output of the notebook's training/evaluation workflow. Analysis modules protect existing outputs from accidental overwrites; consult each module's `--help` options when choosing alternate output paths or rerunning an analysis.

## Limitations and future enhancements

- Purchase predictions are saved holdout/test-set results, not current or live predictions for all customers.
- The dashboard displays existing outputs and does not train or load the Random Forest model.
- Chatbot functionality is not implemented.
- Semantic product search is not implemented.
- Retrieval-Augmented Generation (RAG) integration is not implemented.
- Enhanced recommendation methods beyond the current item-based collaborative filtering are not implemented.
- Automated tests have not yet been added.
- This project is not deployed as a production service.

## Dataset attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5BW33](https://doi.org/10.24432/C5BW33). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
