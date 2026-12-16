# E-commerce Intelligence Platform

A Python analytics project based on the UCI Online Retail transaction dataset. It combines reusable data preparation and analysis modules with a six-page Streamlit dashboard, item-based collaborative filtering, semantic product search, saved customer purchase predictions, and a data-aware chatbot.

The platform is intended to help explore sales performance, customer value, product relationships, and purchasing patterns. It is an analytics project and **has not been deployed**. Purchase predictions displayed in the dashboard are saved holdout/test-set results, not live inference.

## Objectives

- Preserve the source workbook while preparing documented analysis datasets.
- Summarize revenue, orders, products, and country performance.
- Segment customers using Recency, Frequency, and Monetary (RFM) measures.
- Recommend products from customer purchase history and search product descriptions by meaning.
- Explore a saved Random Forest holdout evaluation without running live inference in the dashboard.
- Answer supported retail questions through the chatbot using project data functions.

## Dataset

The project uses the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online%2Bretail), containing transactions from 1 December 2010 to 9 December 2011. The source has 541,909 transaction records. The original workbook belongs at `data/raw/Online Retail.xlsx` and is not modified by project modules.

Raw and processed transaction datasets and generated reports are local inputs/outputs and are excluded from Git. The semantic-search embedding matrix and product mapping are included; they are derived from the public UCI product catalog. The local FAISS index is excluded and is not used by the application.

## Architecture

```text
.
├── dashboard/
│   ├── app.py                    Six-page Streamlit application
│   ├── chatbot_ui.py             Conversational chatbot interface
│   ├── requirements.txt          Linux CPU deployment dependencies
│   └── utils/data_loader.py      Shared cached processed-data loaders
├── data/
│   ├── raw/                      Original source data (Git ignored)
│   └── processed/                Generated datasets (Git ignored)
├── models/semantic_search/       Embeddings and product mapping
├── notebooks/                    Purchase-prediction and search experiments
├── reports/                      Generated analysis outputs (Git ignored)
├── scripts/                      Gemini connection verification
├── src/
│   ├── analytics/                 Initial inspection and sales analytics
│   ├── chatbot/                   Data engine, query handler, Gemini client
│   ├── prediction/                Purchase feature preparation
│   ├── preprocessing/             Data validation and cleaning
│   ├── recommendation/            Item-based collaborative filtering
│   ├── search/                    NumPy semantic product search
│   └── segmentation/              RFM scoring and customer segments
├── tests/                         Unit and integration tests
├── .env.example
├── .gitignore
├── PROJECT_REPORT.md
└── requirements.txt              Local core project dependencies
```

## Implemented data and analytics modules

- **Initial data analysis** (`src/analytics/initial_analysis.py`) reports dimensions, columns, types, missing values, duplicates, and numeric statistics without modifying the workbook.
- **Data cleaning and preprocessing** (`src/preprocessing/data_cleaning.py`) validates required fields, reports data-quality counts, removes cancelled invoices, exact duplicates and rows with nonpositive quantity or price, and adds `Revenue = Quantity × UnitPrice`. The general cleaned output retains otherwise valid rows with missing `CustomerID`; a separate customer-analysis output excludes them. Reported counts are 541,909 original records, 524,878 general cleaned records, and 392,692 customer-analysis records.
- **Sales analytics** (`src/analytics/sales_analysis.py`) calculates revenue by country, identifies leading countries, and saves a chart under `reports/`.
- **RFM segmentation** (`src/segmentation/rfm_segmentation.py`) calculates Recency, Frequency, and Monetary per customer, uses latest invoice date plus one day as the reference date, applies rank-first quartile scoring, reverses Recency scoring, and assigns five segments. The reported dataset contains 4,338 customers: 1,260 Champions, 843 Loyal Customers, 940 Potential Loyalists, 995 At Risk, and 300 Lost Customers.
- **Purchase feature preparation** (`src/prediction/customer_purchase_prediction.py`) builds customer history features and the `PurchasedNext90Days` target. The separate notebook contains the Random Forest workflow and recorded results: Accuracy 68%, ROC-AUC 0.7390, and PR-AUC 0.8200. Its configuration uses 200 estimators, `max_depth=8`, and `class_weight='balanced'`. The dashboard reads saved predictions for 664 holdout/test-set customers and does not load the pickle model or calculate live predictions.

## Recommendations and semantic search

**Collaborative filtering** (`src/recommendation/collaborative_filtering.py`) aggregates customer-product quantities, converts purchases to binary interactions, and computes product cosine similarity with NumPy. It combines similarities across the selected customer's purchased products, excludes products already purchased, and returns ranked recommendations with descriptions. This remains separate from semantic search.

**Semantic product search** (`src/search/semantic_search.py`) encodes a submitted text query using `sentence-transformers/all-MiniLM-L6-v2` at pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It compares the normalized query vector with the existing 3,922 × 384 normalized product embeddings using NumPy dot products and maps matches to product descriptions. It does not use FAISS. Streamlit caches the model and catalog after the first submitted search query.

Sentence Transformers and PyTorch are required for semantic queries. Windows Application Control currently blocks a compiled dependency in the local environment, so the real-model query ranking tests could not be verified there. The Linux deployment dependency file is `dashboard/requirements.txt`; it is intended for a Linux deployment environment and has not been validated through an actual cloud deployment.

## Chatbot and Gemini API

The chatbot interface is in `dashboard/chatbot_ui.py`; `src/chatbot/data_engine.py` retrieves business values from the processed CSVs and `src/chatbot/query_handler.py` handles supported questions deterministically first. For unfamiliar but potentially supported e-commerce phrasing, the handler can use Google's official `google-genai` SDK through `src/chatbot/llm_client.py` to classify the intent and map it to an existing query. The data engine still supplies all numerical and customer-specific results; Gemini does not calculate metrics or invent predictions. API failures return a safe fallback.

Set `GEMINI_API_KEY` as an environment variable or place it in a local `.env` file. Start from `.env.example`; never commit `.env` or a real API key. `.gitignore` excludes secrets and local environment files.

## Dashboard pages

Run `dashboard/app.py` to access these six pages:

1. **Business Overview** — filtered revenue, order, customer, product, and quantity KPIs; monthly trend; leading countries and products.
2. **Sales Analytics** — date/country filters, sales KPIs, chronological monthly and daily trends, country and product breakdowns, and a detail table.
3. **Customer Segmentation** — segment filters, RFM KPIs, segment count/revenue charts, customer behavior plots, and a customer table.
4. **Product Recommendations** — customer-specific item-based collaborative recommendations plus a separate semantic product search section.
5. **Purchase Prediction** — saved holdout predictions, customer and prediction filters, probability distribution, actual-versus-predicted evaluation, and saved feature importance.
6. **AI Chatbot** — conversational questions about supported sales, products, countries, customer segments, RFM profiles, and saved prediction records.

All pages use the shared loader in `dashboard/utils/data_loader.py`. The dashboard reads existing outputs and does not alter source data.

## Installation and local execution

Use Python 3.12. Create a virtual environment and install the root dependencies for the core project and dashboard:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place the UCI workbook at `data/raw/Online Retail.xlsx`. Generate the core processed outputs from the project root:

```powershell
python -m src.preprocessing.data_cleaning
python -m src.analytics.sales_analysis
python -m src.segmentation.rfm_segmentation
python -m src.prediction.customer_purchase_prediction
```

The purchase module prepares features only. The dashboard also expects the customer purchase prediction CSV and RFM segmentation CSV produced by their respective analysis workflow. For semantic product search, the repository includes the embedding matrix and product mapping; the pinned model is loaded on the first search. Do not install the Linux-specific `dashboard/requirements.txt` into Windows as a workaround for Application Control.

Run the dashboard:

```powershell
python -m streamlit run dashboard/app.py
```

To configure the chatbot, copy `.env.example` to `.env`, add a valid `GEMINI_API_KEY`, and keep `.env` local. Rule-based supported questions work without Gemini; Gemini is only the classification fallback.

## Tests

Run the test suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

The latest recorded local run discovered 55 tests: 54 passed and one semantic-search integration setup errored because Windows Application Control blocked a compiled Sentence Transformers dependency. The four real-model semantic ranking checks remain unverified locally. Model-independent semantic validation checks can be run with:

```powershell
python tests\test_semantic_search.py SemanticSearchValidationTests
```

## Limitations and deployment status

- This project has not been deployed to Streamlit Community Cloud or another hosting service.
- Local Windows Application Control blocks the compiled dependency needed to load Sentence Transformers. The security policy has not been bypassed.
- Semantic model-backed rankings and cloud startup/memory behavior remain unverified in the target Linux deployment environment.
- Purchase prediction results are saved holdout/test-set outputs, not live inference for all customers; the dashboard does not load the Random Forest pickle.
- Chatbot answers are limited to supported data-backed questions. Gemini does intent classification only; open-ended analysis, RAG, and vector databases are not implemented.
- Enhanced recommendation algorithms and expanded deployment/testing automation are future work.

## Dataset attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5BW33](https://doi.org/10.24432/C5BW33). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
