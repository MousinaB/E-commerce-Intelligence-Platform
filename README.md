# E-commerce Intelligence Platform

A Python project for analyzing the UCI Online Retail transaction dataset. It combines reusable data preparation and analytics modules with a six-page Streamlit dashboard, a rule-based business chatbot with Gemini intent-classification fallback, and semantic product search.

The project supports retail teams exploring sales, customer value, product relationships, and saved purchase-prediction results. It is an analytics project; it has not been deployed to Streamlit Community Cloud and does not provide live purchase predictions.

## Project capabilities

- Inspect and clean transaction data while preserving the original workbook.
- Analyze revenue, orders, products, and country performance.
- Segment customers with Recency, Frequency, and Monetary (RFM) metrics.
- Recommend products with item-based collaborative filtering.
- Prepare purchase-prediction features and show saved Random Forest holdout/test-set results.
- Search product descriptions semantically with a pinned Sentence Transformers model and NumPy cosine similarity.
- Answer supported business questions through a data-aware chatbot. Gemini is used only as an intent-classification fallback; business values are retrieved through project data functions.

## Dataset

The project uses the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online%2Bretail), containing transaction records from 1 December 2010 to 9 December 2011. UCI reports 541,909 records. The original workbook belongs at `data/raw/Online Retail.xlsx`. Raw and processed data are excluded from Git; obtain the dataset separately and generate the processed outputs locally.

## Architecture

```text
.
├── dashboard/
│   ├── app.py                    Streamlit dashboard with six pages
│   ├── chatbot_ui.py             Chat interface
│   ├── requirements.txt          Linux CPU deployment dependencies
│   └── utils/data_loader.py      Shared cached data loaders
├── data/
│   ├── raw/                      Local source data (Git ignored)
│   └── processed/                Local generated datasets (Git ignored)
├── models/
│   └── semantic_search/          Embeddings and product mapping; FAISS index excluded
├── notebooks/                    Purchase-prediction and semantic-search notebooks
├── reports/                      Generated charts and reports (Git ignored)
├── scripts/                      Gemini connection verification utility
├── src/
│   ├── analytics/                 Initial inspection and sales analysis
│   ├── chatbot/                   Data engine, query handler, and Gemini client
│   ├── prediction/                Purchase-prediction feature preparation
│   ├── preprocessing/             Transaction cleaning and outputs
│   ├── recommendation/            Item-based collaborative filtering
│   ├── search/                    NumPy semantic product search
│   └── segmentation/              RFM calculations and segments
├── tests/                         Chatbot, data-engine, Gemini, and search tests
├── .env.example
├── .gitignore
├── requirements.txt              Local project environment dependencies
└── README.md
```

## Implemented modules

### Data preparation and analytics

- **Initial data analysis** (`src/analytics/initial_analysis.py`) reports shape, columns, types, missing values, duplicates, and descriptive statistics without changing the workbook.
- **Cleaning and preprocessing** (`src/preprocessing/data_cleaning.py`) validates the input, reports data-quality counts, removes cancelled invoices, exact duplicates, and rows with nonpositive quantity or price, and adds `Revenue = Quantity × UnitPrice`. It retains valid rows with missing `CustomerID` in the general cleaned output and creates a separate customer-analysis output without missing IDs. The raw workbook is not modified.
- **Sales analysis** (`src/analytics/sales_analysis.py`) calculates revenue by country, reports the top countries, and saves a chart under `reports/`.
- **RFM segmentation** (`src/segmentation/rfm_segmentation.py`) calculates Recency, Frequency, and Monetary, scores customers using rank-first quartiles, reverses Recency scoring, and assigns customer segments.

### Recommendations and prediction

- **Collaborative filtering** (`src/recommendation/collaborative_filtering.py`) builds a binary customer-product matrix, computes item cosine similarity with NumPy, excludes products already purchased, and ranks recommendations.
- **Purchase prediction preparation** (`src/prediction/customer_purchase_prediction.py`) creates customer features and the `PurchasedNext90Days` target. The notebook `notebooks/customer_purchase_prediction.ipynb` contains the documented Random Forest training/evaluation workflow. Reported holdout/test metrics are Accuracy 68%, ROC-AUC 0.7390, and PR-AUC 0.8200, using 200 estimators, `max_depth=8`, and `class_weight='balanced'`. Dashboard predictions are saved test-set outputs, not live model inference; the dashboard does not load the pickle model.

### Semantic product search

`src/search/semantic_search.py` encodes search queries using `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It ranks the existing normalized product vectors using NumPy dot products, which produce cosine similarities for normalized vectors. FAISS is not used by the application. The embedding matrix and product mapping are stored under `models/semantic_search/`; the FAISS index is not required.

Semantic search requires Sentence Transformers and PyTorch. Windows Application Control in the current local environment blocks a compiled dependency used by Sentence Transformers, so model-backed local search and its four known-query ranking checks cannot currently be verified there. The dashboard catches model loading failures and reports them. The Linux deployment requirements are isolated in `dashboard/requirements.txt`; cloud compatibility still needs a real deployment and runtime test.

### Streamlit dashboard

Run from the repository root. The six pages are:

1. **Business Overview** — filtered revenue, orders, customers, products, quantity, trends, countries, and products.
2. **Sales Analytics** — filtered sales KPIs, monthly/daily trends, country and product breakdowns, and transaction details.
3. **Customer Segmentation** — RFM segment KPIs, segment charts, customer filters, and customer details.
4. **Product Recommendations** — collaborative recommendations by customer and a separate semantic product search section.
5. **Purchase Prediction** — saved holdout/test-set predictions, filters, probability and evaluation charts, and customer results.
6. **AI Chatbot** — conversational access to supported project metrics and customer data. Gemini is a classification fallback for unfamiliar potentially supported questions; it does not calculate business metrics.

## Installation and local execution

Use Python 3.12. Create and activate a virtual environment, then install the root project requirements:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place the UCI workbook at `data/raw/Online Retail.xlsx`, then generate the local processed data required by the dashboard:

```powershell
python -m src.preprocessing.data_cleaning
python -m src.analytics.sales_analysis
python -m src.segmentation.rfm_segmentation
python -m src.prediction.customer_purchase_prediction
```

The purchase prediction module prepares features; it does not create the saved holdout prediction CSV. The dashboard also expects the prediction and RFM outputs used by its pages. The semantic search page needs `models/semantic_search/product_embeddings.npy` and `product_mapping.csv`; these are included in this repository. It loads the pinned model on the first submitted semantic query.

Start Streamlit:

```powershell
python -m streamlit run dashboard/app.py
```

On Windows, Sentence Transformers may be blocked by Application Control. Do not disable or bypass that policy. For a Linux deployment environment, install `dashboard/requirements.txt` from the dashboard dependency configuration; Streamlit Community Cloud deployment has not been completed or verified.

### Gemini chatbot configuration

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` to a valid key. The `.env` file is ignored by Git and must never be committed. The chatbot can still handle its rule-based supported questions without Gemini; Gemini provides intent classification fallback only.

## Tests

Run the project tests with:

```powershell
python -m unittest discover -s tests -v
```

The semantic-search integration tests load the pinned Sentence Transformers model and therefore require that its dependencies can import and the model can be downloaded. Windows Application Control currently blocks this in the local environment; validation-only semantic tests can be run separately:

```powershell
python tests\test_semantic_search.py SemanticSearchValidationTests
```

## Limitations and next steps

- Purchase predictions are saved holdout/test-set results, not live predictions for all customers.
- The saved Random Forest pickle is not loaded by the dashboard.
- Local Windows Application Control currently blocks the Sentence Transformers dependency needed for semantic queries.
- Streamlit Community Cloud deployment has not been performed or tested.
- Chatbot responses are limited to supported data-engine queries; Gemini does not provide open-ended business analysis.
- RAG, vector databases, and a broader semantic search/chat experience are not implemented.
- Additional recommendation approaches and expanded automated coverage remain future work.

## Dataset attribution

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5BW33](https://doi.org/10.24432/C5BW33). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
