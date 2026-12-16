# E-commerce Intelligence Platform — Project Report

**Repository:** [MousinaB/E-commerce-Intelligence-Platform](https://github.com/MousinaB/E-commerce-Intelligence-Platform)

**Project status:** Implemented analytics application; not deployed
**Report date:** 16 December 2026

## 1. Project overview and objectives

The E-commerce Intelligence Platform is a Python application for exploring the UCI Online Retail transaction dataset. It provides reusable data preparation and analysis code, customer segmentation, product recommendations, saved purchase-prediction results, semantic product search, a data-aware chatbot, and a Streamlit dashboard.

The objectives are to:

- preserve the original transaction workbook while producing documented analysis datasets;
- summarize sales performance and customer behavior;
- identify customer groups and recommend relevant products;
- demonstrate a customer purchase-prediction workflow using a historical holdout/test set;
- provide an interactive interface for the implemented analyses; and
- answer supported business questions from project data without allowing a generative model to supply business metrics.

This is an educational and analytical project. It is not a production service and has not been deployed to Streamlit Community Cloud.

## 2. Dataset and preprocessing

The project uses the public [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online%2Bretail), covering transactions from 1 December 2010 to 9 December 2011. The source workbook contains 541,909 transaction records and fields including invoice number, stock code, description, quantity, invoice date, unit price, customer ID, and country.

`src/analytics/initial_analysis.py` performs read-only initial inspection, including dataset shape, columns, data types, missing-value counts, duplicate rows, and descriptive statistics.

`src/preprocessing/data_cleaning.py` validates required fields and types, reports quality issues and row counts through its cleaning stages, removes cancelled invoices, exact duplicate rows, and records with nonpositive quantity or unit price, and calculates `Revenue = Quantity × UnitPrice`. Valid transactions with a missing customer ID remain in the general cleaned dataset. A separate customer-analysis dataset excludes missing customer IDs. The raw workbook is not overwritten.

Reported dataset sizes are:

| Dataset | Records | Purpose |
|---|---:|---|
| Original UCI workbook | 541,909 | Source transactions |
| `cleaned_retail.csv` | 524,878 | General sales analysis |
| `customer_analysis.csv` | 392,692 | Customer-level analyses |

Generated raw and processed transaction files are local files and are excluded from Git.

## 3. Exploratory data analysis and sales analytics

The initial analysis module reports data structure and quality measures without transforming the source data. `src/analytics/sales_analysis.py` uses the cleaned transaction dataset to aggregate revenue by country, identify the ten highest-revenue countries, and save a chart under `reports/`. The Streamlit pages also provide filtered sales metrics, trends, and product/country breakdowns. No additional overall sales total is asserted in this report.

## 4. RFM customer segmentation

`src/segmentation/rfm_segmentation.py` uses customer-analysis transactions to calculate:

- **Recency:** days since the customer's latest invoice, measured relative to the latest invoice date plus one day;
- **Frequency:** distinct invoices per customer; and
- **Monetary:** total customer revenue.

The module applies rank-first quartile scoring and reverses Recency scoring so higher scores represent more recent activity. The implemented score thresholds assign five labels. The reported segmentation contains 4,338 customers:

| Segment | Customers |
|---|---:|
| Champions | 1,260 |
| Loyal Customers | 843 |
| Potential Loyalists | 940 |
| At Risk | 995 |
| Lost Customers | 300 |
| **Total** | **4,338** |

The dashboard reads the saved segmentation output; it does not replace the original scoring logic.

## 5. Product recommendations: collaborative filtering

`src/recommendation/collaborative_filtering.py` aggregates purchased quantity by customer and stock code, converts nonzero purchases into binary interactions, and transposes the interaction data to represent products by customers. NumPy cosine similarity is computed between product vectors. For a selected customer, scores are aggregated across products already purchased, purchased products are excluded from the candidate list, and the highest-scoring products are returned with descriptions.

The Streamlit Product Recommendations page retains this collaborative-filtering flow and displays customer-specific recommendations. This algorithm is separate from semantic product search.

## 6. Semantic product search

`src/search/semantic_search.py` encodes the search query with `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It compares the normalized query embedding to the existing normalized catalog embeddings using NumPy matrix multiplication. The product mapping converts ranked rows to stock codes, descriptions, and aliases. The available catalog vectors have shape 3,922 × 384. The application does not load or use `product_index.faiss`.

The Streamlit Product Recommendations page has a separate semantic search section. It lazily loads and caches the model after the user submits a nonempty query. The four expected top-five query rankings are encoded in the integration tests, but these model-backed checks have not passed in the current Windows environment: Windows Application Control blocks a compiled dependency imported by Sentence Transformers. The ranking behavior therefore remains **unverified locally**. No attempt was made to bypass the policy.

The Linux-specific dependencies are listed in `dashboard/requirements.txt`. Streamlit Community Cloud build, model download, memory use, and query behavior have **not been tested through deployment**.

## 7. Customer purchase prediction

`src/prediction/customer_purchase_prediction.py` prepares customer-level features from historical transactions and defines `PurchasedNext90Days` from a later period. The prepared customer feature table contains 3,317 customers. The Random Forest workflow and saved evaluation are documented in `notebooks/customer_purchase_prediction.ipynb`.

The recorded configuration uses 200 estimators, `max_depth=8`, `class_weight='balanced'`, and an 80/20 stratified train/test split. Reported saved holdout/test-set metrics are:

| Metric | Result |
|---|---:|
| Accuracy | 68% |
| ROC-AUC | 0.7390 |
| PR-AUC | 0.8200 |

The dashboard displays the saved 664-customer prediction output. These are holdout/test-set results, not live predictions for all customers. The dashboard does not retrain the model or load `customer_purchase_model.pkl`.

## 8. Gemini-powered data-aware chatbot

The chatbot UI is in `dashboard/chatbot_ui.py`. `src/chatbot/query_handler.py` first handles known supported questions with rule-based intent detection and reuses the functions in `src/chatbot/data_engine.py`. For unfamiliar but potentially supported e-commerce phrasing, it can call `src/chatbot/llm_client.py`, which uses Google's official `google-genai` SDK to classify the intent and produce a canonical supported query. Actual metrics and customer details are retrieved from the project's CSV-backed data engine. Gemini is not used to calculate or invent revenue, rankings, customer details, or predictions. API errors fall back to a safe response.

The API credential is read from the `GEMINI_API_KEY` environment variable or a local `.env` file. The real `.env` file and credentials are excluded from Git; `.env.example` contains only a placeholder. The Gemini connection script and mocked client/query tests are included.

## 9. Streamlit dashboard

`dashboard/app.py` and the shared loader in `dashboard/utils/data_loader.py` implement six pages:

1. **Business Overview** — filtered business KPIs, monthly revenue trend, and leading countries/products.
2. **Sales Analytics** — sales KPIs, monthly and daily trends, revenue by country, product rankings, and transaction table.
3. **Customer Segmentation** — segment KPIs, segment charts, customer behavior plots, filters, and RFM details.
4. **Product Recommendations** — collaborative recommendations and separate semantic search.
5. **Purchase Prediction** — saved holdout predictions, prediction filters, probability distribution, actual-versus-predicted results, and saved feature importance.
6. **AI Chatbot** — conversational interface for supported data-backed questions.

All pages use existing generated outputs. Dashboard pages do not modify the input datasets.

## 10. Technologies

- Python 3.12
- Pandas and NumPy for data preparation, aggregation, and similarity ranking
- Matplotlib and Altair for analytical and interactive charts
- Streamlit for the dashboard and chat interface
- Scikit-learn for the notebook's Random Forest workflow and its evaluation
- Sentence Transformers and PyTorch for semantic query embeddings
- Google `google-genai` SDK and `python-dotenv` for optional Gemini intent fallback/configuration
- Python `unittest` for automated tests

Root dependencies are listed in `requirements.txt`. Linux CPU deployment dependencies are separated in `dashboard/requirements.txt`. The Windows environment's Application Control restriction remains in effect for blocked compiled dependencies.

## 11. Testing and verification status

The latest recorded full local command was:

```powershell
python -m unittest discover -s tests -v
```

It discovered **55 tests: 54 passed and 1 errored** during setup of the model-backed semantic search integration test class. Sentence Transformers imports scikit-learn, and Windows Application Control blocked the compiled `sklearn.utils._isfinite` dependency. As a result, the four semantic query ranking tests were not executed. Model-independent semantic validation tests passed in a separate run (8 passed). Other chatbot, data-engine, and Gemini tests passed with mocked API calls; the test suite did not consume Gemini API quota.

This result is partial verification, not a fully passing test suite. No Streamlit Cloud deployment or cloud smoke test has been performed.

## 12. Security and repository handling

- `.env`, virtual environments, bytecode caches, raw/processed transaction data, reports, other model pickle files, and the FAISS index are excluded by `.gitignore`. The owner explicitly requested tracking `models/customer_purchase_model.pkl`; no other `.pkl` file is included.
- `.env.example` documents the key name but contains no credential.
- The specifically requested `models/customer_purchase_model.pkl` (4,070,281 bytes) and semantic embeddings/mapping are the tracked generated artifacts. Other pickle files, the public source workbook, and processed customer transaction files remain excluded/local. The dashboard does not load the pickle model.
- The chatbot's Gemini calls are limited to classification fallback, and diagnostic handling is designed to avoid exposing API keys or request headers.
- The project was published in the existing GitHub repository. The project implementation/artifact publication commit preceding this report was `40c98c12f624fffcd81368fc2dfd3afac0128f09` on `main`. This documentation update is intended as a subsequent commit. No deployment is implied by repository publication.

## 13. Future improvements and deployment status

Potential next steps include:

- deploy and smoke-test the dashboard on a supported Linux host;
- measure model download time and memory usage in that deployment environment;
- verify the four semantic query rankings in an environment where Sentence Transformers can load;
- expand test coverage to dashboard interactions and end-to-end data refreshes;
- improve recommendation ranking and evaluation; and
- consider RAG or vector search only if future requirements need broader knowledge retrieval.

**Deployment status: not deployed.** Local model-backed semantic search is partially implemented but unverified on Windows due to Application Control. Saved purchase predictions are test-set outputs, and chatbot results remain grounded in the project's data engine.
