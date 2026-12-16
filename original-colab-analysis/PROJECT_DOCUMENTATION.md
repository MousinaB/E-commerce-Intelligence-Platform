# Original Colab Notebook — Project Documentation

## Provenance and scope

`retail_analysis_original.ipynb` is an archival copy of the original Google Colab notebook supplied by the project owner. It contains 382 cells (378 code cells and 4 Markdown cells). The notebook was inspected but not executed or edited during this documentation work. Notebook cell references below use zero-based cell indexes from the notebook JSON.

The notebook evolved over time: early cells perform the original analysis, later cells repeat or revise project exports and app prototypes, and final cells add chatbot/catalog/image experiments. Recorded outputs are evidence of what ran in the original Colab session, not proof that the whole notebook runs cleanly from top to bottom today.

## 1. Project overview and objectives

The notebook explores an e-commerce intelligence workflow using transaction data. Its objectives are to inspect and prepare retail data, summarize sales, segment customers, recommend products, estimate future purchase likelihood, and build interactive dashboard/chatbot concepts. It later expands into retrieval-augmented answers, an exploratory customer treatment analysis, and product discovery from text descriptions or image captions.

The core analysis is exploratory and notebook-driven. Later prototypes write files such as `/content/chatbot_engine.py`, `/content/ecommerce_ai_agent.py`, and Streamlit app files, but those generated files are not the same as a maintained package or production deployment.

## 2. Dataset

The notebook loads `Online Retail.xlsx` through the Colab upload flow (cell 0). It uses the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online%2Bretail), a public transaction dataset dated from 1 December 2010 through 9 December 2011. The original inspection reports **541,909 rows and 8 columns**: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, and `Country` (cells 1–2).

The initial raw-data summary reports 25,900 distinct invoice numbers, 4,070 stock codes, 4,372 customer IDs, 38 countries, quantity total 5,176,450, and raw line-level revenue total 9,747,747.934 (cell 3). These are notebook outputs before its cleaning filters and should not be confused with the cleaned-customer analysis totals below.

## 3. Data inspection and preprocessing

The notebook inspects dataset dimensions, column names, `.info()`, missing values, duplicates, and descriptive statistics (cells 1–2). Its cleaning flow (cell 4) copies the frame, then:

1. removes rows with missing `CustomerID`;
2. removes cancellation invoices whose `InvoiceNo` starts with `C`;
3. keeps positive `Quantity` and `UnitPrice` rows;
4. drops exact duplicate records; and
5. calculates `Revenue = Quantity × UnitPrice`.

It reports a cleaned shape of **392,692 rows and 9 columns**. It casts `CustomerID` to integer and uses the latest invoice timestamp plus one day as the RFM snapshot (cell 6), reported as `2011-12-10 12:50:00`. The cleaned revenue total is **£8,887,208.894** (cell 6).

**Limitations:** the notebook removes all missing-customer transactions before any later analysis. It does not preserve a separate general-purpose cleaned dataset containing otherwise valid anonymous-customer transactions. The early cleaning cell also does not report per-operation row counts or validate schema/types before filtering. The current modular project uses a different two-output policy; this archival notebook documents its own original logic.

## 4. Exploratory data analysis and sales analysis

Initial exploratory work reports basic business measures such as distinct invoices, products, customers, countries, quantity, and revenue (cell 3). It plots the ten countries with the largest cleaned revenue using a Matplotlib bar chart (cell 5). Later chatbot outputs report the United Kingdom as the highest-revenue country at **£7,285,024.64** and list example top products by revenue (cell 223):

| Product | Revenue reported |
|---|---:|
| PAPER CRAFT , LITTLE BIRDIE | £168,469.60 |
| REGENCY CAKESTAND 3 TIER | £142,264.75 |
| WHITE HANGING HEART T-LIGHT HOLDER | £100,392.10 |
| JUMBO BAG RED RETROSPOT | £85,040.54 |
| MEDIUM CERAMIC TOP STORAGE JAR | £81,416.73 |

Later Streamlit cells add business summary and sales analytics views, but these are notebook-generated app prototypes. Output logs show Streamlit starting on a Colab host and returning HTTP 200 at some points (cells 56–60 and later app checks). This is not a persistent public deployment or a test of the current repository's six-page application.

## 5. RFM analysis and customer segmentation

The notebook groups the cleaned customer data by `CustomerID` and calculates:

- **Recency:** days between the snapshot and the customer's latest invoice;
- **Frequency:** distinct invoice count; and
- **Monetary:** sum of `Revenue`.

It reports descriptive statistics and a 50-bin Monetary histogram (cells 7–9). Scores use rank-first quartiles with `qcut`: Recency labels run from 4 for most recent to 1 for least recent, while Frequency and Monetary score from 1 to 4. The three scores are summed into `RFM_Score`; segment thresholds are Champions (10+), Loyal Customers (8–9), Potential Loyalists (6–7), At Risk (4–5), and Lost Customers (below 4) (cells 10–12).

The recorded segment counts total **4,338 customers**:

| Segment | Customers |
|---|---:|
| Champions | 1,260 |
| At Risk | 995 |
| Potential Loyalists | 940 |
| Loyal Customers | 843 |
| Lost Customers | 300 |

These are heuristic RFM groups, not independently verified churn labels or customer lifecycle outcomes.

## 6. Collaborative filtering and recommendations

The notebook aggregates quantities by customer and `StockCode`, creates a binary purchased/not-purchased customer-product matrix, and reports shape **4,338 × 3,665** (cell 13). It transposes this to a product-customer matrix, then fits scikit-learn `NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=6)` (cell 14).

The recommendation function looks up a customer's purchased products, finds nearest product neighbors, converts cosine distance to a similarity-like score (`1 - distance`), sums scores across the customer's history, removes products already bought, and returns a top-N list (cells 15–17). The notebook maps product codes to the most common description. A sample output lists products such as “LARGE CERAMIC TOP STORAGE JAR” and “SMALL CERAMIC TOP STORAGE JAR” (cell 17).

This is an item-based collaborative recommendation experiment. It does not evaluate recommendations with a held-out recommendation benchmark; scores are ranking signals, not calibrated purchase probabilities. The notebook later saves/reloads recommendation objects through pickle/joblib, so those cells depend on compatible runtime versions and trusted local artifacts.

## 7. Purchase prediction and machine learning

The prediction workflow (cells 19–27) uses historical transactions before **1 September 2011** and a future target window through **30 November 2011 23:59:59**. It constructs seven customer features: Recency, Frequency, Monetary, TotalQuantity, UniqueProducts, CustomerTenure, and AvgOrderValue. The target is whether the customer appears in the future-period transactions. The prepared table has **3,317 customers**, with 1,871 positive and 1,446 negative targets (cells 21 and 48).

The notebook performs an 80/20 stratified train/test split with `random_state=42` and trains `RandomForestClassifier(n_estimators=200, max_depth=8, class_weight='balanced', random_state=42, n_jobs=-1)` (cell 22). The recorded default classification report on 664 test customers shows **Accuracy 0.68** and **ROC-AUC 0.7390449827**. Precision-recall analysis reports **PR-AUC 0.82** (cell 24).

Threshold comparison outputs (cell 24) show the expected precision/recall trade-off. At threshold 0.4—the threshold used for the business prediction table in cell 26—the purchase-class precision is 0.67, recall 0.76, and accuracy approximately 0.65. The default model report at threshold 0.5 is the source of the 0.68 accuracy and 0.739 ROC-AUC. The prediction table contains actual label, probability, predicted label, and “Likely to Purchase” / “Less Likely to Purchase” category for the 664 holdout/test customers.

The notebook includes feature importance and a confusion-matrix visualization. Its predictions are historical holdout/test results, not a live forecast. The dataset is from 2010–2011, so results should not be presented as current customer behavior.

The project also stores the trained purchase-prediction model at `models/customer_purchase_model.pkl` (4,070,281 bytes; approximately 3.882 MiB). Static inspection found a protocol 4 pickle opcode stream with 282 parsed opcodes and a terminal `STOP` opcode. The artifact was **not deserialized or executed** during verification, so this confirms structural pickle parsing only—not runtime compatibility or model behavior. The Colab cells serialize the Random Forest with joblib, while the current dashboard continues to use saved prediction CSVs and does not load this artifact.

## 8. Gemini chatbot experiments

The notebook develops an initial Pandas/joblib chatbot data engine, a regex question router, and a Streamlit chat interface (approximately cells 63–223). Functions retrieve sales summaries, customer segments, customer purchase predictions, top products, country revenue, segment counts, and collaborative recommendations. A later Gemini experiment uses the `google-genai` SDK and function/tool declarations so Python functions provide the business results (cells 216–223).

Some recorded tool-call tests return data-backed values, including a saved prediction for customer 12346 of probability **0.1001** with “Less Likely to Purchase.” However, an example Gemini response formats a GBP revenue amount with a dollar symbol even though the source figure is in pounds (cell 220; later responses vary). This is evidence of a response-grounding/formatting issue, not a reliable result. Later notebook work attempts rule-based greeting handling and broader question routing.

The notebook's Gemini code expects an API key in the runtime environment. For current use, provide it through Colab secrets/environment settings; never embed it in source or saved output. These notebook experiments are distinct from the current project's rule-first query handler and classification-only Gemini fallback.

## 9. RAG and FAISS experiments

Cells 224–242 install Sentence Transformers and FAISS, build a six-document project knowledge base (dataset, segmentation, prediction, evaluation, recommendations, limitations), embed the documents with `all-MiniLM-L6-v2`, and create a FAISS `IndexFlatIP` index over normalized vectors. Queries retrieve up to three documents and pass the retrieved context to Gemini for an answer. A classification prototype labels questions `BUSINESS_DATA`, `PROJECT_KNOWLEDGE`, or `BOTH`, and later code combines project knowledge with data-engine tools.

Recorded retrieval for the purchase-prediction question returns the prediction-method and evaluation documents with similarity scores 0.6837 and 0.5399. The RAG answer repeats model features, date window, threshold, and evaluation details. This is an exploratory proof of concept: the knowledge base is a small hand-authored set, there is no systematic retrieval/answer benchmark, and notebook cells do not provide a maintained production RAG service. The current E-commerce Intelligence Platform does not include this RAG/FAISS chatbot architecture.

## 10. Semantic search and Sentence Transformers

The notebook loads a Sentence Transformer and creates normalized description embeddings for **3,665 products** with vector dimension **384** (cell 333). It ranks products using cosine similarity. For the text query “pink elegant women's long evening dress,” the top result is “PINK VINTAGE VICTORIAN EARRINGS” at 0.518, followed by a mug at 0.469 and a flower item at 0.465. This output demonstrates retrieval execution but also weak semantic relevance for that query.

The notebook then explores image-description-to-product matching: it compares text captions against product-description embeddings and adds category filters for bags, dresses, shoes, mugs, jewelry, scarves, and decorations (cells 334–351). A handbag description yields five bag matches, led by StockCode `20970` (“PINK FLORAL FELTCRAFT SHOULDER BAG”, similarity 0.688). The tested dress category returns no qualifying/genuine catalog item. This is text-to-text matching after a caption/description, not a visual embedding model trained on product photographs.

This notebook experiment uses `sklearn.metrics.pairwise.cosine_similarity` for product retrieval. FAISS appears in the separate RAG knowledge search. Embedding quality, category coverage, and image recommendation quality were not comprehensively evaluated.

## 11. Causal analysis and propensity-score matching

Cells 254–261 add an observational analysis separate from the original core workflow. The treatment is at least two orders during March–May 2011; control customers have fewer than two. The outcome is revenue during June–September 2011. The constructed dataset contains **1,682 customers** (532 treatment, 1,150 control).

The notebook estimates propensity scores with scikit-learn `LogisticRegression`, applies common-support filtering and a caliper of 0.2 standard deviations of the propensity-score logit, and performs greedy 1:1 nearest-neighbor matching without replacement. It retains 529 treated customers in common support and forms **379 matched pairs** (758 customers). The notebook reports three of four baseline features with absolute post-match standardized mean difference below 0.10; baseline revenue is exactly 0.100 and is marked not balanced by its strict `< 0.10` rule.

The recorded matched estimate is ATT **£785.97**, with a 95% bootstrap interval **£504.89 to £1,126.94** and paired-test p-value approximately **1.10 × 10⁻⁶**. A 1%–99% winsorized ATT is **£692.93**; 70.18% of matched-pair differences are positive, and the top 5% of positive pairs contribute 37.55% of the total positive effect (cells 259–261).

These are exploratory observational estimates, not proof that the treatment caused additional revenue. Matching adjusts only for measured covariates; unmeasured confounding, treatment definition choices, outcome-window choices, and sensitivity to extreme values remain. The notebook itself records this limitation.

## 12. Image-based and fashion recommendations

The notebook tests product matching from a textual description of a pink dress/handbag. A Gemini Vision-generated or supplied caption is encoded using the same text model and compared against product description embeddings. Category-specific regex filters narrow candidates. A later prototype wraps this logic in `image_recommender.py` and adds a Gemini tool for catalog search (cells 333–368).

Observed handbag recommendations include `20970` (“PINK FLORAL FELTCRAFT SHOULDER BAG”, 0.688), `84858C` (“PINK RIVIERA HANDBAG”, 0.674), and `84859C` (“PINK DISCO HANDBAG”, 0.665). The tested dress request reports no genuine matching dress products. The dataset contains no image column or image files (cell 371); a later cell creates a 201-row bag catalog with blank `ImageURL` fields and separate Google Images search links (cell 372). Therefore this is an experimental caption-to-text catalog recommender, not a complete product-image catalog or validated visual search feature.

## 13. Technologies and libraries

The notebook imports or installs Pandas, NumPy, Matplotlib, scikit-learn (including `NearestNeighbors`, `RandomForestClassifier`, `LogisticRegression`, metrics and train/test splitting), Joblib/pickle, Streamlit, LocalTunnel/Uvicorn, Google `google-genai`, Sentence Transformers, Hugging Face model utilities, FAISS CPU, Pillow, requests/urllib, speech recognition, gTTS, and `streamlit-mic-recorder`. Not every imported package is part of one final application; several appear in later interface prototypes.

## 14. Experiment status summary

| Experiment | Notebook evidence | Assessment |
|---|---|---|
| Data inspection and cleaning | 541,909 source rows; 392,692 cleaned customer rows | Completed in notebook; cleaning policy drops missing customer IDs and is not the later modular project's two-output policy |
| Sales and EDA | Revenue/volume summaries and country chart; UK top revenue reported | Completed exploratory analysis; not an automated refresh pipeline |
| RFM segmentation | 4,338 customers and five segment counts | Completed notebook analysis; heuristic segments |
| Collaborative filtering | 4,338 × 3,665 matrix, cosine nearest neighbors, sample recommendations | Executed prototype; no offline recommendation evaluation |
| Purchase prediction | 3,317 customers; 664 test rows; Accuracy 0.68, ROC-AUC 0.7390, PR-AUC 0.82 | Completed historical experiment; not current/live inference |
| Gemini chatbot and tool calls | Data functions and sample answers recorded | Exploratory prototype; response formatting/grounding is inconsistent in some outputs |
| RAG + FAISS | Six knowledge documents; top-three retrieval and Gemini answers | Exploratory; no systematic quality benchmark or production service |
| Semantic product retrieval | 3,665 × 384 embeddings and sample rankings | Executed prototype; one text query shows weak relevance; no comprehensive evaluation |
| Caption-based fashion matching | Handbag matches; dress case returns no qualifying products | Partial experiment; no image catalog or validated image model |
| Propensity-score matching | 379 pairs; ATT and sensitivity outputs | Exploratory observational analysis; causal interpretation remains limited |
| Streamlit prototypes | Colab app files and server logs | Prototype run evidence only; not a deployment of this repository's current app |

## 15. Limitations and future improvements

- The notebook has 382 cells, only four of which are Markdown; much methodology is embedded in code comments. It contains repeated revisions, generated files, package-install cells, and app edits, so it is not a single clean, idempotent pipeline.
- Recorded outputs may be stale relative to changed cells or current datasets. Notebook execution was not repeated for this archive.
- The data is historical and is not representative of current retail behavior.
- Cleaning excludes missing customer IDs from the sole notebook dataset, limiting general transaction analysis.
- RFM labels are heuristic. Recommendation similarity is not causal and is not a purchase probability.
- The prediction metrics are from one historical split and may not generalize.
- Gemini answers can misformat values; RAG and tool-call behavior lack systematic evaluation and production safeguards.
- Semantic text matching produced at least one visibly weak result. Image-description matching depends on captions, product descriptions, and category rules; the catalog has no product-image assets.
- The matched ATT can be biased by unmeasured confounding, matching choices, and extreme outcomes.
- Colab-specific paths, package downloads, API credentials, Streamlit tunnels, and optional audio libraries limit portability and reproducibility.

Possible improvements include separating the notebook into smaller documented notebooks, adding data validation and reproducible environment files, testing recommendation and retrieval relevance, evaluating prediction stability over temporal splits, validating the causal design, adding a real product image catalog if required, and moving any hosted deployment into a separately tested project workflow.
