# Original Google Colab Retail Analysis

This folder preserves the original 382-cell Google Colab notebook and documents its analyses and experiments. The notebook is included as an archival, exploratory artifact; it is not the modular application entry point for this repository.

## Files

- [`retail_analysis_original.ipynb`](retail_analysis_original.ipynb) — byte-for-byte copy of the original notebook from the project owner's Downloads folder.
- [`PROJECT_DOCUMENTATION.md`](PROJECT_DOCUMENTATION.md) — methodology, recorded results, verification status, and limitations by experiment.

## Notebook overview

The notebook begins with UCI Online Retail inspection, cleaning, sales summaries, RFM analysis, item-based recommendations, and a Random Forest purchase-prediction experiment. It then develops Colab-specific project exports, Streamlit/chatbot prototypes, Gemini tool-calling and RAG experiments, propensity-score matching, semantic product retrieval, and caption-based fashion/product recommendations.

The repository also contains the trained purchase-prediction artifact at [`../models/customer_purchase_model.pkl`](../models/customer_purchase_model.pkl). It is a 4,070,281-byte pickle artifact associated with the Random Forest workflow. The current dashboard displays saved prediction CSV results and does not load this pickle.

The notebook contains sequential revisions and cells that write or replace files in the Colab `/content` directory. Some cells install packages, use Colab file upload/download, start Streamlit through LocalTunnel, call Gemini, or save artifacts. Read [`PROJECT_DOCUMENTATION.md`](PROJECT_DOCUMENTATION.md) before running cells; the notebook is not a clean, idempotent `Run all` pipeline.

## Dataset source

The notebook expects the original `Online Retail.xlsx` workbook. Obtain it from the [UCI Online Retail dataset page](https://archive.ics.uci.edu/dataset/352/online%2Bretail) and upload it into the Colab runtime when prompted. The notebook's outputs include transaction/customer identifiers from this public dataset. It does not contain the original workbook as an embedded file.

## Run in Google Colab

1. Open `retail_analysis_original.ipynb` in Google Colab and select a Python runtime.
2. Upload `Online Retail.xlsx` when the first data-loading cell opens the Colab file picker.
3. Run the core analysis cells in order so that the notebook variables are defined.
4. For later experiments, install the dependencies requested by the relevant cells. The RAG cells install Sentence Transformers and FAISS; model downloads need network access.
5. Set `GEMINI_API_KEY` through a secure Colab runtime secret/environment setting before running Gemini-dependent cells. Never paste a real key into notebook source or outputs.
6. Review each export/write cell before running it. Cells may overwrite files under `/content`; outputs saved there are temporary to the Colab runtime unless downloaded.

Notebook cells were not executed as part of adding this archive. Colab runtime compatibility and external API availability are not guaranteed.

## Scope and limitations

The notebook contains working recorded outputs for several core analyses, alongside evolving prototypes and incomplete experiments. The product image workflow relies on text descriptions/captions and the available catalog; it does not establish production image search. The RAG and Gemini experiments have no systematic quality evaluation. The causal matching estimate is observational and may be affected by unmeasured confounding. See the documentation for reported metrics and caveats.
