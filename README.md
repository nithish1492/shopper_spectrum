# Shopper Spectrum — Customer Segmentation & Product Recommendations

A full-stack Python analytics project built from the supplied project brief. The frontend is a premium Streamlit dashboard; the backend performs transaction cleaning, RFM engineering, K-Means clustering, model evaluation and item-based collaborative filtering.

## Included features

- **Data ingestion:** CSV and Excel upload in the dashboard.
- **Preprocessing:** removes missing CustomerID/date/product fields, cancelled invoices (`InvoiceNo` begins with `C`), non-positive quantities/prices and duplicate rows; creates `Revenue = Quantity × UnitPrice`.
- **EDA:** transaction volume by country, top products, monthly revenue, order/customer monetary distributions and RFM distributions.
- **RFM:** Recency in days from the latest dataset date, Frequency as distinct invoices, Monetary as total revenue.
- **Segmentation:** log transforms Frequency and Monetary, StandardScaler, K-Means candidate evaluation with inertia and silhouette score, profile-based semantic segment labels.
- **Recommendations:** customer × product purchase matrix, item-based cosine similarity and top-five similar products.
- **Model Lab:** elbow and silhouette charts, candidate scorecard and downloadable model artifact.
- **Deliverables:** documented backend source, dashboard, training script, notebook and this guide.

## Quick start — Windows (VS Code / PyCharm)

1. Extract the ZIP.
2. Open the `shopper_spectrum` folder in VS Code or PyCharm.
3. Open a terminal in that folder.
4. Run:

   ```powershell
   py -3 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   streamlit run app.py
   ```

   Or double-click `run_windows.bat` (it creates the environment, installs dependencies and launches the dashboard).
5. Open the local URL printed by Streamlit (normally `http://localhost:8501`).

For macOS/Linux, run `./run_mac_linux.sh`.

## Dataset

**Important:** The only uploaded source file available for this build was the 9-page project description DOCX. No transaction dataset file was attached. The app therefore starts with a reproducible synthetic demo dataset so that the project can be launched and explored immediately. The demo is clearly identified in the dashboard and must not be presented as real business data.

For the actual project analysis, upload your real CSV/XLSX through the sidebar and click **Process dataset**. Required columns:

`InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country`

The loader also recognizes a few common aliases (`Invoice`, `Item`, `Customer Id`, `Price`, `Date`). Date parsing uses day-first parsing, matching common Online Retail exports. If your dataset uses a different schema, rename columns to the required names before upload.

## Train from the command line

```bash
python -m backend.train --input data/online_retail.csv --output artifacts/shopper_spectrum_model.joblib
```

The dashboard trains its in-memory models when the selected dataset is processed. The Model Lab page lets you download the currently trained model bundle.

## Notebook

Open `notebooks/Shopper_Spectrum_Analysis.ipynb` in Jupyter or VS Code. Update `DATA_PATH` to your transaction file and run the cells top-to-bottom. It documents the preprocessing, RFM analysis, cluster evaluation, segment profiles and item-based recommendations.

## Technical notes / interpretation

- Frequency is the count of **distinct invoices** per customer (not line items).
- Recency is measured against one day after the maximum transaction date, so the most recent customer has a positive day count.
- Monetary is the sum of positive line-item revenue after cleaning.
- The segmentation model is unsupervised. Cluster IDs have no inherent meaning; semantic names are assigned by ranking observed cluster centroids on recency, frequency and monetary value. This is a transparent heuristic for interpretation, not a supervised ground-truth label.
- The number of clusters is selected using silhouette score from the evaluated candidates, preferring k ≥ 4 when there are enough customers so the four business segment types in the brief can be represented. Inspect the elbow and silhouette plots before reporting model quality.
- Product similarity is calculated on log-scaled customer purchase quantities and cosine similarity. It is item-based collaborative filtering, not content-based matching.
- For very large datasets, the recommender caps the candidate catalogue at the 2,500 products with the highest total units to keep memory use practical. Increase `max_products` in `backend/pipeline.py` if your hardware supports it.

## Project structure

```text
shopper_spectrum/
├── app.py                         # Streamlit frontend / dashboard
├── backend/
│   ├── pipeline.py                # cleaning, RFM, K-Means, recommender
│   ├── demo_data.py               # synthetic launch-ready demo data
│   └── train.py                   # CLI model training
├── notebooks/
│   └── Shopper_Spectrum_Analysis.ipynb
├── data/                          # place your dataset here
├── artifacts/                     # trained artifacts output here
├── requirements.txt
├── run_windows.bat
├── run_mac_linux.sh
└── README.md
```

## Validation performed for this build

- Python syntax compilation passed for `app.py` and all backend modules.
- Backend smoke tests passed on the bundled synthetic demo transactions: preprocessing, RFM generation, four-segment clustering, product similarity recommendations and live segment prediction.
- The Streamlit UI itself must be launched after installing `requirements.txt`; Streamlit was not installed in the build environment, so a browser-level UI run was not performed here.
