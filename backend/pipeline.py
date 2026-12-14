from __future__ import annotations
import io
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler, normalize

REQUIRED = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]

@dataclass
class AnalyticsBundle:
    raw: pd.DataFrame
    clean: pd.DataFrame
    rfm: pd.DataFrame
    scaler: StandardScaler
    model: KMeans
    evaluation: pd.DataFrame
    product_names: list[str]
    product_matrix: csr_matrix
    product_index: dict[str, int]
    product_similarity: Optional[np.ndarray]
    latest_date: pd.Timestamp


def read_dataset(file) -> pd.DataFrame:
    if isinstance(file, pd.DataFrame):
        df = file.copy()
    else:
        name = getattr(file, "name", str(file)).lower()
        if name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(file)
        else:
            df = pd.read_csv(file, encoding_errors="replace")
    # Common Online Retail aliases
    df.columns = [str(c).strip() for c in df.columns]
    aliases = {"Invoice": "InvoiceNo", "Item": "StockCode", "Customer Id": "CustomerID", "Price": "UnitPrice", "Date": "InvoiceDate"}
    df = df.rename(columns={k:v for k,v in aliases.items() if k in df.columns and v not in df.columns})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    return df[REQUIRED].copy()


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["InvoiceNo"] = out["InvoiceNo"].astype(str).str.strip()
    out["CustomerID"] = pd.to_numeric(out["CustomerID"], errors="coerce")
    out["Quantity"] = pd.to_numeric(out["Quantity"], errors="coerce")
    out["UnitPrice"] = pd.to_numeric(out["UnitPrice"], errors="coerce")
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], errors="coerce", dayfirst=True)
    out["Description"] = out["Description"].astype("string").str.strip().str.upper()
    out = out.dropna(subset=["CustomerID", "InvoiceDate", "Description", "Quantity", "UnitPrice"])
    out = out[~out["InvoiceNo"].str.upper().str.startswith("C")]
    out = out[(out["Quantity"] > 0) & (out["UnitPrice"] > 0)]
    out = out[out["Description"].ne("")]
    out["CustomerID"] = out["CustomerID"].astype("int64").astype(str)
    out["Revenue"] = out["Quantity"] * out["UnitPrice"]
    return out.drop_duplicates().reset_index(drop=True)


def build_rfm(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    if clean.empty:
        raise ValueError("No valid transactions remain after preprocessing. Check your data.")
    latest = clean["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = clean.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: int((latest - s.max().normalize()).days)),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
        LastPurchase=("InvoiceDate", "max"),
        Country=("Country", lambda s: s.mode().iat[0] if not s.mode().empty else "Unknown"),
    ).reset_index()
    return rfm, latest


def train_segmentation(rfm: pd.DataFrame, max_k: int = 8):
    if len(rfm) < 3:
        raise ValueError("At least 3 distinct customers are required for clustering.")
    features = rfm[["Recency", "Frequency", "Monetary"]].astype(float).copy()
    # Robustly limit extreme spend/frequency skew before standardization.
    features["Frequency"] = np.log1p(features["Frequency"])
    features["Monetary"] = np.log1p(features["Monetary"])
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    n = len(rfm)
    upper = min(max_k, max(2, n - 1), 8)
    rows = []
    for k in range(2, upper + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels, sample_size=min(5000, n), random_state=42) if len(set(labels)) > 1 and n > k else -1
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
    evaluation = pd.DataFrame(rows)
    eligible = evaluation[evaluation["k"] >= 4] if len(rfm) >= 5 else evaluation
    best_k = int(eligible.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]["k"]) if not eligible.empty else 2
    model = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    labels = model.fit_predict(X)
    # Semantic labels from actual RFM profiles, not arbitrary KMeans IDs.
    profiles = rfm.assign(Cluster=labels).groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    score = (-profiles["Recency"].rank(pct=True) + profiles["Frequency"].rank(pct=True) + profiles["Monetary"].rank(pct=True))
    ordered = list(score.sort_values(ascending=False).index)
    semantic = {}
    names = ["High-Value", "Regular", "Occasional", "At-Risk"]
    for i, cluster in enumerate(ordered):
        semantic[int(cluster)] = names[min(i, 3)]
    # In datasets with >4 clusters, map remaining clusters to nearest semantic tier by rank.
    return scaler, model, evaluation, labels, semantic, features


def build_recommender(clean: pd.DataFrame, max_products: int = 2500):
    # Use product descriptions as requested; aggregate customer-product purchase quantities.
    top_products = clean.groupby("Description")["Quantity"].sum().nlargest(max_products).index
    data = clean[clean["Description"].isin(top_products)].groupby(["CustomerID", "Description"])["Quantity"].sum().reset_index()
    customers = pd.Index(data["CustomerID"].unique())
    products = pd.Index(sorted(data["Description"].unique()))
    row = customers.get_indexer(data["CustomerID"])
    col = products.get_indexer(data["Description"])
    matrix = csr_matrix((np.log1p(data["Quantity"].to_numpy(dtype=float)), (row, col)), shape=(len(customers), len(products)))
    # Normalize customer vectors then transpose to product vectors.
    product_matrix = normalize(matrix.T, norm="l2", axis=1)
    return list(products), product_matrix.tocsr(), {p:i for i,p in enumerate(products)}


def build_bundle(file) -> AnalyticsBundle:
    raw = read_dataset(file)
    clean = preprocess(raw)
    rfm, latest = build_rfm(clean)
    scaler, model, evaluation, labels, semantic, _ = train_segmentation(rfm)
    rfm["Cluster"] = labels
    rfm["Segment"] = [semantic[int(x)] for x in labels]
    names, matrix, index = build_recommender(clean)
    return AnalyticsBundle(raw, clean, rfm, scaler, model, evaluation, names, matrix, index, None, latest)


def predict_segment(bundle: AnalyticsBundle, recency: float, frequency: float, monetary: float):
    values = pd.DataFrame([[recency, np.log1p(frequency), np.log1p(monetary)]], columns=["Recency", "Frequency", "Monetary"])
    cluster = int(bundle.model.predict(bundle.scaler.transform(values))[0])
    profiles = bundle.rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    score = (-profiles["Recency"].rank(pct=True) + profiles["Frequency"].rank(pct=True) + profiles["Monetary"].rank(pct=True))
    ordered = list(score.sort_values(ascending=False).index)
    semantic = {int(c): ["High-Value", "Regular", "Occasional", "At-Risk"][min(i,3)] for i,c in enumerate(ordered)}
    return cluster, semantic.get(cluster, "Regular")


def recommend(bundle: AnalyticsBundle, product: str, limit: int = 5):
    query = product.strip().upper()
    if not query:
        return []
    # Exact match first, then useful partial match.
    matches = [p for p in bundle.product_names if p == query]
    if not matches:
        matches = [p for p in bundle.product_names if query in p]
    if not matches:
        return []
    target = matches[0]
    idx = bundle.product_index[target]
    similarities = (bundle.product_matrix @ bundle.product_matrix[idx].T).toarray().ravel()
    similarities[idx] = -1
    best = np.argsort(similarities)[::-1][:limit]
    return [{"product": bundle.product_names[i], "similarity": float(similarities[i])} for i in best if similarities[i] > 0]
