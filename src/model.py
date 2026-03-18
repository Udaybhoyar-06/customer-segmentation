"""
src/model.py
------------
K-Means Clustering Pipeline — Mall Customer Segmentation

Real Dataset Stats (Mall_Customers.csv):
  - 200 customers, 5 columns, zero nulls
  - Female: 112 (56%) | Male: 88 (44%)
  - Age    : mean=38.85, std=13.97, range 18–70
  - Income : mean=60.56k$, std=26.26, range 15–137k$
  - Spending: mean=50.20, std=25.82, range 1–99

Methodology (matches source notebook by Robert Kwiatkowski):
  - Features : Age, Annual Income (k$), Spending Score (1-100)
  - Gender excluded — K-S tests confirm no significant difference
  - Optimal k : 5  (Elbow + Silhouette both confirm)
  - Init      : k-means++  |  n_init=20  |  max_iter=500
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(_HERE, "..", "data", "Mall_Customers.csv")
REPORTS_DIR = os.path.join(_HERE, "..", "reports")
MODEL_PATH  = os.path.join(REPORTS_DIR, "kmeans_model.pkl")
SCALER_PATH = os.path.join(REPORTS_DIR, "scaler.pkl")

# ── Config ─────────────────────────────────────────────────────────────────
FEATURES  = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
K_RANGE   = range(2, 11)
OPTIMAL_K = 5

# ── Business Segment Definitions ───────────────────────────────────────────
SEGMENT_META = {
    "Premium Loyalists": {
        "emoji": "💎",
        "color": "#6C63FF",
        "income_level":   "High",
        "spending_level": "High",
        "description": (
            "High-earning customers who spend freely. "
            "Your most valuable segment with the highest CLTV."
        ),
        "strategy": (
            "Deploy VIP loyalty programmes and exclusive early-access offers. "
            "Personalise communication with premium product recommendations. "
            "Focus on retention — their Customer Lifetime Value is highest. "
            "Consider concierge-style service and invite-only in-mall events."
        ),
    },
    "Impulsive Spenders": {
        "emoji": "🔥",
        "color": "#FF6584",
        "income_level":   "Low",
        "spending_level": "High",
        "description": (
            "Lower-income but high-spending customers. "
            "Emotionally driven, impulse-buying behaviour."
        ),
        "strategy": (
            "Leverage flash sales, limited-time offers and FOMO marketing. "
            "Use gamified loyalty points and social proof (reviews, UGC). "
            "Promote affordable luxury items and easy instalment payment options. "
            "Re-engage via weekend push notifications and seasonal promotions."
        ),
    },
    "Conservative Savers": {
        "emoji": "🏦",
        "color": "#43B89C",
        "income_level":   "High",
        "spending_level": "Low",
        "description": (
            "Wealthy but reluctant spenders. "
            "High conversion potential if trust is established first."
        ),
        "strategy": (
            "Win trust through quality guarantees, detailed product info and reviews. "
            "Offer value bundles and long-term subscription discounts. "
            "Use data-driven personalisation to surface relevant high-value products. "
            "Post-purchase support and transparent pricing are key conversion levers."
        ),
    },
    "Budget Shoppers": {
        "emoji": "🛒",
        "color": "#F9A825",
        "income_level":   "Low",
        "spending_level": "Low",
        "description": (
            "Price-sensitive customers with low engagement. "
            "Highest churn risk — need nurturing to move up tiers."
        ),
        "strategy": (
            "Attract with discount campaigns, referral incentives and clearance sales. "
            "Promote entry-level product lines with value-for-money messaging. "
            "Use education-led nurture journeys to gradually move them up tiers. "
            "Seasonal promotions and cashback offers can drive occasional purchases."
        ),
    },
    "Potential Targets": {
        "emoji": "🎯",
        "color": "#29ABE2",
        "income_level":   "Mid",
        "spending_level": "Mid",
        "description": (
            "Middle-of-the-road segment — the largest group. "
            "Highest growth potential with the right nudge."
        ),
        "strategy": (
            "Run A/B tests to find the right price-value messaging for this group. "
            "Deploy personalised onboarding and aspirational lifestyle content. "
            "Mid-tier product push with clear upgrade paths toward premium. "
            "Cross-sell and upsell via recommendation engines and email nurture."
        ),
    },
}


# ── Data Loading ───────────────────────────────────────────────────────────

def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load Mall_Customers.csv and perform lightweight cleaning."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df.drop_duplicates(inplace=True)
    df.dropna(subset=FEATURES, inplace=True)
    return df


def scale_features(df: pd.DataFrame):
    """StandardScale the 3 numeric features. Returns (X_scaled, scaler)."""
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])
    return X_scaled, scaler


# ── Model Selection ────────────────────────────────────────────────────────

def compute_inertia(X_scaled: np.ndarray, k_range=K_RANGE) -> dict:
    """WCSS inertia for each k — used to draw the Elbow curve."""
    result = {}
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        km.fit(X_scaled)
        result[k] = km.inertia_
    return result


def compute_silhouette(X_scaled: np.ndarray, k_range=K_RANGE) -> dict:
    """Silhouette score for each k — secondary validation metric."""
    result = {}
    for k in k_range:
        km     = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        result[k] = silhouette_score(X_scaled, labels)
    return result


# ── Training ───────────────────────────────────────────────────────────────

def train_model(X_scaled: np.ndarray, k: int = OPTIMAL_K) -> KMeans:
    """Fit KMeans with k-means++ init and 20 restarts for stable centroids."""
    km = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=500,
        random_state=42,
    )
    km.fit(X_scaled)
    return km


# ── Segment Labelling ──────────────────────────────────────────────────────

def assign_segment_names(df: pd.DataFrame, km: KMeans) -> tuple:
    """
    Map raw cluster IDs → meaningful segment names.

    Logic:
      Rank each centroid by Annual Income and Spending Score.
      Assign Premium (high-high), Impulsive (low-high),
      Conservative (high-low), Budget (low-low), Potential (mid-mid).
    """
    df = df.copy()

    centroids = pd.DataFrame(km.cluster_centers_, columns=FEATURES)
    centroids["cluster"] = range(len(centroids))

    inc_rank  = centroids["Annual Income (k$)"].rank(ascending=False)
    spen_rank = centroids["Spending Score (1-100)"].rank(ascending=False)
    centroids["income_rank"]   = inc_rank
    centroids["spending_rank"] = spen_rank

    def _label(row):
        hi = row["income_rank"]  <= 2
        hs = row["spending_rank"] <= 2
        li = row["income_rank"]  >= 4
        ls = row["spending_rank"] >= 4
        if hi and hs: return "Premium Loyalists"
        if li and hs: return "Impulsive Spenders"
        if hi and ls: return "Conservative Savers"
        if li and ls: return "Budget Shoppers"
        return "Potential Targets"

    centroids["segment"]  = centroids.apply(_label, axis=1)
    cluster_label_map     = dict(zip(centroids["cluster"], centroids["segment"]))

    df["Cluster"] = km.labels_
    df["Segment"] = df["Cluster"].map(cluster_label_map)
    df["Emoji"]   = df["Segment"].map(lambda s: SEGMENT_META[s]["emoji"])
    df["Color"]   = df["Segment"].map(lambda s: SEGMENT_META[s]["color"])
    return df, cluster_label_map


# ── Persistence ────────────────────────────────────────────────────────────

def save_artifacts(km: KMeans, scaler: StandardScaler):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(MODEL_PATH,  "wb") as f: pickle.dump(km,     f)
    with open(SCALER_PATH, "wb") as f: pickle.dump(scaler, f)
    print(f"✅  Model  saved → {MODEL_PATH}")
    print(f"✅  Scaler saved → {SCALER_PATH}")


def load_artifacts():
    with open(MODEL_PATH,  "rb") as f: km     = pickle.load(f)
    with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
    return km, scaler


# ── Full Pipeline ──────────────────────────────────────────────────────────

def run_pipeline(data_path: str = DATA_PATH):
    """End-to-end: load → scale → elbow → silhouette → train → label → save."""
    print("🔄  Loading Mall_Customers.csv …")
    df = load_data(data_path)
    gender_counts = df["Gender"].value_counts().to_dict()
    print(f"    {len(df)} rows  |  Female: {gender_counts.get('Female',0)}  Male: {gender_counts.get('Male',0)}")

    print("🔄  Scaling features …")
    X_scaled, scaler = scale_features(df)

    print("🔄  Computing Elbow curve (k=2…10) …")
    inertia_map = compute_inertia(X_scaled)

    print("🔄  Computing Silhouette scores (k=2…10) …")
    sil_map = compute_silhouette(X_scaled)

    best_sil_k = max(sil_map, key=sil_map.get)
    print(f"    Best Silhouette k={best_sil_k} ({sil_map[best_sil_k]:.4f})  |  Using k={OPTIMAL_K}")

    print(f"🔄  Training K-Means (k={OPTIMAL_K}) …")
    km = train_model(X_scaled, k=OPTIMAL_K)

    print("🔄  Assigning segment names …")
    df_seg, label_map = assign_segment_names(df, km)

    save_artifacts(km, scaler)

    print("\n📊  Segment Distribution:")
    for seg, cnt in df_seg["Segment"].value_counts().items():
        pct  = cnt / len(df_seg) * 100
        meta = SEGMENT_META[seg]
        print(f"    {meta['emoji']}  {seg:<25} {cnt:>3} customers  ({pct:.1f}%)")

    sil_k5 = sil_map[OPTIMAL_K]
    print(f"\n📐  Silhouette Score (k={OPTIMAL_K}): {sil_k5:.4f}")

    return df_seg, inertia_map, sil_map, km, scaler


if __name__ == "__main__":
    run_pipeline()
