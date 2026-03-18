"""
app/app.py  —  Streamlit Dashboard
-------------------------------------
Mall Customer Segmentation · Interactive Analytics

5 Tabs:
  📊 Clusters      — 2-D & 3-D scatter, Elbow, Silhouette, segment sizes
  📈 EDA           — Distributions, correlations (mirrors source notebook)
  📋 Data Table    — Filterable + downloadable segmented dataset
  💡 Insights      — Consulting-style strategy cards per segment
  🔮 Predict       — Real-time segment predictor for new customers

Run:
    streamlit run app/app.py
"""

import io
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.model import (
    DATA_PATH, FEATURES, OPTIMAL_K, SEGMENT_META,
    assign_segment_names, compute_inertia, compute_silhouette,
    load_data, scale_features, train_model,
)
from src.visualize import (
    plot_age_distribution, plot_age_spending_corr,
    plot_clusters_2d, plot_clusters_3d,
    plot_correlation_heatmap, plot_elbow,
    plot_gender_pie, plot_income_distribution,
    plot_segment_boxplots, plot_segment_summary,
    plot_silhouette_curve, plot_spending_distribution,
)

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Mall Customer Segmentation",
    page_icon   = "🎯",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Sora', sans-serif; }

/* KPI cards */
.kpi-row  { display:flex; gap:14px; margin-bottom:22px; flex-wrap:wrap; }
.kpi-card {
    flex:1; min-width:140px;
    background: linear-gradient(135deg,#1A1D2E 0%,#22263A 100%);
    border: 1px solid #2E3250; border-radius:14px; padding:16px 20px;
}
.kpi-val { font-size:1.85rem; font-weight:800; color:#fff; line-height:1.1; }
.kpi-lbl { font-size:.75rem; color:#8890B0; letter-spacing:.07em; margin-top:5px; }

/* Segment cards */
.seg-card {
    border-radius:14px; padding:20px 22px;
    margin-bottom:14px; border-left:6px solid;
}
.seg-card h3 { margin:0 0 6px; font-size:1.05rem; }
.seg-card p  { margin:0; font-size:.87rem; color:#ccc; line-height:1.65; }

/* Stat tag pills */
.stat-tag {
    display:inline-block; background:#1e2235; border-radius:8px;
    padding:3px 11px; margin:3px 3px; font-size:.81rem; color:#aab;
}

/* Section headers */
.section-title {
    font-size:1.1rem; font-weight:700; color:#fff;
    border-left:4px solid #6C63FF; padding-left:12px;
    margin:24px 0 14px;
}

/* Streamlit metric override */
div[data-testid="stMetric"] label { color:#8890B0 !important; }
div[data-testid="stMetric"] div   { color:#fff !important; font-weight:700; }

/* Primary button */
.stButton>button {
    background: linear-gradient(90deg,#6C63FF,#9D8FFF);
    color:#fff; border:none; border-radius:8px;
    padding:10px 26px; font-weight:600;
    font-family:'Sora',sans-serif;
}
.stButton>button:hover { opacity:.86; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Mall Customer\nSegmentation")
    st.markdown("---")

    st.markdown("### 📁 Dataset")
    uploaded = st.file_uploader(
        "Upload your own Mall Customers CSV", type=["csv"],
        help="Same format: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)"
    )

    st.markdown("### ⚙️ Model Settings")
    k_choice = st.slider(
        "Number of Clusters (k)", 2, 10, OPTIMAL_K,
        help="Elbow + Silhouette both recommend k=5 for this dataset"
    )
    show_3d = st.checkbox("Show 3-D Cluster Plot", value=False)

    st.markdown("---")
    st.markdown("""
    <small style='color:#555'>
    <b>Dataset:</b> Mall_Customers.csv<br>
    200 customers · 5 features · 0 nulls<br><br>
    <b>Source notebook:</b><br>
    Robert Kwiatkowski —<br>
    <i>K-Means, DBSCAN & Affinity Propagation</i>
    </small>
    """, unsafe_allow_html=True)


# ── Load & Segment Data ────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_segments(csv_bytes, k):
    df_raw            = pd.read_csv(io.BytesIO(csv_bytes)) if csv_bytes else load_data(DATA_PATH)
    X, scaler         = scale_features(df_raw)
    inertia_map       = compute_inertia(X)
    sil_map           = compute_silhouette(X)
    km                = train_model(X, k=k)
    df_seg, lmap      = assign_segment_names(df_raw, km)
    return df_seg, inertia_map, sil_map, km, scaler, lmap


csv_bytes = uploaded.read() if uploaded else None

with st.spinner("⚙️  Running K-Means segmentation on Mall Customers data …"):
    df, inertia_map, sil_map, km, scaler, label_map = get_segments(csv_bytes, k_choice)


# ── Hero Header ────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding:28px 0 10px'>
  <h1 style='font-size:2.3rem; font-weight:800; color:#fff; margin:0'>
    🎯 Mall Customer Segmentation
  </h1>
  <p style='color:#8890B0; font-size:.95rem; margin-top:8px'>
    K-Means Clustering · Real Dataset · Elbow + Silhouette Validated · Business Strategy
  </p>
</div>
""", unsafe_allow_html=True)

# ── KPI Row ────────────────────────────────────────────────────────────────
female_pct = round((df["Gender"] == "Female").mean() * 100, 1)
sil_score  = round(sil_map.get(k_choice, 0), 4)

st.markdown(f"""
<div class="kpi-row">
  <div class="kpi-card">
    <div class="kpi-val">{len(df)}</div>
    <div class="kpi-lbl">TOTAL CUSTOMERS</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{k_choice}</div>
    <div class="kpi-lbl">SEGMENTS</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{female_pct}%</div>
    <div class="kpi-lbl">FEMALE</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">${df['Annual Income (k$)'].mean():.0f}k</div>
    <div class="kpi-lbl">AVG INCOME</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{df['Spending Score (1-100)'].mean():.0f}</div>
    <div class="kpi-lbl">AVG SPENDING SCORE</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{df['Age'].mean():.0f}</div>
    <div class="kpi-lbl">AVG AGE</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{sil_score}</div>
    <div class="kpi-lbl">SILHOUETTE SCORE</div>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Tabs ───────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Clusters", "📈 EDA", "📋 Data Table", "💡 Business Insights", "🔮 Predict",
])


# ─── TAB 1: Clusters ──────────────────────────────────────────────────────
with tab1:
    st.markdown('<p class="section-title">2-D Cluster Scatter (Income × Spending &amp; Age × Spending)</p>',
                unsafe_allow_html=True)
    st.caption("Square markers = cluster centroids  ·  Matches notebook Cell 49 layout")
    fig = plot_clusters_2d(df)
    st.pyplot(fig, use_container_width=True); plt.close()

    if show_3d:
        st.markdown('<p class="section-title">3-D Cluster View (Age × Income × Spending)</p>',
                    unsafe_allow_html=True)
        fig3 = plot_clusters_3d(df)
        st.pyplot(fig3, use_container_width=True); plt.close()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<p class="section-title">Elbow Method (WCSS)</p>',
                    unsafe_allow_html=True)
        st.pyplot(plot_elbow(inertia_map, optimal_k=k_choice),
                  use_container_width=True); plt.close()
    with c2:
        st.markdown('<p class="section-title">Silhouette Score</p>',
                    unsafe_allow_html=True)
        st.pyplot(plot_silhouette_curve(sil_map, optimal_k=k_choice),
                  use_container_width=True); plt.close()

    st.markdown('<p class="section-title">Segment Size Distribution</p>',
                unsafe_allow_html=True)
    st.pyplot(plot_segment_summary(df), use_container_width=True); plt.close()


# ─── TAB 2: EDA ───────────────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="section-title">Age Distribution by Gender</p>',
                unsafe_allow_html=True)
    st.pyplot(plot_age_distribution(df), use_container_width=True); plt.close()

    st.markdown('<p class="section-title">Annual Income Distribution by Gender</p>',
                unsafe_allow_html=True)
    st.pyplot(plot_income_distribution(df), use_container_width=True); plt.close()

    st.markdown('<p class="section-title">Spending Score Distribution by Gender</p>',
                unsafe_allow_html=True)
    st.pyplot(plot_spending_distribution(df), use_container_width=True); plt.close()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<p class="section-title">Gender Split</p>', unsafe_allow_html=True)
        st.pyplot(plot_gender_pie(df), use_container_width=True); plt.close()
    with c2:
        st.markdown('<p class="section-title">Age vs Spending Correlation</p>',
                    unsafe_allow_html=True)
        st.pyplot(plot_age_spending_corr(df), use_container_width=True); plt.close()

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown('<p class="section-title">Correlation Heatmap</p>',
                    unsafe_allow_html=True)
        st.pyplot(plot_correlation_heatmap(df), use_container_width=True); plt.close()
    with c2:
        st.markdown('<p class="section-title">Key EDA Findings</p>',
                    unsafe_allow_html=True)
        st.info("""
**From the real dataset (matches source notebook findings):**

- **Age ↔ Spending Score:** weak negative correlation — older customers tend to spend less
- **Age ↔ Income:** negligible correlation for both genders
- **Income ↔ Spending Score:** negligible — this is why 5 distinct visual clusters emerge

**Gender (K-S test results):**
- Age distribution:     p ≈ 0.49 → not significant ✅
- Income distribution:  p ≈ 0.78 → not significant ✅
- Spending distribution:p ≈ 0.29 → not significant ✅

→ **Gender correctly excluded from clustering features**
        """)

    st.markdown('<p class="section-title">Income &amp; Spending Box-Plots per Segment</p>',
                unsafe_allow_html=True)
    st.pyplot(plot_segment_boxplots(df), use_container_width=True); plt.close()


# ─── TAB 3: Data Table ────────────────────────────────────────────────────
with tab3:
    st.markdown('<p class="section-title">Segmented Customer Data — Real Mall_Customers.csv</p>',
                unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    with f1:
        sel_seg = st.multiselect(
            "Filter by Segment",
            options=df["Segment"].unique().tolist(),
            default=df["Segment"].unique().tolist(),
        )
    with f2:
        sel_gen = st.multiselect(
            "Filter by Gender",
            options=df["Gender"].unique().tolist(),
            default=df["Gender"].unique().tolist(),
        )
    with f3:
        age_min = int(df["Age"].min())
        age_max = int(df["Age"].max())
        age_rng = st.slider("Age Range", age_min, age_max, (age_min, age_max))

    mask = (
        df["Segment"].isin(sel_seg) &
        df["Gender"].isin(sel_gen) &
        df["Age"].between(*age_rng)
    )
    show_cols = [
        "CustomerID", "Gender", "Age",
        "Annual Income (k$)", "Spending Score (1-100)", "Segment",
    ]
    filtered = df[mask][show_cols].reset_index(drop=True)
    st.caption(f"Showing **{len(filtered)}** of **{len(df)}** customers")
    st.dataframe(filtered, use_container_width=True, height=430)

    st.download_button(
        label   = "⬇️  Download Filtered CSV",
        data    = filtered.to_csv(index=False).encode(),
        file_name = "segmented_mall_customers.csv",
        mime    = "text/csv",
    )


# ─── TAB 4: Business Insights ─────────────────────────────────────────────
with tab4:
    st.markdown('<p class="section-title">Segment Strategy Cards</p>',
                unsafe_allow_html=True)

    seg_stats = (
        df.groupby("Segment")
          .agg(
              Count        = ("CustomerID", "count"),
              Avg_Age      = ("Age", "mean"),
              Avg_Income   = ("Annual Income (k$)", "mean"),
              Avg_Spending = ("Spending Score (1-100)", "mean"),
              Female_Pct   = ("Gender", lambda x: (x == "Female").mean() * 100),
          )
          .round(1)
          .reset_index()
    )

    for _, row in seg_stats.iterrows():
        seg   = row["Segment"]
        meta  = SEGMENT_META.get(seg, {})
        color = meta.get("color", "#888")
        emoji = meta.get("emoji", "📌")
        desc  = meta.get("description", "")
        strat = meta.get("strategy", "")
        pct   = row["Count"] / len(df) * 100

        st.markdown(f"""
        <div class="seg-card" style="background:{color}15; border-left-color:{color};">
          <h3 style="color:{color}">
            {emoji} {seg}
            <span style="font-weight:400; font-size:.74rem; color:#888; margin-left:14px">
              {row['Count']} customers &nbsp;·&nbsp; {pct:.1f}% of base
            </span>
          </h3>
          <p style="color:#dde; margin-bottom:10px; font-style:italic">{desc}</p>
          <div style="margin:8px 0 12px; display:flex; flex-wrap:wrap; gap:6px">
            <span class="stat-tag">💰 Income: <b>${row['Avg_Income']:.0f}k</b></span>
            <span class="stat-tag">🛍️ Spending: <b>{row['Avg_Spending']:.0f}/100</b></span>
            <span class="stat-tag">🎂 Age: <b>{row['Avg_Age']:.0f} yrs</b></span>
            <span class="stat-tag">👩 Female: <b>{row['Female_Pct']:.0f}%</b></span>
          </div>
          <p>📌 <b>Marketing Strategy:</b> {strat}</p>
        </div>
        """, unsafe_allow_html=True)

    # Summary table
    st.markdown('<p class="section-title">Segment Comparison Table</p>',
                unsafe_allow_html=True)
    display = seg_stats.rename(columns={
        "Count": "Customers", "Avg_Age": "Avg Age",
        "Avg_Income": "Avg Income (k$)", "Avg_Spending": "Avg Spending Score",
        "Female_Pct": "Female %",
    }).set_index("Segment")
    st.dataframe(display, use_container_width=True)


# ─── TAB 5: Real-time Predictor ───────────────────────────────────────────
with tab5:
    st.markdown('<p class="section-title">Predict Segment for a New Customer</p>',
                unsafe_allow_html=True)
    st.markdown(
        "Enter a new customer's details below. The model will predict their segment "
        "and return the 5 most similar real customers from the dataset."
    )

    c1, c2, c3 = st.columns(3)
    p_age    = c1.number_input("Age",                    18, 70,  35)
    p_income = c2.number_input("Annual Income (k$)",     15, 137, 60)
    p_score  = c3.number_input("Spending Score (1-100)", 1,  99,  50)

    if st.button("🔮  Predict Segment"):
        # Scale and predict
        X_new   = scaler.transform([[p_age, p_income, p_score]])
        cluster = km.predict(X_new)[0]
        seg     = label_map.get(cluster, f"Cluster {cluster}")
        meta    = SEGMENT_META.get(seg, {})
        color   = meta.get("color", "#6C63FF")
        emoji   = meta.get("emoji", "📌")
        desc    = meta.get("description", "")
        strat   = meta.get("strategy", "")

        st.markdown(f"""
        <div class="seg-card"
             style="background:{color}20; border-left-color:{color}; margin-top:20px">
          <h3 style="color:{color}; font-size:1.45rem">{emoji} {seg}</h3>
          <p style="color:#dde; margin-bottom:10px; font-style:italic">{desc}</p>
          <p>📌 <b>Recommended Strategy:</b> {strat}</p>
        </div>
        """, unsafe_allow_html=True)

        # 5 nearest neighbours from real data
        df["_dist"] = (
            (df["Age"]                    - p_age   ) ** 2 +
            (df["Annual Income (k$)"]     - p_income) ** 2 +
            (df["Spending Score (1-100)"] - p_score ) ** 2
        ) ** 0.5

        similar_cols = [
            "CustomerID", "Gender", "Age",
            "Annual Income (k$)", "Spending Score (1-100)", "Segment",
        ]
        similar = (
            df[df["Segment"] == seg]
            .nsmallest(5, "_dist")[similar_cols]
            .reset_index(drop=True)
        )
        df.drop(columns=["_dist"], inplace=True)

        st.markdown("**5 most similar real customers in this segment:**")
        st.dataframe(similar, use_container_width=True)
