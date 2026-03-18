# 🎯 Mall Customer Segmentation using K-Means

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.10+-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)

**Production-ready customer segmentation using the real Kaggle Mall Customers dataset.  
K-Means clustering · Elbow + Silhouette validation · Interactive Streamlit dashboard  
· Consulting-style business strategies for each segment.**

</div>

---

## 📌 Problem Statement

Retail malls collect rich customer data but rarely use it for targeted marketing.
Treating all 200 customers identically wastes budget and reduces conversion rates.

> *"Which distinct customer groups exist, and how should we market to each one?"*

This project answers that question with machine learning and translates the results into
actionable business strategies.

---

## 🗂️ Project Structure

```
customer-segmentation/
│
├── data/
│   └── Mall_Customers.csv           # Real Kaggle dataset — 200 customers
│
├── notebooks/
│   └── eda.ipynb                    # Full EDA + clustering walkthrough
│
├── src/
│   ├── __init__.py
│   ├── model.py                     # K-Means pipeline (load→scale→train→label)
│   └── visualize.py                 # 12 modular plot functions
│
├── app/
│   └── app.py                       # Streamlit dashboard — 5 tabs
│
├── reports/                         # Auto-generated on first run
│   ├── kmeans_model.pkl             # Trained model
│   ├── scaler.pkl                   # Fitted StandardScaler
│   ├── clusters_2d.png
│   ├── elbow_method.png
│   ├── silhouette_curve.png
│   └── ... (12 plots total)
│
├── main.py                          # One-command pipeline runner
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

**Mall Customers Segmentation** — Real Kaggle Dataset  
Source: [kaggle.com/vjchoudhary7/customer-segmentation-tutorial-in-python](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

| Column | Type | Stats |
|---|---|---|
| CustomerID | int | 1–200 |
| Gender | str | Female: 112 (56%) · Male: 88 (44%) |
| Age | int | Mean: 38.85 · Std: 13.97 · Range: 18–70 |
| Annual Income (k$) | int | Mean: 60.56 · Std: 26.26 · Range: 15–137 |
| Spending Score (1-100) | int | Mean: 50.20 · Std: 25.82 · Range: 1–99 |

**Zero missing values. No cleaning required.**

---

## 🛠️ Tech Stack

| Layer | Library | Purpose |
|---|---|---|
| Data wrangling | `pandas`, `numpy` | Load, clean, transform |
| Statistics | `scipy` | Pearson & K-S tests |
| Machine learning | `scikit-learn` | KMeans, StandardScaler, silhouette_score |
| Visualisation | `matplotlib`, `seaborn` | 12 chart functions |
| Dashboard | `streamlit` | Interactive web app |
| Notebooks | `jupyter` | EDA walkthrough |

---

## 🚀 How to Run

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/customer-segmentation.git
cd customer-segmentation

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train model & generate all 12 plots

```bash
python main.py
```

Output:
```
✅  Model  saved → reports/kmeans_model.pkl
✅  Scaler saved → reports/scaler.pkl
💾  Saved  → reports/clusters_2d.png
... (12 plots)
```

### 3. Launch Streamlit dashboard

```bash
streamlit run app/app.py
```

Open **http://localhost:8501**

### 4. Run EDA notebook

```bash
jupyter notebook notebooks/eda.ipynb
```

---

## 🔬 Methodology

| Step | Detail |
|---|---|
| **Features** | Age · Annual Income (k$) · Spending Score — Gender excluded* |
| **Scaling** | `StandardScaler` — normalises all 3 features before clustering |
| **k selection** | Elbow (WCSS) + Silhouette Score — both confirm **k=5** |
| **Algorithm** | `KMeans` · `k-means++` init · 20 restarts · 500 max iterations |
| **Labelling** | Centroid-rank heuristic → meaningful business segment names |

*Gender excluded: K-S tests confirm no statistically significant difference between  
male and female distributions for Age (p=0.49), Income (p=0.78), Spending (p=0.29).  
This matches the IBM guidance cited in the source notebook.

---

## 📋 The Five Customer Segments

| Segment | Income | Spending | Size | Description |
|---|---|---|---|---|
| 💎 **Premium Loyalists** | High | High | ~23 | Highest CLTV — VIP tier |
| 🔥 **Impulsive Spenders** | Low | High | ~23 | Emotionally driven buyers |
| 🏦 **Conservative Savers** | High | Low | ~40 | Wealthy but trust-first |
| 🛒 **Budget Shoppers** | Low | Low | ~40 | Price-sensitive, high churn risk |
| 🎯 **Potential Targets** | Mid | Mid | ~74 | Largest group — highest growth upside |

---

## 💡 Business Strategies

### 💎 Premium Loyalists — *Retain & Upsell*
VIP loyalty programmes, exclusive early access, personalised luxury recommendations.
Maximise CLTV through concierge-style service and invite-only in-mall events.

### 🔥 Impulsive Spenders — *Trigger & Convert*
Flash sales, limited-time offers, gamified loyalty points.
Leverage FOMO and social proof. Offer instalment plans for higher-ticket items.

### 🏦 Conservative Savers — *Earn Trust First*
Quality guarantees, transparent pricing, detailed product information.
Value bundles and long-term subscription discounts drive conversion.

### 🛒 Budget Shoppers — *Nurture Upward*
Discount campaigns, referral incentives, clearance sales.
Education-led nurture journeys to move them toward the Potential Targets tier.

### 🎯 Potential Targets — *Test & Scale*
A/B test price-value messaging. Personalised onboarding and mid-tier product push.
Cross-sell via recommendation engines and email nurture sequences.

---

## 🖥️ Dashboard Features (5 Tabs)

| Tab | Contents |
|---|---|
| 📊 **Clusters** | 2-D scatter (2 views) · optional 3-D · Elbow curve · Silhouette curve · segment sizes |
| 📈 **EDA** | Age/Income/Spending distributions by gender · correlation heatmap · K-S test results · box-plots |
| 📋 **Data Table** | Filter by segment/gender/age · export CSV |
| 💡 **Insights** | Strategy cards with real stats · comparison table |
| 🔮 **Predict** | Enter any profile → predicted segment + 5 nearest real customers |

---

## 📈 Business Impact

| Metric | Without Segmentation | With Segmentation |
|---|---|---|
| Marketing spend | Undifferentiated | Segment-targeted |
| Campaign conversion | ~2–3% | ~7–12% (estimated) |
| Customer LTV | No visibility | Per-segment CLTV tracking |
| Personalisation | None | Full segment personas |
| Churn management | Reactive | Proactive (Budget tier nurture) |

---

## 🤝 Contributing

```bash
git checkout -b feature/my-feature
git commit -m "feat: my feature"
git push origin feature/my-feature
# Open a Pull Request
```

---

## 📜 License

MIT License — free to use, modify and distribute.

---

<div align="center">
  Made with ❤️ using the real Mall Customers dataset<br>
  Suitable for data analytics & consulting portfolios (Mu Sigma, ZS Associates level)
</div>
