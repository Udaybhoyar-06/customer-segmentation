"""
src/visualize.py
----------------
All visualisation functions for Mall Customer Segmentation.

12 plots — each mirrors or extends a chart from the source notebook
(Robert Kwiatkowski — K-Means, DBSCAN & AP on Mall Customers):

  1.  plot_age_distribution()       — Age histograms by gender
  2.  plot_income_distribution()    — Income histograms + boxplot by gender
  3.  plot_spending_distribution()  — Spending score histograms + boxplot
  4.  plot_gender_pie()             — Donut pie with total in centre
  5.  plot_age_spending_corr()      — Age vs Spending scatter + regression
  6.  plot_correlation_heatmap()    — Pearson heatmap (3 numeric features)
  7.  plot_elbow()                  — WCSS inertia curve
  8.  plot_silhouette_curve()       — Silhouette score curve
  9.  plot_clusters_2d()            — Income×Spending + Age×Spending scatter
  10. plot_clusters_3d()            — 3-D scatter (Age × Income × Spending)
  11. plot_segment_summary()        — Horizontal bar chart of segment sizes
  12. plot_segment_boxplots()       — Box-plots per segment
"""

import os
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from mpl_toolkits.mplot3d import Axes3D   # registers 3-D projection

# ── Palette & paths ────────────────────────────────────────────────────────
PALETTE = {
    "Premium Loyalists":   "#6C63FF",
    "Impulsive Spenders":  "#FF6584",
    "Conservative Savers": "#43B89C",
    "Budget Shoppers":     "#F9A825",
    "Potential Targets":   "#29ABE2",
}
GENDER_COLORS = {"Male": "#0066ff", "Female": "#cc66ff"}

REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")

def _apply_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family":        "DejaVu Sans",
        "axes.titlesize":     13,
        "axes.titleweight":   "bold",
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "figure.dpi":         110,
    })

_apply_style()


def _save(fig, filename: str):
    """Save figure to reports/ directory."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"💾  Saved → {path}")


# ── 1. Age Distribution by Gender ─────────────────────────────────────────
def plot_age_distribution(df: pd.DataFrame, save: bool = False):
    age_bins = list(range(15, 75, 5))
    males    = df[df["Gender"] == "Male"]["Age"]
    females  = df[df["Gender"] == "Female"]["Age"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, data, label, color in [
        (ax1, males,   "Males",   GENDER_COLORS["Male"]),
        (ax2, females, "Females", GENDER_COLORS["Female"]),
    ]:
        ax.hist(data, bins=age_bins, color=color, edgecolor="k",
                linewidth=1.1, alpha=0.85)
        ax.set_xticks(age_bins)
        ax.set_title(label)
        ax.set_xlabel("Age")
        ax.set_ylabel("Count")
        ax.text(0.97, 0.97,
                f"Total : {len(data)}\nMean  : {data.mean():.1f}\nStd   : {data.std():.1f}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, color="#444",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    ks_p = stats.ks_2samp(males, females)[1]
    fig.suptitle(
        f"Age Distribution by Gender  (K-S test p={ks_p:.2f} → not significant)",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    if save: _save(fig, "age_distribution.png")
    return fig


# ── 2. Annual Income Distribution by Gender ────────────────────────────────
def plot_income_distribution(df: pd.DataFrame, save: bool = False):
    bins    = list(range(10, 150, 10))
    males   = df[df["Gender"] == "Male"]["Annual Income (k$)"]
    females = df[df["Gender"] == "Female"]["Annual Income (k$)"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    for ax, data, label, color in [
        (ax1, males,   "Males",   GENDER_COLORS["Male"]),
        (ax2, females, "Females", GENDER_COLORS["Female"]),
    ]:
        ax.hist(data, bins=bins, color=color, edgecolor="k",
                linewidth=1.0, alpha=0.85)
        ax.set_xticks(bins)
        ax.tick_params(axis="x", rotation=45)
        ax.set_title(label)
        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Count")
        ax.text(0.97, 0.97,
                f"Mean  : {data.mean():.1f}k$\nMedian: {data.median():.1f}k$\nStd   : {data.std():.1f}k$",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    sns.boxplot(x="Gender", y="Annual Income (k$)", data=df, ax=ax3,
                palette={"Male": GENDER_COLORS["Male"], "Female": GENDER_COLORS["Female"]})
    ax3.set_title("Boxplot — Annual Income")

    ks_p = stats.ks_2samp(males, females)[1]
    fig.suptitle(f"Annual Income Distribution by Gender  (K-S p={ks_p:.2f})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save: _save(fig, "income_distribution.png")
    return fig


# ── 3. Spending Score Distribution by Gender ───────────────────────────────
def plot_spending_distribution(df: pd.DataFrame, save: bool = False):
    bins    = list(range(0, 105, 5))
    males   = df[df["Gender"] == "Male"]["Spending Score (1-100)"]
    females = df[df["Gender"] == "Female"]["Spending Score (1-100)"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    for ax, data, label, color in [
        (ax1, males,   "Males",   GENDER_COLORS["Male"]),
        (ax2, females, "Females", GENDER_COLORS["Female"]),
    ]:
        ax.hist(data, bins=bins, color=color, edgecolor="k",
                linewidth=1.0, alpha=0.85)
        ax.set_title(label)
        ax.set_xlabel("Spending Score (1-100)")
        ax.set_ylabel("Count")
        ax.text(0.97, 0.97,
                f"Mean  : {data.mean():.1f}\nMedian: {data.median():.1f}\nStd   : {data.std():.1f}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    sns.boxplot(x="Gender", y="Spending Score (1-100)", data=df, ax=ax3,
                palette={"Male": GENDER_COLORS["Male"], "Female": GENDER_COLORS["Female"]})
    ax3.set_title("Boxplot — Spending Score")

    ks_p = stats.ks_2samp(males, females)[1]
    fig.suptitle(f"Spending Score Distribution by Gender  (K-S p={ks_p:.2f})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save: _save(fig, "spending_distribution.png")
    return fig


# ── 4. Gender Donut Pie ────────────────────────────────────────────────────
def plot_gender_pie(df: pd.DataFrame, save: bool = False):
    counts = df["Gender"].value_counts()

    def _labeler(pct, allvals):
        absolute = int(pct / 100. * np.sum(allvals))
        return f"{pct:.1f}%\n({absolute})"

    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        counts,
        autopct=lambda pct: _labeler(pct, counts),
        radius=1,
        colors=[GENDER_COLORS["Male"], GENDER_COLORS["Female"]],
        startangle=90,
        textprops=dict(color="w"),
        wedgeprops=dict(width=0.65, edgecolor="white", linewidth=2),
    )
    plt.setp(autotexts, size=12, weight="bold")
    ax.legend(wedges, counts.index, loc="center right",
              bbox_to_anchor=(0.7, 0, 0.5, 1))
    ax.text(0, 0, f"TOTAL\n{len(df)}", weight="bold", size=13,
            color="#333", ha="center", va="center")
    ax.set_title("Gender Distribution", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    if save: _save(fig, "gender_pie.png")
    return fig


# ── 5. Age vs Spending Correlation ────────────────────────────────────────
def plot_age_spending_corr(df: pd.DataFrame, save: bool = False):
    corr, pval = stats.pearsonr(df["Age"], df["Spending Score (1-100)"])

    fig, ax = plt.subplots(figsize=(9, 5))
    for gender, color in GENDER_COLORS.items():
        sub = df[df["Gender"] == gender]
        ax.scatter(sub["Age"], sub["Spending Score (1-100)"],
                   color=color, alpha=0.65, s=55, label=gender,
                   edgecolors="white", linewidths=0.5)

    # Overall regression line
    m, b   = np.polyfit(df["Age"], df["Spending Score (1-100)"], 1)
    x_line = np.array([df["Age"].min(), df["Age"].max()])
    ax.plot(x_line, m * x_line + b, color="#555", linewidth=1.8,
            linestyle="--", label="Trend")

    ax.set_title("Age vs Spending Score")
    ax.set_xlabel("Age")
    ax.set_ylabel("Spending Score (1-100)")
    ax.legend()
    ax.text(0.03, 0.97, f"Pearson r = {corr:.2f}  (p = {pval:.4f})",
            transform=ax.transAxes, va="top", fontsize=10, color="#333",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
    plt.tight_layout()
    if save: _save(fig, "age_spending_corr.png")
    return fig


# ── 6. Correlation Heatmap ────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame, save: bool = False):
    cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(6, 5))
    mask = np.zeros_like(corr, dtype=bool)
    np.fill_diagonal(mask, False)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax, linewidths=0.5, square=True,
                vmin=-1, vmax=1, annot_kws={"size": 12})
    ax.set_title("Pearson Correlation Matrix", pad=12)
    plt.tight_layout()
    if save: _save(fig, "correlation_heatmap.png")
    return fig


# ── 7. Elbow Method ───────────────────────────────────────────────────────
def plot_elbow(inertia_map: dict, optimal_k: int = 5, save: bool = False):
    ks  = list(inertia_map.keys())
    ins = list(inertia_map.values())

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(ks, ins, "o-", color="#6C63FF", linewidth=2.5, markersize=9,
            markerfacecolor="white", markeredgewidth=2.5)
    ax.fill_between(ks, ins, alpha=0.08, color="#6C63FF")
    ax.axvline(optimal_k, color="#FF6584", linestyle="--",
               linewidth=2, label=f"Optimal k = {optimal_k}")
    for k, v in zip(ks, ins):
        ax.annotate(f"{v:,.0f}", (k, v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="#555")
    ax.set_title("Elbow Method — Within-Cluster Sum of Squares (WCSS)")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia (WCSS)")
    ax.set_xticks(ks)
    ax.legend()
    plt.tight_layout()
    if save: _save(fig, "elbow_method.png")
    return fig


# ── 8. Silhouette Score Curve ─────────────────────────────────────────────
def plot_silhouette_curve(sil_map: dict, optimal_k: int = 5, save: bool = False):
    ks  = list(sil_map.keys())
    scs = list(sil_map.values())

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(ks, scs, "s-", color="#43B89C", linewidth=2.5, markersize=9,
            markerfacecolor="white", markeredgewidth=2.5)
    ax.fill_between(ks, scs, alpha=0.10, color="#43B89C")
    ax.axvline(optimal_k, color="#FF6584", linestyle="--",
               linewidth=2, label=f"Selected k = {optimal_k}")
    for k, v in zip(ks, scs):
        ax.annotate(f"{v:.3f}", (k, v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="#555")
    ax.set_title("Silhouette Score vs Number of Clusters")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(ks)
    ax.legend()
    plt.tight_layout()
    if save: _save(fig, "silhouette_curve.png")
    return fig


# ── 9. 2-D Cluster Scatter ────────────────────────────────────────────────
def plot_clusters_2d(df: pd.DataFrame, save: bool = False):
    """
    Two panels:
      Left  — Annual Income vs Spending Score
      Right — Age vs Spending Score
    Matches notebook Cell 49 layout.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    for seg in df["Segment"].unique():
        sub   = df[df["Segment"] == seg]
        emoji = sub["Emoji"].iloc[0]
        color = PALETTE.get(seg, "#888")
        kw    = dict(c=color, s=70, alpha=0.82,
                     edgecolors="white", linewidths=0.6)
        ax1.scatter(sub["Annual Income (k$)"],
                    sub["Spending Score (1-100)"],
                    label=f"{emoji}  {seg}", **kw)
        ax2.scatter(sub["Age"],
                    sub["Spending Score (1-100)"],
                    label=f"{emoji}  {seg}", **kw)

    # Centroids (square markers like notebook)
    cents = df.groupby("Segment")[
        ["Annual Income (k$)", "Spending Score (1-100)", "Age"]
    ].mean()
    ax1.scatter(cents["Annual Income (k$)"], cents["Spending Score (1-100)"],
                marker="s", s=200, c="black", zorder=6, label="Centroid")
    ax2.scatter(cents["Age"],               cents["Spending Score (1-100)"],
                marker="s", s=200, c="black", zorder=6, label="Centroid")

    ax1.set_title("Annual Income vs Spending Score")
    ax1.set_xlabel("Annual Income (k$)")
    ax1.set_ylabel("Spending Score (1-100)")
    ax1.legend(fontsize=8, loc="upper left")

    ax2.set_title("Age vs Spending Score")
    ax2.set_xlabel("Age")
    ax2.set_ylabel("Spending Score (1-100)")
    ax2.legend(fontsize=8, loc="upper right")

    fig.suptitle("K-Means Customer Segments (k=5) — Real Mall Customers Data",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save: _save(fig, "clusters_2d.png")
    return fig


# ── 10. 3-D Cluster Scatter ───────────────────────────────────────────────
def plot_clusters_3d(df: pd.DataFrame, save: bool = False):
    """3-D scatter: Age × Income × Spending. Matches notebook Cell 54."""
    fig = plt.figure(figsize=(9, 7))
    ax  = fig.add_subplot(111, projection="3d")

    for seg, color in PALETTE.items():
        sub = df[df["Segment"] == seg]
        if sub.empty:
            continue
        ax.scatter(
            sub["Age"],
            sub["Annual Income (k$)"],
            sub["Spending Score (1-100)"],
            c=color, s=45, edgecolor="k", linewidths=0.3,
            label=f"{PALETTE.get(seg,'')} {seg}", alpha=0.85,
        )

    ax.set_xlabel("Age")
    ax.set_ylabel("Annual Income (k$)")
    ax.set_zlabel("Spending Score")
    ax.set_title("3-D View of K-Means Clusters (k=5)")
    ax.legend(fontsize=7, loc="upper left")
    ax.view_init(elev=20, azim=210)
    plt.tight_layout()
    if save: _save(fig, "clusters_3d.png")
    return fig


# ── 11. Segment Size Bar Chart ────────────────────────────────────────────
def plot_segment_summary(df: pd.DataFrame, save: bool = False):
    counts = df["Segment"].value_counts().sort_values()
    colors = [PALETTE.get(s, "#888") for s in counts.index]

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.barh(counts.index, counts.values, color=colors,
                   edgecolor="white", linewidth=1.2, height=0.55)
    ax.bar_label(bars, padding=5, fontsize=10, fontweight="bold")
    ax.set_title("Customer Count per Segment")
    ax.set_xlabel("Number of Customers")
    ax.set_xlim(0, counts.max() * 1.20)
    plt.tight_layout()
    if save: _save(fig, "segment_summary.png")
    return fig


# ── 12. Segment Box-Plots ─────────────────────────────────────────────────
def plot_segment_boxplots(df: pd.DataFrame, save: bool = False):
    seg_order = [s for s in PALETTE if s in df["Segment"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, col, title in zip(
        axes,
        ["Annual Income (k$)", "Spending Score (1-100)"],
        ["Annual Income (k$) by Segment", "Spending Score by Segment"],
    ):
        sns.boxplot(data=df, x="Segment", y=col, order=seg_order,
                    palette=PALETTE, ax=ax, linewidth=1.3,
                    flierprops={"alpha": 0.45, "markersize": 5})
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=22)

    fig.suptitle("Income & Spending Distribution per Segment — Real Data",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save: _save(fig, "segment_boxplots.png")
    return fig


# ── Batch Save ────────────────────────────────────────────────────────────
def save_all(df: pd.DataFrame, inertia_map: dict, sil_map: dict):
    """Render and persist all 12 plots to reports/."""
    print("📈  Generating all 12 visualisations …")
    plot_age_distribution(df,       save=True)
    plot_income_distribution(df,    save=True)
    plot_spending_distribution(df,  save=True)
    plot_gender_pie(df,             save=True)
    plot_age_spending_corr(df,      save=True)
    plot_correlation_heatmap(df,    save=True)
    plot_elbow(inertia_map,         save=True)
    plot_silhouette_curve(sil_map,  save=True)
    plot_clusters_2d(df,            save=True)
    plot_clusters_3d(df,            save=True)
    plot_segment_summary(df,        save=True)
    plot_segment_boxplots(df,       save=True)
    print("✅  All 12 plots saved to reports/")
