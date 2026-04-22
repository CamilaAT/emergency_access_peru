"""
visualization.py
Static charts and maps using matplotlib, seaborn, and GeoPandas.

Chart selection rationale (documented per chart for README):
  1. Choropleth map (EAI by district)     → Shows spatial inequality pattern directly
  2. Distribution histogram (EAI)         → Reveals skewness in access distribution
  3. Scatter plot (facility vs activity)  → Tests if more facilities = more activity
  4. Bar chart (top/bottom 15 districts)  → Directly answers Q3 (most/least served)
  5. Box plot by department               → Shows regional inequality (Q1/Q3)
  6. Sensitivity scatter (baseline vs alt)→ Answers Q4 (how results change)
  7. Distance distribution by class       → Links access score to raw CCPP distances
"""

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script use

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path

FIGURES_DIR = Path("output/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Style
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
PALETTE = {"Well Served": "#2ecc71", "Moderately Served": "#f39c12", "Underserved": "#e74c3c"}


# ─────────────────────────────────────────────
# 1. CHOROPLETH — EAI Baseline
# ─────────────────────────────────────────────

def plot_choropleth(district_table: pd.DataFrame, distritos_gdf: gpd.GeoDataFrame,
                   column: str = "eai_baseline", title: str = "Emergency Access Index (Baseline)",
                   filename: str = "map_eai_baseline.png"):
    """
    Static choropleth map of EAI scores by district.
    WHY: The most direct way to show spatial inequality across Peru.
    BETTER THAN: A dot map (doesn't show district-level aggregates clearly).
    """
    gdf = distritos_gdf[["ubigeo", "geometry"]].rename(columns={"ubigeo": "ubigeo_distrito"})
    gdf = gdf.merge(district_table[["ubigeo_distrito", column]], on="ubigeo_distrito", how="left")

    fig, ax = plt.subplots(1, 1, figsize=(12, 14))
    # When any values are missing, geopandas builds a patch legend for the
    # "No data" entry and forwards legend_kwds to ax.legend(), which rejects
    # colorbar-only kwargs like 'label'/'shrink'. So we disable the built-in
    # legend and attach our own colorbar afterwards.
    plot = gdf.plot(
        column=column,
        ax=ax,
        cmap="RdYlGn",
        legend=False,
        missing_kwds={"color": "lightgrey"},
    )
    vmin, vmax = gdf[column].min(), gdf[column].max()
    sm = plt.cm.ScalarMappable(cmap="RdYlGn",
                               norm=plt.Normalize(vmin=vmin, vmax=vmax))
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6)
    cbar.set_label("EAI Score (0=worst, 1=best)")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_choropleth] Saved: {filename}")


# ─────────────────────────────────────────────
# 2. DISTRIBUTION — EAI Histogram
# ─────────────────────────────────────────────

def plot_eai_distribution(district_table: pd.DataFrame,
                          filename: str = "hist_eai_distribution.png"):
    """
    Histogram + KDE of EAI baseline and alternative scores.
    WHY: Shows whether access inequality is concentrated or uniformly distributed.
    BETTER THAN: A simple bar chart of mean values (hides the spread).
    """
    df = district_table[["eai_baseline", "eai_alternative"]].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, col, label, color in zip(
        axes,
        ["eai_baseline", "eai_alternative"],
        ["Baseline EAI", "Alternative EAI"],
        ["#3498db", "#9b59b6"]
    ):
        sns.histplot(df[col], bins=40, kde=True, ax=ax, color=color, alpha=0.7)
        ax.axvline(df[col].quantile(0.20), color="#e74c3c", linestyle="--", label="20th pct (underserved threshold)")
        ax.axvline(df[col].quantile(0.80), color="#2ecc71", linestyle="--", label="80th pct (well-served threshold)")
        ax.set_title(f"Distribution: {label}", fontweight="bold")
        ax.set_xlabel("EAI Score")
        ax.set_ylabel("Number of Districts")
        ax.legend(fontsize=8)

    plt.suptitle("Emergency Access Index — Score Distributions", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_eai_distribution] Saved: {filename}")


# ─────────────────────────────────────────────
# 3. SCATTER — Facility Count vs Emergency Activity
# ─────────────────────────────────────────────

def plot_facility_vs_activity(district_table: pd.DataFrame,
                               filename: str = "scatter_facility_activity.png"):
    """
    Scatter plot: number of IPRESS vs total annual emergencies per district.
    WHY: Tests whether facility presence correlates with actual emergency use.
    BETTER THAN: Two separate bar charts (misses the relationship between variables).
    """
    cols = ["ubigeo_distrito", "n_ipress", "mean_annual_emergencias",
            "class_baseline", "departamento"]
    df = district_table[cols].dropna()
    # Multi-polygon districts repeat the same (n_ipress, activity) pair across
    # rows; keep one point per district so the scatter reflects distinct units.
    df = df.drop_duplicates(subset="ubigeo_distrito")
    df = df[(df["n_ipress"] > 0) & (df["mean_annual_emergencias"] > 0)]

    fig, ax = plt.subplots(figsize=(10, 7))
    for cls, group in df.groupby("class_baseline", observed=True):
        if group.empty:
            continue
        ax.scatter(group["n_ipress"], group["mean_annual_emergencias"],
                   label=cls, color=PALETTE.get(str(cls), "grey"),
                   alpha=0.6, s=40, edgecolors="white", linewidths=0.4)

    # Log scale both axes due to high skew
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of IPRESS (log scale)")
    ax.set_ylabel("Mean Annual Emergency Consultations (log scale)")
    ax.set_title("Facility Availability vs Emergency Activity by District",
                 fontweight="bold")
    ax.legend(title="Access Class (Baseline)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_facility_vs_activity] Saved: {filename}")


# ─────────────────────────────────────────────
# 4. BAR CHART — Top / Bottom 15 Districts
# ─────────────────────────────────────────────

def plot_top_bottom_districts(district_table: pd.DataFrame,
                               n: int = 15,
                               filename: str = "bar_top_bottom_districts.png"):
    """
    Horizontal bar chart: top N and bottom N districts by EAI baseline.
    WHY: Directly answers Q3 — which districts are most/least served.
    BETTER THAN: A full ranked table (too many districts; visual comparison is clearer).
    """
    df = district_table[["distrito", "departamento", "eai_baseline"]].dropna()
    df["label"] = df["distrito"] + " (" + df["departamento"] + ")"

    top = df.nlargest(n, "eai_baseline").sort_values("eai_baseline")
    bottom = df.nsmallest(n, "eai_baseline").sort_values("eai_baseline", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    for ax, data, title, color, xlim_top in [
        (axes[0], bottom, f"Bottom {n} — Most Underserved", "#e74c3c",
         max(float(bottom["eai_baseline"].max()) * 1.25, 0.01)),
        (axes[1], top,   f"Top {n} — Best Served",          "#2ecc71", 1.0),
    ]:
        bars = ax.barh(data["label"], data["eai_baseline"], color=color, alpha=0.85)
        ax.set_xlabel("EAI Baseline Score")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, xlim_top)
        # Bottom-15 scores are so close to zero that the bars are invisible on
        # a shared [0,1] axis; annotate the raw value at the end of each bar.
        for bar, val in zip(bars, data["eai_baseline"]):
            ax.text(bar.get_width() + xlim_top * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}" if val < 0.01 else f"{val:.2f}",
                    va="center", fontsize=8, color="#333")

    plt.suptitle("Emergency Access Index — Top and Bottom Districts", fontsize=13,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_top_bottom_districts] Saved: {filename}")


# ─────────────────────────────────────────────
# 5. BOX PLOT — EAI by Department
# ─────────────────────────────────────────────

def plot_eai_by_department(district_table: pd.DataFrame,
                            filename: str = "box_eai_by_department.png"):
    """
    Box plot: EAI baseline distribution per department, sorted by median.
    WHY: Shows regional patterns and within-department inequality (Q1).
    BETTER THAN: A bar chart of department means (hides within-dept variance).
    """
    df = district_table[["departamento", "eai_baseline"]].dropna()
    order = (df.groupby("departamento")["eai_baseline"]
               .median()
               .sort_values()
               .index.tolist())

    fig, ax = plt.subplots(figsize=(14, 8))
    sns.boxplot(data=df, x="eai_baseline", y="departamento", order=order,
                palette="RdYlGn", ax=ax, linewidth=0.8)
    ax.set_xlabel("EAI Baseline Score")
    ax.set_ylabel("")
    ax.set_title("Emergency Access Index by Department\n(sorted by median)",
                 fontweight="bold")
    ax.axvline(df["eai_baseline"].quantile(0.20), color="#e74c3c",
               linestyle="--", linewidth=0.8, label="National 20th pct")
    ax.axvline(df["eai_baseline"].quantile(0.80), color="#2ecc71",
               linestyle="--", linewidth=0.8, label="National 80th pct")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_eai_by_department] Saved: {filename}")


# ─────────────────────────────────────────────
# 6. SENSITIVITY — Baseline vs Alternative
# ─────────────────────────────────────────────

def plot_sensitivity(sensitivity_df: pd.DataFrame,
                     filename: str = "scatter_sensitivity.png"):
    """
    Scatter plot: baseline EAI vs alternative EAI per district.
    Color = whether classification changed between the two.
    WHY: Directly answers Q4 — methodological sensitivity analysis.
    BETTER THAN: Two separate maps (harder to see which districts moved).
    """
    df = sensitivity_df.copy()
    colors = df["class_changed"].map({True: "#e74c3c", False: "#95a5a6"})

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(df["eai_baseline"], df["eai_alternative"],
               c=colors, alpha=0.5, s=25, edgecolors="none")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect agreement")
    ax.set_xlabel("EAI Baseline")
    ax.set_ylabel("EAI Alternative")
    ax.set_title("Sensitivity Analysis: Baseline vs Alternative EAI", fontweight="bold")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(color="#e74c3c", label="Classification changed"),
        Patch(color="#95a5a6", label="Same classification"),
    ]
    ax.legend(handles=legend_handles)
    pct = df["class_changed"].mean() * 100
    ax.text(0.02, 0.96, f"{pct:.1f}% of districts changed class",
            transform=ax.transAxes, fontsize=9, color="#e74c3c", va="top")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_sensitivity] Saved: {filename}")


# ─────────────────────────────────────────────
# 7. DISTANCE DISTRIBUTION by ACCESS CLASS
# ─────────────────────────────────────────────

def plot_distance_by_class(district_table: pd.DataFrame,
                            filename: str = "violin_distance_by_class.png"):
    """
    Violin plot: mean CCPP distance to nearest IPRESS by access classification.
    WHY: Links the abstract EAI score back to a concrete, interpretable metric.
    BETTER THAN: A histogram (doesn't allow class comparison in one view).
    """
    df = district_table[["class_baseline", "mean_dist_km"]].dropna()
    order = ["Underserved", "Moderately Served", "Well Served"]
    df["class_baseline"] = pd.Categorical(df["class_baseline"], categories=order, ordered=True)
    df = df.sort_values("class_baseline")

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.violinplot(data=df, x="class_baseline", y="mean_dist_km",
                   palette=PALETTE, ax=ax, inner="quartile", cut=0)
    ax.set_xlabel("Access Classification (Baseline EAI)")
    ax.set_ylabel("Mean Distance: CCPP → Nearest IPRESS (km)")
    ax.set_title("Distance to Nearest Facility by Access Class", fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_distance_by_class] Saved: {filename}")


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_visualization_pipeline(metrics_data: dict, geo_data: dict):
    """Run all static visualizations."""
    print("=" * 60)
    print("VISUALIZATION PIPELINE")
    print("=" * 60)

    dt = metrics_data["district_table"]
    sens = metrics_data["sensitivity"]
    distritos = geo_data["distritos"]

    plot_choropleth(dt, distritos, column="eai_baseline",
                    title="Emergency Access Index — Baseline", filename="map_eai_baseline.png")
    plot_choropleth(dt, distritos, column="eai_alternative",
                    title="Emergency Access Index — Alternative", filename="map_eai_alternative.png")
    plot_eai_distribution(dt)
    plot_facility_vs_activity(dt)
    plot_top_bottom_districts(dt)
    plot_eai_by_department(dt)
    plot_sensitivity(sens)
    plot_distance_by_class(dt)

    print("\n[run_visualization_pipeline] All figures saved to output/figures/")


if __name__ == "__main__":
    from src.data_loader import load_all
    from src.cleaning import run_cleaning_pipeline
    from src.geospatial import run_geospatial_pipeline
    from src.metrics import run_metrics_pipeline
    raw = load_all()
    cleaned = run_cleaning_pipeline(raw)
    geo = run_geospatial_pipeline(cleaned)
    metrics = run_metrics_pipeline(geo)
    run_visualization_pipeline(metrics, geo)