"""
metrics.py
Constructs the district-level Emergency Access Index (EAI).

Methodology:
We build two specifications:

BASELINE (EAI_baseline):
  Combines three normalized components using equal weights (1/3 each):
  1. Facility Density Score  — n_ipress per 10,000 population (or per district if pop unavailable)
  2. Emergency Activity Score — log-normalized total emergencies per IPRESS
  3. Spatial Access Score    — inverse of mean distance from CCPPs to nearest IPRESS

ALTERNATIVE (EAI_alternative):
  Uses the same three components but:
  - Doubles the weight on the Spatial Access component (most policy-relevant)
  - Uses median distance instead of mean (more robust to outliers)
  - Uses % of CCPPs > 30km as a penalty term

Scores are min-max normalized to [0, 1] per component before aggregating,
so the final EAI is also in [0, 1] (higher = better served).

Classification:
  - Top 20%    → "Well Served"
  - Middle 60% → "Moderately Served"
  - Bottom 20% → "Underserved"
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
OUTPUT_TABLES_DIR = Path("output/tables")
OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# NORMALIZATION UTILITIES
# ─────────────────────────────────────────────

def minmax(series: pd.Series) -> pd.Series:
    """Min-max normalize a series to [0, 1]. Returns 0 for constant series."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(0.0, index=series.index)
    return (series - mn) / (mx - mn)


def log_normalize(series: pd.Series) -> pd.Series:
    """Apply log1p then min-max normalize. Handles zeros and reduces right skew."""
    return minmax(np.log1p(series))


# ─────────────────────────────────────────────
# COMPONENT CONSTRUCTION
# ─────────────────────────────────────────────

def build_facility_score(ipress_counts: pd.DataFrame) -> pd.Series:
    """
    Component 1: Facility availability score.
    Uses log-normalized count of IPRESS per district.
    Rationale: log transform reduces the dominance of large urban districts.
    """
    score = log_normalize(ipress_counts.set_index("ubigeo_distrito")["n_ipress"])
    return score


def build_activity_score(emerg_activity: pd.DataFrame) -> pd.Series:
    """
    Component 2: Emergency care activity score.
    Uses log-normalized mean annual emergency consultations per district.
    """
    score = log_normalize(
        emerg_activity.set_index("ubigeo_distrito")["mean_annual_emergencias"]
    )
    return score


def build_access_score_baseline(ccpp_access: pd.DataFrame) -> pd.Series:
    """
    Component 3 (baseline): Spatial access score.
    Uses inverse of mean distance from CCPPs to nearest IPRESS.
    Higher score = shorter distances = better access.
    """
    inv_dist = 1.0 / (ccpp_access.set_index("ubigeo_distrito")["mean_dist_km"] + 0.001)
    return minmax(inv_dist)


def build_access_score_alternative(ccpp_access: pd.DataFrame) -> pd.Series:
    """
    Component 3 (alternative): Uses median distance and penalizes high % of
    remote CCPPs (>30 km). This puts more emphasis on the worst-off communities
    within a district rather than the average.
    """
    idx = ccpp_access.set_index("ubigeo_distrito")
    inv_median = 1.0 / (idx["median_dist_km"] + 0.001)
    penalty = idx["pct_ccpp_gt30km"] / 100.0   # 0 to 1
    combined = inv_median * (1 - penalty)
    return minmax(combined)


# ─────────────────────────────────────────────
# INDEX ASSEMBLY
# ─────────────────────────────────────────────

def build_eai(ipress_counts: pd.DataFrame,
              emerg_activity: pd.DataFrame,
              ccpp_access: pd.DataFrame) -> pd.DataFrame:
    """
    Build the Emergency Access Index for all districts.
    Returns a DataFrame with both baseline and alternative EAI,
    plus all component scores and a classification label.
    """
    # ── Get full district list from ipress_counts ──
    all_districts = set(ipress_counts["ubigeo_distrito"]) | \
                    set(emerg_activity["ubigeo_distrito"]) | \
                    set(ccpp_access["ubigeo_distrito"])
    all_districts.discard("unknown")
    idx = pd.Index(sorted(all_districts), name="ubigeo_distrito")

    # ── Component scores ──
    fac = build_facility_score(ipress_counts).reindex(idx, fill_value=0.0)
    act = build_activity_score(emerg_activity).reindex(idx, fill_value=0.0)
    acc_base = build_access_score_baseline(ccpp_access).reindex(idx, fill_value=0.0)
    acc_alt  = build_access_score_alternative(ccpp_access).reindex(idx, fill_value=0.0)

    # ── BASELINE: equal weights (1/3 each) ──
    eai_baseline = (fac + act + acc_base) / 3.0

    # ── ALTERNATIVE: spatial access weighted double ──
    # Weights: facility=0.25, activity=0.25, spatial_access=0.50
    eai_alternative = 0.25 * fac + 0.25 * act + 0.50 * acc_alt

    # ── Assemble result DataFrame ──
    result = pd.DataFrame({
        "ubigeo_distrito":       idx,
        "score_facility":        fac.values,
        "score_activity":        act.values,
        "score_access_baseline": acc_base.values,
        "score_access_alt":      acc_alt.values,
        "eai_baseline":          eai_baseline.values,
        "eai_alternative":       eai_alternative.values,
    })

    # ── Re-normalize final indices to [0, 1] ──
    result["eai_baseline"]    = minmax(result["eai_baseline"])
    result["eai_alternative"] = minmax(result["eai_alternative"])

    # ── Classification (quintile-based) ──
    for col, label_col in [("eai_baseline", "class_baseline"),
                            ("eai_alternative", "class_alternative")]:
        q20 = result[col].quantile(0.20)
        q80 = result[col].quantile(0.80)
        result[label_col] = pd.cut(
            result[col],
            bins=[-np.inf, q20, q80, np.inf],
            labels=["Underserved", "Moderately Served", "Well Served"]
        )

    # ── Rank ──
    result["rank_baseline"]    = result["eai_baseline"].rank(ascending=False).astype(int)
    result["rank_alternative"] = result["eai_alternative"].rank(ascending=False).astype(int)

    print(f"[build_eai] EAI computed for {len(result):,} districts.")
    print(f"  Baseline   — mean: {result['eai_baseline'].mean():.3f}, "
          f"std: {result['eai_baseline'].std():.3f}")
    print(f"  Alternative — mean: {result['eai_alternative'].mean():.3f}, "
          f"std: {result['eai_alternative'].std():.3f}")
    return result


# ─────────────────────────────────────────────
# SENSITIVITY ANALYSIS
# ─────────────────────────────────────────────

def sensitivity_comparison(eai_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare baseline vs alternative EAI rankings.
    Returns a DataFrame with:
        - rank change per district
        - classification change flag
        - top movers (districts that change class)
    """
    df = eai_df[["ubigeo_distrito", "eai_baseline", "eai_alternative",
                 "rank_baseline", "rank_alternative",
                 "class_baseline", "class_alternative"]].copy()

    df["rank_change"] = df["rank_baseline"] - df["rank_alternative"]
    df["class_changed"] = df["class_baseline"] != df["class_alternative"]
    df["abs_rank_change"] = df["rank_change"].abs()

    n_changed = df["class_changed"].sum()
    print(f"[sensitivity] {n_changed} districts changed classification "
          f"({n_changed/len(df)*100:.1f}% of total).")
    print(f"  Mean absolute rank change: {df['abs_rank_change'].mean():.1f}")
    return df.sort_values("abs_rank_change", ascending=False)


# ─────────────────────────────────────────────
# FULL DISTRICT TABLE
# ─────────────────────────────────────────────

def build_district_table(eai_df: pd.DataFrame,
                         distritos_gdf,
                         ipress_counts: pd.DataFrame,
                         ccpp_access: pd.DataFrame,
                         emerg_activity: pd.DataFrame) -> pd.DataFrame:
    """
    Merge EAI scores with district metadata and raw indicators
    to produce the final district-level table.
    """
    meta = distritos_gdf[["ubigeo", "departamento", "provincia", "distrito"]].copy()
    meta = meta.rename(columns={"ubigeo": "ubigeo_distrito"})

    table = (meta
             .merge(eai_df, on="ubigeo_distrito", how="left")
             .merge(ipress_counts[["ubigeo_distrito", "n_ipress"]], on="ubigeo_distrito", how="left")
             .merge(ccpp_access[["ubigeo_distrito", "n_ccpp", "mean_dist_km", "median_dist_km",
                                 "pct_ccpp_gt10km", "pct_ccpp_gt30km"]], on="ubigeo_distrito", how="left")
             .merge(emerg_activity[["ubigeo_distrito", "total_emergencias", "mean_annual_emergencias",
                                    "n_ipress_with_activity"]], on="ubigeo_distrito", how="left"))

    table = table.fillna({
        "n_ipress": 0,
        "n_ccpp": 0,
        "total_emergencias": 0,
        "n_ipress_with_activity": 0,
        "eai_baseline": np.nan,
        "eai_alternative": np.nan,
    })

    # Guard against object-dtype leaking into downstream nlargest/plots.
    for c in ("eai_baseline", "eai_alternative", "n_ipress", "n_ccpp",
              "mean_dist_km", "median_dist_km", "pct_ccpp_gt10km",
              "pct_ccpp_gt30km", "total_emergencias",
              "mean_annual_emergencias", "n_ipress_with_activity"):
        if c in table.columns:
            table[c] = pd.to_numeric(table[c], errors="coerce")

    return table


def run_metrics_pipeline(geo_data: dict) -> dict:
    """
    Full metrics pipeline.
    Input: output dict from geospatial.run_geospatial_pipeline
    """
    print("=" * 60)
    print("METRICS PIPELINE")
    print("=" * 60)

    eai = build_eai(
        geo_data["ipress_counts"],
        geo_data["emerg_activity"],
        geo_data["ccpp_access"]
    )

    sensitivity = sensitivity_comparison(eai)

    district_table = build_district_table(
        eai,
        geo_data["distritos"],
        geo_data["ipress_counts"],
        geo_data["ccpp_access"],
        geo_data["emerg_activity"]
    )

    # Save outputs
    eai.to_csv(PROCESSED_DIR / "eai_scores.csv", index=False)
    sensitivity.to_csv(OUTPUT_TABLES_DIR / "sensitivity_comparison.csv", index=False)
    district_table.to_csv(OUTPUT_TABLES_DIR / "district_final_table.csv", index=False)

    print("\n[run_metrics_pipeline] Metrics saved.")
    return {
        "eai": eai,
        "sensitivity": sensitivity,
        "district_table": district_table,
    }


if __name__ == "__main__":
    from src.data_loader import load_all
    from src.cleaning import run_cleaning_pipeline
    from src.geospatial import run_geospatial_pipeline
    raw = load_all()
    cleaned = run_cleaning_pipeline(raw)
    geo = run_geospatial_pipeline(cleaned)
    metrics = run_metrics_pipeline(geo)