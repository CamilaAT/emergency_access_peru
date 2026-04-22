"""
geospatial.py
Spatial integration: assigns facilities and populated centers to districts,
computes distances, and builds the spatial relationships needed for the analysis.

CRS Strategy:
  - All geometries are stored in EPSG:4326 (WGS84) for compatibility with Folium.
  - For distance calculations we reproject to EPSG:32718 (UTM Zone 18S),
    the standard metric projection for Peru, so distances are in metres.
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path
from shapely.geometry import Point

PROCESSED_DIR = Path("data/processed")

# Metric CRS for Peru (UTM Zone 18S) — used for distance calculations
PERU_METRIC_CRS = "EPSG:32718"
# Geographic CRS for storage and Folium
GEO_CRS = "EPSG:4326"


# ─────────────────────────────────────────────
# BUILD GeoDataFrames FROM TABULAR DATA
# ─────────────────────────────────────────────

def ipress_to_geodataframe(ipress_df: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    Convert the cleaned IPRESS DataFrame to a GeoDataFrame.
    Requires 'latitud' and 'longitud' columns.
    Returns GeoDataFrame in EPSG:4326.
    """
    df = ipress_df.copy()
    geometry = [Point(lon, lat) for lon, lat in zip(df["longitud"], df["latitud"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs=GEO_CRS)
    print(f"[ipress_to_geodataframe] {len(gdf):,} IPRESS facilities as GeoDataFrame.")
    return gdf


# ─────────────────────────────────────────────
# SPATIAL JOINS — ASSIGN TO DISTRICTS
# ─────────────────────────────────────────────

def assign_ipress_to_districts(ipress_gdf: gpd.GeoDataFrame,
                                distritos_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Spatial join: assign each IPRESS facility to its district polygon.
    Uses 'within' predicate; falls back to 'nearest' for facilities that
    fall outside any polygon (border cases).

    Returns the IPRESS GeoDataFrame with an added 'ubigeo_distrito' column
    taken from the district shapefile.
    """
    # Work in metric CRS for robustness
    ipress_m = ipress_gdf.to_crs(PERU_METRIC_CRS)
    distritos_m = distritos_gdf[["ubigeo", "departamento", "provincia",
                                  "distrito", "geometry"]].to_crs(PERU_METRIC_CRS)
    distritos_m = distritos_m.rename(columns={
        "ubigeo": "ubigeo_distrito",
        "departamento": "dep_distrito",
        "provincia": "prov_distrito",
        "distrito": "nombre_distrito"
    })

    # Primary join: within
    joined = gpd.sjoin(ipress_m, distritos_m, how="left", predicate="within")

    # Count unmatched
    unmatched = joined["ubigeo_distrito"].isna().sum()
    if unmatched > 0:
        print(f"  [assign_ipress] {unmatched} facilities not within any district — using nearest.")
        matched_mask = joined["ubigeo_distrito"].notna()
        unmatched_gdf = ipress_m[~ipress_m.index.isin(joined[matched_mask].index)]
        nearest = gpd.sjoin_nearest(unmatched_gdf, distritos_m, how="left")
        joined = pd.concat([joined[matched_mask], nearest], ignore_index=True)

    result = joined.to_crs(GEO_CRS)
    print(f"[assign_ipress_to_districts] {len(result):,} facilities assigned to districts.")
    return result


def assign_ccpp_to_districts(ccpp_gdf: gpd.GeoDataFrame,
                              distritos_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Spatial join: assign each populated center (CCPP) to its district polygon.
    Returns the CCPP GeoDataFrame with district info added.
    """
    ccpp_m = ccpp_gdf.to_crs(PERU_METRIC_CRS)
    distritos_m = distritos_gdf[["ubigeo", "departamento", "provincia",
                                  "distrito", "geometry"]].to_crs(PERU_METRIC_CRS)
    distritos_m = distritos_m.rename(columns={
        "ubigeo": "ubigeo_distrito",
        "departamento": "dep_distrito",
        "provincia": "prov_distrito",
        "distrito": "nombre_distrito"
    })

    joined = gpd.sjoin(ccpp_m, distritos_m, how="left", predicate="within")
    unmatched = joined["ubigeo_distrito"].isna().sum()
    if unmatched > 0:
        print(f"  [assign_ccpp] {unmatched} CCPPs not within any district — using nearest.")
        matched_mask = joined["ubigeo_distrito"].notna()
        unmatched_gdf = ccpp_m[~ccpp_m.index.isin(joined[matched_mask].index)]
        nearest = gpd.sjoin_nearest(unmatched_gdf, distritos_m, how="left")
        joined = pd.concat([joined[matched_mask], nearest], ignore_index=True)

    result = joined.to_crs(GEO_CRS)
    print(f"[assign_ccpp_to_districts] {len(result):,} CCPPs assigned to districts.")
    return result


# ─────────────────────────────────────────────
# DISTANCE: CCPP → NEAREST IPRESS
# ─────────────────────────────────────────────

def compute_ccpp_to_nearest_ipress(ccpp_gdf: gpd.GeoDataFrame,
                                    ipress_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    For each populated center, compute the distance (in km) to the nearest
    IPRESS facility using sjoin_nearest in the metric CRS.

    Rationale: straight-line distance is used as a proxy for physical access.
    Road-network distance would be more accurate but requires external routing data
    not available in the public datasets.

    Returns the CCPP GeoDataFrame with added columns:
        nearest_ipress_code : codigo_ipress of the closest facility
        nearest_ipress_name : nombre_ipress of the closest facility
        dist_km             : straight-line distance in kilometres
    """
    ccpp_m = ccpp_gdf[["geometry"]].copy().to_crs(PERU_METRIC_CRS)
    ipress_m = ipress_gdf[["codigo_ipress", "nombre_ipress", "geometry"]].copy().to_crs(PERU_METRIC_CRS)

    joined = gpd.sjoin_nearest(ccpp_m, ipress_m, how="left", distance_col="dist_m")
    # sjoin_nearest can return multiple rows per ccpp when there are distance
    # ties; keep the first match so we realign with ccpp_gdf's index.
    joined = joined[~joined.index.duplicated(keep="first")]
    joined["dist_km"] = joined["dist_m"] / 1000.0

    # Merge back to original ccpp
    result = ccpp_gdf.copy()
    result["nearest_ipress_code"] = joined["codigo_ipress"].values
    result["nearest_ipress_name"] = joined["nombre_ipress"].values
    result["dist_km"] = joined["dist_km"].values

    print(f"[compute_ccpp_to_nearest_ipress] Median distance: {result['dist_km'].median():.2f} km")
    return result


# ─────────────────────────────────────────────
# DISTRICT-LEVEL SPATIAL AGGREGATIONS
# ─────────────────────────────────────────────

def district_ipress_counts(ipress_assigned: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Aggregate IPRESS facilities per district.
    Returns DataFrame with:
        ubigeo_distrito : district code
        n_ipress        : total number of facilities
        n_ipress_cat_i  : count of Category I facilities (primary)
        n_ipress_cat_ii : count of Category II facilities (secondary)
        n_ipress_cat_iii: count of Category III facilities (tertiary/hospital)
    """
    df = ipress_assigned.copy()
    df["ubigeo_distrito"] = df["ubigeo_distrito"].fillna("unknown")

    agg = df.groupby("ubigeo_distrito").size().reset_index(name="n_ipress")

    if "categoria" in df.columns:
        df["cat_group"] = df["categoria"].str.upper().str[0]
        cat_counts = (df.groupby(["ubigeo_distrito", "cat_group"])
                        .size()
                        .unstack(fill_value=0)
                        .reset_index())
        cat_counts.columns = (
            ["ubigeo_distrito"] +
            [f"n_ipress_cat_{c.lower()}" for c in cat_counts.columns[1:]]
        )
        agg = agg.merge(cat_counts, on="ubigeo_distrito", how="left")

    print(f"[district_ipress_counts] {len(agg):,} districts with IPRESS data.")
    return agg


def district_ccpp_access(ccpp_assigned: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Aggregate populated center access metrics per district.
    Returns DataFrame with:
        ubigeo_distrito     : district code
        n_ccpp              : number of populated centers
        mean_dist_km        : mean distance to nearest IPRESS
        median_dist_km      : median distance to nearest IPRESS
        pct_ccpp_gt10km     : % of CCPPs more than 10 km from any IPRESS
        pct_ccpp_gt30km     : % of CCPPs more than 30 km from any IPRESS
    """
    df = ccpp_assigned.copy()
    df["ubigeo_distrito"] = df["ubigeo_distrito"].fillna("unknown")

    agg = df.groupby("ubigeo_distrito").agg(
        n_ccpp=("dist_km", "count"),
        mean_dist_km=("dist_km", "mean"),
        median_dist_km=("dist_km", "median"),
        pct_ccpp_gt10km=("dist_km", lambda x: (x > 10).mean() * 100),
        pct_ccpp_gt30km=("dist_km", lambda x: (x > 30).mean() * 100),
    ).reset_index()

    print(f"[district_ccpp_access] {len(agg):,} districts with CCPP access data.")
    return agg


def district_emergency_activity(emergencias_df: pd.DataFrame,
                                  ipress_assigned: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Aggregate total emergency care activity per district.
    Joins emergency records to IPRESS, then aggregates by district.

    Returns DataFrame with:
        ubigeo_distrito         : district code
        total_emergencias       : total emergency consultations (all years)
        mean_annual_emergencias : mean per year
        n_ipress_with_activity  : number of IPRESS with reported activity
    """
    emerg = emergencias_df.copy()
    ipress_map = ipress_assigned[["codigo_ipress", "ubigeo_distrito"]].drop_duplicates()

    if "codigo_ipress" not in emerg.columns:
        print("  [district_emergency_activity] WARNING: 'codigo_ipress' not in emergencias.")
        return pd.DataFrame(columns=["ubigeo_distrito", "total_emergencias",
                                     "mean_annual_emergencias", "n_ipress_with_activity"])

    emerg = emerg.merge(ipress_map, on="codigo_ipress", how="left")
    emerg["ubigeo_distrito"] = emerg["ubigeo_distrito"].fillna("unknown")

    agg = emerg.groupby("ubigeo_distrito").agg(
        total_emergencias=("total_emergencias", "sum"),
        n_ipress_with_activity=("codigo_ipress", "nunique")
    ).reset_index()

    if "year" in emerg.columns:
        n_years = emerg["year"].nunique()
        agg["mean_annual_emergencias"] = agg["total_emergencias"] / n_years
    else:
        agg["mean_annual_emergencias"] = agg["total_emergencias"]

    print(f"[district_emergency_activity] {len(agg):,} districts with emergency activity data.")
    return agg


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_geospatial_pipeline(cleaned: dict) -> dict:
    """
    Full geospatial pipeline.
    Input: cleaned dict from cleaning.py
    Output: dict with spatial datasets and district-level aggregations.
    """
    print("=" * 60)
    print("GEOSPATIAL PIPELINE")
    print("=" * 60)

    distritos = cleaned["distritos"]
    ccpp = cleaned["centros_poblados"]
    ipress_df = cleaned["ipress"]
    emerg = cleaned["emergencias"]

    # 1. Convert IPRESS to GeoDataFrame
    ipress_gdf = ipress_to_geodataframe(ipress_df)

    # 2. Assign to districts
    ipress_assigned = assign_ipress_to_districts(ipress_gdf, distritos)
    ccpp_assigned = assign_ccpp_to_districts(ccpp, distritos)

    # 3. Compute distances CCPP → nearest IPRESS
    ccpp_with_dist = compute_ccpp_to_nearest_ipress(ccpp_assigned, ipress_assigned)

    # 4. District-level aggregations
    ipress_counts = district_ipress_counts(ipress_assigned)
    ccpp_access = district_ccpp_access(ccpp_with_dist)
    emerg_activity = district_emergency_activity(emerg, ipress_assigned)

    # 5. Save intermediate spatial files
    ipress_assigned.to_file(PROCESSED_DIR / "ipress_assigned.gpkg", driver="GPKG")
    ccpp_with_dist.to_file(PROCESSED_DIR / "ccpp_with_dist.gpkg", driver="GPKG")
    ipress_counts.to_csv(PROCESSED_DIR / "district_ipress_counts.csv", index=False)
    ccpp_access.to_csv(PROCESSED_DIR / "district_ccpp_access.csv", index=False)
    emerg_activity.to_csv(PROCESSED_DIR / "district_emerg_activity.csv", index=False)

    print("\n[run_geospatial_pipeline] All spatial outputs saved.")
    return {
        "distritos": distritos,
        "ipress_gdf": ipress_assigned,
        "ccpp_gdf": ccpp_with_dist,
        "ipress_counts": ipress_counts,
        "ccpp_access": ccpp_access,
        "emerg_activity": emerg_activity,
    }


if __name__ == "__main__":
    from src.data_loader import load_all
    from src.cleaning import run_cleaning_pipeline
    raw = load_all()
    cleaned = run_cleaning_pipeline(raw)
    geo = run_geospatial_pipeline(cleaned)