"""
utils.py
Helper functions used across the pipeline.
"""

import pandas as pd
import geopandas as gpd
import folium
from folium.plugins import MarkerCluster
import json
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("output/figures")


def _ubigeo_str(s: pd.Series) -> pd.Series:
    """Normalize a ubigeo column to a 6-char zero-padded string.

    CSV roundtrips turn '010101' into int 10101 or float 10101.0 depending on
    NaN presence. Folium merges mix gpkg (str) with CSV-loaded tables, so we
    must coerce both sides to the same string form before joining.
    """
    return (s.astype(str)
             .str.replace(r"\.0$", "", regex=True)
             .str.replace("nan", "", regex=False)
             .str.zfill(6)
             .str.strip())


# ─────────────────────────────────────────────
# DATA LOADING HELPERS
# ─────────────────────────────────────────────

def load_processed_district_table() -> pd.DataFrame:
    """Load the final district table from data/processed/."""
    path = Path("output/tables/district_final_table.csv")
    if not path.exists():
        raise FileNotFoundError(f"District table not found at {path}. Run pipeline first.")
    return pd.read_csv(path)


def load_processed_distritos() -> gpd.GeoDataFrame:
    """Load cleaned district GeoDataFrame."""
    path = PROCESSED_DIR / "distritos_clean.gpkg"
    if not path.exists():
        raise FileNotFoundError(f"Cleaned districts not found at {path}. Run pipeline first.")
    return gpd.read_file(str(path))


def load_processed_ipress() -> gpd.GeoDataFrame:
    """Load IPRESS GeoDataFrame with district assignment."""
    path = PROCESSED_DIR / "ipress_assigned.gpkg"
    if not path.exists():
        raise FileNotFoundError(f"IPRESS assigned not found at {path}. Run pipeline first.")
    return gpd.read_file(str(path))


def load_processed_ccpp() -> gpd.GeoDataFrame:
    """Load CCPP GeoDataFrame with distance data."""
    path = PROCESSED_DIR / "ccpp_with_dist.gpkg"
    if not path.exists():
        raise FileNotFoundError(f"CCPP with dist not found at {path}. Run pipeline first.")
    return gpd.read_file(str(path))


def load_eai_scores() -> pd.DataFrame:
    """Load the EAI scores table."""
    path = PROCESSED_DIR / "eai_scores.csv"
    if not path.exists():
        raise FileNotFoundError(f"EAI scores not found at {path}. Run pipeline first.")
    return pd.read_csv(path)


# ─────────────────────────────────────────────
# FOLIUM MAP HELPERS
# ─────────────────────────────────────────────

def make_choropleth_folium(district_table: pd.DataFrame,
                            distritos_gdf: gpd.GeoDataFrame,
                            column: str = "eai_baseline",
                            title: str = "Emergency Access Index") -> folium.Map:
    """
    Build a Folium choropleth map of a district-level metric.
    Returns a folium.Map object.
    """
    # Merge scores into GeoDataFrame
    gdf = distritos_gdf[["ubigeo", "distrito", "departamento", "geometry"]].copy()
    gdf = gdf.rename(columns={"ubigeo": "ubigeo_distrito"})
    # Drop polygons with no ubigeo — geopandas omits null-valued keys when
    # emitting GeoJSON, which breaks Folium's key_on lookup mid-render.
    gdf = gdf[gdf["ubigeo_distrito"].notna()]
    gdf["ubigeo_distrito"] = _ubigeo_str(gdf["ubigeo_distrito"])
    gdf = gdf[gdf["ubigeo_distrito"].str.len() == 6]
    dt = district_table.copy()
    dt["ubigeo_distrito"] = _ubigeo_str(dt["ubigeo_distrito"])
    gdf = gdf.merge(
        dt[["ubigeo_distrito", column, "class_baseline"]],
        on="ubigeo_distrito", how="left"
    )

    # Center on Peru
    m = folium.Map(location=[-9.19, -75.0], zoom_start=5, tiles="CartoDB positron")

    # Choropleth layer
    folium.Choropleth(
        geo_data=gdf.__geo_interface__,
        data=dt,
        columns=["ubigeo_distrito", column],
        key_on="feature.properties.ubigeo_distrito",
        fill_color="RdYlGn",
        fill_opacity=0.75,
        line_opacity=0.1,
        nan_fill_color="lightgrey",
        legend_name=f"{title} (0=worst, 1=best)",
        name=title,
    ).add_to(m)

    # Tooltip layer
    style_fn = lambda x: {"fillOpacity": 0, "weight": 0}
    tooltip_gdf = gdf.copy()
    tooltip_gdf[column] = tooltip_gdf[column].round(3)
    folium.GeoJson(
        tooltip_gdf.__geo_interface__,
        style_function=style_fn,
        tooltip=folium.GeoJsonTooltip(
            fields=["distrito", "departamento", column, "class_baseline"],
            aliases=["District:", "Department:", f"{title}:", "Classification:"],
            sticky=True
        )
    ).add_to(m)

    folium.LayerControl().add_to(m)
    return m


def make_ipress_cluster_map(ipress_gdf: gpd.GeoDataFrame) -> folium.Map:
    """
    Folium map with clustered IPRESS facility markers.
    """
    m = folium.Map(location=[-9.19, -75.0], zoom_start=5, tiles="CartoDB positron")
    cluster = MarkerCluster(name="IPRESS Facilities").add_to(m)

    for _, row in ipress_gdf.iterrows():
        try:
            lat, lon = row.geometry.y, row.geometry.x
            name = row.get("nombre_ipress", "Unknown")
            cat = row.get("categoria", "N/A")
            ubigeo = row.get("ubigeo_distrito", "N/A")
            folium.CircleMarker(
                location=[lat, lon],
                radius=4,
                color="#2980b9",
                fill=True,
                fill_opacity=0.7,
                popup=folium.Popup(f"<b>{name}</b><br>Category: {cat}<br>UBIGEO: {ubigeo}", max_width=250),
            ).add_to(cluster)
        except Exception:
            continue

    folium.LayerControl().add_to(m)
    return m


def make_comparison_folium(district_table: pd.DataFrame,
                            distritos_gdf: gpd.GeoDataFrame) -> folium.Map:
    """
    Dual-layer Folium map: toggle between baseline and alternative EAI choropleth.
    """
    gdf = distritos_gdf[["ubigeo", "distrito", "departamento", "geometry"]].copy()
    gdf = gdf.rename(columns={"ubigeo": "ubigeo_distrito"})
    gdf = gdf[gdf["ubigeo_distrito"].notna()]
    gdf["ubigeo_distrito"] = _ubigeo_str(gdf["ubigeo_distrito"])
    gdf = gdf[gdf["ubigeo_distrito"].str.len() == 6]
    dt = district_table.copy()
    dt["ubigeo_distrito"] = _ubigeo_str(dt["ubigeo_distrito"])
    gdf = gdf.merge(
        dt[["ubigeo_distrito", "eai_baseline", "eai_alternative",
            "class_baseline", "class_alternative"]],
        on="ubigeo_distrito", how="left"
    )

    m = folium.Map(location=[-9.19, -75.0], zoom_start=5, tiles="CartoDB positron")

    for col, label in [("eai_baseline", "Baseline EAI"), ("eai_alternative", "Alternative EAI")]:
        folium.Choropleth(
            geo_data=gdf.__geo_interface__,
            data=dt,
            columns=["ubigeo_distrito", col],
            key_on="feature.properties.ubigeo_distrito",
            fill_color="RdYlGn",
            fill_opacity=0.75,
            line_opacity=0.1,
            nan_fill_color="lightgrey",
            legend_name=label,
            name=label,
            show=(col == "eai_baseline"),
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


# ─────────────────────────────────────────────
# MISC
# ─────────────────────────────────────────────

def color_class(val: str) -> str:
    """Return a hex color for an access class label."""
    return {"Well Served": "#2ecc71",
            "Moderately Served": "#f39c12",
            "Underserved": "#e74c3c"}.get(str(val), "#bdc3c7")


def format_number(n) -> str:
    """Format a large number with comma separators."""
    try:
        return f"{int(n):,}"
    except (ValueError, TypeError):
        return str(n)