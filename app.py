"""
app.py
Streamlit application — Emergency Healthcare Access Inequality in Peru
4 tabs: Data & Methodology | Static Analysis | GeoSpatial Results | Interactive Exploration
"""

import streamlit as st
import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Emergency Access Peru",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Lazy imports to avoid heavy load at startup ───────────────
@st.cache_data(show_spinner=False)
def load_district_table():
    path = Path("output/tables/district_final_table.csv")
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data(show_spinner=False)
def load_eai():
    path = Path("data/processed/eai_scores.csv")
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data(show_spinner=False)
def load_sensitivity():
    path = Path("output/tables/sensitivity_comparison.csv")
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_resource(show_spinner=False)
def load_distritos_gdf():
    path = Path("data/processed/distritos_clean.gpkg")
    if path.exists():
        return gpd.read_file(str(path))
    return None

@st.cache_resource(show_spinner=False)
def load_ipress_gdf():
    path = Path("data/processed/ipress_assigned.gpkg")
    if path.exists():
        return gpd.read_file(str(path))
    return None

def _data_ready():
    return load_district_table() is not None

def _not_ready_msg():
    st.warning("⚠️ Processed data not found. Please run the pipeline first:\n\n"
               "```bash\npython run_pipeline.py\n```")

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏥 Emergency Access Peru")
    st.markdown("---")
    st.markdown("**Analytical goal:**  \nIdentify which districts have lower or higher "
                "emergency healthcare access across Peru.")
    st.markdown("---")
    st.markdown("**Datasets used:**")
    st.markdown("- Centros Poblados (CCPP)")
    st.markdown("- DISTRITOS.shp")
    st.markdown("- Emergencias IPRESS (ConsultaC1)")
    st.markdown("- IPRESS facilities")
    st.markdown("---")
    if _data_ready():
        dt = load_district_table()
        st.metric("Districts analysed", f"{len(dt):,}")
        st.metric("Underserved districts",
                  f"{(dt['class_baseline'] == 'Underserved').sum():,}")
        st.metric("Well-served districts",
                  f"{(dt['class_baseline'] == 'Well Served').sum():,}")


# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Data & Methodology",
    "📊 Static Analysis",
    "🗺️ GeoSpatial Results",
    "🔍 Interactive Exploration",
])


# ════════════════════════════════════════════════════════════
# TAB 1 — Data & Methodology
# ════════════════════════════════════════════════════════════
with tab1:
    st.header("Data & Methodology")

    st.subheader("Problem Statement")
    st.markdown("""
    Emergency healthcare access in Peru is unequal across its 1,800+ districts.
    Rural and remote districts may have few or no health facilities, high distances
    from populated centers to the nearest emergency-capable facility, and low reported
    emergency care activity — creating compounding disadvantages.

    This project builds a district-level **Emergency Access Index (EAI)** that combines
    facility availability, emergency activity, and spatial access to quantify and rank
    districts by access conditions.
    """)

    st.subheader("Data Sources")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        | Dataset | Source | Key variables |
        |---------|--------|---------------|
        | ConsultaC1 (2015–2026) | MINSA | Emergency consultations per IPRESS per year |
        | IPRESS | MINSA | Facility name, category, coordinates, UBIGEO |
        | CCPP_IGN100K | INEI/IGN | Populated center locations (points) |
        | DISTRITOS.shp | INEI | District polygon boundaries |
        """)
    with col2:
        st.info("All datasets are public and available from MINSA and INEI official portals.")

    st.subheader("Cleaning Decisions")
    st.markdown("""
    - **IPRESS**: Removed facilities with missing or out-of-range coordinates (Peru bounding box).
      Duplicate IPRESS codes removed, keeping first occurrence.
    - **ConsultaC1**: Removed rows with zero or negative emergency counts. All years (2015–2026)
      concatenated into one file with a `year` column.
    - **CCPP**: Removed records with null or empty geometries.
    - **DISTRITOS**: Invalid polygon geometries fixed using `buffer(0)`. All datasets
      standardized to **EPSG:4326** for storage and Folium; reprojected to **EPSG:32718**
      (UTM Zone 18S) for metric distance calculations.
    - UBIGEO codes standardized to 6-character zero-padded strings across all datasets.
    """)

    st.subheader("Emergency Access Index (EAI) — Methodology")
    st.markdown("""
    The EAI combines three normalized components, each scaled to [0, 1]:

    | Component | Measure | Rationale |
    |-----------|---------|-----------|
    | **Facility Score** | Log-normalized count of IPRESS per district | More facilities = higher potential access |
    | **Activity Score** | Log-normalized mean annual emergency consultations | Actual use reflects real access |
    | **Spatial Access Score** | Inverse of mean CCPP-to-IPRESS distance | Shorter distances = better physical access |

    **Baseline EAI** (equal weights 1/3 each):
    > `EAI = (Facility + Activity + Access) / 3`

    **Alternative EAI** (spatial access weighted double, with remote-CCPP penalty):
    > `EAI = 0.25×Facility + 0.25×Activity + 0.50×Access_alt`
    > where `Access_alt` uses median distance and penalizes districts with high % of CCPPs > 30 km.

    Districts are classified into:
    - 🔴 **Underserved** (bottom 20%)
    - 🟡 **Moderately Served** (middle 60%)
    - 🟢 **Well Served** (top 20%)
    """)

    st.subheader("CRS Strategy")
    st.markdown("""
    - All data stored in **EPSG:4326** (WGS84) — compatible with Folium and standard GIS.
    - Distance calculations performed in **EPSG:32718** (UTM Zone 18S) — the standard
      metric projection for Peru. This ensures distances are in metres and minimises
      distortion for the country's latitude range.
    """)

    st.subheader("Limitations")
    st.markdown("""
    - Straight-line distances are used as a proxy for access. Road-network or travel-time
      distances would be more accurate but require external routing data not in the public datasets.
    - The EAI does not account for population size — a district with 1 facility and 100 people
      scores the same as one with 1 facility and 100,000 people.
    - Emergency activity data may be incomplete for facilities that do not report to MINSA.
    - Years 2015–2026 span large changes in healthcare infrastructure; temporal analysis is
      outside the scope of this project.
    """)


# ════════════════════════════════════════════════════════════
# TAB 2 — Static Analysis
# ════════════════════════════════════════════════════════════
with tab2:
    st.header("Static Analysis")
    if not _data_ready():
        _not_ready_msg()
    else:
        figures_dir = Path("output/figures")

        charts = [
            ("hist_eai_distribution.png",
             "EAI Score Distribution",
             "**What this shows.** The histogram plots how many districts fall at each EAI "
             "score, with dashed lines marking the 20th and 80th percentiles used to label "
             "districts as Underserved, Moderately Served, or Well Served. "
             "\n\n**What we see.** The distribution is strongly right-skewed: most districts sit "
             "in the low-to-mid range and only a handful reach the top. This means poor access "
             "is the norm, not the exception — a small group of urban districts pulls the "
             "national average up. \n\n**Why a histogram.** A single national mean would hide "
             "this shape entirely; a boxplot would flatten it into five numbers. The histogram "
             "shows both where the bulk of districts sit *and* how long the good-access tail "
             "actually is."),
            ("bar_top_bottom_districts.png",
             "Top & Bottom 15 Districts",
             "**What this shows.** The 15 districts with the highest and lowest baseline EAI "
             "scores. Values are annotated at the end of each bar because bottom-15 scores are "
             "so close to zero that the bars on a shared 0–1 axis would be invisible."
             "\n\n**What we see.** The top is dominated by Lima, Callao, Trujillo, and other "
             "large urban centres with dense facility networks. The bottom is mostly small "
             "rural districts in Arequipa and Puno where a single IPRESS serves a wide, "
             "dispersed population. \n\n**Why a bar chart.** This is the most direct way to "
             "answer \"which specific districts are best and worst served?\". A ranked table "
             "would convey the same numbers, but the horizontal bars make the magnitude gap "
             "between the two groups immediately visible."),
            ("box_eai_by_department.png",
             "EAI by Department",
             "**What this shows.** One boxplot per department, sorted by median EAI. Each box "
             "captures the spread of district-level scores within that department."
             "\n\n**What we see.** Coastal and metropolitan departments (Lima, Callao, La "
             "Libertad) sit at the top; Andean and Amazon departments (Puno, Huancavelica, "
             "Loreto) at the bottom. Just as important, several departments show a long box — "
             "meaning well-served and underserved districts coexist within the same region, so "
             "department-level averages hide a lot. \n\n**Why a boxplot.** A bar of department "
             "means would suggest uniform access inside each department, which the spread "
             "clearly contradicts. Boxplots expose that within-department inequality."),
            ("scatter_facility_activity.png",
             "Facility Count vs Emergency Activity",
             "**What this shows.** Each point is a district. The x-axis is the number of "
             "IPRESS facilities (log scale), the y-axis is the mean annual emergency "
             "consultations per district (log scale). Colours are the baseline access class."
             "\n\n**What we see.** More facilities broadly associate with more activity, but "
             "the cloud is wide: some districts with many facilities report relatively little "
             "activity, which points to reporting gaps rather than low demand. \n\n**Why a "
             "scatter on log–log axes.** Both variables are heavily right-skewed — a linear "
             "scale would collapse the bottom-left into a single point. The log transform "
             "lets us compare rural and urban districts on the same plot and see whether the "
             "relationship is consistent across the scale."),
            ("scatter_sensitivity.png",
             "Sensitivity Analysis: Baseline vs Alternative EAI",
             "**What this shows.** Each point compares a district's baseline EAI (x-axis) "
             "against its alternative EAI (y-axis). The dashed diagonal is where the two "
             "specifications agree perfectly. Points in red are districts whose access "
             "classification changed between the two versions. \n\n**What we see.** The bulk "
             "of points lies close to the diagonal, so the two specifications largely agree "
             "on which districts are well-served or underserved. The red points cluster near "
             "the 20th- and 80th-percentile cut-offs — they are borderline cases whose label "
             "is sensitive to how much weight we put on spatial access. \n\n**Why this "
             "chart.** It directly answers the methodological question: how robust are the "
             "conclusions to the modelling choice? Two side-by-side maps would answer it too, "
             "but it would be hard to tell which districts moved and by how much."),
            ("violin_distance_by_class.png",
             "Distance to Nearest Facility by Access Class",
             "**What this shows.** For each access class, the full distribution of the mean "
             "distance (km) from populated centres to the nearest IPRESS. The width of the "
             "violin is the density; the internal lines are quartiles."
             "\n\n**What we see.** Underserved districts have distances concentrated well "
             "above those of well-served districts, with a long upper tail. This confirms that "
             "the EAI is not just an abstract composite — it tracks a very concrete reality: "
             "how far people have to travel for emergency care. \n\n**Why a violin plot.** A "
             "bar of class-wise means would collapse each distribution into one number. The "
             "violin shows the shape — for example, whether underserved districts are "
             "uniformly far or split between \"moderately far\" and \"extremely remote\"."),
        ]

        for fname, title, interpretation in charts:
            fpath = figures_dir / fname
            if fpath.exists():
                st.subheader(title)
                st.image(str(fpath), use_container_width=True)
                with st.expander("📖 Interpretation & Chart Choice"):
                    st.markdown(interpretation)
                st.markdown("---")
            else:
                st.info(f"Chart not yet generated: {fname}")


# ════════════════════════════════════════════════════════════
# TAB 3 — GeoSpatial Results
# ════════════════════════════════════════════════════════════
with tab3:
    st.header("GeoSpatial Results")
    if not _data_ready():
        _not_ready_msg()
    else:
        dt = load_district_table()
        figures_dir = Path("output/figures")

        col1, col2 = st.columns(2)
        with col1:
            f = figures_dir / "map_eai_baseline.png"
            if f.exists():
                st.subheader("Baseline EAI Map")
                st.image(str(f), use_container_width=True)
        with col2:
            f = figures_dir / "map_eai_alternative.png"
            if f.exists():
                st.subheader("Alternative EAI Map")
                st.image(str(f), use_container_width=True)

        st.markdown("---")
        st.subheader("District-Level Results Table")

        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            depts = ["All"] + sorted(dt["departamento"].dropna().unique().tolist())
            dept_sel = st.selectbox("Filter by Department", depts)
        with col2:
            classes = ["All", "Underserved", "Moderately Served", "Well Served"]
            class_sel = st.selectbox("Filter by Access Class", classes)
        with col3:
            sort_col = st.selectbox("Sort by", ["eai_baseline", "eai_alternative",
                                                  "n_ipress", "mean_dist_km"])

        filtered = dt.copy()
        if dept_sel != "All":
            filtered = filtered[filtered["departamento"] == dept_sel]
        if class_sel != "All":
            filtered = filtered[filtered["class_baseline"] == class_sel]
        filtered = filtered.sort_values(sort_col, ascending=(sort_col == "mean_dist_km"))

        display_cols = ["departamento", "provincia", "distrito", "n_ipress",
                        "mean_dist_km", "total_emergencias", "eai_baseline",
                        "eai_alternative", "class_baseline"]
        display_cols = [c for c in display_cols if c in filtered.columns]

        st.dataframe(
            filtered[display_cols].reset_index(drop=True)
                .style.format({
                    "eai_baseline": "{:.3f}",
                    "eai_alternative": "{:.3f}",
                    "mean_dist_km": "{:.1f}",
                    "total_emergencias": "{:,.0f}",
                }),
            use_container_width=True,
            height=400
        )
        st.caption(f"Showing {len(filtered):,} of {len(dt):,} districts.")

        # Summary stats
        st.markdown("---")
        st.subheader("Access Class Summary")
        if "class_baseline" in dt.columns:
            summary = (dt.groupby("class_baseline")
                         .agg(n_districts=("distrito", "count"),
                              mean_eai=("eai_baseline", "mean"),
                              mean_dist_km=("mean_dist_km", "mean"),
                              total_ipress=("n_ipress", "sum"))
                         .reset_index()
                         .sort_values("mean_eai"))
            st.dataframe(summary.style.format({
                "mean_eai": "{:.3f}",
                "mean_dist_km": "{:.1f}",
            }), use_container_width=True)


# ════════════════════════════════════════════════════════════
# TAB 4 — Interactive Exploration
# ════════════════════════════════════════════════════════════
with tab4:
    st.header("Interactive Exploration")
    if not _data_ready():
        _not_ready_msg()
    else:
        from src.utils import (make_choropleth_folium, make_ipress_cluster_map,
                                make_comparison_folium)
        from streamlit_folium import st_folium

        dt = load_district_table()
        distritos = load_distritos_gdf()
        ipress = load_ipress_gdf()

        if distritos is None:
            st.error("Processed district GeoDataFrame not found.")
        else:
            map_choice = st.radio(
                "Select map view",
                ["Baseline EAI Choropleth",
                 "Alternative EAI Choropleth",
                 "Baseline vs Alternative Comparison",
                 "IPRESS Facility Locations"],
                horizontal=True
            )

            with st.spinner("Rendering map..."):
                if map_choice == "Baseline EAI Choropleth":
                    m = make_choropleth_folium(dt, distritos, "eai_baseline",
                                               "Baseline EAI")
                    st.caption("🗺️ Choropleth: Baseline Emergency Access Index by district. "
                               "Green = well served, red = underserved.")
                elif map_choice == "Alternative EAI Choropleth":
                    m = make_choropleth_folium(dt, distritos, "eai_alternative",
                                               "Alternative EAI")
                    st.caption("🗺️ Choropleth: Alternative EAI (spatial access weighted x2).")
                elif map_choice == "Baseline vs Alternative Comparison":
                    m = make_comparison_folium(dt, distritos)
                    st.caption("🗺️ Toggle layers to compare baseline vs alternative classification.")
                else:
                    if ipress is not None:
                        m = make_ipress_cluster_map(ipress)
                        st.caption("🗺️ Clustered IPRESS facilities. Zoom in to see individual facilities.")
                    else:
                        st.error("IPRESS GeoDataFrame not found.")
                        m = None

                if m is not None:
                    st_folium(m, width="100%", height=600, returned_objects=[])

            # ── Sensitivity comparison table ──
            st.markdown("---")
            st.subheader("Baseline vs Alternative: Districts That Changed Classification")
            sens = load_sensitivity()
            if sens is not None:
                changed = sens[sens["class_changed"] == True].copy()
                if "ubigeo_distrito" in changed.columns and dt is not None:
                    # Both sides roundtrip through CSV + GPKG so they can come
                    # back as str OR float64; coerce to a common string form.
                    changed["ubigeo_distrito"] = (changed["ubigeo_distrito"]
                        .astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6))
                    meta = dt[["ubigeo_distrito", "departamento", "provincia", "distrito"]].drop_duplicates().copy()
                    meta["ubigeo_distrito"] = (meta["ubigeo_distrito"]
                        .astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6))
                    changed = changed.merge(meta, on="ubigeo_distrito", how="left")

                disp_cols = [c for c in ["distrito", "departamento", "class_baseline",
                                          "class_alternative", "eai_baseline",
                                          "eai_alternative", "rank_change"]
                             if c in changed.columns]
                st.dataframe(
                    changed[disp_cols].sort_values("rank_change", key=abs, ascending=False)
                                      .reset_index(drop=True)
                                      .style.format({
                                          "eai_baseline": "{:.3f}",
                                          "eai_alternative": "{:.3f}",
                                      }),
                    use_container_width=True,
                    height=350
                )
                st.caption(f"{len(changed):,} districts changed access classification "
                           f"between the two specifications.")

            # ── District comparison tool ──
            st.markdown("---")
            st.subheader("District Comparison Tool")
            if dt is not None:
                dist_list = sorted(dt["distrito"].dropna().unique().tolist())
                selected = st.multiselect("Select districts to compare (up to 5)",
                                          dist_list, max_selections=5)
                if selected:
                    compare_cols = ["departamento", "distrito", "n_ipress", "mean_dist_km",
                                    "pct_ccpp_gt30km", "total_emergencias",
                                    "eai_baseline", "eai_alternative", "class_baseline"]
                    compare_cols = [c for c in compare_cols if c in dt.columns]
                    comp = dt[dt["distrito"].isin(selected)][compare_cols]
                    st.dataframe(comp.style.format({
                        "eai_baseline": "{:.3f}",
                        "eai_alternative": "{:.3f}",
                        "mean_dist_km": "{:.1f}",
                        "pct_ccpp_gt30km": "{:.1f}%",
                        "total_emergencias": "{:,.0f}",
                    }), use_container_width=True)