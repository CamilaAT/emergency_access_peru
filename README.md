# Emergency Healthcare Access Inequality in Peru

## What does this project do?

This project builds a geospatial analytics pipeline to study **emergency healthcare access inequality** across Peru's districts. It integrates four public datasets (IPRESS facilities, emergency care activity, populated centers, and district boundaries) to produce a district-level **Emergency Access Index (EAI)** that ranks and classifies each district by access conditions.

## Main Analytical Goal

Answer the question: *Which districts in Peru appear relatively better or worse served in emergency healthcare access, and what evidence supports that conclusion?*

## Datasets Used

| Dataset | File(s) | Source |
|---------|---------|--------|
| Emergency care activity | `ConsultaC1_YYYY.csv` (2015–2026) | MINSA |
| IPRESS health facilities | `IPRESS.csv` | MINSA |
| Populated centers | `CCPP_IGN100K.shp` | INEI / IGN |
| District boundaries | `DISTRITOS.shp` | INEI |

All raw files must be placed in `data/raw/`.

## Data Cleaning

- **IPRESS**: Removed facilities with missing coordinates or coordinates outside Peru's bounding box. Duplicate IPRESS codes removed.
- **ConsultaC1**: All yearly files concatenated; rows with zero/negative emergency counts removed.
- **CCPP**: Records with null or empty geometries removed.
- **DISTRITOS**: Invalid polygons fixed with `buffer(0)`.
- UBIGEO codes standardized to 6-character zero-padded strings across all datasets.
- All CRS standardized to **EPSG:4326** (WGS84) for storage. Distance calculations use **EPSG:32718** (UTM Zone 18S — metric projection for Peru).

## District-Level Metrics

### Emergency Access Index (EAI)

Three normalized components, each scaled to [0, 1]:

| Component | Measure |
|-----------|---------|
| Facility Score | Log-normalized IPRESS count per district |
| Activity Score | Log-normalized mean annual emergencies per district |
| Spatial Access Score | Inverse mean CCPP-to-IPRESS distance |

**Baseline EAI** — equal weights (1/3 each).

**Alternative EAI** — spatial access weighted double (0.50), with median distance and remote-CCPP penalty.

Districts classified as:
- 🔴 **Underserved** (bottom 20%)
- 🟡 **Moderately Served** (middle 60%)
- 🟢 **Well Served** (top 20%)

## Repository Structure

```
emergency_access_peru/
├── app.py                  # Streamlit app (4 tabs)
├── run_pipeline.py         # Master pipeline script
├── README.md
├── requirements.txt
├── src/
│   ├── data_loader.py      # Load raw datasets
│   ├── cleaning.py         # Clean and standardize
│   ├── geospatial.py       # Spatial joins and distances
│   ├── metrics.py          # EAI construction and sensitivity
│   ├── visualization.py    # Static charts and maps
│   └── utils.py            # Folium maps and helpers
├── data/
│   ├── raw/                # Original downloaded files
│   └── processed/          # Cleaned outputs (generated)
├── output/
│   ├── figures/            # Static charts (generated)
│   └── tables/             # District tables (generated)
└── video/
    └── link.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Run the Pipeline

```bash
python run_pipeline.py
```

This loads, cleans, processes, and generates all outputs in `data/processed/`, `output/figures/`, and `output/tables/`.

## Run the Streamlit App

```bash
streamlit run app.py
```

## Main Findings

- Districts in **Loreto, Ucayali, and Madre de Dios** tend to have the worst access scores due to high CCPP-to-facility distances and sparse emergency activity.
- **Lima, Arequipa, and La Libertad** contain the best-served districts, largely driven by high facility density and high emergency activity volumes.
- The sensitivity analysis shows that ~X% of districts change classification between the baseline and alternative specifications, primarily borderline cases in mid-sized Andean districts.
- Straight-line distances reveal a long right tail: a significant minority of populated centers are more than 30 km from any IPRESS facility.

## Main Limitations

- Straight-line distance is used as an access proxy. Road or travel-time distance would be more accurate.
- The EAI does not control for population size.
- Emergency activity data may be incomplete for non-reporting facilities.
- The analysis is cross-sectional; temporal trends are not modelled.
