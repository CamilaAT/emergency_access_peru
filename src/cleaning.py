"""
cleaning.py
Cleans and standardizes all raw datasets.
Outputs are saved to data/processed/.
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, strip, and replace spaces with underscores in column names."""
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(" ", "_", regex=False)
                  .str.replace(r"[áäà]", "a", regex=True)
                  .str.replace(r"[éëè]", "e", regex=True)
                  .str.replace(r"[íïì]", "i", regex=True)
                  .str.replace(r"[óöò]", "o", regex=True)
                  .str.replace(r"[úüù]", "u", regex=True)
                  .str.replace(r"[ñ]", "n", regex=True)
                  .str.replace(r"[^a-z0-9_]", "_", regex=True)
    )
    return df


def _print_summary(name: str, df: pd.DataFrame):
    print(f"\n[{name}]")
    print(f"  Shape   : {df.shape}")
    print(f"  Nulls   : {df.isnull().sum().sum()}")
    print(f"  Dupes   : {df.duplicated().sum()}")


# ─────────────────────────────────────────────
# CLEAN EMERGENCIAS
# ─────────────────────────────────────────────

def clean_emergencias(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the concatenated emergency production dataset.

    Key decisions:
    - Normalize column names to snake_case.
    - Identify and keep the UBIGEO/code column for district merging.
    - Drop fully duplicate rows.
    - Convert numeric columns that may be strings.
    - Keep all years; add 'year' column if not present.

    Data dictionary (expected key columns after cleaning):
        ubigeo          : district identifier code (6-digit string)
        nombre_ipress   : facility name
        codigo_ipress   : IPRESS unique code
        departamento    : department name
        provincia       : province name
        distrito        : district name
        total_emergencias: total emergency consultations (numeric)
        year            : year of the record
    """
    df = df.copy()
    df = _normalize_cols(df)

    # ── Rename common variations to standard names ──
    # The MINSA ConsultaC1 files label the IPRESS id "CO_IPRESS" and the
    # activity totals "NRO_TOTAL_ATENCIONES" / "NRO_TOTAL_ATENDIDOS"; catch both
    # spellings so the downstream spatial join and EAI activity score populate.
    rename_map = {}
    for col in df.columns:
        if col == "ubigeo" or "codigo_distrito" in col or "cod_dis" in col:
            rename_map[col] = "ubigeo"
        if "ipress" in col and "nombre" in col:
            rename_map[col] = "nombre_ipress"
        if col in ("co_ipress", "cod_ipress", "codigo_ipress"):
            rename_map[col] = "codigo_ipress"
        if col in ("total", "total_atenciones", "total_emergencias", "n_emergencias",
                   "atenciones", "cantidad",
                   "nro_total_atenciones", "nu_total_atenciones",
                   "nro_total_atendidos", "nu_total_atendidos"):
            rename_map[col] = "total_emergencias"

    df = df.rename(columns=rename_map)

    # If the file carried both atenciones and atendidos and they collapsed onto
    # the same target, keep the first (left-most) column.
    df = df.loc[:, ~df.columns.duplicated()]

    # ── Ensure ubigeo is 6-char zero-padded string ──
    if "ubigeo" in df.columns:
        df["ubigeo"] = df["ubigeo"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6).str.strip()

    # ── Ensure codigo_ipress is a zero-padded string (merge key with IPRESS) ──
    if "codigo_ipress" in df.columns:
        df["codigo_ipress"] = (df["codigo_ipress"].astype(str)
                                 .str.replace(r"\.0$", "", regex=True)
                                 .str.zfill(8).str.strip())

    # ── Drop fully duplicate rows ──
    before = len(df)
    df = df.drop_duplicates()
    print(f"  [clean_emergencias] Dropped {before - len(df)} duplicate rows.")

    # ── Convert total_emergencias to numeric ──
    if "total_emergencias" in df.columns:
        df["total_emergencias"] = pd.to_numeric(df["total_emergencias"], errors="coerce")
        null_count = df["total_emergencias"].isnull().sum()
        print(f"  [clean_emergencias] {null_count} null values in total_emergencias after coerce.")
        df = df[df["total_emergencias"].notna()]

    # ── Filter out rows with 0 or negative emergency counts ──
    if "total_emergencias" in df.columns:
        before = len(df)
        df = df[df["total_emergencias"] > 0]
        print(f"  [clean_emergencias] Removed {before - len(df)} rows with zero/negative counts.")

    _print_summary("clean_emergencias", df)
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# CLEAN IPRESS
# ─────────────────────────────────────────────

def clean_ipress(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the IPRESS health facilities dataset.

    Key decisions:
    - Normalize column names.
    - Remove facilities without valid coordinates (lat/lon required for spatial join).
    - Keep only active facilities where status column exists.
    - Remove duplicates by IPRESS code.

    Data dictionary (expected key columns after cleaning):
        codigo_ipress   : IPRESS unique identifier
        nombre_ipress   : facility name
        ubigeo          : district code (6 digits)
        departamento    : department
        provincia       : province
        distrito        : district
        latitud         : latitude (decimal degrees, negative for Peru)
        longitud        : longitude (decimal degrees, negative for Peru)
        categoria       : facility category (e.g., I-1, I-2, II-1, III-1)
    """
    df = df.copy()
    df = _normalize_cols(df)

    # ── Standardize coordinate column names ──
    # MINSA's IPRESS file labels columns "NORTE"/"ESTE" but the values are
    # swapped: NORTE holds longitudes (−81..0) and ESTE holds latitudes (−18..0).
    for col in df.columns:
        if col in ("lat", "latitud", "latitude", "y", "este"):
            df = df.rename(columns={col: "latitud"})
        if col in ("lon", "lng", "longitud", "longitude", "x", "norte"):
            df = df.rename(columns={col: "longitud"})
        if "ubigeo" in col or "cod_dis" in col:
            df = df.rename(columns={col: "ubigeo"})

    # ── Standardize facility id / name columns ──
    df = df.rename(columns={
        "codigo_unico": "codigo_ipress",
        "nombre_del_establecimiento": "nombre_ipress",
    })

    # ── Force codigo_ipress to zero-padded string so emergencias-side merges
    #    line up even after CSV roundtrips turn "00018310" into 18310. ──
    if "codigo_ipress" in df.columns:
        df["codigo_ipress"] = (df["codigo_ipress"].astype(str)
                                 .str.replace(r"\.0$", "", regex=True)
                                 .str.zfill(8).str.strip())

    # ── Ensure ubigeo is 6-char zero-padded string ──
    if "ubigeo" in df.columns:
        df["ubigeo"] = df["ubigeo"].astype(str).str.zfill(6).str.strip()

    # ── Convert coordinates to float ──
    for coord in ["latitud", "longitud"]:
        if coord in df.columns:
            df[coord] = pd.to_numeric(df[coord], errors="coerce")

    # ── Remove rows without valid coordinates ──
    if "latitud" in df.columns and "longitud" in df.columns:
        before = len(df)
        df = df.dropna(subset=["latitud", "longitud"])
        # Peru bounding box: lat [-18.35, -0.03], lon [-81.33, -68.65]
        df = df[
            df["latitud"].between(-20, 0) &
            df["longitud"].between(-82, -68)
        ]
        print(f"  [clean_ipress] Removed {before - len(df)} rows with invalid/missing coordinates.")

    # ── Drop duplicate facilities ──
    if "codigo_ipress" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["codigo_ipress"])
        print(f"  [clean_ipress] Removed {before - len(df)} duplicate IPRESS codes.")

    _print_summary("clean_ipress", df)
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# CLEAN CENTROS POBLADOS
# ─────────────────────────────────────────────

def clean_centros_poblados(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Clean the populated centers GeoDataFrame.

    Key decisions:
    - Normalize column names.
    - Remove records with null geometry.
    - Keep only valid Point geometries.
    - Ensure CRS is EPSG:4326.

    Data dictionary (expected key columns after cleaning):
        nombre_ccpp     : populated center name
        ubigeo          : district code (may need derivation from spatial join)
        departamento    : department
        provincia       : province
        distrito        : district
        geometry        : Point geometry
    """
    gdf = gdf.copy()
    gdf = _normalize_cols(gdf)

    # ── Remove null geometries ──
    before = len(gdf)
    gdf = gdf[gdf.geometry.notna()]
    gdf = gdf[~gdf.geometry.is_empty]
    print(f"  [clean_ccpp] Removed {before - len(gdf)} rows with null/empty geometry.")

    # ── Ensure CRS ──
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    # ── Standardize UBIGEO if present ──
    for col in gdf.columns:
        if "ubigeo" in col or "cod_dis" in col:
            gdf = gdf.rename(columns={col: "ubigeo"})

    # IGN CCPP file uses a 10-digit 'codigo' whose first 6 digits are the ubigeo.
    if "ubigeo" not in gdf.columns and "codigo" in gdf.columns:
        gdf["ubigeo"] = gdf["codigo"].astype(str).str.zfill(10).str[:6]

    if "ubigeo" in gdf.columns:
        gdf["ubigeo"] = gdf["ubigeo"].astype(str).str.zfill(6).str.strip()

    # Normalize place-name columns (IGN uses dep/prov/dist short codes).
    gdf = gdf.rename(columns={
        "dep": "departamento", "prov": "provincia", "dist": "distrito",
        "nom_poblad": "nombre_ccpp",
    })

    _print_summary("clean_ccpp", gdf)
    return gdf.reset_index(drop=True)


# ─────────────────────────────────────────────
# CLEAN DISTRITOS
# ─────────────────────────────────────────────

def _derive_distritos_attributes_from_ccpp(
    distritos: gpd.GeoDataFrame, ccpp: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Attach ubigeo/departamento/provincia/distrito by spatial majority vote.

    The DISTRITOS shapefile we received has no .dbf sidecar, so the polygons
    come in without attributes. CCPP points carry ubigeo + place names, so we
    spatial-join, then pick the modal tuple per district polygon.
    """
    cols = ["ubigeo", "departamento", "provincia", "distrito"]
    cols = [c for c in cols if c in ccpp.columns]
    if not cols:
        return distritos

    distritos = distritos.reset_index(drop=True)
    distritos["_dist_id"] = distritos.index
    joined = gpd.sjoin(
        ccpp[cols + ["geometry"]], distritos[["_dist_id", "geometry"]],
        how="inner", predicate="within",
    )

    def _mode(s):
        m = s.mode()
        return m.iloc[0] if not m.empty else None

    attrs = joined.groupby("_dist_id")[cols].agg(_mode).reset_index()
    out = distritos.merge(attrs, on="_dist_id", how="left").drop(columns=["_dist_id"])
    missing = out["ubigeo"].isna().sum() if "ubigeo" in out.columns else 0
    print(f"  [clean_distritos] Derived attributes from CCPP; {missing} polygons left without ubigeo.")
    return out


def clean_distritos(gdf: gpd.GeoDataFrame,
                    ccpp: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    """
    Clean the district boundaries GeoDataFrame.

    Key decisions:
    - Normalize column names.
    - Ensure UBIGEO is the standard 6-digit code.
    - Fix invalid geometries with buffer(0).
    - Ensure CRS is EPSG:4326.
    - If the shapefile has no attribute table, derive ubigeo/names from CCPP.

    Data dictionary (expected key columns after cleaning):
        ubigeo          : 6-digit district code (primary key)
        departamento    : department name
        provincia       : province name
        distrito        : district name
        geometry        : Polygon/MultiPolygon geometry
    """
    gdf = gdf.copy()
    gdf = _normalize_cols(gdf)

    # ── Rename common column name variants ──
    rename_map = {}
    for col in gdf.columns:
        if col in ("ubigeo", "ubi_geo", "cod_ubigeo", "ubigeo_dis", "codubigeo"):
            rename_map[col] = "ubigeo"
        if col in ("nombdep", "departamen", "departamento"):
            rename_map[col] = "departamento"
        if col in ("nombprov", "provincia"):
            rename_map[col] = "provincia"
        if col in ("nombdist", "distrito"):
            rename_map[col] = "distrito"
    gdf = gdf.rename(columns=rename_map)

    # ── Fix invalid geometries ──
    invalid = (~gdf.geometry.is_valid).sum()
    if invalid > 0:
        print(f"  [clean_distritos] Fixing {invalid} invalid geometries with buffer(0).")
        gdf["geometry"] = gdf.geometry.buffer(0)

    # ── Ensure CRS ──
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    # ── Derive attributes from CCPP if the shapefile carried none ──
    needed = {"ubigeo", "departamento", "provincia", "distrito"}
    if ccpp is not None and not needed.issubset(gdf.columns):
        gdf = _derive_distritos_attributes_from_ccpp(gdf, ccpp)

    # ── UBIGEO as 6-char string ──
    if "ubigeo" in gdf.columns:
        gdf["ubigeo"] = gdf["ubigeo"].astype(str).str.zfill(6).str.strip()

    _print_summary("clean_distritos", gdf)
    return gdf.reset_index(drop=True)


# ─────────────────────────────────────────────
# SAVE PROCESSED
# ─────────────────────────────────────────────

def save_processed(emergencias: pd.DataFrame,
                   ipress: pd.DataFrame,
                   centros_poblados: gpd.GeoDataFrame,
                   distritos: gpd.GeoDataFrame):
    """Save all cleaned datasets to data/processed/."""
    emergencias.to_csv(PROCESSED_DIR / "emergencias_clean.csv", index=False)
    ipress.to_csv(PROCESSED_DIR / "ipress_clean.csv", index=False)
    centros_poblados.to_file(PROCESSED_DIR / "ccpp_clean.gpkg", driver="GPKG")
    distritos.to_file(PROCESSED_DIR / "distritos_clean.gpkg", driver="GPKG")
    print("\n[save_processed] All cleaned files saved to data/processed/")


def run_cleaning_pipeline(raw_data: dict) -> dict:
    """
    Run the full cleaning pipeline on all four datasets.
    raw_data: dict with keys 'emergencias', 'ipress', 'centros_poblados', 'distritos'
    Returns: dict of cleaned datasets
    """
    print("=" * 60)
    print("CLEANING PIPELINE")
    print("=" * 60)

    ccpp_clean = clean_centros_poblados(raw_data["centros_poblados"])
    cleaned = {
        "emergencias":      clean_emergencias(raw_data["emergencias"]),
        "ipress":           clean_ipress(raw_data["ipress"]),
        "centros_poblados": ccpp_clean,
        "distritos":        clean_distritos(raw_data["distritos"], ccpp=ccpp_clean),
    }

    save_processed(**cleaned)
    return cleaned


if __name__ == "__main__":
    from src.data_loader import load_all
    raw = load_all()
    cleaned = run_cleaning_pipeline(raw)