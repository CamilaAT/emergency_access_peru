"""
data_loader.py
Loads all raw datasets for the emergency healthcare access analysis.
"""

import os
import pandas as pd
import geopandas as gpd
from pathlib import Path

# DISTRITOS.shp ships without a .shx sidecar; let GDAL regenerate it on read.
os.environ.setdefault("SHAPE_RESTORE_SHX", "YES")

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# MINSA CSVs are typically latin-1 or cp1252; try in that order before utf-8 variants.
CSV_ENCODINGS = ("latin-1", "cp1252", "utf-8-sig", "utf-8")


def _sniff_delimiter(filepath, encoding: str) -> str:
    """Pick the delimiter by counting candidates in the header line."""
    with open(filepath, "r", encoding=encoding, errors="replace") as f:
        header = f.readline()
    return max((",", ";", "|", "\t"), key=header.count)


def read_csv_with_fallback(filepath, **kwargs) -> pd.DataFrame:
    """Try a list of encodings in order and return the first successful read.

    Also auto-detects the delimiter (MINSA switched from ',' to ';' in 2022).
    """
    last_err = None
    for enc in CSV_ENCODINGS:
        try:
            sep = kwargs.pop("sep", None) or _sniff_delimiter(filepath, enc)
            return pd.read_csv(filepath, encoding=enc, sep=sep, **kwargs)
        except (UnicodeDecodeError, UnicodeError) as e:
            last_err = e
    raise UnicodeDecodeError(
        "none", b"", 0, 1,
        f"Could not decode {filepath} with any of {CSV_ENCODINGS}: {last_err}"
    )


def load_emergencias() -> pd.DataFrame:
    """
    Load and concatenate all ConsultaC1_YYYY.csv files (emergency production by IPRESS).
    Each file represents one year of emergency care activity.
    Returns a single concatenated DataFrame with a 'year' column.
    """
    files = sorted(RAW_DIR.glob("ConsultaC1_*.csv"))
    if not files:
        raise FileNotFoundError(f"No ConsultaC1_*.csv files found in {RAW_DIR}")

    dfs = []
    for f in files:
        year = int(f.stem.split("_")[-1])
        df = read_csv_with_fallback(f, low_memory=False)
        df["year"] = year
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    print(f"[load_emergencias] Loaded {len(combined):,} rows from {len(files)} files.")
    return combined


def load_ipress() -> pd.DataFrame:
    """
    Load the IPRESS health facilities dataset.
    Expects a file named IPRESS.csv (or IPRESS.xlsx) in data/raw/.
    Returns a DataFrame with facility metadata including coordinates.
    """
    csv_path = RAW_DIR / "IPRESS.csv"
    xlsx_path = RAW_DIR / "IPRESS.xlsx"

    if csv_path.exists():
        df = read_csv_with_fallback(csv_path, low_memory=False)
    elif xlsx_path.exists():
        df = pd.read_excel(xlsx_path)
    else:
        raise FileNotFoundError(f"IPRESS file not found in {RAW_DIR}")

    print(f"[load_ipress] Loaded {len(df):,} IPRESS facilities.")
    return df


def load_centros_poblados() -> gpd.GeoDataFrame:
    """
    Load the Centros Poblados shapefile (CCPP_IGN100K.shp).
    Returns a GeoDataFrame in WGS84 (EPSG:4326).
    """
    shp_path = RAW_DIR / "CCPP_IGN100K.shp"
    if not shp_path.exists():
        raise FileNotFoundError(f"CCPP_IGN100K.shp not found in {RAW_DIR}")

    gdf = gpd.read_file(str(shp_path))
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    print(f"[load_centros_poblados] Loaded {len(gdf):,} populated centers. CRS: {gdf.crs}")
    return gdf


def load_distritos() -> gpd.GeoDataFrame:
    """
    Load the district boundaries shapefile (DISTRITOS.shp).
    Returns a GeoDataFrame in WGS84 (EPSG:4326).
    """
    shp_path = RAW_DIR / "DISTRITOS.shp"
    if not shp_path.exists():
        raise FileNotFoundError(f"DISTRITOS.shp not found in {RAW_DIR}")

    gdf = gpd.read_file(str(shp_path))
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    print(f"[load_distritos] Loaded {len(gdf):,} districts. CRS: {gdf.crs}")
    return gdf


def load_all() -> dict:
    """
    Convenience function: loads all four datasets and returns them in a dict.
    Keys: 'emergencias', 'ipress', 'centros_poblados', 'distritos'
    """
    return {
        "emergencias": load_emergencias(),
        "ipress": load_ipress(),
        "centros_poblados": load_centros_poblados(),
        "distritos": load_distritos(),
    }


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all()
    print("\nAll datasets loaded successfully.")
    for k, v in data.items():
        print(f"  {k}: {len(v):,} rows")