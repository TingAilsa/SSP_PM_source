"""Shared helpers for the SSP source-specific PM2.5 projection pipeline."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

EARTH_R = 6_371_000.0  # m
SEC_PER_YEAR = 365.0 * 86400.0

SCEN_COLORS = {  # IPCC AR6 SSP colours
    "historical": "#000000",
    "ssp119": "#00ADCF",
    "ssp126": "#173C66",
    "ssp245": "#F79420",
    "ssp370": "#E71D25",
    "ssp585": "#951B1E",
}
SCEN_LABELS = {
    "ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5",
    "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5",
}


# --------------------------------------------------------------------------- config / io
def load_config(path: str | Path = "config.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    out = Path(cfg["paths"]["out_dir"])
    for sub in ["raw", "tables", "figures", "premodel", "projections"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    cfg["_out"] = out
    if cfg.get("demo"):
        import os
        os.environ["SSP_PM25_DEMO"] = "1"
    return cfg


def get_logger(name: str) -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        try:
            import fastparquet  # noqa: F401
            return True
        except ImportError:
            return False


def save_table(df: pd.DataFrame, path: str | Path) -> Path:
    """Save as parquet when an engine exists, else gzip CSV. Returns the real path."""
    path = Path(path).with_suffix("")
    path.parent.mkdir(parents=True, exist_ok=True)
    if _has_parquet():
        p = path.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    else:
        p = path.with_suffix(".csv.gz")
        df.to_csv(p, index=False)
    return p


def load_table(path: str | Path) -> pd.DataFrame:
    """Load parquet/csv; if the given extension is missing, try the alternatives."""
    path = Path(path)
    cands = [path] if path.suffix else []
    stem = Path(str(path).replace(".csv.gz", "")).with_suffix("")
    cands += [stem.with_suffix(".parquet"), Path(str(stem) + ".csv.gz"), stem.with_suffix(".csv")]
    for p in cands:
        if p.exists():
            if p.suffix == ".parquet":
                return pd.read_parquet(p)
            return pd.read_csv(p)
    raise FileNotFoundError(f"No table found for {path} (tried {[str(c) for c in cands]})")


def table_exists(path: str | Path) -> bool:
    try:
        stem = Path(str(path).replace(".csv.gz", "")).with_suffix("")
        return any(p.exists() for p in [stem.with_suffix(".parquet"), Path(str(stem) + ".csv.gz")])
    except Exception:
        return False


# --------------------------------------------------------------------------- training table
def load_training_table(cfg: dict) -> pd.DataFrame:
    """Load the 2010-2020 training table and standardise key column names."""
    tc = cfg["training_columns"]
    df = load_table(cfg["paths"]["training_table"])
    ren = {tc["cell_id"]: "cell_id", tc["lat"]: "lat", tc["lon"]: "lon", tc["year"]: "year"}
    if tc.get("month") and tc["month"] in df.columns:
        ren[tc["month"]] = "month"
    df = df.rename(columns=ren)
    if "month" not in df.columns:
        if "date" not in df.columns:
            raise KeyError("Training table needs a month column or a 'date' column.")
        df["month"] = pd.to_datetime(df["date"]).dt.month
    df["lon"] = ((df["lon"] + 180) % 360) - 180
    if tc.get("region") and tc["region"] in df.columns:
        df = df.rename(columns={tc["region"]: "region"})
    else:
        df["region"] = assign_region(df["lat"].to_numpy(), df["lon"].to_numpy())
    return df


def cell_index(train: pd.DataFrame) -> pd.DataFrame:
    """Unique cells with coordinates and region."""
    return (train.groupby("cell_id", as_index=False)
                 .agg(lat=("lat", "first"), lon=("lon", "first"), region=("region", "first")))


# --------------------------------------------------------------------------- geography
# Coarse CONUS regions (approximate NOAA climate-region boxes). Replace with a
# shapefile join if you need exact state-based regions.
REGION_BOXES = [
    ("Northwest", 42.0, 50.0, -125.0, -111.0),
    ("West", 32.0, 42.0, -125.0, -114.0),
    ("Southwest", 31.0, 42.0, -114.0, -102.0),
    ("N_Rockies_Plains", 40.0, 50.0, -111.0, -95.0),
    ("South", 25.0, 40.0, -102.0, -88.5),
    ("Upper_Midwest", 40.0, 50.0, -95.0, -82.0),
    ("Ohio_Valley", 35.0, 40.0, -88.5, -77.0),
    ("Southeast", 24.0, 35.0, -88.5, -66.0),
    ("Northeast", 37.5, 50.0, -82.0, -66.0),
]


def assign_region(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    out = np.full(lat.shape, "Other", dtype=object)
    for name, la0, la1, lo0, lo1 in REGION_BOXES:
        m = (lat >= la0) & (lat < la1) & (lon >= lo0) & (lon < lo1) & (out == "Other")
        out[m] = name
    return out


def area_weight(lat) -> np.ndarray:
    return np.cos(np.deg2rad(np.asarray(lat, dtype=float)))


def grid_cell_area(lat: np.ndarray, dlat: float, dlon: float) -> np.ndarray:
    """Area (m2) of regular lat-lon cells centred on `lat`."""
    lat = np.asarray(lat, dtype=float)
    s = np.sin(np.deg2rad(lat + dlat / 2)) - np.sin(np.deg2rad(lat - dlat / 2))
    return EARTH_R ** 2 * np.deg2rad(dlon) * np.abs(s)


def weighted_mean(df: pd.DataFrame, cols: list[str], by: list[str], lat_col: str = "lat") -> pd.DataFrame:
    w = area_weight(df[lat_col])
    tmp = df[by].copy()
    tmp["_w"] = w
    for c in cols:
        tmp[c] = df[c].to_numpy() * w
    g = tmp.groupby(by, as_index=False).sum(numeric_only=True)
    for c in cols:
        g[c] = g[c] / g["_w"]
    return g.drop(columns="_w")


# --------------------------------------------------------------------------- units
def apply_transform(x, name: str | None):
    """Convert CMIP6 units to training units."""
    if name in (None, "none"):
        return x
    if name == "K_to_C":
        return x - 273.15
    if name == "kgm2s_to_mmday":
        return x * 86400.0
    if name == "Pa_to_hPa":
        return x / 100.0
    if name == "kgkg_to_gkg":
        return x * 1000.0
    if name.startswith("scale:"):
        return x * float(name.split(":")[1])
    raise ValueError(f"Unknown transform {name}")


def period_of_year(year: np.ndarray, cfg: dict) -> np.ndarray:
    out = np.full(np.shape(year), None, dtype=object)
    b0, b1 = cfg["baseline"]
    out[(year >= b0) & (year <= b1)] = "baseline"
    for name, (y0, y1) in cfg["periods"].items():
        m = (year >= y0) & (year <= y1) & (out == None)  # noqa: E711
        out[m] = name
    return out


def met_vars_needed(cfg: dict) -> list[str]:
    return sorted({p["var"] for p in cfg["predictors"].values() if p.get("kind") == "met"})


def emis_predictors(cfg: dict) -> dict:
    return {k: v for k, v in cfg["predictors"].items() if v.get("kind") == "emis"}
