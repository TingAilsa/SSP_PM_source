#!/usr/bin/env python
"""
Step 1 - Download CMIP6 meteorology for the historical + SSP experiments over CONUS
and reduce it to compact tables on YOUR training cells.

Sources
  pangeo  : raw CMIP6 monthly output, analysis-ready zarr on Google Cloud (anonymous).
            Catalog: https://storage.googleapis.com/cmip6/pangeo-cmip6.csv
  nexgddp : NASA NEX-GDDP-CMIP6, daily, 0.25 deg, already bias-corrected/downscaled
            (s3://nex-gddp-cmip6, anonymous). Only tas/tasmax/tasmin/pr/hurs/huss/sfcWind/rsds/rlds.

Outputs (in <out_dir>/tables)
  gcm_clim_<model>_<ssp>   : cell_id, period, month, <vars>   period-by-calendar-month climatology
                             (period = baseline|near|mid|long, raw CMIP6 units)
  gcm_ts_<model>_<ssp>     : region, year, <vars>  area-weighted annual means (CONUS + regions)
  cmip6_inventory.csv      : availability matrix (model x experiment x variable)

The historical experiment ends in 2014, so the 2010-2020 baseline is built from
historical 2010-2014 + the respective SSP 2015-2020 (SSPs barely differ before 2020).

Usage
  python 01_download_cmip6.py --inventory-only
  python 01_download_cmip6.py                       # all models/scenarios in config
  python 01_download_cmip6.py --models MRI-ESM2-0 --scenarios ssp245 ssp585
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from common import (area_weight, cell_index, get_logger, load_config, load_training_table,
                    met_vars_needed, period_of_year, save_table, table_exists)

log = get_logger("cmip6")
NEX_VARS = {"tas", "tasmax", "tasmin", "pr", "hurs", "huss", "sfcWind", "rsds", "rlds"}


# --------------------------------------------------------------------------- grid helpers
def standardise(ds: xr.Dataset | xr.DataArray, dom: dict):
    """Rename coords, convert lon to -180..180, sort, subset CONUS + buffer."""
    ren = {k: v for k, v in {"latitude": "lat", "longitude": "lon", "nav_lat": "lat", "nav_lon": "lon"}.items()
           if k in ds.coords or k in ds.dims}
    ds = ds.rename(ren)
    if ds["lat"].ndim != 1 or ds["lon"].ndim != 1:
        raise ValueError("Curvilinear grid - regrid first (e.g. xESMF) or drop this model.")
    ds = ds.assign_coords(lon=((ds["lon"] + 180) % 360) - 180).sortby("lon").sortby("lat")
    b = dom["buffer_deg"]
    ds = ds.sel(lat=slice(dom["lat_min"] - b, dom["lat_max"] + b),
                lon=slice(dom["lon_min"] - b, dom["lon_max"] + b))
    drop = [c for c in ds.coords if c not in ("time", "lat", "lon")]
    return ds.drop_vars(drop, errors="ignore")


def to_cells(da: xr.DataArray, cells: pd.DataFrame) -> xr.DataArray:
    """Bilinear interpolation to cell centres; nearest-neighbour where bilinear is NaN."""
    lat = xr.DataArray(cells["lat"].to_numpy(), dims="cell")
    lon = xr.DataArray(cells["lon"].to_numpy(), dims="cell")
    out = da.interp(lat=lat, lon=lon, method="linear")
    if bool(out.isnull().any()):
        out = out.fillna(da.sel(lat=lat, lon=lon, method="nearest"))
    return out


def reduce_series(da: xr.DataArray, cells: pd.DataFrame, cfg: dict, var: str):
    """Monthly/daily CONUS series -> (clim table, annual regional ts table)."""
    years = da["time"].dt.year
    per = xr.DataArray(period_of_year(years.values, cfg), dims="time")
    clim_parts = []
    for p in ["baseline", *cfg["periods"].keys()]:
        sel = da.isel(time=np.where(per.values == p)[0])
        if sel.sizes["time"] == 0:
            continue
        c = sel.groupby("time.month").mean("time").load()
        c = to_cells(c, cells)  # (month, cell)
        df = pd.DataFrame(c.values.T, columns=c["month"].values)
        df["cell_id"] = cells["cell_id"].to_numpy()
        df = df.melt(id_vars="cell_id", var_name="month", value_name=var)
        df["period"] = p
        clim_parts.append(df)
    clim = pd.concat(clim_parts, ignore_index=True)

    ann = to_cells(da.groupby("time.year").mean("time").load(), cells)  # (year, cell)
    w = area_weight(cells["lat"].to_numpy())
    rows = []
    groups = {"CONUS": np.ones(len(cells), bool)}
    groups.update({r: (cells["region"] == r).to_numpy() for r in cells["region"].unique()})
    for name, m in groups.items():
        vals = (ann.values[:, m] * w[m]).sum(1) / w[m].sum()
        rows.append(pd.DataFrame({"region": name, "year": ann["year"].values, var: vals}))
    return clim, pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- Pangeo
def pangeo_catalog(cfg: dict) -> pd.DataFrame:
    cache = cfg["_out"] / "raw" / "pangeo-cmip6.csv"
    if not cache.exists():
        log.info("Downloading Pangeo CMIP6 catalog (~100 MB, cached once)")
        pd.read_csv(cfg["cmip6"]["pangeo_catalog_csv"]).to_csv(cache, index=False)
    return pd.read_csv(cache)


def pangeo_inventory(cat: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    exps = ["historical", *cfg["scenarios"]]
    tabs = cfg["cmip6"]["variables"]
    rows = []
    for model in cfg["cmip6"]["models"]:
        for exp in exps:
            for var, tab in tabs.items():
                q = cat[(cat.source_id == model) & (cat.experiment_id == exp)
                        & (cat.variable_id == var) & (cat.table_id == tab)]
                rows.append(dict(model=model, experiment=exp, variable=var,
                                 n_members=q.member_id.nunique(),
                                 has_pref_member=cfg["cmip6"]["models"][model] in set(q.member_id)))
    inv = pd.DataFrame(rows)
    inv.to_csv(cfg["_out"] / "tables" / "cmip6_inventory.csv", index=False)
    piv = inv.pivot_table(index=["model", "variable"], columns="experiment", values="n_members", aggfunc="first")
    log.info("Availability (number of members):\n%s", piv.to_string())
    return inv


def pangeo_open(cat, model, exp, var, table, member) -> xr.DataArray | None:
    q = cat[(cat.source_id == model) & (cat.experiment_id == exp)
            & (cat.variable_id == var) & (cat.table_id == table)]
    if q.empty:
        return None
    if member in set(q.member_id):
        q = q[q.member_id == member]
    else:
        alt = sorted(q.member_id.unique())[0]
        log.warning("%s %s %s: member %s missing, using %s", model, exp, var, member, alt)
        q = q[q.member_id == alt]
    zstore = q.sort_values("version").iloc[-1]["zstore"]
    ds = xr.open_zarr(zstore, consolidated=True, storage_options={"token": "anon"}, use_cftime=True)
    return ds[var]


# --------------------------------------------------------------------------- NEX-GDDP
def nex_open(cfg, model, exp, var, member, years) -> xr.DataArray | None:
    import s3fs
    fs = s3fs.S3FileSystem(anon=True)
    base = f"{cfg['cmip6']['nexgddp_bucket'].replace('s3://', '')}/{model}/{exp}"
    if not fs.exists(f"{base}/{member}"):
        mems = [p.split("/")[-1] for p in fs.ls(base)] if fs.exists(base) else []
        if not mems:
            return None
        member = sorted(mems)[0]
    files = fs.glob(f"{base}/{member}/{var}/{var}_day_{model}_{exp}_{member}_*.nc")
    by_year: dict[int, str] = {}
    for f in sorted(files):  # later versions (_v1.1, _v1.2) sort last and win
        y = int(Path(f).stem.split("_")[6][:4])
        if y in years:
            by_year[y] = f
    if not by_year:
        return None
    parts = []
    for y in sorted(by_year):
        log.info("  NEX %s %s %s %d", model, exp, var, y)
        with fs.open(by_year[y]) as fh:
            ds = xr.open_dataset(fh, engine="h5netcdf", use_cftime=True)
            parts.append(standardise(ds[var], cfg["domain"]).load())
    return xr.concat(parts, "time")


# --------------------------------------------------------------------------- main
def needed_years(cfg) -> set[int]:
    yrs = set(range(cfg["baseline"][0], cfg["baseline"][1] + 1))
    for y0, y1 in cfg["periods"].values():
        yrs |= set(range(y0, y1 + 1))
    return yrs


def process(cfg, cells, model, member, scen, source, cat=None):
    out_clim = cfg["_out"] / "tables" / f"gcm_clim_{model}_{scen}"
    out_ts = cfg["_out"] / "tables" / f"gcm_ts_{model}_{scen}"
    yrs = needed_years(cfg)
    b0 = cfg["baseline"][0]
    clim_all, ts_all = None, None
    for var in met_vars_needed(cfg):
        table = cfg["cmip6"]["variables"].get(var, "Amon")
        try:
            if source == "pangeo":
                h = pangeo_open(cat, model, "historical", var, table, member)
                f = pangeo_open(cat, model, scen, var, table, member)
                if h is None or f is None:
                    log.warning("%s %s %s: not available - skipped", model, scen, var)
                    continue
                h = standardise(h, cfg["domain"])
                f = standardise(f, cfg["domain"])
                h = h.sel(time=(h.time.dt.year >= b0) & (h.time.dt.year <= 2014))
                f = f.sel(time=(f.time.dt.year >= 2015) & (f.time.dt.year <= 2100))
                da = xr.concat([h, f], "time")
            else:
                if var not in NEX_VARS:
                    log.warning("%s not in NEX-GDDP-CMIP6 - skipped", var)
                    continue
                h = nex_open(cfg, model, "historical", var, member, {y for y in yrs if y <= 2014})
                f = nex_open(cfg, model, scen, var, member, {y for y in yrs if y >= 2015})
                if h is None or f is None:
                    log.warning("%s %s %s: not available - skipped", model, scen, var)
                    continue
                da = xr.concat([h, f], "time")
            log.info("%s %s %s: reducing %d time steps", model, scen, var, da.sizes["time"])
            clim, ts = reduce_series(da, cells, cfg, var)
        except Exception as e:  # keep going for other variables/models
            log.error("%s %s %s failed: %s", model, scen, var, e)
            continue
        key_c, key_t = ["cell_id", "period", "month"], ["region", "year"]
        clim_all = clim if clim_all is None else clim_all.merge(clim, on=key_c, how="outer")
        ts_all = ts if ts_all is None else ts_all.merge(ts, on=key_t, how="outer")
    if clim_all is not None:
        p1 = save_table(clim_all, out_clim)
        p2 = save_table(ts_all, out_ts)
        log.info("wrote %s and %s", p1.name, p2.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--source", choices=["pangeo", "nexgddp"])
    ap.add_argument("--inventory-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    source = a.source or cfg["cmip6"]["source"]
    models = a.models or list(cfg["cmip6"]["models"])
    scens = a.scenarios or cfg["scenarios"]

    cat = pangeo_catalog(cfg) if source == "pangeo" else None
    if source == "pangeo":
        pangeo_inventory(cat, cfg)
    if a.inventory_only:
        return

    cells = cell_index(load_training_table(cfg))
    log.info("%d training cells", len(cells))
    for model in models:
        member = cfg["cmip6"]["models"].get(model, "r1i1p1f1")
        for scen in scens:
            if table_exists(cfg["_out"] / "tables" / f"gcm_clim_{model}_{scen}") and not a.overwrite:
                log.info("%s %s exists - skip (use --overwrite)", model, scen)
                continue
            process(cfg, cells, model, member, scen, source, cat)


if __name__ == "__main__":
    main()
