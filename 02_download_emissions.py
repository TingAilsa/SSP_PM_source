#!/usr/bin/env python
"""
Step 2 - Download CMIP6 SSP gridded emissions (input4MIPs, IAM scenarios harmonised to
CEDS 2015, 0.5 deg, monthly) for the four SSPs and turn them into:

  emis_ts_<ssp>    : year, species, category, sector, region, emis_Tg_yr
                     CONUS-footprint annual totals by sector (for exploration)
  emis_ratio_<ssp> : period, cell_id, predictor, ratio
                     future-period / baseline (2015-2020) ratio for every emission
                     predictor in config (used to scale YOUR observed emission predictors)

Why ratios: IAM emissions are coarse and not identical to the inventory you trained on
(e.g. NEI, CEDS-0.1deg, EDGAR). Scaling the observed predictor by the scenario's relative
change keeps your training-data spatial detail and avoids inventory-to-inventory bias.
The baseline uses 2015-2020 of the same SSP file so the ratio is internally consistent.

Scenario source_ids (picked automatically, latest version):
  ssp126 IAMC-IMAGE-ssp126-*, ssp245 IAMC-MESSAGE-GLOBIOM-ssp245-*,
  ssp370 IAMC-AIM-ssp370-*,   ssp585 IAMC-REMIND-MAGPIE-ssp585-*

Usage
  python 02_download_emissions.py --search-only
  python 02_download_emissions.py
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from common import (SEC_PER_YEAR, assign_region, cell_index, emis_predictors, get_logger,
                    grid_cell_area, load_config, load_training_table, save_table)

log = get_logger("emis")


# --------------------------------------------------------------------------- ESGF search
def esgf_search(cfg: dict, variable_id: str, scenario: str) -> list[dict]:
    """Return file records [{'title','url','size'}] for the newest IAMC source_id of a scenario."""
    params = dict(project="input4MIPs", variable_id=variable_id, institution_id="IAMC",
                  type="File", latest="true", format="application/solr+json", limit=500)
    for node in cfg["emissions"]["esgf_index_nodes"]:
        try:
            r = requests.get(node, params=params, timeout=90)
            r.raise_for_status()
            docs = r.json()["response"]["docs"]
        except Exception as e:
            log.warning("ESGF node %s failed: %s", node, e)
            continue
        docs = [d for d in docs if any(scenario in s for s in _as_list(d.get("source_id", [])))]
        if not docs:
            continue
        srcs = sorted({_as_list(d["source_id"])[0] for d in docs}, key=_version_key)
        best = srcs[-1]
        out = {}
        for d in docs:
            if _as_list(d["source_id"])[0] != best:
                continue
            urls = [u.split("|")[0] for u in _as_list(d.get("url", [])) if "HTTPServer" in u]
            if urls:
                out.setdefault(d["title"], dict(title=d["title"], urls=[], size=d.get("size")))
                out[d["title"]]["urls"] += urls
        if out:
            log.info("%s %s -> %s (%d files) via %s", variable_id, scenario, best, len(out), node)
            return list(out.values())
    log.error("No files found for %s %s", variable_id, scenario)
    return []


def _as_list(x):
    return x if isinstance(x, list) else [x]


def _version_key(s: str):
    return [int(n) for n in re.findall(r"(\d+)-(\d+)$", s)[0]] if re.search(r"\d+-\d+$", s) else [0, 0]


def download(rec: dict, dest_dir: Path) -> Path | None:
    dest = dest_dir / rec["title"]
    if dest.exists() and (rec.get("size") is None or dest.stat().st_size == int(rec["size"])):
        return dest
    for url in rec["urls"]:
        try:
            log.info("downloading %s", url)
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 22):
                        f.write(chunk)
                tmp.rename(dest)
            return dest
        except Exception as e:
            log.warning("  failed (%s), trying next mirror", e)
    return None


# --------------------------------------------------------------------------- processing
def open_emission(paths: list[Path], cfg: dict) -> xr.DataArray:
    """Open file(s), subset to CONUS, return annual-mean flux (year, [sector], lat, lon)."""
    dom = cfg["domain"]
    parts = []
    for p in sorted(paths):
        ds = xr.open_dataset(p, use_cftime=True)
        name = [v for v in ds.data_vars if ds[v].ndim >= 3][0]
        da = ds[name]
        da = da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby("lon").sortby("lat")
        da = da.sel(lat=slice(dom["lat_min"], dom["lat_max"]), lon=slice(dom["lon_min"], dom["lon_max"]))
        parts.append(da.load())
    da = xr.concat(parts, "time") if len(parts) > 1 else parts[0]
    ann = da.groupby("time.year").mean("time")
    # some files hold only selected years (2015, 2020, 2030, ...); interpolate to every year
    yrs = np.arange(int(ann.year.min()), int(ann.year.max()) + 1)
    return ann.interp(year=yrs)


def sector_sum(da: xr.DataArray, sectors, cfg) -> xr.DataArray:
    if "sector" not in da.dims:
        return da
    if sectors in (None, "all"):
        return da.sum("sector")
    names = {int(k): v for k, v in cfg["anthro_sectors"].items()}
    idx = [i for i in range(da.sizes["sector"]) if names.get(i) in sectors]
    return da.isel(sector=idx).sum("sector")


def footprint(da: xr.DataArray, cells: pd.DataFrame) -> np.ndarray:
    """Boolean (lat, lon) mask of 0.5-deg cells that contain/are nearest to a training cell."""
    m = np.zeros((da.sizes["lat"], da.sizes["lon"]), bool)
    iy = np.abs(da.lat.values[None, :] - cells["lat"].to_numpy()[:, None]).argmin(1)
    ix = np.abs(da.lon.values[None, :] - cells["lon"].to_numpy()[:, None]).argmin(1)
    m[iy, ix] = True
    return m


def period_mean(series: xr.DataArray, y0: int, y1: int) -> xr.DataArray:
    yrs = [y for y in series.year.values if y0 <= y <= y1]
    if not yrs:  # period outside file coverage -> use nearest year
        yrs = [int(series.year.values[np.abs(series.year.values - (y0 + y1) / 2).argmin()])]
    return series.sel(year=yrs).mean("year")


def ratios_for_predictor(flux: xr.DataArray, cells, cfg, pred: str) -> pd.DataFrame:
    """flux: (year, lat, lon) kg m-2 s-1 summed over requested sectors."""
    scale = cfg["emissions"]["ratio_scale"]
    lo, hi = cfg["emissions"]["ratio_cap"]
    dlat = float(np.diff(flux.lat.values).mean())
    dlon = float(np.diff(flux.lon.values).mean())
    area = xr.DataArray(grid_cell_area(flux.lat.values, dlat, dlon), dims="lat", coords={"lat": flux.lat})
    mass = flux * area  # kg s-1 per grid cell
    fp = xr.DataArray(footprint(flux, cells), dims=("lat", "lon"), coords={"lat": flux.lat, "lon": flux.lon})
    lat2, lon2 = np.meshgrid(flux.lat.values, flux.lon.values, indexing="ij")
    reg = xr.DataArray(assign_region(lat2, lon2), dims=("lat", "lon"), coords=fp.coords)

    base = period_mean(mass, 2015, 2020)  # same-scenario harmonised baseline
    rows = []
    iy = np.abs(flux.lat.values[None, :] - cells["lat"].to_numpy()[:, None]).argmin(1)
    ix = np.abs(flux.lon.values[None, :] - cells["lon"].to_numpy()[:, None]).argmin(1)
    for pname, (y0, y1) in [("baseline", (2015, 2020)), *cfg["periods"].items()]:
        fut = period_mean(mass, y0, y1)
        if scale == "cell":
            r = xr.where(base > 0, fut / base, 1.0).values[iy, ix]
        elif scale == "region":
            rmap = {}
            for rg in np.unique(reg.values[fp.values]):
                m = fp & (reg == rg)
                b = float(base.where(m).sum())
                rmap[rg] = float(fut.where(m).sum()) / b if b > 0 else 1.0
            r = cells["region"].map(rmap).fillna(1.0).to_numpy()
        else:  # conus
            b = float(base.where(fp).sum())
            r = np.full(len(cells), float(fut.where(fp).sum()) / b if b > 0 else 1.0)
        rows.append(pd.DataFrame(dict(period=pname, cell_id=cells["cell_id"].to_numpy(),
                                      predictor=pred, ratio=np.clip(r, lo, hi))))
    return pd.concat(rows, ignore_index=True)


def sector_totals(ann: xr.DataArray, cells, cfg, species, category) -> pd.DataFrame:
    dlat = float(np.diff(ann.lat.values).mean())
    dlon = float(np.diff(ann.lon.values).mean())
    area = xr.DataArray(grid_cell_area(ann.lat.values, dlat, dlon), dims="lat", coords={"lat": ann.lat})
    fp = xr.DataArray(footprint(ann, cells), dims=("lat", "lon"), coords={"lat": ann.lat, "lon": ann.lon})
    tg = (ann * area).where(fp).sum(("lat", "lon")) * SEC_PER_YEAR / 1e9  # Tg/yr
    names = {int(k): v for k, v in cfg["anthro_sectors"].items()}
    df = tg.to_dataframe(name="emis_Tg_yr").reset_index()
    if "sector" in df:
        df["sector"] = df["sector"].map(lambda i: names.get(int(i), str(i)) if category == "anthro" else f"fire_{int(i)}")
    else:
        df["sector"] = "total"
    df["species"], df["category"], df["region"] = species, category, "CONUS"
    return df[["year", "species", "category", "sector", "region", "emis_Tg_yr"]]


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--search-only", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    scens = a.scenarios or cfg["scenarios"]
    raw = cfg["_out"] / "raw" / "emissions"
    raw.mkdir(parents=True, exist_ok=True)
    preds = emis_predictors(cfg)

    # species/category combos needed for predictors + exploration
    combos = {(s, c) for s in cfg["emissions"]["species"] for c in cfg["emissions"]["categories"]}
    combos |= {(p["species"], p.get("category", "anthro")) for p in preds.values()}

    cells = None if a.search_only else cell_index(load_training_table(cfg))
    for scen in scens:
        ts_parts, ratio_parts = [], []
        for species, cat in sorted(combos):
            vid = f"{species}-em-{cat}"
            recs = esgf_search(cfg, vid, scen)
            if a.search_only or not recs:
                for r in recs:
                    log.info("   %s", r["title"])
                continue
            files = [p for p in (download(r, raw) for r in recs) if p is not None]
            if not files:
                continue
            ann = open_emission(files, cfg)
            ts_parts.append(sector_totals(ann, cells, cfg, species, cat))
            for pname, p in preds.items():
                if p["species"] == species and p.get("category", "anthro") == cat:
                    flux = sector_sum(ann, p.get("sectors", "all"), cfg)
                    ratio_parts.append(ratios_for_predictor(flux, cells, cfg, pname))
            if not cfg["emissions"]["keep_raw_files"]:
                for f in files:
                    f.unlink()
        if ts_parts:
            p = save_table(pd.concat(ts_parts, ignore_index=True), cfg["_out"] / "tables" / f"emis_ts_{scen}")
            log.info("wrote %s", p.name)
        if ratio_parts:
            p = save_table(pd.concat(ratio_parts, ignore_index=True), cfg["_out"] / "tables" / f"emis_ratio_{scen}")
            log.info("wrote %s", p.name)


if __name__ == "__main__":
    main()
