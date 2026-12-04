#!/usr/bin/env python
"""
Create a SYNTHETIC demo dataset so steps 3-6 can be run end-to-end without downloads:
  demo/training_table          fake 2010-2020 monthly predictors + 6 source contributions on a 1-deg grid
  demo/models/<source>.joblib  HistGradientBoosting models trained on it
  demo/out/tables/...          fake gcm_clim / gcm_ts / emis_ratio / emis_ts tables (3 fake GCMs)
  demo_config.yaml             config pointing at the above (figures are watermarked as synthetic)

Run:  python make_demo_data.py && for s in 03 04 05 06; do python ${s}_*.py --config demo_config.yaml; done
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor

from common import assign_region, save_table

rng = np.random.default_rng(0)
root = Path("demo")
(root / "models").mkdir(parents=True, exist_ok=True)
tabs = root / "out" / "tables"
tabs.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(open("config.yaml"))
cfg["demo"] = True
cfg["paths"] = dict(out_dir=str(root / "out"), training_table=str(root / "training_table.parquet"),
                    model_dir=str(root / "models"))
cfg["premodel"] = dict(adversarial_sample=4000, mess_sample=15000)
cfg["projection"]["rows_per_cell_month"] = 3

# ---------------------------------------------------------------- cells
lat, lon = np.meshgrid(np.arange(25.5, 49.6, 1.0), np.arange(-124.5, -66.4, 1.0), indexing="ij")
lat, lon = lat.ravel(), lon.ravel()
reg = assign_region(lat, lon)
keep = (reg != "Other") & ~((lat < 30) & (lon < -98)) & ~((lat < 29) & (lon > -80)) & ~((lat > 46) & (lon > -82))
cells = pd.DataFrame(dict(cell_id=np.arange(keep.sum()), lat=lat[keep], lon=lon[keep]))
n = len(cells)
elev = np.clip(2200 * np.exp(-((cells.lon + 108) / 9) ** 2) + rng.normal(0, 120, n), 0, None).to_numpy()
east = ((cells.lon + 125) / 59).to_numpy()
urban = rng.gamma(1.2, 1.0, n) * (0.4 + east)

# ---------------------------------------------------------------- training table
years, months = np.arange(2010, 2021), np.arange(1, 13)
idx = pd.MultiIndex.from_product([cells.cell_id, years, months], names=["cell_id", "year", "month"])
df = idx.to_frame(index=False).merge(cells, on="cell_id")
N = len(df)
c = df.cell_id.to_numpy()
season = np.cos(2 * np.pi * (df.month - 7) / 12)
df["temp_2m"] = 30 - 0.75 * (df.lat - 25) - elev[c] / 180 + 11 * season + rng.normal(0, 1.5, N)
df["tmax_2m"] = df.temp_2m + 7 + rng.normal(0, 1, N)
df["precip"] = rng.gamma(2, 1.0 + 1.6 * east[c] - 0.4 * season * (df.lon < -115))
df["rh"] = np.clip(45 + 30 * east[c] + rng.normal(0, 7, N), 5, 100)
df["wind_speed"] = rng.gamma(4, 0.9, N)
df["pblh"] = np.clip(600 + 450 * season + 300 * (1 - east[c]) + rng.normal(0, 120, N), 80, None)
df["surf_pressure"] = 1013 - elev[c] / 8.5 + rng.normal(0, 3, N)
trend = 1 - 0.05 * (df.year - 2010)
df["so2_emis"] = urban[c] * rng.lognormal(0, 0.4, N) * trend * (0.5 + east[c])
df["nox_traffic"] = urban[c] * rng.lognormal(0, 0.3, N) * (1 - 0.03 * (df.year - 2010))
df["nh3_emis"] = rng.gamma(2, 1, n)[c] * (1 + 0.4 * season)
df["bc_emis"] = urban[c] * rng.lognormal(0, 0.3, N) * 0.3
df["fire_oc"] = rng.lognormal(-2, 1.5, N) * (1 - east[c]) * (1 + season)
df["elevation"] = elev[c]

T, P, RH, WS, PB = df.temp_2m, df.precip, df.rh, df.wind_speed, df.pblh
df["Secondary_sulfate"] = 1.2 * df.so2_emis * (1 + 0.03 * T) * (RH / 70) / (1 + 0.15 * P) + rng.normal(0, 0.2, N)
df["Secondary_nitrate"] = 0.6 * df.nox_traffic * df.nh3_emis * np.exp(-0.06 * T) * (RH / 70) / (WS / 3) + rng.normal(0, 0.2, N)
df["Traffic"] = 1.5 * df.nox_traffic * 800 / PB / (WS / 3) + rng.normal(0, 0.15, N)
df["Biomass_burning"] = 3.0 * df.fire_oc * np.exp(0.05 * (df.tmax_2m - 25)) / (1 + 0.3 * P) + rng.normal(0, 0.1, N)
df["Industrial"] = 0.8 * df.bc_emis * 900 / PB + rng.normal(0, 0.1, N)
df["Dust"] = 0.4 * (1 - east[c]) * WS * np.exp(-0.3 * P) * (1 + 0.02 * T) + rng.normal(0, 0.1, N)
for s in cfg["sources"]:
    df[s] = df[s].clip(lower=0)
save_table(df, root / "training_table")

feats = [p for p in cfg["predictors"] if p in df.columns]
for s in cfg["sources"]:
    m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, random_state=0)
    m.fit(df[feats], df[s])
    joblib.dump(m, root / "models" / f"{s}.joblib")
    print(f"trained {s}: R2(train)={m.score(df[feats], df[s]):.2f}")

# ---------------------------------------------------------------- fake GCM tables (raw CMIP6 units)
warm = {"ssp126": [0.8, 1.1, 1.2], "ssp245": [0.9, 1.6, 2.6], "ssp370": [0.9, 1.9, 4.0], "ssp585": [1.0, 2.3, 5.0]}
obs_clim = df.groupby(["cell_id", "month"])[["temp_2m", "tmax_2m", "precip", "rh", "wind_speed", "pblh", "surf_pressure"]].mean()
gcms = {"DemoGCM-A": (1.0, -1.0), "DemoGCM-B": (1.3, 0.8), "DemoGCM-C": (0.8, 0.0)}  # sensitivity, bias
for scen, wv in warm.items():
    for g, (sens, bias) in gcms.items():
        parts = []
        for per, dT in zip(["baseline", "near", "mid", "long"], [0.0, *wv]):
            d = obs_clim.copy()
            dTc = dT * sens * (1 + 0.25 * (d.index.get_level_values(0).map(cells.set_index("cell_id").lat) - 37) / 12)
            out = pd.DataFrame(index=d.index)
            out["tas"] = d.temp_2m + 273.15 + bias + dTc
            out["tasmax"] = d.tmax_2m + 273.15 + bias + 1.1 * dTc
            out["pr"] = d.precip / 86400 * (1 + 0.02 * dTc * (1 if g != "DemoGCM-B" else -0.5)) * (1.15 if bias > 0 else 0.9)
            out["hurs"] = d.rh - 0.6 * dTc + bias
            out["sfcWind"] = d.wind_speed * (1 - 0.01 * dTc)
            out["ps"] = d.surf_pressure * 100 + 30 * bias
            if g != "DemoGCM-C":  # one GCM without boundary-layer depth
                out["bldep"] = d.pblh * (1 + 0.025 * dTc) * (1.1 + 0.05 * bias)
            out["period"] = per
            parts.append(out.reset_index())
        save_table(pd.concat(parts, ignore_index=True), tabs / f"gcm_clim_{g}_{scen}")
        yrs = np.arange(2010, 2101)
        frac = np.clip((yrs - 2015) / 85, 0, None)
        ts_parts = []
        for r in ["CONUS", *sorted(set(assign_region(cells.lat.to_numpy(), cells.lon.to_numpy())))]:
            noise = rng.normal(0, 0.25, len(yrs))
            dT = sens * wv[2] * frac ** 1.3 + noise
            ts_parts.append(pd.DataFrame(dict(region=r, year=yrs, tas=287 + bias + dT, tasmax=294 + bias + 1.1 * dT,
                                              pr=3e-5 * (1 + 0.015 * dT + rng.normal(0, .03, len(yrs))),
                                              hurs=65 - 0.6 * dT, sfcWind=3.6 * (1 - 0.01 * dT),
                                              ps=98000 + 30 * bias + rng.normal(0, 10, len(yrs)),
                                              **({"bldep": 700 * (1 + 0.02 * dT)} if g != "DemoGCM-C" else {}))))
        save_table(pd.concat(ts_parts, ignore_index=True), tabs / f"gcm_ts_{g}_{scen}")

# ---------------------------------------------------------------- fake emission tables
traj = {  # multiplicative factor at near/mid/long vs 2015-2020
    "ssp126": dict(SO2=[0.45, 0.2, 0.08], NOx=[0.55, 0.3, 0.15], NH3=[0.95, 0.85, 0.75], BC=[0.6, 0.35, 0.2], OC=[0.9, 0.7, 0.5]),
    "ssp245": dict(SO2=[0.6, 0.4, 0.25], NOx=[0.7, 0.5, 0.35], NH3=[1.05, 1.05, 1.0], BC=[0.75, 0.55, 0.4], OC=[1.0, 0.95, 0.85]),
    "ssp370": dict(SO2=[0.95, 0.9, 0.8], NOx=[0.95, 0.95, 0.9], NH3=[1.15, 1.3, 1.4], BC=[1.0, 1.0, 0.95], OC=[1.05, 1.1, 1.15]),
    "ssp585": dict(SO2=[0.55, 0.35, 0.2], NOx=[0.7, 0.55, 0.45], NH3=[1.1, 1.15, 1.2], BC=[0.7, 0.5, 0.35], OC=[1.0, 1.0, 1.0]),
}
pred_species = {p: s["species"] for p, s in cfg["predictors"].items() if s.get("kind") == "emis"}
base_tg = dict(SO2=2.5, NOx=8.0, NH3=3.5, BC=0.25, OC=0.6, NMVOC=9.0, CO=40.0)
sectors = list(cfg["anthro_sectors"].values())
for scen, tr in traj.items():
    tr = {**tr, "NMVOC": tr["NOx"], "CO": tr["NOx"]}
    rows = []
    for per, k in [("baseline", None), ("near", 0), ("mid", 1), ("long", 2)]:
        for p, sp in pred_species.items():
            f = 1.0 if k is None else tr[sp][k]
            rr = f * rng.normal(1, 0.08, n) if k is not None else np.ones(n)
            rows.append(pd.DataFrame(dict(period=per, cell_id=cells.cell_id, predictor=p, ratio=np.clip(rr, 0, 5))))
    save_table(pd.concat(rows, ignore_index=True), tabs / f"emis_ratio_{scen}")
    yrs = np.arange(2015, 2101)
    ts = []
    for sp, b in base_tg.items():
        f = np.interp(yrs, [2015, 2030, 2050, 2090], [1, *tr[sp]])
        shares = rng.dirichlet(np.ones(len(sectors)) * 2)
        for sec, sh in zip(sectors, shares):
            tilt = 1 + (0.3 if sec == "Agriculture" else -0.2) * (yrs - 2015) / 85
            ts.append(pd.DataFrame(dict(year=yrs, species=sp, category="anthro", sector=sec, region="CONUS",
                                        emis_Tg_yr=b * sh * f * tilt)))
        ts.append(pd.DataFrame(dict(year=yrs, species=sp, category="openburning", sector="total", region="CONUS",
                                    emis_Tg_yr=0.08 * b * np.interp(yrs, [2015, 2100], [1, tr["OC"][2]]))))
    save_table(pd.concat(ts, ignore_index=True), tabs / f"emis_ts_{scen}")

yaml.safe_dump(cfg, open("demo_config.yaml", "w"), sort_keys=False)
print(f"demo ready: {n} cells, {N} training rows -> run steps 03-06 with --config demo_config.yaml")
