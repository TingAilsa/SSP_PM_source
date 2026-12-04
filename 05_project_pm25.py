#!/usr/bin/env python
"""
Step 5 - Project source-specific PM2.5 under each SSP with your trained ML models.

For every GCM x SSP x period (x variant), observed 2010-2020 rows are moved into the future
with the delta method (see scenario_features.py) and passed through each source model.
Reporting the CHANGE relative to the model's own baseline prediction removes the ML model's
baseline error to first order.

Variants (config projection.variants):
  combined       climate + emissions change            -> headline projection
  climate_only   meteorology changes, emissions fixed  -> "climate penalty"
  emission_only  emissions change, meteorology fixed   -> policy/technology effect
  interaction    = combined - climate_only - emission_only (computed afterwards)

Outputs (<out_dir>/projections)
  proj_region           gcm, scenario, period, variant, source, region, season, base, fut, delta, delta_pct
  proj_cell_ensemble    scenario, period, source, cell_id, base, fut_mean, delta_mean, delta_sd,
                        agree_frac (share of GCMs with the ensemble-mean sign), n_gcm
  proj_uncertainty      period, source: scenario vs GCM variance shares (CONUS annual, combined)
  proj_attribution      scenario, period, source: climate / emission / interaction contributions
  proj_summary          CONUS annual table, ensemble mean [min, max]  (ready for a paper table)
"""
from __future__ import annotations

import argparse
import re
import time

import numpy as np
import pandas as pd

from common import cell_index, get_logger, load_config, load_training_table, save_table
from scenario_features import (build_future, check_predictor_mapping, emission_ratios, load_models,
                               met_change_factors, model_features, predict, sample_rows)

log = get_logger("project")
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def gcm_list(cfg):
    out = {}
    for p in sorted((cfg["_out"] / "tables").glob("gcm_clim_*")):
        m = re.match(r"gcm_clim_(.+)_(ssp\d+)\.(parquet|csv\.gz)$", p.name)
        if m:
            out.setdefault(m.group(2), []).append(m.group(1))
    return out


def aggregate(pred: dict, X: pd.DataFrame, w: np.ndarray) -> pd.DataFrame:
    """Area-weighted means by region x season (+CONUS, +ANN) of every source column."""
    df = pd.DataFrame(pred)
    srcs = list(df.columns)
    df["region"] = X["region"].to_numpy()
    df["season"] = X["month"].map(SEASON).to_numpy()
    df["_w"] = w
    for s in srcs:
        df[s] = df[s] * df["_w"]
    parts = []
    for reg_all in (False, True):
        for sea_all in (False, True):
            d = df.assign(region="CONUS") if reg_all else df
            d = d.assign(season="ANN") if sea_all else d
            g = d.groupby(["region", "season"])[srcs + ["_w"]].sum()
            parts.append(g[srcs].div(g["_w"], axis=0))
    out = pd.concat(parts).reset_index().melt(id_vars=["region", "season"], var_name="source", value_name="value")
    return out


def cell_means(pred: dict, X: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(pred)
    df["cell_id"] = X["cell_id"].to_numpy()
    return df.groupby("cell_id").mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--scenarios", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    outd = cfg["_out"] / "projections"
    pc = cfg["projection"]

    train = load_training_table(cfg)
    cells = cell_index(train)
    X = sample_rows(train, pc.get("rows_per_cell_month"), pc["random_state"]).reset_index(drop=True)
    log.info("using %d of %d observed rows (%d cells)", len(X), len(train), X.cell_id.nunique())
    w = np.cos(np.deg2rad(X["lat"].to_numpy()))

    models = load_models(cfg)
    if not models:
        raise SystemExit("No trained models found in paths.model_dir")
    feats = {s: model_features(cfg, m, list(X.columns)) for s, m in models.items()}
    check_predictor_mapping(cfg, set().union(*feats.values()))
    for s, f in feats.items():
        miss = [c for c in f if c not in X.columns]
        if miss:
            raise SystemExit(f"Model {s} needs columns missing from the training table: {miss}")

    def run(Xin):
        p = {s: predict(cfg, m, Xin, feats[s]) for s, m in models.items()}
        p["Total"] = np.sum([p[s] for s in models], axis=0)
        return p

    # ---- baseline (observed predictors)
    base_pred = run(X)
    base_reg = aggregate(base_pred, X, w).rename(columns={"value": "base"})
    base_cell = cell_means(base_pred, X)
    save_table(base_reg, outd / "proj_baseline_region")

    by_scen = gcm_list(cfg)
    scens = [s for s in (a.scenarios or cfg["scenarios"]) if s in by_scen]
    reg_rows, ens_rows = [], []
    for scen in scens:
        er = emission_ratios(cfg, scen)
        for per in cfg["periods"]:
            cell_stack = []
            variants = [v for v in pc["variants"]
                        if v == "combined" or per in pc.get("attribution_periods", list(cfg["periods"]))]
            for g in by_scen[scen]:
                t0 = time.time()
                met, _ = met_change_factors(cfg, g, scen)
                for var in variants:
                    Xf = build_future(cfg, X, met.get(per), er.get(per), var)
                    fp = run(Xf)
                    r = aggregate(fp, Xf, w).rename(columns={"value": "fut"})
                    r[["gcm", "scenario", "period", "variant"]] = g, scen, per, var
                    reg_rows.append(r)
                    if var == "combined":
                        cell_stack.append(cell_means(fp, Xf))
                log.info("%s %s %s done (%.1fs)", scen, per, g, time.time() - t0)
            # ensemble statistics at cell level (combined)
            arr = np.stack([c.reindex(base_cell.index).to_numpy() for c in cell_stack])  # (gcm, cell, src)
            d = arr - base_cell.to_numpy()[None]
            dm = d.mean(0)
            agree = (np.sign(d) == np.sign(dm)[None]).mean(0)
            for j, src in enumerate(base_cell.columns):
                ens_rows.append(pd.DataFrame(dict(
                    scenario=scen, period=per, source=src, cell_id=base_cell.index,
                    base=base_cell[src].to_numpy(), fut_mean=arr[:, :, j].mean(0), delta_mean=dm[:, j],
                    delta_sd=d[:, :, j].std(0), agree_frac=agree[:, j], n_gcm=arr.shape[0])))

    reg = pd.concat(reg_rows, ignore_index=True).merge(base_reg, on=["region", "season", "source"])
    reg["delta"] = reg["fut"] - reg["base"]
    reg["delta_pct"] = 100 * reg["delta"] / reg["base"].replace(0, np.nan)
    save_table(reg, outd / "proj_region")
    ens = pd.concat(ens_rows, ignore_index=True).merge(cells, on="cell_id")
    save_table(ens, outd / "proj_cell_ensemble")

    # ---- uncertainty decomposition (Hawkins & Sutton style, single member per GCM)
    c = reg[(reg.region == "CONUS") & (reg.season == "ANN") & (reg.variant == "combined")]
    unc = []
    for (per, src), g in c.groupby(["period", "source"]):
        mm = g.groupby("scenario").delta.mean()
        v_scen = mm.var(ddof=0)
        v_gcm = g.groupby("scenario").delta.var(ddof=0).mean()
        tot = v_scen + v_gcm
        unc.append(dict(period=per, source=src, var_scenario=v_scen, var_gcm=v_gcm,
                        frac_scenario=v_scen / tot if tot > 0 else np.nan,
                        frac_gcm=v_gcm / tot if tot > 0 else np.nan))
    pd.DataFrame(unc).to_csv(outd / "proj_uncertainty.csv", index=False)

    # ---- attribution (climate vs emissions)
    a_ = reg[(reg.region == "CONUS") & (reg.season == "ANN")]
    piv = a_.pivot_table(index=["scenario", "period", "source", "gcm"], columns="variant", values="delta")
    if {"combined", "climate_only", "emission_only"} <= set(piv.columns):
        piv = piv.dropna(subset=["climate_only", "emission_only"])
        piv["interaction"] = piv["combined"] - piv["climate_only"] - piv["emission_only"]
        att = piv.groupby(level=[0, 1, 2]).agg(["mean", "min", "max"])
        att.columns = [f"{v}_{s}" for v, s in att.columns]
        att.reset_index().to_csv(outd / "proj_attribution.csv", index=False)

    # ---- paper-ready summary
    s = c.groupby(["scenario", "period", "source"]).agg(
        base=("base", "first"), fut_mean=("fut", "mean"), delta_mean=("delta", "mean"),
        delta_min=("delta", "min"), delta_max=("delta", "max"), pct_mean=("delta_pct", "mean"),
        n_gcm=("gcm", "nunique")).reset_index()
    s["label"] = s.apply(lambda r: f"{r.delta_mean:+.2f} [{r.delta_min:+.2f}, {r.delta_max:+.2f}]", axis=1)
    s.to_csv(outd / "proj_summary.csv", index=False)
    log.info("CONUS annual change in µg/m3 (combined, ensemble mean):\n%s",
             s.pivot_table(index=["source"], columns=["scenario", "period"], values="delta_mean").round(2).to_string())


if __name__ == "__main__":
    main()
