#!/usr/bin/env python
"""
Step 3 - Explore the SSP meteorology and emission trajectories over CONUS.

Reads the tables written by steps 1-2 and produces (in <out_dir>/figures/explore and tables):
  explore_inventory.csv          which model x scenario tables exist
  explore_met_change_summary.csv CONUS-mean change by var x SSP x period (ensemble mean/min/max)
  met_timeseries_CONUS.png       annual anomalies vs 2010-2020, ensemble mean + model range, per SSP
  met_timeseries_regions_<var>   same by region
  met_change_maps_<period>.png   ensemble-mean change maps (rows var, cols SSP)
  met_seasonal_change_<period>   change by calendar month (CONUS mean)
  model_spread_dT_dP_<period>    each model's CONUS dT vs dP (helps pick a model subset)
  emis_trajectories.png          CONUS totals by species and SSP
  emis_sectors_<species>.png     sector composition per SSP
"""
from __future__ import annotations

import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (SCEN_COLORS, SCEN_LABELS, cell_index, get_logger, load_config, load_table,
                    load_training_table, met_vars_needed)
from plotting import DIVERGING, diverging_norm, map_axes, plot_cells, savefig

log = get_logger("explore")
RELATIVE_VARS = {"pr", "sfcWind", "bldep"}  # shown as % change


def find_tables(cfg, prefix):
    out = {}
    for p in sorted((cfg["_out"] / "tables").glob(f"{prefix}_*")):
        m = re.match(rf"{prefix}_(.+)_(ssp\d+)\.(parquet|csv\.gz)$", p.name)
        if m:
            out[(m.group(1), m.group(2))] = p
    return out


def change(fut, base, var):
    return 100 * (fut - base) / np.where(np.abs(base) > 1e-12, base, np.nan) if var in RELATIVE_VARS else fut - base


def unit_label(var):
    return f"Δ{var} (%)" if var in RELATIVE_VARS else f"Δ{var}"


# --------------------------------------------------------------------------- meteorology
def met_timeseries(cfg, ts_tabs, fig_dir):
    frames = []
    for (model, scen), p in ts_tabs.items():
        d = load_table(p)
        d["model"], d["scenario"] = model, scen
        frames.append(d)
    ts = pd.concat(frames, ignore_index=True)
    vars_ = [v for v in met_vars_needed(cfg) if v in ts.columns]
    b0, b1 = cfg["baseline"]
    base = ts[(ts.year >= b0) & (ts.year <= b1)].groupby(["model", "scenario", "region"])[vars_].mean()
    ts = ts.set_index(["model", "scenario", "region"])
    for v in vars_:
        ts[f"anom_{v}"] = change(ts[v], base[v].reindex(ts.index), v)
    ts = ts.reset_index()

    def panel(ax, d, v):
        for scen in cfg["scenarios"]:
            s = d[d.scenario == scen]
            if s.empty:
                continue
            g = s.groupby("year")[f"anom_{v}"]
            mu, lo, hi = g.mean(), g.min(), g.max()
            # 5-yr running mean on the ensemble mean keeps the trend legible
            ax.fill_between(mu.index, lo.rolling(5, center=True, min_periods=1).mean(),
                            hi.rolling(5, center=True, min_periods=1).mean(),
                            color=SCEN_COLORS[scen], alpha=0.15, linewidth=0)
            ax.plot(mu.index, mu.rolling(5, center=True, min_periods=1).mean(), color=SCEN_COLORS[scen],
                    label=f"{SCEN_LABELS.get(scen, scen)} (n={s.model.nunique()})")
        ax.axhline(0, color="#8a8a8a", lw=0.6)

    n = len(vars_)
    nc = 3
    nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 2.8 * nr), squeeze=False)
    for ax, v in zip(axes.flat, vars_):
        panel(ax, ts[ts.region == "CONUS"], v)
        ax.set_title(v)
        ax.set_ylabel(unit_label(v))
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"CMIP6 CONUS annual anomaly vs {b0}-{b1}: ensemble mean (5-yr smoothed) and model range")
    savefig(fig, fig_dir / "met_timeseries_CONUS.png")

    regions = [r for r in ts.region.unique() if r != "CONUS"]
    for v in vars_:
        nc = 3
        nr = int(np.ceil(len(regions) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4 * nc, 2.5 * nr), squeeze=False, sharex=True, sharey=True)
        for ax, r in zip(axes.flat, regions):
            panel(ax, ts[ts.region == r], v)
            ax.set_title(r)
        for ax in axes.flat[len(regions):]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=6)
        fig.suptitle(f"{unit_label(v)} vs {b0}-{b1} by region")
        savefig(fig, fig_dir / f"met_timeseries_regions_{v}.png")
    return ts


def met_clim(cfg, clim_tabs, cells, fig_dir, tab_dir):
    frames = []
    for (model, scen), p in clim_tabs.items():
        d = load_table(p)
        d["model"], d["scenario"] = model, scen
        frames.append(d)
    cl = pd.concat(frames, ignore_index=True)
    vars_ = [v for v in met_vars_needed(cfg) if v in cl.columns]
    base = cl[cl.period == "baseline"].drop(columns="period")
    key = ["model", "scenario", "cell_id", "month"]
    summary = []
    for per in cfg["periods"]:
        fut = cl[cl.period == per].drop(columns="period")
        m = fut.merge(base, on=key, suffixes=("", "_b"))
        for v in vars_:
            m[f"d_{v}"] = change(m[v], m[f"{v}_b"], v)
        m = m.merge(cells, on="cell_id")
        w = np.cos(np.deg2rad(m["lat"]))
        # ---- CONUS summary by model (annual)
        for v in vars_:
            tmp = m.assign(_w=w, _x=m[f"d_{v}"] * w).groupby(["model", "scenario"])[["_x", "_w"]].sum()
            by_model = (tmp["_x"] / tmp["_w"]).rename("d").reset_index()
            for scen, g in by_model.groupby("scenario"):
                summary.append(dict(var=v, scenario=scen, period=per, ens_mean=g.d.mean(),
                                    ens_min=g.d.min(), ens_max=g.d.max(), n_models=len(g),
                                    units="%" if v in RELATIVE_VARS else "abs"))
        # ---- maps: annual ensemble mean change; stipple where >= 80% of models agree on sign
        ann = m.groupby(["model", "scenario", "cell_id"])[[f"d_{v}" for v in vars_]].mean().reset_index()
        scens = [s for s in cfg["scenarios"] if s in set(ann.scenario)]
        fig = plt.figure(figsize=(3.2 * len(scens) + 1.2, 2.0 * len(vars_)))
        for i, v in enumerate(vars_):
            row_axes = []
            allv = ann[f"d_{v}"].to_numpy()
            norm = diverging_norm(allv)
            for j, scen in enumerate(scens):
                a = ann[ann.scenario == scen]
                g = a.groupby("cell_id")[f"d_{v}"]
                mu = g.mean()
                agree = g.apply(lambda x: max((x > 0).mean(), (x < 0).mean()) >= 0.8)
                c = cells.set_index("cell_id").loc[mu.index]
                ax = map_axes(fig, len(vars_), len(scens), i * len(scens) + j + 1)
                row_axes.append(ax)
                mesh = plot_cells(ax, c.lon, c.lat, mu.values, DIVERGING, norm=norm, stipple=agree.values)
                if i == 0:
                    ax.set_title(SCEN_LABELS.get(scen, scen))
            fig.colorbar(mesh, ax=row_axes, shrink=0.8, label=unit_label(v), pad=0.01)
        fig.suptitle(f"Ensemble-mean change, {per} {cfg['periods'][per]} vs baseline "
                     f"(dots: >=80% of models agree on sign)")
        savefig(fig, fig_dir / f"met_change_maps_{per}.png")
        # ---- seasonal cycle of change (CONUS mean)
        mon = m.assign(_w=w)
        fig, axes = plt.subplots(1, len(vars_), figsize=(3.0 * len(vars_), 2.6), squeeze=False)
        for ax, v in zip(axes[0], vars_):
            t = mon.assign(_x=mon[f"d_{v}"] * mon["_w"]).groupby(["scenario", "model", "month"])[["_x", "_w"]].sum()
            t = (t["_x"] / t["_w"]).groupby(["scenario", "month"]).mean().reset_index(name="d")
            for scen in scens:
                s = t[t.scenario == scen]
                ax.plot(s.month, s.d, color=SCEN_COLORS[scen], marker="o", ms=3, label=SCEN_LABELS[scen])
            ax.axhline(0, color="#8a8a8a", lw=0.6)
            ax.set_xticks(range(1, 13))
            ax.set_xticklabels("JFMAMJJASOND")
            ax.set_title(unit_label(v))
        axes[0, 0].legend(fontsize=6)
        fig.suptitle(f"Seasonal cycle of CONUS-mean change, {per}")
        savefig(fig, fig_dir / f"met_seasonal_change_{per}.png")
        # ---- model spread dT vs dP
        if {"tas", "pr"} <= set(vars_):
            d = m.assign(_w=w, _t=m["d_tas"] * w, _p=m["d_pr"] * w).groupby(["model", "scenario"])[["_t", "_p", "_w"]].sum()
            d = pd.DataFrame({"dT": d["_t"] / d["_w"], "dP": d["_p"] / d["_w"]}).reset_index()
            fig, ax = plt.subplots(figsize=(5.2, 4))
            for scen in scens:
                s = d[d.scenario == scen]
                ax.scatter(s.dT, s.dP, s=36, color=SCEN_COLORS[scen], edgecolor="white", linewidth=1,
                           label=SCEN_LABELS[scen], zorder=3)
            for _, r in d[d.scenario == scens[-1]].iterrows():
                ax.annotate(r.model, (r.dT, r.dP), fontsize=6, color="#6b6b6b", xytext=(3, 2),
                            textcoords="offset points")
            ax.set_xlabel("ΔT CONUS (K)")
            ax.set_ylabel("ΔP CONUS (%)")
            ax.set_title(f"Model spread, {per}: pick models spanning the corners")
            ax.legend(fontsize=7)
            savefig(fig, fig_dir / f"model_spread_dT_dP_{per}.png")
    sm = pd.DataFrame(summary)
    sm.to_csv(tab_dir / "explore_met_change_summary.csv", index=False)
    log.info("CONUS-mean change summary:\n%s",
             sm.pivot_table(index=["var", "period"], columns="scenario", values="ens_mean").round(2).to_string())


# --------------------------------------------------------------------------- emissions
def emissions(cfg, fig_dir):
    frames = []
    for scen in cfg["scenarios"]:
        try:
            d = load_table(cfg["_out"] / "tables" / f"emis_ts_{scen}")
        except FileNotFoundError:
            continue
        d["scenario"] = scen
        frames.append(d)
    if not frames:
        log.warning("No emission tables - run step 2")
        return
    e = pd.concat(frames, ignore_index=True)
    tot = e.groupby(["scenario", "species", "category", "year"], as_index=False)["emis_Tg_yr"].sum()
    combos = tot[["species", "category"]].drop_duplicates().sort_values(["category", "species"]).values.tolist()
    nc = 4
    nr = int(np.ceil(len(combos) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.5 * nr), squeeze=False)
    for ax, (sp, cat) in zip(axes.flat, combos):
        for scen in cfg["scenarios"]:
            s = tot[(tot.scenario == scen) & (tot.species == sp) & (tot.category == cat)]
            ax.plot(s.year, s.emis_Tg_yr, color=SCEN_COLORS[scen], label=SCEN_LABELS[scen])
        ax.set_title(f"{sp} ({cat})")
        ax.set_ylabel("Tg / yr")
        ax.set_ylim(bottom=0)
    for ax in axes.flat[len(combos):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("SSP emissions over the CONUS footprint (input4MIPs, harmonised to CEDS 2015)")
    savefig(fig, fig_dir / "emis_trajectories.png")

    from plotting import CATEGORICAL
    an = e[e.category == "anthro"]
    sectors = list(dict.fromkeys(cfg["anthro_sectors"].values()))
    cols = {s: CATEGORICAL[i] for i, s in enumerate(sectors)}
    for sp in an.species.unique():
        fig, axes = plt.subplots(1, len(cfg["scenarios"]), figsize=(3.4 * len(cfg["scenarios"]), 2.8),
                                 sharey=True, squeeze=False)
        for ax, scen in zip(axes[0], cfg["scenarios"]):
            s = an[(an.species == sp) & (an.scenario == scen)].pivot_table(
                index="year", columns="sector", values="emis_Tg_yr", aggfunc="sum").reindex(columns=sectors).fillna(0)
            if s.empty:
                continue
            ax.stackplot(s.index, s.T.values, colors=[cols[c] for c in s.columns], labels=s.columns,
                         edgecolor="white", linewidth=0.5)
            ax.set_title(SCEN_LABELS[scen])
        axes[0, 0].set_ylabel(f"{sp} Tg / yr")
        axes[0, -1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1))
        fig.suptitle(f"{sp} anthropogenic emissions by sector")
        savefig(fig, fig_dir / f"emis_sectors_{sp}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    fig_dir = cfg["_out"] / "figures" / "explore"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir = cfg["_out"] / "tables"

    clim_tabs, ts_tabs = find_tables(cfg, "gcm_clim"), find_tables(cfg, "gcm_ts")
    inv = pd.DataFrame([dict(model=m, scenario=s) for m, s in clim_tabs]).assign(available=1)
    if inv.empty:
        log.warning("No CMIP6 tables found - run step 1")
    else:
        piv = inv.pivot_table(index="model", columns="scenario", values="available", fill_value=0)
        piv.to_csv(tab_dir / "explore_inventory.csv")
        log.info("Model x scenario availability:\n%s", piv.to_string())
        cells = cell_index(load_training_table(cfg))
        met_timeseries(cfg, ts_tabs, fig_dir)
        met_clim(cfg, clim_tabs, cells, fig_dir, tab_dir)
    emissions(cfg, fig_dir)
    log.info("figures in %s", fig_dir)


if __name__ == "__main__":
    main()
