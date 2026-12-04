#!/usr/bin/env python
"""
Step 6 - Figures for the projected source-specific PM2.5 (reads step-5 outputs).

  P1_composition_CONUS.png       stacked source contributions: baseline vs SSP x period (+ shares)
  P2_change_maps_<period>.png    ensemble-mean change maps, rows = source, cols = SSP (dots: >=80% agree)
  P3_change_by_period.png        CONUS change per source over time, ensemble mean + GCM range
  P4_regional_change_<period>    region x source % change heatmaps per SSP
  P5_attribution_<period>.png    climate vs emission vs interaction contributions
  P6_uncertainty.png             scenario vs GCM share of projection variance
  P7_seasonal_change_<period>    seasonal change per source
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import SCEN_COLORS, SCEN_LABELS, get_logger, load_config, load_table
from plotting import (DIVERGING, diverging_norm, map_axes, plot_cells, savefig, source_colors)

log = get_logger("viz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--agree", type=float, default=0.8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    pdir = cfg["_out"] / "projections"
    fdir = cfg["_out"] / "figures" / "projections"
    fdir.mkdir(parents=True, exist_ok=True)

    reg = load_table(pdir / "proj_region")
    ens = load_table(pdir / "proj_cell_ensemble")
    srcs = [s for s in cfg["sources"] if s in set(reg.source)]
    cols = source_colors(srcs)
    scens = [s for s in cfg["scenarios"] if s in set(reg.scenario)]
    periods = [p for p in cfg["periods"] if p in set(reg.period)]
    last = periods[-1]
    comb = reg[reg.variant == "combined"]
    conus = comb[(comb.region == "CONUS") & (comb.season == "ANN")]

    # ---------------- P1 composition
    base = conus.groupby("source").base.first()
    fut = conus.groupby(["scenario", "period", "source"]).fut.mean()
    tot_rng = conus[conus.source == "Total"].groupby(["scenario", "period"]).fut.agg(["min", "max"])
    labels = ["Baseline\n" + "-".join(map(str, cfg["baseline"]))]
    stacks = [base.reindex(srcs).to_numpy()]
    rng = [(np.nan, np.nan)]
    for scen in scens:
        for per in periods:
            labels.append(f"{SCEN_LABELS[scen]}\n{per}")
            stacks.append(fut.loc[(scen, per)].reindex(srcs).to_numpy())
            rng.append(tuple(tot_rng.loc[(scen, per)]))
    stacks = np.array(stacks)
    fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.62 * len(labels) + 2), 7.2), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1]))
    x = np.arange(len(labels))
    xpos = x + np.repeat(np.r_[0, np.arange(len(scens))], np.r_[1, [len(periods)] * len(scens)]) * 0.5
    for ax, data, ylab in [(axes[0], stacks, "PM2.5 (µg/m³)"),
                           (axes[1], 100 * stacks / stacks.sum(1, keepdims=True), "share of total (%)")]:
        bottom = np.zeros(len(labels))
        for j, s in enumerate(srcs):
            ax.bar(xpos, data[:, j], bottom=bottom, width=0.72, color=cols[s], edgecolor="white",
                   linewidth=1.0, label=s)
            bottom += data[:, j]
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    lo = np.array([r[0] for r in rng])
    hi = np.array([r[1] for r in rng])
    tot = stacks.sum(1)
    axes[0].errorbar(xpos[1:], tot[1:], yerr=[tot[1:] - lo[1:], hi[1:] - tot[1:]], fmt="none",
                     ecolor="#1f1f1f", elinewidth=1, capsize=2.5, label="GCM range (total)")
    for i in range(len(labels)):
        axes[0].text(xpos[i], tot[i] + 0.02 * tot.max() + (hi[i] - tot[i] if np.isfinite(hi[i]) else 0),
                     f"{tot[i]:.2f}", ha="center", fontsize=6.5, color="#6b6b6b")
    axes[1].set_xticks(xpos, labels, fontsize=7)
    axes[0].set_ylim(0, 1.12 * np.nanmax(np.where(np.isfinite(hi), hi, tot)))
    axes[0].legend(fontsize=7, ncol=len(srcs) + 1, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("CONUS area-weighted mean source contributions (ensemble mean; whiskers = GCM range of total)")
    savefig(fig, fdir / "P1_composition_CONUS.png")

    # ---------------- P2 maps
    show = srcs + ["Total"]
    for per in periods:
        e = ens[ens.period == per]
        fig = plt.figure(figsize=(3.2 * len(scens) + 1.2, 2.0 * len(show)))
        for i, s in enumerate(show):
            row_axes = []
            d_all = e[e.source == s]
            norm = diverging_norm(d_all.delta_mean.to_numpy())
            for j, scen in enumerate(scens):
                d = d_all[d_all.scenario == scen]
                ax = map_axes(fig, len(show), len(scens), i * len(scens) + j + 1)
                row_axes.append(ax)
                m = plot_cells(ax, d.lon, d.lat, d.delta_mean, DIVERGING, norm=norm,
                               stipple=(d.agree_frac >= a.agree).to_numpy())
                if i == 0:
                    ax.set_title(SCEN_LABELS[scen])
                if j == 0:
                    ax.text(-0.03, 0.5, s.replace("_", " "), transform=ax.transAxes, rotation=90,
                            ha="right", va="center", fontsize=9)
            fig.colorbar(m, ax=row_axes, shrink=0.8, label="Δ µg/m³", pad=0.01)
        fig.suptitle(f"Projected change in source-specific PM2.5, {per} {cfg['periods'][per]} vs baseline\n"
                     f"ensemble mean; dots = ≥{int(a.agree * 100)}% of GCMs agree on sign")
        savefig(fig, fdir / f"P2_change_maps_{per}.png")

    # ---------------- P3 change through time
    show = srcs + ["Total"]
    nc = 4
    nr = int(np.ceil(len(show) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.6 * nr), squeeze=False)
    mid = {p: np.mean(cfg["periods"][p]) for p in periods}
    for ax, s in zip(axes.flat, show):
        g = conus[conus.source == s]
        for k, scen in enumerate(scens):
            q = g[g.scenario == scen].groupby("period").delta.agg(["mean", "min", "max"]).reindex(periods)
            xx = np.array([mid[p] for p in periods]) + (k - len(scens) / 2) * 1.2
            ax.vlines(xx, q["min"], q["max"], color=SCEN_COLORS[scen], lw=1.2, alpha=0.6)
            ax.plot(xx, q["mean"], marker="o", ms=4, color=SCEN_COLORS[scen], label=SCEN_LABELS[scen])
        ax.axhline(0, color="#8a8a8a", lw=0.6)
        ax.set_title(s)
        ax.set_ylabel("Δ µg/m³")
    for ax in axes.flat[len(show):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6.5)
    fig.suptitle("CONUS annual change vs baseline: ensemble mean (dot) and GCM range (bar)")
    savefig(fig, fdir / "P3_change_by_period.png")

    # ---------------- P4 regional heatmaps
    for per in periods:
        r = comb[(comb.season == "ANN") & (comb.period == per)]
        rr = r.groupby(["scenario", "region", "source"]).delta_pct.mean().reset_index()
        norm = diverging_norm(rr.delta_pct.to_numpy(), q=100)
        regions = ["CONUS"] + sorted(x for x in rr.region.unique() if x != "CONUS")
        fig, axes = plt.subplots(1, len(scens), figsize=(2.9 * len(scens) + 1.4, 0.7 + 0.33 * len(regions)),
                                 sharey=True, squeeze=False)
        for ax, scen in zip(axes[0], scens):
            piv = rr[rr.scenario == scen].pivot(index="region", columns="source", values="delta_pct") \
                .reindex(index=regions, columns=srcs + ["Total"])
            im = ax.imshow(piv.values, cmap=DIVERGING, norm=norm, aspect="auto")
            for (i, j), v in np.ndenumerate(piv.values):
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6)
            ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=7)
            ax.grid(False)
            ax.set_title(SCEN_LABELS[scen])
        fig.colorbar(im, ax=axes[0].tolist(), label="% change", shrink=0.8)
        fig.suptitle(f"Regional % change in annual mean, {per}")
        savefig(fig, fdir / f"P4_regional_change_{per}.png")

    # ---------------- P5 attribution
    try:
        att = pd.read_csv(pdir / "proj_attribution.csv")
    except FileNotFoundError:
        att = None
    if att is not None:
        comp = [("climate_only_mean", "Climate", "#257de0"), ("emission_only_mean", "Emissions", "#f47230"),
                ("interaction_mean", "Interaction", "#9c9c9c")]
        for per in sorted(att.period.unique()):
            d = att[att.period == per]
            fig, axes = plt.subplots(1, len(scens), figsize=(3.2 * len(scens), 0.8 + 0.42 * (len(srcs) + 1)),
                                     sharey=True, sharex=True, squeeze=False)
            order = srcs + ["Total"]
            for ax, scen in zip(axes[0], scens):
                q = d[d.scenario == scen].set_index("source").reindex(order)
                y = np.arange(len(order))
                h = 0.26
                for k, (c, lab, col) in enumerate(comp):
                    ax.barh(y + (k - 1) * h, q[c], height=h * 0.92, color=col, label=lab)
                ax.scatter(q["combined_mean"], y, marker="D", s=22, color="#1f1f1f", zorder=3, label="Combined")
                ax.axvline(0, color="#8a8a8a", lw=0.6)
                ax.set_yticks(y, order)
                ax.invert_yaxis()
                ax.set_title(SCEN_LABELS[scen])
                ax.set_xlabel("Δ µg/m³ (CONUS)")
                ax.grid(axis="y", visible=False)
            h, l = axes[0, 0].get_legend_handles_labels()
            fig.legend(h, l, loc="outside right center", fontsize=7.5)
            fig.suptitle(f"What drives the change? {per}: climate-only vs emission-only runs")
            savefig(fig, fdir / f"P5_attribution_{per}.png")

    # ---------------- P6 uncertainty decomposition
    unc = pd.read_csv(pdir / "proj_uncertainty.csv")
    order = srcs + ["Total"]
    fig, axes = plt.subplots(1, len(periods), figsize=(3.4 * len(periods), 0.8 + 0.4 * len(order)),
                             sharey=True, squeeze=False)
    for ax, per in zip(axes[0], periods):
        q = unc[unc.period == per].set_index("source").reindex(order)
        y = np.arange(len(order))
        ax.barh(y, 100 * q.frac_scenario, color="#173C66", label="Scenario (SSP)")
        ax.barh(y, 100 * q.frac_gcm, left=100 * q.frac_scenario, color="#84b9f3", label="GCM")
        ax.set_yticks(y, order)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(per)
        ax.set_xlabel("% of projection variance")
        ax.grid(axis="y", visible=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside right center", fontsize=7.5)
    fig.suptitle("Uncertainty decomposition (one member per GCM; internal variability not separated)")
    savefig(fig, fdir / "P6_uncertainty.png")

    # ---------------- P7 seasonal change
    for per in periods:
        r = comb[(comb.region == "CONUS") & (comb.season != "ANN") & (comb.period == per)]
        seas = ["DJF", "MAM", "JJA", "SON"]
        nc = 4
        nr = int(np.ceil(len(order) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.3 * nr), squeeze=False, sharex=True)
        for ax, s in zip(axes.flat, order):
            g = r[r.source == s]
            for k, scen in enumerate(scens):
                q = g[g.scenario == scen].groupby("season").delta.agg(["mean", "min", "max"]).reindex(seas)
                xx = np.arange(4) + (k - (len(scens) - 1) / 2) * 0.16
                ax.vlines(xx, q["min"], q["max"], color=SCEN_COLORS[scen], lw=1, alpha=0.6)
                ax.plot(xx, q["mean"], "o", ms=4, color=SCEN_COLORS[scen], label=SCEN_LABELS[scen])
            ax.axhline(0, color="#8a8a8a", lw=0.6)
            ax.set_xticks(range(4), seas)
            ax.set_title(s)
        for ax in axes.flat[len(order):]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=6)
        fig.suptitle(f"Seasonal CONUS change, {per} (Δ µg/m³; dot = ensemble mean, bar = GCM range)")
        savefig(fig, fdir / f"P7_seasonal_change_{per}.png")
    log.info("figures in %s", fdir)


if __name__ == "__main__":
    main()
