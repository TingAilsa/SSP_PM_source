#!/usr/bin/env python
"""
Step 4 - Pre-modeling checks before applying ML models (trained on 2010-2020) to SSP futures.

  A. Predictor mapping      which model inputs change, which are held constant / unmapped
  B. Baseline realism       GCM 2010-2020 vs your training predictors (bias, spatial r, seasonal r)
  C. Extrapolation          share of future values outside the training range, per predictor
  D. MESS                   multivariate environmental similarity surface (Elith et al. 2010):
                            MESS < 0 = novel conditions; MoD = most dissimilar predictor
  E. Adversarial validation classifier separating training vs future rows (AUC; 0.5 = no shift)
  F. Correlation structure  change in Spearman correlations among dynamic predictors
  G. Driver screening       predicted change in each source when ONE predictor is moved by its
                            ensemble-mean projected change (needs trained models)

Outputs: <out_dir>/premodel/*.csv and <out_dir>/figures/premodel/*.png
"""
from __future__ import annotations

import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

from common import (SCEN_COLORS, SCEN_LABELS, apply_transform, cell_index, get_logger, load_config, load_table,
                    load_training_table)
from plotting import DIVERGING, SEQUENTIAL, diverging_norm, map_axes, plot_cells, savefig
from scenario_features import (build_future, check_predictor_mapping, dynamic_predictors, emission_ratios,
                               load_models, met_change_factors, model_features, predict)

log = get_logger("premodel")


def gcm_list(cfg):
    out = {}
    for p in sorted((cfg["_out"] / "tables").glob("gcm_clim_*")):
        m = re.match(r"gcm_clim_(.+)_(ssp\d+)\.(parquet|csv\.gz)$", p.name)
        if m:
            out.setdefault(m.group(2), []).append(m.group(1))
    return out


# --------------------------------------------------------------------------- B. baseline realism
def baseline_realism(cfg, train, cells, models_by_scen, out, fig_dir):
    met = {p: s for p, s in cfg["predictors"].items() if s.get("kind") == "met" and p in train.columns}
    obs = train.groupby(["cell_id", "month"])[list(met)].mean()
    obs_sd = train[list(met)].std()
    rows, seas = [], []
    models = sorted({m for ms in models_by_scen.values() for m in ms})
    scen0 = {m: next(s for s, ms in models_by_scen.items() if m in ms) for m in models}
    w_cell = np.cos(np.deg2rad(cells.set_index("cell_id")["lat"]))
    for m in models:
        cl = load_table(cfg["_out"] / "tables" / f"gcm_clim_{m}_{scen0[m]}")
        b = cl[cl.period == "baseline"].set_index(["cell_id", "month"]).reindex(obs.index)
        for p, s in met.items():
            if s["var"] not in b.columns or b[s["var"]].isna().all():
                continue
            g = apply_transform(b[s["var"]], s.get("transform"))
            o = obs[p]
            d = pd.DataFrame({"g": g, "o": o}).dropna()
            w = w_cell.reindex(d.index.get_level_values(0)).to_numpy()
            ann = d.groupby(level=0).mean()
            mon = d.assign(w=w).groupby(level=1).apply(
                lambda x: pd.Series({"g": np.average(x.g, weights=x.w), "o": np.average(x.o, weights=x.w)}))
            bias = np.average(d.g - d.o, weights=w)
            rows.append(dict(gcm=m, predictor=p, bias=bias, norm_bias=bias / obs_sd[p],
                             rmse=np.sqrt(np.average((d.g - d.o) ** 2, weights=w)),
                             spatial_r=np.corrcoef(ann.g, ann.o)[0, 1],
                             seasonal_r=np.corrcoef(mon.g, mon.o)[0, 1]))
            seas.append(mon.assign(gcm=m, predictor=p).reset_index())
    if not rows:
        log.warning("No GCM baseline to compare")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "B_baseline_realism.csv", index=False)
    log.info("Baseline realism (normalised bias = bias / training SD):\n%s",
             df.pivot(index="gcm", columns="predictor", values="norm_bias").round(2).to_string())

    piv = df.pivot(index="gcm", columns="predictor", values="norm_bias")
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * piv.shape[1], 0.8 + 0.35 * piv.shape[0]))
    im = ax.imshow(piv.values, cmap=DIVERGING, norm=diverging_norm(piv.values, q=100), aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=40, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(piv.values):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax, label="bias / training SD")
    ax.set_title("GCM baseline (2010-2020) bias vs training predictors\n"
                 "delta method cancels mean bias; |value| > 1 means the change signal deserves scrutiny")
    savefig(fig, fig_dir / "B_baseline_bias_heatmap.png")

    s = pd.concat(seas)
    preds = list(s.predictor.unique())
    fig, axes = plt.subplots(1, len(preds), figsize=(3 * len(preds), 2.6), squeeze=False)
    for ax, p in zip(axes[0], preds):
        d = s[s.predictor == p]
        for m, g in d.groupby("gcm"):
            ax.plot(g.month, g.g, color="#9c9c9c", lw=1)
        o = d.groupby("month").o.first()
        ax.plot(o.index, o.values, color="#1f1f1f", lw=2.4, label="training (obs)")
        ax.set_title(p)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels("JFMAMJJASOND")
    axes[0, 0].plot([], [], color="#9c9c9c", lw=1, label="each GCM")
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("CONUS seasonal cycle 2010-2020: training predictors vs GCMs")
    savefig(fig, fig_dir / "B_baseline_seasonal_cycle.png")


# --------------------------------------------------------------------------- C-D helpers
def mess(train_vals: np.ndarray, new_vals: np.ndarray):
    """MESS and most-dissimilar-variable index. train_vals (n, k), new_vals (m, k)."""
    k = train_vals.shape[1]
    sims = np.empty((new_vals.shape[0], k))
    for j in range(k):
        t = np.sort(train_vals[:, j][np.isfinite(train_vals[:, j])])
        lo, hi = t[0], t[-1]
        rng = hi - lo if hi > lo else 1.0
        p = new_vals[:, j]
        f = 100.0 * np.searchsorted(t, p, side="right") / len(t)
        s = np.where(f == 0, (p - lo) / rng * 100,
            np.where(f <= 50, 2 * f, np.where(f < 100, 2 * (100 - f), (hi - p) / rng * 100)))
        sims[:, j] = s
    return sims.min(1), sims.argmin(1)


def future_samples(cfg, train_s, models_by_scen):
    """Yield (scen, period, gcm, Xf) for the sampled rows."""
    for scen, gcms in models_by_scen.items():
        er = emission_ratios(cfg, scen)
        for g in gcms:
            met, _ = met_change_factors(cfg, g, scen)
            for per in cfg["periods"]:
                yield scen, per, g, build_future(cfg, train_s, met.get(per), er.get(per), "combined")


def extrapolation(cfg, train, train_s, cells, dyn, models_by_scen, out, fig_dir):
    tv = train[dyn].to_numpy(float)
    tmin, tmax = np.nanmin(tv, 0), np.nanmax(tv, 0)
    q01, q99 = np.nanpercentile(tv, 1, 0), np.nanpercentile(tv, 99, 0)
    rng = np.random.default_rng(cfg["projection"]["random_state"])
    tv_ref = tv[rng.choice(len(tv), min(len(tv), 200_000), replace=False)]
    ext_rows, mess_rows, adv_rows, corr_store = [], [], [], {}
    cell_mess = []
    pooled = {}
    for scen, per, g, Xf in future_samples(cfg, train_s, models_by_scen):
        fv = Xf[dyn].to_numpy(float)
        for j, p in enumerate(dyn):
            ext_rows.append(dict(scenario=scen, period=per, gcm=g, predictor=p,
                                 frac_outside_range=np.mean((fv[:, j] < tmin[j]) | (fv[:, j] > tmax[j])),
                                 frac_beyond_p01_p99=np.mean((fv[:, j] < q01[j]) | (fv[:, j] > q99[j]))))
        ms, mod = mess(tv_ref, fv)
        mess_rows.append(dict(scenario=scen, period=per, gcm=g, frac_mess_negative=np.mean(ms < 0),
                              median_mess=np.median(ms)))
        neg = ms < 0
        for j, p in enumerate(dyn):
            mess_rows[-1][f"MoD_share_{p}"] = np.mean(neg & (mod == j)) / max(neg.mean(), 1e-12) if neg.any() else 0
        cell_mess.append(pd.DataFrame({"cell_id": Xf["cell_id"].to_numpy(), "neg": neg}).groupby("cell_id")
                         .neg.mean().rename("frac_novel").reset_index().assign(scenario=scen, period=per, gcm=g))
        pooled.setdefault((scen, per), []).append(Xf[dyn])

    ext = pd.DataFrame(ext_rows)
    ext.to_csv(out / "C_extrapolation_by_predictor.csv", index=False)
    ms = pd.DataFrame(mess_rows)
    ms.to_csv(out / "D_mess_summary.csv", index=False)
    log.info("Share of rows with novel conditions (MESS<0), ensemble mean:\n%s",
             ms.pivot_table(index="period", columns="scenario", values="frac_mess_negative").round(3).to_string())

    # heatmap: predictor x (scenario, period) of frac outside training range (ensemble mean)
    piv = ext.pivot_table(index="predictor", columns=["scenario", "period"], values="frac_outside_range")
    piv = piv.reindex(columns=[(s, p) for s in cfg["scenarios"] for p in cfg["periods"] if (s, p) in piv.columns])
    fig, ax = plt.subplots(figsize=(1.2 + 0.55 * piv.shape[1], 0.8 + 0.38 * piv.shape[0]))
    im = ax.imshow(100 * piv.values, cmap=SEQUENTIAL, vmin=0, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [f"{SCEN_LABELS[s]} {p}" for s, p in piv.columns], fontsize=6.5,
                  rotation=45, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(100 * piv.values):
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6,
                color="white" if v > 0.6 * np.nanmax(100 * piv.values) else "#1f1f1f")
    fig.colorbar(im, ax=ax, label="% of rows outside training min-max")
    ax.set_title("Univariate extrapolation (ensemble mean)\ntree models flat-line beyond the training range")
    savefig(fig, fig_dir / "C_extrapolation_heatmap.png")

    # MESS maps for the last period
    cm = pd.concat(cell_mess).groupby(["scenario", "period", "cell_id"]).frac_novel.mean().reset_index()
    last = list(cfg["periods"])[-1]
    scens = [s for s in cfg["scenarios"] if s in models_by_scen]
    fig = plt.figure(figsize=(3.6 * len(scens), 2.6))
    for j, scen in enumerate(scens):
        d = cm[(cm.scenario == scen) & (cm.period == last)].merge(cells, on="cell_id")
        ax = map_axes(fig, 1, len(scens), j + 1)
        mesh = plot_cells(ax, d.lon, d.lat, 100 * d.frac_novel, SEQUENTIAL, vmin=0, vmax=100)
        ax.set_title(SCEN_LABELS[scen])
    fig.colorbar(mesh, ax=fig.axes, shrink=0.7, label="% of rows with MESS < 0")
    fig.suptitle(f"Novel (out-of-training) predictor combinations, {last} {cfg['periods'][last]}")
    savefig(fig, fig_dir / "D_mess_maps.png")

    # E. adversarial validation per scenario x period (pooled over GCMs)
    n = cfg["premodel"]["adversarial_sample"]
    base = train_s[dyn].sample(min(n, len(train_s)), random_state=1)
    imp_rows = []
    for (scen, per), parts in pooled.items():
        fut = pd.concat(parts).sample(min(n, sum(len(p) for p in parts)), random_state=2)
        X = pd.concat([base, fut]).to_numpy(float)
        y = np.r_[np.zeros(len(base)), np.ones(len(fut))]
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=0)
        prob = cross_val_predict(clf, X, y, cv=3, method="predict_proba")[:, 1]
        auc = roc_auc_score(y, prob)
        clf.fit(X, y)
        # drop-column importance proxy: AUC loss when each predictor is shuffled
        rng = np.random.default_rng(0)
        base_auc = roc_auc_score(y, clf.predict_proba(X)[:, 1])
        for j, p in enumerate(dyn):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            imp_rows.append(dict(scenario=scen, period=per, predictor=p,
                                 auc_drop=base_auc - roc_auc_score(y, clf.predict_proba(Xp)[:, 1])))
        adv_rows.append(dict(scenario=scen, period=per, cv_auc=auc))
        # F. correlation structure
        corr_store[(scen, per)] = (pd.DataFrame(fut, columns=dyn).corr("spearman")
                                   - base.corr("spearman"))
    adv = pd.DataFrame(adv_rows)
    adv.to_csv(out / "E_adversarial_auc.csv", index=False)
    pd.DataFrame(imp_rows).to_csv(out / "E_adversarial_feature_importance.csv", index=False)
    log.info("Adversarial validation AUC (0.5 = indistinguishable from training):\n%s",
             adv.pivot(index="period", columns="scenario", values="cv_auc").round(3).to_string())

    imp = pd.DataFrame(imp_rows).pivot_table(index="predictor", columns=["scenario", "period"], values="auc_drop")
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.9 + 0.36 * len(dyn)),
                             gridspec_kw=dict(width_ratios=[1, 2.2]))
    a = adv.pivot(index="scenario", columns="period", values="cv_auc").reindex(columns=list(cfg["periods"]))
    for i, scen in enumerate(a.index):
        axes[0].plot(range(a.shape[1]), a.loc[scen], marker="o", ms=5, color=SCEN_COLORS[scen],
                     label=SCEN_LABELS[scen])
    axes[0].set_xticks(range(a.shape[1]), a.columns)
    axes[0].axhline(0.5, color="#8a8a8a", lw=0.6)
    axes[0].set_ylim(0.45, 1.0)
    axes[0].set_ylabel("CV AUC (training vs future)")
    axes[0].legend(fontsize=7)
    axes[0].set_title("E. Adversarial validation")
    imp = imp.reindex(columns=[(s, p) for s in cfg["scenarios"] for p in cfg["periods"] if (s, p) in imp.columns])
    im = axes[1].imshow(imp.values, cmap=SEQUENTIAL, vmin=0, aspect="auto")
    axes[1].set_xticks(range(imp.shape[1]), [f"{SCEN_LABELS[s]} {p}" for s, p in imp.columns], fontsize=6.5,
                       rotation=45, ha="right")
    axes[1].set_yticks(range(imp.shape[0]), imp.index)
    axes[1].grid(False)
    fig.colorbar(im, ax=axes[1], label="AUC drop when shuffled")
    axes[1].set_title("Which predictors drive the shift")
    savefig(fig, fig_dir / "E_adversarial_validation.png")

    key = (cfg["scenarios"][-1], last)
    if key in corr_store:
        c = corr_store[key]
        fig, ax = plt.subplots(figsize=(1 + 0.45 * len(dyn), 0.8 + 0.42 * len(dyn)))
        im = ax.imshow(c.values, cmap=DIVERGING, vmin=-0.5, vmax=0.5)
        ax.set_xticks(range(len(dyn)), dyn, rotation=45, ha="right")
        ax.set_yticks(range(len(dyn)), dyn)
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="Δ Spearman ρ (future − training)")
        ax.set_title(f"F. Correlation-structure change, {SCEN_LABELS[key[0]]} {key[1]}")
        savefig(fig, fig_dir / "F_correlation_change.png")
        pd.concat({f"{k[0]}_{k[1]}": v for k, v in corr_store.items()}).to_csv(out / "F_correlation_change.csv")


# --------------------------------------------------------------------------- G. driver screening
def driver_screening(cfg, train_s, dyn, models_by_scen, out, fig_dir):
    models = load_models(cfg)
    if not models:
        log.warning("No trained models found - skipping driver screening")
        return
    last = list(cfg["periods"])[-1]
    rows = []
    for scen, gcms in models_by_scen.items():
        er = emission_ratios(cfg, scen).get(last)
        # ensemble-mean met change factors for this scenario
        mets = [met_change_factors(cfg, g, scen)[0][last] for g in gcms]
        met = pd.concat(mets).groupby(level=[0, 1]).mean() if mets else None
        for src, mdl in models.items():
            feats = model_features(cfg, mdl, list(train_s.columns))
            base = predict(cfg, mdl, train_s, feats).mean()
            for p in dyn:
                if p not in feats:
                    continue
                kind = cfg["predictors"][p]["kind"]
                m1 = met[[p]] if (kind == "met" and met is not None and p in met.columns) else None
                e1 = er[[p]] if (kind == "emis" and er is not None and p in er.columns) else None
                if m1 is None and e1 is None:
                    continue
                Xf = build_future(cfg, train_s, m1, e1, "combined")
                rows.append(dict(scenario=scen, source=src, predictor=p,
                                 delta=predict(cfg, mdl, Xf, feats).mean() - base, base=base))
    df = pd.DataFrame(rows)
    if df.empty:
        return
    df["delta_pct"] = 100 * df.delta / df.base.replace(0, np.nan)
    df.to_csv(out / "G_driver_screening.csv", index=False)
    scens = [s for s in cfg["scenarios"] if s in set(df.scenario)]
    fig, axes = plt.subplots(1, len(scens), figsize=(3.3 * len(scens) + 1.5, 0.9 + 0.36 * len(dyn)),
                             squeeze=False, sharey=True)
    norm = diverging_norm(df.delta_pct.to_numpy(), q=100)
    for ax, scen in zip(axes[0], scens):
        piv = df[df.scenario == scen].pivot(index="predictor", columns="source", values="delta_pct")
        im = ax.imshow(piv.values, cmap=DIVERGING, norm=norm, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=45, ha="right")
        ax.set_yticks(range(piv.shape[0]), piv.index)
        ax.grid(False)
        ax.set_title(SCEN_LABELS[scen])
    fig.colorbar(im, ax=axes[0].tolist(), label="% change in source (one predictor moved)")
    fig.suptitle(f"G. One-at-a-time driver screening, {last} {cfg['periods'][last]}")
    savefig(fig, fig_dir / "G_driver_screening.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = cfg["_out"] / "premodel"
    fig_dir = cfg["_out"] / "figures" / "premodel"
    fig_dir.mkdir(parents=True, exist_ok=True)

    train = load_training_table(cfg)
    cells = cell_index(train)
    models_by_scen = gcm_list(cfg)
    if not models_by_scen:
        raise SystemExit("No gcm_clim tables found - run step 1 first")

    # A. mapping
    models = load_models(cfg)
    feats = set()
    for s, mdl in models.items():
        feats |= set(model_features(cfg, mdl, list(train.columns)))
    if not feats:
        feats = {p for p in cfg["predictors"] if p in train.columns}
    mapping = check_predictor_mapping(cfg, feats)
    miss = []
    for scen, gcms in models_by_scen.items():
        for g in gcms:
            _, m = met_change_factors(cfg, g, scen)
            miss += [dict(scenario=scen, gcm=g, predictor=p) for p in m]
    mapping.to_csv(out / "A_predictor_mapping.csv", index=False)
    pd.DataFrame(miss).to_csv(out / "A_missing_met_by_gcm.csv", index=False)
    if miss:
        log.warning("%d gcm x scenario x predictor combos lack the CMIP6 variable (held constant): "
                    "see A_missing_met_by_gcm.csv", len(miss))

    dyn = dynamic_predictors(cfg, list(train.columns))
    rng_seed = cfg["projection"]["random_state"]
    n = cfg["premodel"]["mess_sample"]
    train_s = train.sample(min(n, len(train)), random_state=rng_seed)

    baseline_realism(cfg, train, cells, models_by_scen, out, fig_dir)
    extrapolation(cfg, train, train_s, cells, dyn, models_by_scen, out, fig_dir)
    driver_screening(cfg, train_s, dyn, models_by_scen, out, fig_dir)
    log.info("pre-modeling outputs in %s and %s", out, fig_dir)


if __name__ == "__main__":
    main()
