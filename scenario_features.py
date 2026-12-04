"""Build future predictor tables from observed 2010-2020 rows + CMIP6/SSP change factors.

Delta (change-factor) method, per cell x calendar month:
    met, additive       : X_fut = X_obs + (GCM_period - GCM_baseline)
    met, multiplicative : X_fut = X_obs * clip(GCM_period / GCM_baseline)
    emis                : X_fut = X_obs * SSP_ratio(period / 2015-2020)
    static, time        : unchanged
The observed spatial detail, inter-annual variability and predictor covariance are kept,
and GCM mean biases cancel to first order.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common import apply_transform, get_logger, load_table

log = get_logger("features")


# --------------------------------------------------------------------------- change factors
def met_change_factors(cfg: dict, model: str, scen: str) -> tuple[dict, list]:
    """Return {period: DataFrame indexed (cell_id, month) with one column per met predictor}
    and the list of met predictors that could not be built for this model."""
    clim = load_table(cfg["_out"] / "tables" / f"gcm_clim_{model}_{scen}")
    lo, hi = cfg["projection"]["multiplicative_cap"]
    base = clim[clim.period == "baseline"].set_index(["cell_id", "month"])
    out, missing = {}, []
    for per in cfg["periods"]:
        fut = clim[clim.period == per].set_index(["cell_id", "month"]).reindex(base.index)
        cols = {}
        for p, spec in cfg["predictors"].items():
            if spec.get("kind") != "met":
                continue
            v = spec["var"]
            if v not in clim.columns or base[v].isna().all() or fut[v].isna().all():
                if per == list(cfg["periods"])[0]:
                    missing.append(p)
                continue
            b = apply_transform(base[v], spec.get("transform"))
            f = apply_transform(fut[v], spec.get("transform"))
            if spec.get("delta", "additive") == "multiplicative":
                r = np.where(np.abs(b) > 1e-12, f / b, 1.0)
                cols[p] = np.clip(np.nan_to_num(r, nan=1.0), lo, hi)
            else:
                cols[p] = np.nan_to_num((f - b).to_numpy(), nan=0.0)
        out[per] = pd.DataFrame(cols, index=base.index)
    return out, missing


def emission_ratios(cfg: dict, scen: str) -> dict:
    """{period: DataFrame indexed cell_id, one column per emission predictor (ratio)}"""
    try:
        r = load_table(cfg["_out"] / "tables" / f"emis_ratio_{scen}")
    except FileNotFoundError:
        log.warning("no emission ratios for %s - emission predictors held constant", scen)
        return {}
    return {per: g.pivot_table(index="cell_id", columns="predictor", values="ratio")
            for per, g in r.groupby("period")}


# --------------------------------------------------------------------------- apply
def _to_linear(x, scale):
    return np.exp(x) if scale == "log" else np.expm1(x) if scale == "log1p" else x


def _from_linear(x, scale):
    x = np.maximum(x, 1e-30) if scale == "log" else x
    return np.log(x) if scale == "log" else np.log1p(x) if scale == "log1p" else x


def build_future(cfg: dict, X: pd.DataFrame, met: pd.DataFrame | None, emis: pd.DataFrame | None,
                 variant: str = "combined") -> pd.DataFrame:
    """X must contain cell_id, month and the predictor columns. Returns a modified copy."""
    Xf = X.copy()
    preds = cfg["predictors"]
    if met is not None and variant in ("combined", "climate_only") and len(met.columns):
        idx = pd.MultiIndex.from_arrays([X["cell_id"].to_numpy(), X["month"].to_numpy()])
        m = met.reindex(idx)
        for p in met.columns:
            if p not in Xf.columns:
                continue
            spec = preds[p]
            sc = spec.get("scale", "linear")
            x = _to_linear(Xf[p].to_numpy(dtype=float), sc)
            if spec.get("delta", "additive") == "multiplicative":
                x = x * m[p].fillna(1.0).to_numpy()
            else:
                x = x + m[p].fillna(0.0).to_numpy()
            if spec.get("lower_bound") is not None:
                x = np.maximum(x, spec["lower_bound"])
            if spec.get("upper_bound") is not None:
                x = np.minimum(x, spec["upper_bound"])
            Xf[p] = _from_linear(x, sc)
    if emis is not None and variant in ("combined", "emission_only") and len(emis.columns):
        e = emis.reindex(X["cell_id"].to_numpy())
        for p in emis.columns:
            if p not in Xf.columns:
                continue
            sc = preds[p].get("scale", "linear")
            x = _to_linear(Xf[p].to_numpy(dtype=float), sc) * e[p].fillna(1.0).to_numpy()
            Xf[p] = _from_linear(x, sc)
    return Xf


def dynamic_predictors(cfg: dict, present: list[str]) -> list[str]:
    return [p for p, s in cfg["predictors"].items() if s.get("kind") in ("met", "emis") and p in present]


# --------------------------------------------------------------------------- trained models
def load_models(cfg: dict) -> dict:
    models = {}
    for s in cfg["sources"]:
        p = Path(cfg["paths"]["model_dir"]) / f"{s}.joblib"
        if p.exists():
            models[s] = joblib.load(p)
        else:
            log.warning("model file missing: %s", p)
    return models


def model_features(cfg: dict, model, train_cols: list[str]) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(model, "feature_name_"):  # LightGBM sklearn API
        return list(model.feature_name_)
    if hasattr(model, "get_booster"):  # XGBoost sklearn API
        names = model.get_booster().feature_names
        if names:
            return list(names)
    if cfg.get("feature_order"):
        return list(cfg["feature_order"])
    return [p for p in cfg["predictors"] if p in train_cols]


def predict(cfg: dict, model, X: pd.DataFrame, feats: list[str]) -> np.ndarray:
    y = np.asarray(model.predict(X[feats]), dtype=float)
    t = cfg.get("target_transform", "none")
    if t == "log":
        y = np.exp(y)
    elif t == "log1p":
        y = np.expm1(y)
    if cfg.get("clip_negative", True):
        y = np.maximum(y, 0.0)
    return y


def check_predictor_mapping(cfg: dict, feats_all: set[str]) -> pd.DataFrame:
    rows = []
    for f in sorted(feats_all):
        spec = cfg["predictors"].get(f)
        rows.append(dict(predictor=f, kind=spec.get("kind") if spec else "UNMAPPED (held constant)",
                         source=(spec.get("var") or spec.get("species")) if spec else None))
    df = pd.DataFrame(rows)
    um = df[df.kind.str.startswith("UNMAPPED")]
    if len(um):
        log.warning("Predictors with no future mapping (held at observed values): %s", ", ".join(um.predictor))
    return df


def sample_rows(df: pd.DataFrame, per_cell_month: int | None, seed: int) -> pd.DataFrame:
    """Keep up to k random rows per (cell, month) so every cell and season stays represented."""
    if not per_cell_month:
        return df
    sh = df.sample(frac=1.0, random_state=seed)
    keep = sh.groupby(["cell_id", "month"]).cumcount() < per_cell_month
    return sh[keep].sort_index()
