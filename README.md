<<<<<<< HEAD
# Projecting source-specific PM2.5 over CONUS under CMIP6 SSPs

This pipeline takes ML models trained on 2010–2020 source-apportioned PM2.5 (for example PMF sources
plus meteorology, emission and land predictors) and projects them under
SSP1-2.6, SSP2-4.5, SSP3-7.0 and SSP5-8.5.

```
01_download_cmip6.py        CMIP6 meteorology  -> per-cell climatologies + regional time series
02_download_emissions.py    SSP gridded emissions (input4MIPs) -> sector totals + per-predictor ratios
03_explore_scenarios.py     exploration figures/tables (trajectories, change maps, model spread)
04_premodel_checks.py       pre-modeling diagnostics (bias, extrapolation, MESS, covariate shift, drivers)
05_project_pm25.py          projections with your trained models (+ attribution, uncertainty)
06_visualize_projections.py publication-style figures
make_demo_data.py           synthetic dataset to try steps 03–06 without downloading anything
config.yaml                 the only file you need to edit
```

## Quick start

```bash
pip install -r requirements.txt
python make_demo_data.py                        # optional: try the workflow on synthetic data
for s in 03 04 05 06; do python ${s}_*.py --config demo_config.yaml; done

# real run: edit config.yaml first (paths, training columns, sources, predictor mapping)
python 01_download_cmip6.py --inventory-only    # which model/SSP/variable combinations exist
python 01_download_cmip6.py                     # about 1-3 min per model x SSP x variable (Pangeo)
python 02_download_emissions.py --search-only   # check ESGF finds the files
python 02_download_emissions.py                 # several GB of 0.5-deg global NetCDF
python 03_explore_scenarios.py
python 04_premodel_checks.py
python 05_project_pm25.py
python 06_visualize_projections.py
```

## What your inputs must look like

**Training table** (parquet or csv): one row per cell (or site) and time step, covering 2010–2020.
It needs `cell_id, lat, lon, year, month` (or `date`), every predictor your models use. Target columns are optional. Daily rows are fine; `month` is used to match change factors.

**Models**: one `joblib` file per source in `model_dir`, named `<source>.joblib`. Any object with
`.predict(DataFrame)` works (scikit-learn, LightGBM or XGBoost sklearn API). Feature names are read from
`feature_names_in_`, or set `feature_order` in the config. If your models were trained on log
targets, set `target_transform`.

**Predictor mapping** (`predictors:` in config.yaml): tell the pipeline how each predictor moves:

| kind | how it is projected | examples |
|---|---|---|
| `met` | observed value + GCM change (additive) or × GCM ratio (multiplicative), per cell and calendar month | T2m, RH, precip, wind, PBLH, pressure |
| `emis` | observed value × SSP emission ratio (period / 2015–2020) for the chosen species and sectors | SO2 energy+industry, NOx transport, NH3, fire OC |
| `static` | held at observed value | elevation, road density, land cover |
| `time` | held at observed value | year, month, day of year |

Predictors that are not listed are held constant, and step 4 lists them. Typical ones are satellite
AOD, NDVI and population. Decide for each one whether that is acceptable, or supply your own
scenario layers for them, such as SSP gridded population (SEDAC) or LUH2 land use.

## Method notes (worth reading before you trust the numbers)

1. **Delta (change-factor) method.** GCM fields are never fed to the ML model directly. Each
   observed 2010–2020 row is shifted by the GCM's change between its own baseline and the future
   period (per cell × calendar month). This cancels GCM mean bias. It also keeps your observed spatial
   detail, inter-annual variability and predictor covariance. The trade-off is that changes in
   variability and extremes are not represented. For those, use NEX-GDDP-CMIP6
   (`cmip6.source: nexgddp`, already bias-corrected daily data) or quantile delta mapping (e.g. xclim
   `sdba.QuantileDeltaMapping`) before step 5.
2. **Report changes, not absolute levels.** Step 5 reports `fut − base`, where both come from the
   same ML model. This removes most of the model's own baseline error.
3. **Baseline splice.** CMIP6 historical ends in 2014, so the 2010–2020 baseline is historical
   2010–2014 plus each SSP's 2015–2020. Emission ratios use the SSP files' own 2015–2020 values,
   which are harmonised to CEDS 2015. That makes the ratios internally consistent, even though your
   training inventory (NEI, CEDS, EDGAR…) has a different absolute level.
4. **Extrapolation.** Tree ensembles flat-line outside the training range, and neural nets
   extrapolate unpredictably. Read `C_extrapolation_heatmap`, `D_mess_maps` and
   `E_adversarial_validation` before interpreting long-term SSP3-7.0 and SSP5-8.5 results. Treat
   cells with MESS < 0 as low-confidence or mask them.
5. **Biomass burning.** The IAM open-burning emissions do not respond to climate, so future wildfire
   smoke is driven mainly by meteorological predictors such as Tmax, RH and precipitation. If fire
   activity is a model input, consider a climate-driven fire projection.
6. **Ensemble.** Use 5 or more GCMs that span the ΔT–ΔP space (`model_spread_dT_dP_*`). Report the
   ensemble mean with the GCM range, plus sign agreement (dots on maps). `proj_uncertainty.csv` splits
   variance into scenario and GCM parts. With one member per GCM, internal variability is folded
   into the GCM part.
7. **Attribution.** `climate_only` holds emissions at observed values, and `emission_only` holds
   meteorology at observed values. Their difference from `combined` is the interaction term. The
   climate-only result is the "climate penalty" on each source.
8. **Availability.** Not every GCM archives every variable or SSP (e.g. `bldep`, and ssp370 for some
   models). Missing variables are held constant for that GCM, and the gaps are listed in
   `A_missing_met_by_gcm.csv`.

## Data endpoints (current as of December 2026)

* Pangeo CMIP6 zarr catalog: `https://storage.googleapis.com/cmip6/pangeo-cmip6.csv` (anonymous GCS)
* NEX-GDDP-CMIP6: `s3://nex-gddp-cmip6/NEX-GDDP-CMIP6/<model>/<exp>/<member>/<var>/` (anonymous S3)
* input4MIPs SSP emissions via the ESGF search API. The LLNL node shut down in July 2025, so the
  script tries `esgf-node.ornl.gov/esgf-1-5-bridge`, then CEDA, then DKRZ.
=======
# SSP_PM_source
SSP CIM6, PM2.5 source impacts and predictor relationships from HEI CONUS, future projections
>>>>>>> 0408ab0092588ad605084972c900a5f15a4fef95
