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

## Data endpoints (current as of December 2026)

* Pangeo CMIP6 zarr catalog: `https://storage.googleapis.com/cmip6/pangeo-cmip6.csv` (anonymous GCS)
* NEX-GDDP-CMIP6: `s3://nex-gddp-cmip6/NEX-GDDP-CMIP6/<model>/<exp>/<member>/<var>/` (anonymous S3)
* input4MIPs SSP emissions via the ESGF search API. The LLNL node shut down in July 2025, so the
  script tries `esgf-node.ornl.gov/esgf-1-5-bridge`, then CEDA, then DKRZ.
=======
# SSP_PM_source
SSP CIM6, PM2.5 source impacts and predictor relationships from HEI CONUS, future projections
