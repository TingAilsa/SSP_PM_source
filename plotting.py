"""Plot helpers: consistent style, palettes and CONUS maps (cartopy optional)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from common import SCEN_COLORS, SCEN_LABELS  # noqa: E402,F401

# Fixed categorical order (assigned to sources in config order, never cycled)
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_GREY = "#9c9c9c"
# Diverging: blue <-> red with a neutral grey midpoint; sequential: one blue hue light->dark
DIVERGING = LinearSegmentedColormap.from_list(
    "div_br", ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f4a3a3", "#ec4647", "#8f1d1e"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_b", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

TEXT = "#1f1f1f"
TEXT2 = "#6b6b6b"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "legend.frameon": False,
    "figure.constrained_layout.use": True,
})

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False


def source_colors(sources: list[str]) -> dict:
    return {s: (CATEGORICAL[i] if i < len(CATEGORICAL) else OTHER_GREY) for i, s in enumerate(sources)}


def map_axes(fig, nrows, ncols, idx):
    if HAS_CARTOPY:
        ax = fig.add_subplot(nrows, ncols, idx, projection=ccrs.LambertConformal(
            central_longitude=-96, standard_parallels=(33, 45)))
        ax.set_extent([-124.5, -67, 24.5, 49.5], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.25, edgecolor="#8a8a8a")
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.4, edgecolor="#5a5a5a")
        ax.grid(False)
    else:
        ax = fig.add_subplot(nrows, ncols, idx)
        ax.set_xlim(-125, -66)
        ax.set_ylim(24, 50)
        ax.set_aspect(1.25)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    return ax


def _grid_or_none(lon, lat):
    """If points form a regular lon/lat grid return (LON, LAT edges, index arrays)."""
    ulon, ulat = np.unique(np.round(lon, 5)), np.unique(np.round(lat, 5))
    if len(ulon) < 3 or len(ulat) < 3:
        return None
    dl, dt = np.diff(ulon), np.diff(ulat)
    if dl.std() > 0.01 * dl.mean() or dt.std() > 0.01 * dt.mean():
        return None
    ix = np.searchsorted(ulon, np.round(lon, 5))
    iy = np.searchsorted(ulat, np.round(lat, 5))
    ex = np.r_[ulon - dl.mean() / 2, ulon[-1] + dl.mean() / 2]
    ey = np.r_[ulat - dt.mean() / 2, ulat[-1] + dt.mean() / 2]
    return ex, ey, ix, iy


def plot_cells(ax, lon, lat, val, cmap, norm=None, vmin=None, vmax=None, stipple=None):
    """Draw cell values as a mesh (regular grid) or squares (irregular cells/sites)."""
    lon, lat, val = map(np.asarray, (lon, lat, val))
    kw = dict(transform=ccrs.PlateCarree()) if HAS_CARTOPY else {}
    g = _grid_or_none(lon, lat)
    if g is not None:
        ex, ey, ix, iy = g
        Z = np.full((len(ey) - 1, len(ex) - 1), np.nan)
        Z[iy, ix] = val
        m = ax.pcolormesh(ex, ey, np.ma.masked_invalid(Z), cmap=cmap, norm=norm, vmin=vmin, vmax=vmax,
                          shading="flat", rasterized=True, **kw)
    else:
        m = ax.scatter(lon, lat, c=val, s=3, marker="s", linewidths=0, cmap=cmap, norm=norm,
                       vmin=vmin, vmax=vmax, rasterized=True, **kw)
    if stipple is not None and np.any(stipple):
        st = np.asarray(stipple, bool)
        step = max(1, int(st.sum() // 1500))  # thin the dots so the map stays readable
        ax.scatter(lon[st][::step], lat[st][::step], s=0.6, c="#1f1f1f", linewidths=0, **kw)
    return m


def diverging_norm(values, q=98):
    v = np.nanpercentile(np.abs(values), q) if np.isfinite(values).any() else 1.0
    v = v if v > 0 else 1.0
    return TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)


def savefig(fig, path):
    import os
    if os.environ.get("SSP_PM25_DEMO"):
        fig.text(0.5, -0.02, "SYNTHETIC DEMO DATA - illustrates the workflow, not real projections",
                 ha="center", va="top", fontsize=8, color="#ec4647")
    fig.savefig(path)
    plt.close(fig)
    return path
