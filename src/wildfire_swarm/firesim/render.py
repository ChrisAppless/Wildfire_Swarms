"""Shared plotting: a live view of a running sim and a 3-panel summary figure."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LightSource
from . import landscape as L

FUEL_CODES  = [L.WATER, L.BARE, L.GR2, L.GS2, L.SH2, L.TU5]
FUEL_NAMES  = ["water", "bare rock", "grass", "grass-shrub", "shrub", "timber"]
FUEL_COLORS = ["#3a6ea5", "#b0a99f", "#d9d17a", "#a8bf6a", "#6f9e52", "#2f6b3a"]
FUEL_CMAP   = ListedColormap(FUEL_COLORS)


def hillshade(ls):
    """Grey hillshade layer giving the terrain visible relief."""
    return LightSource(azdeg=315, altdeg=45).hillshade(
        ls.elevation, vert_exag=1.2, dx=ls.cfg.cell_size, dy=ls.cfg.cell_size)


def fuel_index(ls):
    """Map fuel-model codes to 0..N-1 indices into FUEL_CMAP."""
    idx = np.zeros(ls.shape, dtype=int)
    for i, code in enumerate(FUEL_CODES):
        idx[ls.fuel_model == code] = i
    return idx


def draw_fuel(ax, ls, hs=None, fuel_alpha=1.0, hs_alpha=0.25):
    """Draw the fuel-model map with a hillshade overlay."""
    if hs is None:
        hs = hillshade(ls)
    ax.imshow(fuel_index(ls), cmap=FUEL_CMAP,
              vmin=-0.5, vmax=len(FUEL_CODES) - 0.5, alpha=fuel_alpha)
    ax.imshow(hs, cmap="gray", alpha=hs_alpha)


def draw_toa(ax, fs, vmax_h=None):
    """Overlay time-of-arrival (hours) on burned cells; returns the image."""
    toa = fs.matrices["time_of_arrival"].copy()
    toa[~fs.burned] = np.nan
    return ax.imshow(toa / 60.0, cmap="inferno", alpha=0.9, vmin=0, vmax=vmax_h)


def draw_wind(ax, wx, xy=(20, 140)):
    """Draw a downwind-pointing arrow with a wind-speed label."""
    th = np.deg2rad(wx.upwind_direction - 180.0)
    dx, dy = np.sin(th) * 28, -np.cos(th) * 28
    ax.arrow(*xy, dx, dy, width=2.5, color="cyan", ec="k", zorder=5)
    ax.text(xy[0], xy[1] + 12, f"wind {wx.wind_speed_10m:.0f} km/h",
            color="cyan", fontsize=8, weight="bold")


def draw_ignition(ax, row, col):
    """Mark the ignition cell with a star."""
    ax.plot(col, row, "c*", ms=15, mec="k", label="ignition", zorder=6)


def _spread_title(fs):
    """Axes title summarising elapsed time and burned fraction."""
    return f"Fire spread, {fs.t/60:.1f} h  ({100*fs.burned_fraction():.0f}% burned)"


class LiveView:
    """Interactive window that redraws fire progress as the sim advances."""

    def __init__(self, fs, sim_hours, ignition=None, figsize=(9, 8)):
        """Set up the figure: fuel map, wetness tint, fire overlay, wind arrow."""
        plt.ion()
        self.fs = fs
        self.fig, self.ax = plt.subplots(figsize=figsize)

        draw_fuel(self.ax, fs.ls)
        self._water_rgba = np.zeros((*fs.ls.shape, 4))
        self._water_rgba[..., :3] = (0.0, 0.45, 1.0)   # deep sky blue
        self.im_water = self.ax.imshow(self._water_rgba)
        empty = np.full(fs.ls.shape, np.nan)
        self.im_fire = self.ax.imshow(empty, cmap="inferno", alpha=0.9,
                                      vmin=0, vmax=sim_hours)
        self._front = None
        self._drones = None

        draw_wind(self.ax, fs.weather)
        if ignition is not None:
            draw_ignition(self.ax, *ignition)

        self.ax.set_xticks([]); self.ax.set_yticks([])
        self.fig.colorbar(self.im_fire, ax=self.ax,
                          label="time of arrival (h)", fraction=0.046)

    def update(self):
        """Redraw the wetness tint, burned area, and fire-front contour."""
        fs = self.fs
        self._water_rgba[..., 3] = 0.55 * fs.wetness
        self.im_water.set_data(self._water_rgba)

        toa = fs.matrices["time_of_arrival"].copy()
        toa[~fs.burned] = np.nan
        self.im_fire.set_data(toa / 60.0)

        if self._front is not None:
            self._front.remove()
        self._front = self.ax.contour(fs.burned.astype(float), levels=[0.5],
                                      colors="red", linewidths=1.5, zorder=4)

        self.ax.set_title(_spread_title(fs))
        plt.pause(0.001)

    def set_drones(self, cols_rows):
        """Draw or move drone markers, given an array of (col, row) positions."""
        pts = np.atleast_2d(cols_rows)
        if self._drones is None:
            self._drones = self.ax.scatter(pts[:, 0], pts[:, 1], marker="D",
                                           c="white", ec="k", s=45, zorder=7)
        else:
            self._drones.set_offsets(pts)

    def finish(self):
        """Keep the final frame on screen until the window is closed."""
        plt.ioff()
        plt.show()


def _draw_elevation(ax, ls, hs):
    """Terrain panel: elevation, hillshade and contour lines."""
    ax.imshow(ls.elevation, cmap="terrain")
    ax.imshow(hs, cmap="gray", alpha=0.35)
    ax.contour(ls.elevation, levels=8, colors="k", linewidths=0.4, alpha=0.5)
    ax.set_title(f"Elevation  ({ls.elevation.min():.0f}–{ls.elevation.max():.0f} m)")


def _draw_vegetation(ax, ls, hs):
    """Fuel-model panel with a colour legend."""
    draw_fuel(ax, ls, hs)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FUEL_COLORS]
    ax.legend(handles, FUEL_NAMES, loc="lower left", fontsize=7, framealpha=0.9)
    ax.set_title("Vegetation / fuel model")


def _draw_spread(ax, fig, fs, hs, snaps, ignition):
    """Fire panel: time of arrival over a faded fuel map, plus perimeters."""
    draw_fuel(ax, fs.ls, hs, fuel_alpha=0.45, hs_alpha=0.3)
    im = draw_toa(ax, fs)
    fig.colorbar(im, ax=ax, label="time of arrival (h)", fraction=0.046)
    for _, burned in snaps:
        ax.contour(burned.astype(float), levels=[0.5], colors="w",
                   linewidths=0.8, alpha=0.7)
    if ignition is not None:
        draw_ignition(ax, *ignition)
        ax.legend(loc="upper right", fontsize=8)
    draw_wind(ax, fs.weather)
    ax.set_title(_spread_title(fs))


def summary_figure(fs, snaps=(), ignition=None):
    """3-panel figure: elevation, fuel model, and fire spread."""
    hs = hillshade(fs.ls)
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.6))
    _draw_elevation(ax[0], fs.ls, hs)
    _draw_vegetation(ax[1], fs.ls, hs)
    _draw_spread(ax[2], fig, fs, hs, snaps, ignition)

    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    return fig
