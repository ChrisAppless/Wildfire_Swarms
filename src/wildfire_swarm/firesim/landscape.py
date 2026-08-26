"""Procedural landscape generation. Arrays are (rows, cols), row 0 = North."""
from dataclasses import dataclass, field
import numpy as np
from scipy.ndimage import gaussian_filter, label

# Fuel model codes (Scott & Burgan 40 + non-burnable 90s).
WATER, BARE = 98, 99
GR2, GS2, SH2, TU5 = 102, 122, 142, 165

# 0 puts every lake in the deepest basin, higher scatters them across low ground.
WATER_PATCHINESS = 0.35
MIN_LAKE_M = 150.0          # smallest lake a drone can be relied on to hit


@dataclass(frozen=True)
class LandscapeConfig:
    """Terrain and vegetation knobs for generate()."""
    rows: int = 128
    cols: int = 128
    cell_size: float = 30.0        # metres per cell
    relief: float = 400.0          # peak-to-trough elevation, metres
    octaves: int = 4               # terrain roughness detail
    lacunarity: float = 2.0
    persistence: float = 0.45
    treeline_frac: float = 0.95    # above this elevation fraction -> bare rock
    water_frac: float = 0.06       # fraction of map that becomes water
    veg_patchiness: float = 0.5   # 0 = purely elevation-banded, 1 = very patchy


def _fbm(shape, octaves, lacunarity, persistence, rng):
    """Fractal Brownian motion via summed Gaussian-smoothed white noise."""
    out = np.zeros(shape, dtype=np.float64)
    amp, sigma = 1.0, max(shape) / 6.0
    for _ in range(octaves):
        layer = gaussian_filter(rng.normal(size=shape), sigma, mode="wrap")
        out += amp * (layer / (layer.std() + 1e-12))
        amp *= persistence
        sigma /= lacunarity
        if sigma < 1.0:            # below ~1 px smoothing is just white noise
            break
    out -= out.min()
    return out / (out.max() + 1e-12)


def _slope_aspect(elevation, cell_size):
    """Slope as rise/run and aspect as the downslope azimuth (GIS convention)."""
    dz_dy, dz_dx = np.gradient(elevation, cell_size)
    dz_dnorth = -dz_dy
    slope = np.hypot(dz_dx, dz_dnorth)
    aspect = np.degrees(np.arctan2(-dz_dx, -dz_dnorth)) % 360.0
    return slope, aspect


def _vegetation(elevation_norm, cfg, rng):
    """Assign fuel models by elevation band, perturbed by an independent noise field."""
    patch = _fbm((cfg.rows, cfg.cols), 3, 2.0, 0.5, rng)
    band = np.clip(elevation_norm + cfg.veg_patchiness * (patch - 0.5), 0.0, 1.0)

    fuel = np.full((cfg.rows, cfg.cols), GR2, dtype=np.int64)
    fuel[band > 0.30] = GS2                       # grass-shrub
    fuel[band > 0.50] = SH2                       # shrub
    fuel[band > 0.65] = TU5                       # timber-understory
    fuel[band > cfg.treeline_frac] = BARE         # above treeline

    if cfg.water_frac > 0:
        fuel[_water_bodies(elevation_norm, cfg, rng)] = WATER
    return fuel


def _water_bodies(elevation_norm, cfg, rng):
    """Lake mask: low ground, broken into several bodies by its own noise field."""
    score = elevation_norm + WATER_PATCHINESS * (
        _fbm((cfg.rows, cfg.cols), 3, 2.0, 0.5, rng) - 0.5)
    water = score <= np.quantile(score, cfg.water_frac)
    min_cells = max(1, int(round((MIN_LAKE_M / cfg.cell_size) ** 2)))
    labels, n = label(water)
    if n:
        too_small = np.bincount(labels.ravel(), minlength=n + 1) < min_cells
        too_small[0] = False                      # label 0 is the background
        water &= ~too_small[labels]
    return water


# Canopy structure per fuel model: (cover 0-1, height m, base height m, bulk density kg/m3)
_CANOPY = {
    GR2:  (0.00, 0.0, 0.0, 0.00),
    GS2:  (0.15, 2.0, 0.3, 0.05),
    SH2:  (0.30, 3.0, 0.5, 0.08),
    TU5:  (0.65, 18.0, 3.0, 0.15),
    BARE: (0.00, 0.0, 0.0, 0.00),
    WATER:(0.00, 0.0, 0.0, 0.00),
}


@dataclass
class Landscape:
    """A generated landscape. All layers are (rows, cols) float/int arrays."""
    elevation: np.ndarray
    slope: np.ndarray
    aspect: np.ndarray
    fuel_model: np.ndarray
    canopy_cover: np.ndarray
    canopy_height: np.ndarray
    canopy_base_height: np.ndarray
    canopy_bulk_density: np.ndarray
    cfg: LandscapeConfig = field(default_factory=LandscapeConfig)

    @property
    def shape(self):
        """(rows, cols) of every layer."""
        return self.elevation.shape

    @property
    def burnable(self):
        """Boolean mask of cells that can carry fire (codes 91-99 are non-burnable)."""
        return (self.fuel_model < 91) | (self.fuel_model > 99)


def generate(cfg=LandscapeConfig(), seed=0):
    """Generate a complete landscape from a seed."""
    rng = np.random.default_rng(seed)
    shape = (cfg.rows, cfg.cols)

    norm = _fbm(shape, cfg.octaves, cfg.lacunarity, cfg.persistence, rng)
    elevation = norm * cfg.relief
    slope, aspect = _slope_aspect(elevation, cfg.cell_size)
    fuel = _vegetation(norm, cfg, rng)

    cover  = np.zeros(shape); height = np.zeros(shape)
    base   = np.zeros(shape); density = np.zeros(shape)
    for code, (c, h, b, d) in _CANOPY.items():
        m = fuel == code
        cover[m], height[m], base[m], density[m] = c, h, b, d

    return Landscape(elevation, slope, aspect, fuel,
                     cover, height, base, density, cfg)
