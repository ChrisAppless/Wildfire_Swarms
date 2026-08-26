"""Fire spread on a generated landscape, via pyretechnics' Eulerian level set."""
from dataclasses import dataclass
import numpy as np
from pyretechnics.space_time_cube import SpaceTimeCube
from pyretechnics.eulerian_level_set import SpreadState, spread_fire_with_phi_field


@dataclass(frozen=True)
class Weather:
    """Spatially uniform weather and ambient fuel-moisture conditions."""
    wind_speed_10m: float = 20.0      # km/h
    upwind_direction: float = 225.0   # degrees clockwise from N that wind comes FROM
    temperature: float = 30.0         # deg C
    moisture_dead_1hr: float = 0.04   # kg/kg
    moisture_dead_10hr: float = 0.05
    moisture_dead_100hr: float = 0.07
    moisture_live_herb: float = 0.40
    moisture_live_woody: float = 0.70
    foliar_moisture: float = 0.90


# Exponential time lags (minutes) for moisture relaxing toward ambient.
MOISTURE_TIMELAG_MIN = {
    "fuel_moisture_dead_1hr":        60.0,
    "fuel_moisture_dead_10hr":       600.0,
    "fuel_moisture_dead_100hr":      6000.0,
    "fuel_moisture_live_herbaceous": 60.0,
    "fuel_moisture_live_woody":      60.0,
    "foliar_moisture":               60.0,
}


class FireSim:
    """A single fire episode on one landscape."""

    def __init__(self, landscape, weather=Weather(), duration_min=480.0,
                 band_duration=60.0):
        """Build the pyretechnics space-time cubes and an empty spread state."""
        self.ls = landscape
        self.weather = weather
        rows, cols = landscape.shape
        bands = max(1, int(np.ceil(duration_min / band_duration)))
        self.cube_shape = (bands, rows, cols)
        self.cube_resolution = (band_duration,
                                landscape.cfg.cell_size,
                                landscape.cfg.cell_size)

        self._init_mutable_layers(rows, cols)
        self.cubes = self._build_cubes()
        self._refresh = {name: 1.0 for name in self.moisture}
        self._refresh["upwind_direction"] = 1.0
        self.state = SpreadState(self.cube_shape)
        self.t = 0.0                    # simulation clock, minutes

    def _init_mutable_layers(self, rows, cols):
        """Per-cell moisture and wind, writable so drops can steer the fire."""
        self.ambient = {
            "fuel_moisture_dead_1hr":        self.weather.moisture_dead_1hr,
            "fuel_moisture_dead_10hr":       self.weather.moisture_dead_10hr,
            "fuel_moisture_dead_100hr":      self.weather.moisture_dead_100hr,
            "fuel_moisture_live_herbaceous": self.weather.moisture_live_herb,
            "fuel_moisture_live_woody":      self.weather.moisture_live_woody,
            "foliar_moisture":               self.weather.foliar_moisture,
        }
        self.moisture = {name: np.full((rows, cols), value, np.float32)
                         for name, value in self.ambient.items()}
        self.wind_direction = np.full((rows, cols),
                                      self.weather.upwind_direction, np.float32)

    def _build_cubes(self):
        """Wrap every landscape and weather layer as a pyretechnics cube."""
        ls, wx = self.ls, self.weather

        def cube(layer):
            return SpaceTimeCube(self.cube_shape, np.asarray(layer, np.float32))

        return {
            "slope":               cube(ls.slope),
            "aspect":              cube((ls.aspect + 180.0) % 360.0),
            "fuel_model":          cube(ls.fuel_model),
            "canopy_cover":        cube(ls.canopy_cover),
            "canopy_height":       cube(ls.canopy_height),
            "canopy_base_height":  cube(ls.canopy_base_height),
            "canopy_bulk_density": cube(ls.canopy_bulk_density),
            "temperature":         SpaceTimeCube(self.cube_shape, wx.temperature),
            "wind_speed_10m":      SpaceTimeCube(self.cube_shape, wx.wind_speed_10m),
            "upwind_direction":    SpaceTimeCube(self.cube_shape, self.wind_direction),
            **{name: SpaceTimeCube(self.cube_shape, layer)
               for name, layer in self.moisture.items()},
        }

    def ignite(self, row=None, col=None, rng=None):
        """Ignite one cell. Defaults to a random burnable cell."""
        if row is None or col is None:
            rng = rng or np.random.default_rng()
            ys, xs = np.nonzero(self.ls.burnable)
            i = rng.integers(len(ys))
            row, col = int(ys[i]), int(xs[i])
        self.state.ignite_cell((row, col))
        return row, col

    def _disk(self, row, col, radius_m):
        """Boolean mask of the cells within radius_m of a cell centre."""
        rows, cols = self.ls.shape
        cell = self.ls.cfg.cell_size
        rr, cc = np.ogrid[:rows, :cols]
        return ((rr - row)**2 + (cc - col)**2) * cell**2 <= radius_m**2

    def pour_water(self, row, col, radius_m=60.0, soak=1.0):
        """Soak a disk of cells to at least `soak`; returns the doused mask."""
        mask = self._disk(row, col, radius_m)
        for layer in self.moisture.values():
            np.maximum(layer, np.float32(soak), out=layer, where=mask)
        return mask

    def _capsule(self, p0, p1, radius_m):
        """Boolean mask of cells within radius_m of the segment p0 -> p1 (metres)."""
        rows, cols = self.ls.shape
        cell = self.ls.cfg.cell_size
        yy, xx = np.ogrid[:rows, :cols]
        cx, cy = (xx + 0.5) * cell, (yy + 0.5) * cell       # cell centres, x=col
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length2 = dx * dx + dy * dy
        if length2 <= 0.0:
            t = 0.0                                          # hovering: a disk
        else:
            t = np.clip(((cx - p0[0]) * dx + (cy - p0[1]) * dy) / length2, 0.0, 1.0)
        near_x, near_y = p0[0] + t * dx, p0[1] + t * dy
        return (cx - near_x)**2 + (cy - near_y)**2 <= radius_m**2

    def drop_along(self, p0, p1, radius_m, litres, absorb=20.0):
        """Lay `litres` in a swath along p0 -> p1; returns the realised gain."""
        return self.add_water(self._capsule(p0, p1, radius_m), litres, absorb)

    def add_water(self, mask, litres, absorb=20.0):
        """Apply `litres` over the masked cells; returns the realised moisture gain."""
        area = float(mask.sum()) * self.ls.cfg.cell_size**2
        if area <= 0.0:
            return np.zeros_like(self.moisture["fuel_moisture_dead_1hr"])
        dm = np.float32(absorb * litres / area)

        governing = self.moisture["fuel_moisture_dead_1hr"]
        gain = np.zeros_like(governing)
        gain[mask] = np.minimum(governing[mask] + dm, np.float32(1.0)) - governing[mask]
        for layer in self.moisture.values():
            np.minimum(layer + dm, np.float32(1.0), out=layer, where=mask)
        return gain

    def advance(self, minutes):
        """Run the fire forward. Returns pyretechnics' stop info dict."""
        start = self.t
        result = spread_fire_with_phi_field(
            self.cubes, self.state, self.cube_resolution,
            start_time=self.t, max_duration=minutes,
            cube_refresh_rates=self._refresh,
        )
        self.state = result["spread_state"]
        self.t = result["stop_time"]
        self._evaporate(self.t - start)
        return result

    def _evaporate(self, dt_min):
        """Relax every moisture layer toward ambient: dm/dt = -(m - ambient)/tau."""
        if dt_min <= 0:
            return
        for name, layer in self.moisture.items():
            k = 1.0 - np.exp(-dt_min / MOISTURE_TIMELAG_MIN[name])
            layer += np.float32(k) * (np.float32(self.ambient[name]) - layer)

    @property
    def wetness(self):
        """Excess dead 1-hr moisture above ambient, scaled to [0, 1] for rendering."""
        amb = self.ambient["fuel_moisture_dead_1hr"]
        m = self.moisture["fuel_moisture_dead_1hr"]
        return np.clip((m - amb) / max(1.0 - amb, 1e-6), 0.0, 1.0)

    @property
    def matrices(self):
        """Pyretechnics output rasters (fire_type, time_of_arrival, ...)."""
        return self.state.get_full_matrices()

    @property
    def burned(self):
        """Every cell the fire has reached so far."""
        return self.matrices["fire_type"] > 0

    def burned_fraction(self):
        """Fraction of burnable cells the fire has reached."""
        return float(self.burned.sum() / max(1, self.ls.burnable.sum()))
