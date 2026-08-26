"""PettingZoo parallel environment where a drone swarm fights a wildfire."""
import hashlib
import json

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv
from scipy.ndimage import grey_dilation

from ..firesim import landscape as L
from ..firesim.fire import FireSim, Weather
from .drone import Drone, DroneConfig

# Layout of the "vec" observation, followed by `teammate_slots` teammate blocks.
VEL, TANK, EDGE = slice(0, 2), 2, slice(3, 7)
FIRE, WATER, WIND = slice(7, 11), slice(11, 15), slice(15, 18)
CAN_REFILL = 18
REFILLING = 19
N_VEC = 20
TEAMMATES = 20              # nearest first
TEAMMATE_STRIDE = 5         # unit dx, unit dy, flight minutes, present, tank

LEGACY_PATCH_CHANNELS = 8   # frontier, burned, wetness, water, burnable,
                            # elevation, threat weight, drone density
FUEL_MODEL_CODES = (L.GR2, L.GS2, L.SH2, L.TU5, L.BARE)
FUEL_MODEL_NAMES = ("grass", "grass_shrub", "shrub", "timber", "bare")
PATCH_FUEL_START = LEGACY_PATCH_CHANNELS
PATCH_CHANNELS = LEGACY_PATCH_CHANNELS + len(FUEL_MODEL_CODES)

SUBSTEP_S = 5.0             # seconds of flight per physics sub-step
SPREAD_RATE_REF = 10.0      # m/min counting as a maximally urgent threat
WIND_UPDATE_MIN = 10.0      # wind direction random-walks this often
WIND_DRIFT_DEG = 4.0

# Pyretechnics' clock is float32 and cannot land on an arbitrary float64 target.
CLOCK_TOL = 1e-3

# Current critic state: 17 pooled planes + wind (dx, dy, speed) + team size,
# mean tank, and burned fraction real/counterfactual as constant planes.
STATE_CHANNELS = 24
AGENT_STATE_V1_CHANNELS = 19
LEGACY_STATE_CHANNELS = 15
STATE_BURNED = 0
STATE_OCCUPANCY = 5
STATE_TWIN_BURNED = 7
STATE_WATER = 8
STATE_TANK_OCCUPANCY = 9
STATE_VELOCITY_X = 10
STATE_VELOCITY_Y = 11
STATE_FUEL_MODELS = slice(12, 17)
STATE_WIND = slice(17, 20)
STATE_TEAM_SIZE = 20
STATE_MEAN_TANK = 21
STATE_BURNED_FRACTION = 22
STATE_TWIN_FRACTION = 23


def scenario_fingerprint(scenario):
    """Stable identifier for diagnostics and train/evaluation separation tests."""
    payload = json.dumps(scenario, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _nearest(xy, pos):
    """Offset vector and distance from pos to the nearest point in xy."""
    d = xy - pos
    i = np.argmin(np.einsum("ij,ij->i", d, d))
    return d[i], float(np.hypot(*d[i]))


class WildfireEnv(ParallelEnv):
    """Drone swarm over a spreading fire, with a shared team reward."""

    metadata = {"render_modes": ["human"], "name": "wildfire_swarm_v0"}

    def __init__(self, conf, render_mode=None, *, worker_id=0, pool_seed=None):
        """Store config and build spaces; the sim itself is built in reset()."""
        self.conf = conf
        self.render_mode = render_mode
        self.worker_id = int(worker_id)
        self._read_env_config(conf["env"])
        self._read_reward_config(conf["reward"])
        self._build_team(conf["drones"])

        self._obs_space, self._act_space = self._agent_spaces()
        self.state_space = self._state_space(conf["landscape"])

        self.scenarios = conf.get("scenarios")
        self.pool_seed = int(conf["landscape"]["seed"] if pool_seed is None
                             else pool_seed)
        self._pool = self._draw_pool(self.pool_seed)
        self.pool_fingerprints = (() if self._pool is None else
                                  tuple(scenario_fingerprint(sc)
                                        for sc in self._pool))
        self.episode_index = -1
        self.current_scenario = None
        self.current_scenario_key = None
        self.current_scenario_fingerprint = None
        self.spawn_fingerprint = None
        self._twin_toa = {}
        self._view = None

    def _read_env_config(self, e):
        """Unpack the env block, checking dt against the physics sub-step."""
        self.action_mode = e["action_mode"]
        if self.action_mode != "desired_velocity_auto_refill":
            raise ValueError(f"unknown env.action_mode {self.action_mode!r}")
        self.critic_state_mode = e.get("critic_state_mode", "scalar_v1")
        if self.critic_state_mode not in {
                "scalar_v1", "agent_conditioned_v1", "agent_conditioned_v2"}:
            raise ValueError(
                f"unknown env.critic_state_mode {self.critic_state_mode!r}")
        self.state_channels = {
            "scalar_v1": LEGACY_STATE_CHANNELS,
            "agent_conditioned_v1": AGENT_STATE_V1_CHANNELS,
            "agent_conditioned_v2": STATE_CHANNELS,
        }[self.critic_state_mode]
        # Phase 5 adds explicit terrain/fuel categories. Saved configs without
        # this marker keep eight-channel patches, allowing old actors to reload.
        self.actor_observation_mode = e.get(
            "actor_observation_mode", "legacy_v1")
        if self.actor_observation_mode not in {"legacy_v1", "terrain_fuel_v1"}:
            raise ValueError(
                "unknown env.actor_observation_mode "
                f"{self.actor_observation_mode!r}")
        self.patch_channels = (PATCH_CHANNELS
                               if self.actor_observation_mode == "terrain_fuel_v1"
                               else LEGACY_PATCH_CHANNELS)
        self.dt = e["dt"]
        if abs(self.dt / SUBSTEP_S - round(self.dt / SUBSTEP_S)) > 1e-9:
            raise ValueError(f"env.dt {self.dt} must be a multiple of the "
                             f"{SUBSTEP_S}s physics sub-step")
        self.substeps = int(round(self.dt / SUBSTEP_S))
        self.episode_hours = e["episode_hours"]
        self.episode_steps = int(self.episode_hours * 3600 / self.dt)
        self.window = e["window"]
        self.head_start = e["head_start_min"]
        self.wind_speed_range = e["wind_speed_range"]
        self.teammate_slots = e["teammate_slots"]
        self.coarse_window = self.window   # BenchMARL's Cnn needs equal H x W
        self.coarse_factor = e["coarse_factor"]
        self.fire_vector = e["fire_vector"]
        self.state_factor = e["state_factor"]
        self.band_duration = e["band_duration"]
        self.scenario_pool = e.get("scenario_pool", 0)   # 0 = fresh draw per episode

    def _read_reward_config(self, r):
        """Unpack the reward block's coefficients."""
        self.penalty = r["new_burn_penalty"]
        self.water_bonus = r["water_on_front"]
        self.threat_radius = r["threat_radius_m"]
        self.approach_coeff = r["approach_shaping"]

    def _build_team(self, drones):
        """Set the shared drone config and the agent names."""
        drones = dict(drones)
        n = drones.pop("count")
        self.drone_cfg = DroneConfig(**drones)
        self.possible_agents = [f"drone_{i}" for i in range(n)]

    def _agent_spaces(self):
        """The (observation, action) spaces every drone shares."""
        n_vec = N_VEC + TEAMMATE_STRIDE * self.teammate_slots
        obs = spaces.Dict({
            "vec": spaces.Box(-np.inf, np.inf, (n_vec,), np.float32),
            "fine": spaces.Box(-np.inf, np.inf,
                               (self.window, self.window, self.patch_channels),
                               np.float32),
            "coarse": spaces.Box(-np.inf, np.inf,
                                 (self.coarse_window, self.coarse_window,
                                  self.patch_channels), np.float32),
        })
        return obs, spaces.Box(-1.0, 1.0, (3,), np.float32)

    def _state_space(self, land):
        """The critic's global view, sized from the config rather than a sim."""
        # It must exist before reset(): the TorchRL wrapper builds specs at
        # construction.
        rows, cols = land["rows"], land["cols"]
        f = self.state_factor
        if rows % f or cols % f:
            raise ValueError(f"landscape {rows}x{cols} not divisible by "
                             f"state_factor {f}")
        return spaces.Box(-np.inf, np.inf,
                          (rows // f, cols // f, self.state_channels), np.float32)

    def _draw_pool(self, seed):
        """The fixed scenario pool, or None when every episode draws fresh."""
        # Each environment owns its twin cache, so pool index i only needs to
        # identify scenario i within this environment. Distinct worker pools
        # safely increase training coverage without increasing cache size.
        if not self.scenario_pool:
            return None
        rng = np.random.default_rng(seed)
        return [self._draw_scenario(rng) for _ in range(self.scenario_pool)]

    def observation_space(self, agent):
        """Same Dict space for every drone (they are interchangeable)."""
        return self._obs_space

    def action_space(self, agent):
        """Three continuous controls; their semantics are config-versioned."""
        return self._act_space

    def reset(self, seed=None, options=None):
        """Generate a fresh landscape, ignite it, and respawn the drones."""
        if seed is not None or not hasattr(self, "rng"):
            self.rng = np.random.default_rng(seed)

        self.episode_index += 1
        sc, key = self._scenario(options)
        self.current_scenario = dict(sc)
        self.current_scenario_key = key
        self.current_scenario_fingerprint = scenario_fingerprint(sc)
        self.head_start = float(sc["head_start_min"])
        weather = self._build_world(sc)
        self._ignite(sc, weather, key)
        self._spawn_drones()

        self.close()
        self._refresh_layers()
        obs = {a: self._obs(d) for a, d in zip(self.agents, self.drones)}
        return obs, {a: {} for a in self.agents}

    def _build_world(self, sc):
        """Generate the scenario's landscape and fire sim; returns its Weather."""
        land = dict(self.conf["landscape"])
        land.pop("seed")
        self.ls = L.generate(L.LandscapeConfig(**land),
                             seed=sc["landscape_seed"])
        self.cell = self.ls.cfg.cell_size
        rows, cols = self.ls.shape
        self.extent = np.array([cols * self.cell, rows * self.cell])
        self._span = float(np.hypot(*self.extent))   # normalises the potentials

        weather = dict(self.conf["weather"])
        weather["wind_speed_10m"] = sc["wind_speed"]
        weather["upwind_direction"] = sc["wind_direction"]
        wx = Weather(**weather)
        self.fs = self._new_sim(wx)
        self._cache_terrain()
        return wx

    def _cache_terrain(self):
        """Precompute the layers and normalisers that hold for the episode."""
        self._water = (self.ls.fuel_model == L.WATER).astype(np.float32)
        self._water_xy = self._centres(np.argwhere(self._water > 0))
        self._burnable_f = self.ls.burnable.astype(np.float32)
        self._elev_f = (self.ls.elevation
                        / max(self.ls.cfg.relief, 1e-6)).astype(np.float32)
        self._fuel_f = tuple(
            (self.ls.fuel_model == code).astype(np.float32)
            for code in FUEL_MODEL_CODES)
        self._burnable_total = max(1, int(self.ls.burnable.sum()))

        r = max(1, int(round(self.threat_radius / self.cell)))
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        self._threat_disk = (xx * xx + yy * yy) <= r * r
        # Moisture gain per tank landed perfectly: the unit water_on_front is in.
        self._water_norm = (self.drone_cfg.soak_coeff
                            * self.drone_cfg.tank_capacity / self.cell**2)

    def _ignite(self, sc, weather, key):
        """Light the fire, run the head start, and build the no-water twin."""
        self._wind_speed = weather.wind_speed_10m
        self._wind_traj = self._wind_trajectory(sc)
        self._apply_wind()

        # Detection delay: the head-start burn is excluded from the reward.
        row, col = self._ignition_cell(sc)
        self.fs.ignite(row, col)
        if self.head_start > 0:
            self._advance_with_wind(self.fs, self.head_start)
        self._twin_arrival = self._twin_arrivals(weather, row, col, key)
        self._burned_count = 0
        self._twin_burned = int(self.twin_burned_mask().sum())
        self._refresh_fire()

    def _spawn_drones(self):
        """Place a fresh full-tank team at random."""
        spawn = self.rng.uniform([0.0, 0.0], self.extent,
                                 (len(self.possible_agents), 2))
        self.spawn_fingerprint = hashlib.sha256(
            spawn.astype("<f8", copy=False).tobytes()).hexdigest()
        self.drones = [Drone(self.drone_cfg, x, y) for x, y in spawn]
        self.agents = list(self.possible_agents)
        self.steps = 0
        self._update_occupancy()

    def _sample_head_start(self, rng):
        """Head start in minutes; a [lo, hi] config value is sampled per episode."""
        hs = self.conf["env"]["head_start_min"]
        return float(rng.uniform(*hs)) if isinstance(hs, (list, tuple)) else float(hs)

    def _draw_scenario(self, rng):
        """Draw one random scenario: seeds and parameters, never a landscape."""
        return {
            "landscape_seed": int(rng.integers(2**31)),
            "wind_speed": float(rng.uniform(*self.wind_speed_range)),
            "wind_direction": float(rng.uniform(0.0, 360.0)),
            "ignition_frac": float(rng.random()),
            "head_start_min": self._sample_head_start(rng),
        }

    def _scenario(self, options=None):
        """The episode's draw and its cache key: pinned, pooled, or fresh."""
        if self.scenarios:
            i = (options or {}).get("scenario", 0) % len(self.scenarios)
            sc = dict(self.scenarios[i])
            sc.setdefault("ignition", None)
            if "head_start_min" not in sc:
                sc["head_start_min"] = self._sample_head_start(self.rng)
            return sc, ("pinned", i)
        if self._pool:
            i = int(self.rng.integers(len(self._pool)))
            return dict(self._pool[i]), ("pool", i)
        return self._draw_scenario(self.rng), None

    def _ignition_cell(self, sc):
        """Resolve a scenario's ignition to a concrete (row, col)."""
        if sc.get("ignition"):
            return tuple(sc["ignition"])
        ys, xs = np.nonzero(self.ls.burnable)
        frac = sc.get("ignition_frac")
        i = (int(frac * len(ys)) if frac is not None
             else int(self.rng.integers(len(ys))))
        return int(ys[i]), int(xs[i])

    def _twin_arrivals(self, weather, row, col, key):
        """Arrival-time field of the no-water twin, built once per scenario."""
        if key is not None and key in self._twin_toa:
            return self._twin_toa[key]
        twin = self._new_sim(weather)
        twin.ignite(row, col)
        self._advance_with_wind(twin, self.head_start + self.episode_hours * 60.0)
        # Never-burned cells come back NaN; +inf compares cleanly against a clock.
        arrival = np.nan_to_num(twin.matrices["time_of_arrival"].astype(np.float32),
                                nan=np.inf)
        if key is not None:
            self._twin_toa[key] = arrival
        return arrival

    def twin_burned_mask(self):
        """Cells the no-water twin has burned by the current sim clock."""
        return self._twin_arrival <= self.fs.t

    def _wind_at(self, t):
        """Upwind direction (deg) at sim time t, drifting through the episode."""
        i = min(int(t / WIND_UPDATE_MIN), len(self._wind_traj) - 1)
        return float(self._wind_traj[i])

    def _wind_trajectory(self, sc):
        """Piecewise-constant upwind direction over the episode, from the scenario."""
        rng = np.random.default_rng(sc["landscape_seed"])
        total = self.head_start + self.episode_hours * 60.0
        n = int(total / WIND_UPDATE_MIN) + 2
        steps = rng.normal(0.0, WIND_DRIFT_DEG, n).cumsum()
        return (sc["wind_direction"] + steps) % 360.0

    def _advance_with_wind(self, sim, until):
        """Advance a sim to `until` minutes, following the wind trajectory."""
        step = self.dt / 60.0
        while until - sim.t > CLOCK_TOL:
            sim.wind_direction[:] = self._wind_at(sim.t)
            before = sim.t
            sim.advance(min(step, until - sim.t))
            if sim.t <= before:
                break

    def _apply_wind(self):
        """Point the sim and the observation at the current wind direction."""
        deg = self._wind_at(self.fs.t)
        self.fs.wind_direction[:] = deg
        th = np.deg2rad((deg + 180.0) % 360.0)
        # Downwind unit vector in map frame (x = east, y = south).
        self._wind = np.array([np.sin(th), -np.cos(th),
                               self._wind_speed / 50.0], np.float32)

    def _new_sim(self, weather):
        """Fresh fire sim on the current landscape, sized to the episode."""
        return FireSim(self.ls, weather,
                       duration_min=self.episode_hours * 60 + self.head_start,
                       band_duration=self.band_duration)

    def step(self, actions):
        """Advance all drones by dt in sub-steps, then advance the fire."""
        self.steps += 1
        navigation_before = self._navigation_distances()
        on_target = np.array(
            [self._fly(d, actions[name])
             for name, d in zip(self.agents, self.drones)], np.float32)
        navigation_after = self._navigation_distances()
        self._navigation_progress = (
            (navigation_before - navigation_after) / self._span)
        # The action and progress above use the mode visible in the preceding
        # observation. Update only now so the next observation is consistent.
        self._update_refilling_modes()

        self._update_occupancy()
        self._apply_wind()
        self.fs.advance(self.dt / 60.0)
        new_burned = self._refresh_fire()
        twin_new = self._twin_new_burned()
        reward = self._reward(new_burned, twin_new, on_target)
        truncated = self.steps >= self.episode_steps

        names = self.agents
        self._refresh_layers()
        obs = {a: self._obs(d) for a, d in zip(names, self.drones)}
        rewards = {a: float(r) for a, r in zip(names, reward)}
        terminations = {a: False for a in names}
        truncations = {a: truncated for a in names}
        # Makes the learner bootstrap gamma*V(s_T) rather than treating the
        # horizon as death-with-value-0.
        infos = {a: ({"TimeLimit.truncated": True} if truncated else {})
                 for a in names}
        if truncated:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    def _fly(self, drone, action):
        """Fly one drone through dt; returns the threat-weighted wetting landed."""
        cfg = self.drone_cfg
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        on_target = np.zeros(1, np.float32)   # float32 accumulation, as stored
        for _ in range(self.substeps):
            start = drone.pos.copy()
            drone.step(a[0], a[1], SUBSTEP_S, self.extent)
            row, col = self._cell_of(drone)
            # Per sub-step: a drone covers 225 m per decision and could
            # otherwise cross a lake unnoticed.
            over_water = self._water[row, col] > 0
            litres = drone.pump(a[2], SUBSTEP_S, over_water=over_water)
            if litres > 0.0:
                gain = self.fs.drop_along(start, drone.pos, cfg.drop_radius_m,
                                          litres, absorb=cfg.soak_coeff)
                on_target[0] += float((gain * self._threat_weight).sum())
        return float(on_target[0])

    def _reward(self, new_burned, twin_new_burned, on_target_litres):
        """Per-drone reward vector; coefficients live in conf["reward"]."""
        burn = (self.penalty * (twin_new_burned - new_burned)
                / self._burnable_total)
        water = self.water_bonus * on_target_litres / self._water_norm

        shaping = self.approach_coeff * self._navigation_progress

        return burn + water + shaping

    def _navigation_distances(self):
        """Distance to each drone's current target, before the fire advances."""
        distances = np.zeros(len(self.drones), np.float32)
        for i, drone in enumerate(self.drones):
            targets = self._water_xy if drone.refilling else self._fire_xy
            if len(targets):
                distances[i] = _nearest(targets, drone.pos)[1]
        return distances

    def _update_refilling_modes(self):
        """Apply low/full tank hysteresis before movement and reward."""
        for drone in self.drones:
            tank_fraction = drone.tank / self.drone_cfg.tank_capacity

            if tank_fraction <= 0.10:
                drone.refilling = True
            elif tank_fraction >= 0.95:
                drone.refilling = False

    def _twin_new_burned(self):
        """Newly burned cell count in the no-water twin since the last call."""
        total = int(self.twin_burned_mask().sum())
        new = total - self._twin_burned
        self._twin_burned = total
        return new

    def _refresh_fire(self):
        """Recompute the burn caches; returns the newly burned cell count."""
        # phi < 0, not fire_type: it includes the ignition cell from t=0.
        burned = self.fs.matrices["phi"] < 0.0
        unburned_fuel = ~burned & self.ls.burnable
        frontier = self._frontier_mask(burned, unburned_fuel)

        self._fire_xy = self._centres(np.argwhere(frontier))
        self._frontier_f = frontier.astype(np.float32)
        self._burned_f = burned.astype(np.float32)
        self._threatened, self._threat_weight = self._threat_field(
            frontier, unburned_fuel)

        new = int(burned.sum()) - self._burned_count
        self._burned_count += new
        return new

    def _frontier_mask(self, burned, unburned_fuel):
        """Burned cells 4-adjacent to unburned fuel: the edge that can advance."""
        frontier = np.zeros_like(burned)
        frontier[1:, :]  |= unburned_fuel[:-1, :]
        frontier[:-1, :] |= unburned_fuel[1:, :]
        frontier[:, 1:]  |= unburned_fuel[:, :-1]
        frontier[:, :-1] |= unburned_fuel[:, 1:]
        return frontier & burned

    def _threat_field(self, frontier, unburned_fuel):
        """(threatened mask, weight) for fuel the front is about to reach."""
        # Weighted by how fast the nearest front moves, so defending the head
        # counts for more than defending a backing edge. Dilating only the
        # fire's padded bounding box: a 7x7 footprint over the whole grid cost
        # more per step than advancing the fire itself.
        weight = np.zeros(frontier.shape, np.float32)
        threatened = np.zeros_like(frontier)
        if not frontier.any():
            return threatened, weight
        rs, cs = np.nonzero(frontier)
        pad = self._threat_disk.shape[0]
        r0, r1 = max(0, rs.min() - pad), min(frontier.shape[0], rs.max() + pad + 1)
        c0, c1 = max(0, cs.min() - pad), min(frontier.shape[1], cs.max() + pad + 1)
        box = (slice(r0, r1), slice(c0, c1))
        spread = np.where(frontier[box], self.fs.matrices["spread_rate"][box], 0.0)
        reach = grey_dilation(spread, footprint=self._threat_disk)
        threatened[box] = (reach > 0.0) & unburned_fuel[box]
        weight[box] = (np.clip(reach / SPREAD_RATE_REF, 0.0, 1.0)
                       * threatened[box])
        return threatened, weight

    def _centres(self, coords):
        """(x, y) metre centres of an array of (row, col) cell indices."""
        return (coords[:, ::-1] + 0.5) * self.cell

    def _cell_of(self, drone):
        """(row, col) of the cell the drone is currently over."""
        rows, cols = self.ls.shape
        col = min(int(drone.pos[0] / self.cell), cols - 1)
        row = min(int(drone.pos[1] / self.cell), rows - 1)
        return row, col

    def _target_vec(self, xy, pos):
        """(unit dx, unit dy, flight minutes, present) to the nearest point."""
        # Flight time rather than metres, so it does not depend on map size.
        if len(xy) == 0:
            return np.zeros(4, np.float32)
        d, dist = _nearest(xy, pos)
        minutes = dist / (self.drone_cfg.max_speed * 60.0)
        return np.array([d[0] / (dist + 1e-9), d[1] / (dist + 1e-9),
                         minutes, 1.0], np.float32)

    def fire_target_vec(self, pos):
        """FIRE block for a position, regardless of the fire_vector setting."""
        return self._target_vec(self._fire_xy, pos)

    def _pool_layers(self, layers):
        """Mean-pool the whole grid once, so each drone only has to crop it."""
        # Also makes the coarse view world-aligned rather than ego-aligned, so
        # moving one cell no longer reshuffles every coarse pixel.
        f = self.coarse_factor
        rows, cols = self.ls.shape
        pr, pc = -rows % f, -cols % f          # pad up to a whole coarse cell
        pooled = np.empty((len(layers), (rows + pr) // f, (cols + pc) // f),
                          np.float32)
        for i, a in enumerate(layers):
            padded = np.pad(a, ((0, pr), (0, pc))) if pr or pc else a
            pooled[i] = padded.reshape(padded.shape[0] // f, f,
                                       padded.shape[1] // f, f).mean(axis=(1, 3))
        return pooled

    def _refresh_layers(self):
        """Assemble the observation planes and their globally pooled version."""
        base = (self._frontier_f, self._burned_f,
                self.fs.wetness.astype(np.float32), self._water,
                self._burnable_f, self._elev_f,
                self._threat_weight, self._occ_f)
        self._layers = (base + self._fuel_f
                        if self.actor_observation_mode == "terrain_fuel_v1"
                        else base)
        self._coarse = self._pool_layers(self._layers)

    def _patch(self, arrs, row, col, k=None):
        """Egocentric k x k crop of each array, zero-padded at edges."""
        k = k or self.window
        h = k // 2
        rows, cols = arrs[0].shape
        out = np.zeros((len(arrs), k, k), np.float32)
        r0, r1 = max(0, row - h), min(rows, row + h + 1)
        c0, c1 = max(0, col - h), min(cols, col + h + 1)
        for i, a in enumerate(arrs):
            out[i, r0 - row + h:r1 - row + h,
                c0 - col + h:c1 - col + h] = a[r0:r1, c0:c1]
        return out

    def _teammate_blocks(self, drone):
        """Nearest-K teammate features, distance-sorted; empty slots stay zero."""
        k = self.teammate_slots
        s = TEAMMATE_STRIDE
        out = np.zeros(s * k, np.float32)
        others = [d for d in self.drones if d is not drone]
        if k == 0 or not others:
            return out
        diffs = np.array([o.pos - drone.pos for o in others])
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        for slot, j in enumerate(np.argsort(dists)[:k]):
            u = diffs[j] / (dists[j] + 1e-9)
            # Tank level lets the team divide roles: who refills, who holds.
            out[s * slot:s * slot + s] = (
                u[0], u[1], dists[j] / (self.drone_cfg.max_speed * 60.0), 1.0,
                others[j].tank / self.drone_cfg.tank_capacity)
        return out

    def _obs(self, drone):
        """Build one drone's {vec, fine, coarse} observation."""
        row, col = self._cell_of(drone)
        v = np.empty(N_VEC, np.float32)
        v[VEL]   = drone.vel / self.drone_cfg.max_speed
        v[TANK]  = drone.tank / self.drone_cfg.tank_capacity
        # Edge distances, not absolute position: the landscape is fresh every
        # episode, so position carries nothing transferable.
        v[EDGE]  = np.concatenate([drone.pos, self.extent - drone.pos]) / self._span
        v[FIRE]  = (self._target_vec(self._fire_xy, drone.pos)
                    if self.fire_vector else 0.0)
        v[WATER] = self._target_vec(self._water_xy, drone.pos)
        v[WIND]  = self._wind
        # Redundant with the fine water channel, but the strided convs blur the
        # patch centre. This now tells the actor where automatic refill is on.
        v[CAN_REFILL] = float(self._water[row, col] > 0)
        v[REFILLING] = float(drone.refilling)
        team   = self._teammate_blocks(drone)
        patch  = self._patch(self._layers, row, col)
        f = self.coarse_factor
        coarse = self._patch(self._coarse, row // f, col // f,
                             k=self.coarse_window)
        return {"vec": np.concatenate([v, team]),
                "fine": patch.transpose(1, 2, 0),
                "coarse": coarse.transpose(1, 2, 0)}

    def _update_occupancy(self):
        """Rebuild the drone-count grid used by both observations and state()."""
        self._occ_f = np.zeros(self.ls.shape, np.float32)
        for d in self.drones:
            self._occ_f[self._cell_of(d)] += 1.0

    def state(self):
        """Global critic view: the whole grid pooled by state_factor."""
        # Privileged -- never fed to the actors, so execution stays decentralized.
        f = self.state_factor
        shape = (self.ls.shape[0] // f, self.ls.shape[1] // f)
        pooled = self._pooled_state_planes(f, shape)
        wind = np.broadcast_to(self._wind[:, None, None], (3, *shape))
        scalars = self._state_scalars()
        planes = np.broadcast_to(scalars[:, None, None], (len(scalars), *shape))
        return np.concatenate([pooled, wind, planes]).transpose(1, 2, 0)

    def _pooled_state_planes(self, f, shape):
        """Spatial critic planes, mean-pooled onto `shape`."""
        # Recomputed: a cached grid goes stale for callers that move a drone.
        self._update_occupancy()
        fuel = self._burnable_f * (1.0 - self._burned_f)
        layers = [self._burned_f, self._frontier_f, fuel,
                  self.fs.wetness.astype(np.float32),
                  self._elev_f, self._occ_f, self._threat_weight,
                  self.twin_burned_mask().astype(np.float32)]
        weighted_indices = [5]
        if self.critic_state_mode in {
                "agent_conditioned_v1", "agent_conditioned_v2"}:
            tank = np.zeros(self.ls.shape, np.float32)
            velocity_x = np.zeros(self.ls.shape, np.float32)
            velocity_y = np.zeros(self.ls.shape, np.float32)
            for drone in self.drones:
                cell = self._cell_of(drone)
                tank[cell] += drone.tank / self.drone_cfg.tank_capacity
                velocity_x[cell] += drone.vel[0] / self.drone_cfg.max_speed
                velocity_y[cell] += drone.vel[1] / self.drone_cfg.max_speed
            layers.extend((self._water, tank, velocity_x, velocity_y))
            weighted_indices.extend((9, 10, 11))
            if self.critic_state_mode == "agent_conditioned_v2":
                layers.extend(self._fuel_f)
        layers = np.stack(layers)
        pooled = layers.reshape(len(layers), shape[0], f, shape[1], f) \
                       .mean(axis=(2, 4))
        # Rescale drone-weighted planes to team fractions per block. Occupancy
        # sums to one; tank and signed velocity sums are team means.
        pooled[weighted_indices] *= f * f / len(self.drones)
        return pooled

    def _state_scalars(self):
        """Team size, mean tank, and the real and counterfactual burn fractions."""
        # _burned_f.sum(), not _burned_count: the latter excludes the head-start
        # burn that _twin_burned includes, which would mismatch the pair.
        tank = np.mean([d.tank for d in self.drones]) / self.drone_cfg.tank_capacity
        return np.array([len(self.drones) / 10.0, tank,
                         float(self._burned_f.sum()) / self._burnable_total,
                         self._twin_burned / self._burnable_total], np.float32)

    def render(self):
        """Update the live view, redrawing the fire only when it has moved."""
        if self.render_mode != "human":
            return
        from ..firesim.render import LiveView
        if self._view is None:
            self._view = LiveView(self.fs, sim_hours=self.episode_hours)
            self._rendered_t = -1.0
        self._view.set_drones(np.array([d.pos / self.cell for d in self.drones]))
        if self.fs.t != self._rendered_t:
            self._rendered_t = self.fs.t
            self._view.update()
        else:
            self._view.fig.canvas.draw_idle()
            self._view.fig.canvas.flush_events()

    def finish_render(self):
        """Keep the last rendered frame on screen until the window is closed."""
        if self._view is not None:
            self._view.finish()

    def close(self):
        """Close the live view if one was opened."""
        if self._view is not None:
            import matplotlib.pyplot as plt
            plt.close(self._view.fig)
            self._view = None
