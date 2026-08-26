"""YAML config loading and simulation construction shared by the entry scripts."""
import pathlib

import yaml
from .firesim import landscape as L
from .firesim.fire import FireSim, Weather

CONFIG_DIR = pathlib.Path(__file__).parents[2] / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"
# The scripted-viewer knobs live here so a run's saved config is only the RL task.
SIM_CONFIG = CONFIG_DIR / "sim.yaml"


def load_config(path):
    """Parse a YAML config file into a dict, applying any `extends:` base."""
    path = pathlib.Path(path)
    with open(path) as f:
        conf = yaml.safe_load(f) or {}
    base = conf.pop("extends", None)
    if base is None:
        return conf
    merged = load_config(path.parent / base)
    _deep_merge(merged, conf)
    return merged


def _deep_merge(base, override):
    """Recursively fold override's keys into base (lists replace, not merge)."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def build_sim(conf):
    """Build an ignited FireSim from a config dict. Returns (sim, (row, col))."""
    sim = conf["simulation"]
    land = dict(conf["landscape"])
    seed = land.pop("seed")
    ls = L.generate(L.LandscapeConfig(**land), seed=seed)
    fs = FireSim(ls, Weather(**conf["weather"]),
                 duration_min=sim["sim_time_hours"] * 60,
                 band_duration=conf["env"]["band_duration"])
    ignition = fs.ignite(*(sim["ignition"] or ()))
    return fs, ignition
