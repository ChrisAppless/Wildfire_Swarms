"""Generate a frozen scenario-set YAML file.

Bare filenames are written under configs/. Existing files are protected unless
--force is passed explicitly.

    uv run python scripts/make_yaml_scenario.py validation.yaml \
        --count 64 --seed 20260805
"""
import argparse
import os
import pathlib

import numpy as np

from wildfire_swarm.config import DEFAULT_CONFIG, load_config
from wildfire_swarm.firesim import landscape as L

ROOT = pathlib.Path(__file__).parents[1]
CONFIGS = ROOT / "configs"

HEADER = """# Frozen {name} scenarios.
# Generated once by scripts/make_yaml_scenario.py with count={count}, seed={seed}.
# Do not regenerate after this set has been used to compare policies.
#
# Every scenario parameter is explicit, so map generation and reset-time RNG
# consumption cannot change which fire this entry describes.
extends: {base}

scenarios:"""


def _stratified(lo, hi, n, rng):
    """n values evenly covering [lo, hi], jittered within their bin, shuffled."""
    # Guarantees the wind and fire-age axes are covered rather than leaving it
    # to the draw.
    edges = np.linspace(lo, hi, n + 1)
    vals = edges[:-1] + rng.random(n) * np.diff(edges)
    rng.shuffle(vals)
    return vals


def _scenario_yaml(land, seed, wind, direction, head, rng):
    """The YAML lines for one scenario, drawing its landscape and ignition."""
    ls = L.generate(L.LandscapeConfig(**land), seed=seed)
    ys, xs = np.nonzero(ls.burnable)
    j = int(rng.integers(len(ys)))
    return [f"  - landscape_seed: {seed}",
            f"    wind_speed: {wind:.2f}",
            f"    wind_direction: {direction:.1f}",
            f"    ignition: [{int(ys[j])}, {int(xs[j])}]",
            f"    head_start_min: {head:.1f}"]


def _resolve_output(filename):
    """Resolve a bare name under configs/, or an explicit path under the repo."""
    out = pathlib.Path(filename)
    if out.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("output filename must end in .yaml or .yml")
    if not out.is_absolute():
        out = CONFIGS / out if out.parent == pathlib.Path(".") else ROOT / out
    return out.resolve()


def _generate_yaml(conf, count, seed, name, base):
    """Return (YAML text, sampled heads, winds) for one frozen set."""
    if count <= 0:
        raise ValueError("count must be greater than zero")

    land = dict(conf["landscape"])
    land.pop("seed")
    e = conf["env"]
    rng = np.random.default_rng(seed)

    head = e["head_start_min"]
    head_lo, head_hi = head if isinstance(head, (list, tuple)) else (head, head)
    heads = _stratified(head_lo, head_hi, count, rng)
    winds = _stratified(*e["wind_speed_range"], count, rng)
    directions = _stratified(0.0, 360.0, count, rng)

    lines = [HEADER.format(name=name, count=count, seed=seed, base=base)]
    used_seeds = set()
    for i in range(count):
        landscape_seed = int(rng.integers(2**31))
        while landscape_seed in used_seeds:
            landscape_seed = int(rng.integers(2**31))
        used_seeds.add(landscape_seed)
        lines += _scenario_yaml(land, landscape_seed, winds[i], directions[i],
                                heads[i], rng)
    return "\n".join(lines) + "\n", heads, winds


def write_scenario_set(filename, config, count, seed, force=False):
    """Generate and write one scenario set, protecting existing files."""
    out = _resolve_output(filename)
    if out.exists() and not force:
        raise FileExistsError(f"{out} already exists; pass --force to replace it")

    config = pathlib.Path(config).resolve()
    conf = load_config(config)
    base = pathlib.Path(os.path.relpath(config, out.parent)).as_posix()
    text, heads, winds = _generate_yaml(
        conf, count=count, seed=seed, name=out.stem, base=base)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return out, heads, winds


def main():
    """Draw the scenarios and write them out as YAML."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("filename",
                   help="output YAML filename; bare names are placed in configs/")
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--seed", type=int, default=20260804,
                   help="generator seed; must differ from landscape.seed")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--force", action="store_true",
                   help="replace an existing output file")
    args = p.parse_args()

    try:
        out, heads, winds = write_scenario_set(
            args.filename, args.config, args.count, args.seed, args.force)
    except (FileExistsError, ValueError) as error:
        p.error(str(error))
    print(f"wrote {args.count} scenarios to {out}")
    print(f"  head_start {heads.min():.0f}-{heads.max():.0f} min, "
          f"wind {winds.min():.1f}-{winds.max():.1f} km/h")


if __name__ == "__main__":
    main()
