#!/usr/bin/env python3
"""Generate a clean simulation-derived map for the report cover."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from wildfire_swarm.config import load_config
from wildfire_swarm.env import WildfireEnv
from wildfire_swarm.firesim.render import draw_fuel, hillshade
from wildfire_swarm.policies import make_actor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "benchmark.yaml"
DEFAULT_CHECKPOINT = (
    ROOT / "runs" / "final_run" / "checkpoints" / "checkpoint_9270720.pt"
)
DEFAULT_OUTPUT = ROOT / "latex" / "figures" / "cover_map.pdf"
DEFAULT_SCENARIO = 49
DEFAULT_SEED = 1049
DEFAULT_SNAPSHOT_MINUTES = 150.0

FIRE_CMAP = LinearSegmentedColormap.from_list(
    "cover_fire",
    ("#4A0909", "#A7190B", "#F0440B", "#FF9D0A", "#FFF06A"),
)


def rollout_snapshot(conf, checkpoint, scenario, seed, snapshot_minutes):
    """Run the learned policy and retain paths and maximum deposited wetness."""
    env = WildfireEnv(conf)
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    actor = make_actor(env, checkpoint)
    positions = [np.stack([drone.pos.copy() for drone in env.drones])]
    maximum_wetness = env.fs.wetness.copy()
    target_steps = min(
        int(round(snapshot_minutes * 60.0 / env.dt)), env.episode_steps
    )
    while env.agents and env.steps < target_steps:
        obs, _, _, _, _ = env.step(actor(obs))
        positions.append(np.stack([drone.pos.copy() for drone in env.drones]))
        np.maximum(maximum_wetness, env.fs.wetness, out=maximum_wetness)
    return env, np.stack(positions), maximum_wetness


def water_overlay(wetness):
    """Render water drops as a luminous cyan layer."""
    rgba = np.zeros((*wetness.shape, 4), dtype=float)
    rgba[..., :3] = to_rgb("#18D9FF")
    rgba[..., 3] = 0.36 * np.sqrt(np.clip(wetness, 0.0, 1.0))
    return rgba


def cover_figure(env, positions, maximum_wetness):
    """Create the label-free square cover artwork."""
    fig, ax = plt.subplots(figsize=(7.5, 7.5), facecolor="#101612")
    draw_fuel(ax, env.ls, hillshade(env.ls), fuel_alpha=1.0, hs_alpha=0.30)

    arrival = env.fs.matrices["time_of_arrival"].astype(float) / 60.0
    arrival[~env.fs.burned] = np.nan
    finite = arrival[np.isfinite(arrival)]
    if finite.size:
        ax.imshow(
            arrival,
            cmap=FIRE_CMAP,
            vmin=float(finite.min()),
            vmax=float(finite.max()),
            alpha=1.0,
            zorder=4,
        )
    ax.imshow(water_overlay(maximum_wetness), zorder=5)
    if np.any(env._frontier_f):
        ax.contour(
            env._frontier_f,
            levels=[0.5],
            colors="#FF3B0A",
            linewidths=2.6,
            zorder=7,
        )

    paths = positions / env.cell
    for agent in range(paths.shape[1]):
        ax.scatter(
            paths[-1, agent, 0],
            paths[-1, agent, 1],
            marker="D",
            s=135,
            c="#FFFDF5",
            edgecolors="#171717",
            linewidths=2.4,
            zorder=10,
        )

    ax.set_xlim(-0.5, env.ls.shape[1] - 0.5)
    ax.set_ylim(env.ls.shape[0] - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#EAF7EE")
        spine.set_linewidth(2.0)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.985)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--scenario", type=int, default=DEFAULT_SCENARIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--snapshot-minutes", type=float, default=DEFAULT_SNAPSHOT_MINUTES
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    env, positions, maximum_wetness = rollout_snapshot(
        load_config(args.config),
        args.checkpoint,
        args.scenario,
        args.seed,
        args.snapshot_minutes,
    )
    fig = cover_figure(env, positions, maximum_wetness)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=360, facecolor=fig.get_facecolor())
    png = args.out.with_suffix(".png")
    fig.savefig(png, dpi=360, facecolor=fig.get_facecolor())
    print(
        f"scenario {args.scenario}, seed {args.seed}, "
        f"{100 * env.fs.burned_fraction():.1f}% burned -> {args.out} and {png}"
    )
    env.close()


if __name__ == "__main__":
    main()
