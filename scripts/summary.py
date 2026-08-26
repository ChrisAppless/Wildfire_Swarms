"""Generate the report's two-panel wildfire-environment overview."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from wildfire_swarm.config import load_config
from wildfire_swarm.env import WildfireEnv
from wildfire_swarm.firesim.render import (
    FUEL_COLORS,
    FUEL_NAMES,
    draw_fuel,
    draw_ignition,
    draw_wind,
    hillshade,
)
from wildfire_swarm.policies import make_actor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "benchmark.yaml"
DEFAULT_OUTPUT = ROOT / "latex" / "figures" / "environment_overview.pdf"


def _rollout_snapshot(conf, policy, seed, scenario, snapshot_minutes):
    """Run a deterministic episode until the requested post-arrival time."""
    env = WildfireEnv(conf)
    options = None if scenario is None else {"scenario": scenario}
    obs, _ = env.reset(seed=seed, options=options)
    actor = make_actor(env, policy)
    target_steps = min(
        int(round(snapshot_minutes * 60.0 / env.dt)), env.episode_steps
    )
    while env.agents and env.steps < target_steps:
        obs, _, _, _, _ = env.step(actor(obs))
    return env


def _fuel_legend(ax):
    handles = [Patch(facecolor=color, edgecolor="none") for color in FUEL_COLORS]
    ax.legend(
        handles,
        FUEL_NAMES,
        loc="lower left",
        ncol=2,
        fontsize=7,
        columnspacing=0.8,
        handlelength=1.2,
        framealpha=0.92,
    )


def _wetness_rgba(wetness):
    rgba = np.zeros((*wetness.shape, 4), dtype=float)
    rgba[..., :3] = to_rgb("#00b8ff")
    rgba[..., 3] = 0.80 * np.sqrt(np.clip(wetness, 0.0, 1.0))
    return rgba


def report_figure(env):
    """Create a compact terrain panel and an annotated suppression snapshot."""
    hs = hillshade(env.ls)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0))
    terrain, state = axes

    draw_fuel(terrain, env.ls, hs, hs_alpha=0.30)
    terrain.contour(
        env.ls.elevation,
        levels=7,
        colors="black",
        linewidths=0.35,
        alpha=0.35,
    )
    terrain.set_title(
        f"(a) Procedural terrain and fuels\n"
        f"Elevation {env.ls.elevation.min():.0f}--{env.ls.elevation.max():.0f} m"
    )
    _fuel_legend(terrain)

    draw_fuel(state, env.ls, hs, fuel_alpha=0.60, hs_alpha=0.18)
    burned_rgba = np.zeros((*env.fs.burned.shape, 4), dtype=float)
    burned_rgba[..., :3] = to_rgb("#4b1f1f")
    burned_rgba[..., 3] = 0.72 * env.fs.burned.astype(float)
    state.imshow(burned_rgba)
    state.imshow(_wetness_rgba(env.fs.wetness))
    if np.any(env._frontier_f):
        state.contour(
            env._frontier_f,
            levels=[0.5],
            colors="#ff2d2d",
            linewidths=1.5,
            zorder=5,
        )
    drones = np.array([drone.pos / env.cell for drone in env.drones])
    state.scatter(
        drones[:, 0],
        drones[:, 1],
        marker="D",
        c="white",
        edgecolors="black",
        linewidths=0.8,
        s=42,
        zorder=7,
    )
    ignition = env._ignition_cell(env.current_scenario)
    draw_ignition(state, *ignition)
    current_wind = SimpleNamespace(
        upwind_direction=float(env._wind_at(env.fs.t)),
        wind_speed_10m=float(env._wind_speed),
    )
    draw_wind(state, current_wind)
    elapsed_hours = env.steps * env.dt / 3600.0
    state.set_title(
        f"(b) Suppression snapshot\n"
        f"{elapsed_hours:.1f} h after UAV arrival"
    )
    state.legend(
        handles=[
            Patch(facecolor="#4b1f1f", alpha=0.72, label="burned"),
            Line2D([0], [0], color="#ff2d2d", lw=1.5, label="active front"),
            Patch(facecolor="#00b8ff", alpha=0.70, label="deposited water"),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor="white",
                markeredgecolor="black",
                markersize=6,
                label="UAV",
            ),
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor="cyan",
                markeredgecolor="black",
                markersize=9,
                label="ignition",
            ),
        ],
        loc="upper right",
        fontsize=7,
        framealpha=0.92,
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-0.5, env.ls.shape[1] - 0.5)
        ax.set_ylim(env.ls.shape[0] - 0.5, -0.5)
    fig.tight_layout(w_pad=0.8)
    return fig


def main():
    """Roll out one episode and save the reproducible report figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument(
        "--policy",
        default="scripted",
        help="'none', 'random', 'scripted', or a BenchMARL checkpoint .pt",
    )
    parser.add_argument("--seed", type=int, default=1021)
    parser.add_argument(
        "--scenario",
        type=int,
        default=21,
        help="index into a config's pinned scenarios (default: 21)",
    )
    parser.add_argument(
        "--snapshot-minutes",
        type=float,
        default=90.0,
        help="minutes of suppression to simulate before drawing the snapshot",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    env = _rollout_snapshot(
        load_config(args.config),
        args.policy,
        args.seed,
        args.scenario,
        args.snapshot_minutes,
    )
    fig = report_figure(env)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=240, bbox_inches="tight")
    if args.out.suffix.lower() == ".pdf":
        fig.savefig(args.out.with_suffix(".png"), dpi=240, bbox_inches="tight")
    print(
        f"burned {100 * env.fs.burned_fraction():.1f}% after "
        f"{env.steps * env.dt / 3600.0:.1f} h of suppression -> {args.out}"
    )
    env.close()


if __name__ == "__main__":
    main()
