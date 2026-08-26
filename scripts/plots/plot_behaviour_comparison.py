#!/usr/bin/env python3
"""Plot matched scripted and MAPPO trajectories for a benchmark fire."""
import argparse
from dataclasses import dataclass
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
from wildfire_swarm.firesim.render import draw_fuel, draw_wind, hillshade
from wildfire_swarm.policies import make_actor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "benchmark.yaml"
DEFAULT_CHECKPOINT = (
    ROOT / "runs" / "final_run" / "checkpoints" / "checkpoint_9270720.pt"
)
DEFAULT_OUTPUT = ROOT / "latex" / "figures" / "behaviour_comparison.pdf"
DEFAULT_SCENARIO = 15
DEFAULT_SEED = 1015
UAV_COLORS = ("#7B2CBF", "#E76F51", "#2A9D8F", "#F4A261")


@dataclass
class RolloutView:
    """Data needed to reproduce one policy panel without retaining the env."""

    policy: str
    landscape: object
    burned: np.ndarray
    frontier: np.ndarray
    maximum_wetness: np.ndarray
    positions: np.ndarray
    ignition: tuple[int, int]
    wind_direction: float
    wind_speed: float
    cell_size: float
    burned_fraction: float


def run_rollout(conf, policy, scenario, seed):
    """Run one complete matched episode and retain its spatial history."""
    env = WildfireEnv(conf)
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    actor = make_actor(env, policy)
    positions = [np.stack([drone.pos.copy() for drone in env.drones])]
    maximum_wetness = env.fs.wetness.copy()

    while env.agents:
        obs, _, _, _, _ = env.step(actor(obs))
        positions.append(np.stack([drone.pos.copy() for drone in env.drones]))
        np.maximum(maximum_wetness, env.fs.wetness, out=maximum_wetness)

    view = RolloutView(
        policy=str(policy),
        landscape=env.ls,
        burned=env.fs.burned.copy(),
        frontier=env._frontier_f.astype(bool).copy(),
        maximum_wetness=maximum_wetness,
        positions=np.stack(positions),
        ignition=env._ignition_cell(env.current_scenario),
        wind_direction=float(env._wind_at(env.fs.t)),
        wind_speed=float(env._wind_speed),
        cell_size=float(env.cell),
        burned_fraction=float(env.fs.burned_fraction()),
    )
    env.close()
    return view


def rgba_overlay(mask, color, alpha):
    """Turn a scalar mask into a constant-colour variable-alpha image."""
    rgba = np.zeros((*mask.shape, 4), dtype=float)
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = alpha * np.sqrt(np.clip(mask, 0.0, 1.0))
    return rgba


def draw_panel(ax, view, title):
    """Draw one policy's final fire, water footprint, and UAV trajectories."""
    draw_fuel(
        ax,
        view.landscape,
        hillshade(view.landscape),
        fuel_alpha=0.52,
        hs_alpha=0.18,
    )
    ax.imshow(rgba_overlay(view.burned.astype(float), "#5A2A22", 0.72))
    ax.imshow(rgba_overlay(view.maximum_wetness, "#00B8F0", 0.72))
    if np.any(view.frontier):
        ax.contour(
            view.frontier.astype(float),
            levels=[0.5],
            colors="#FF2D2D",
            linewidths=1.35,
            zorder=6,
        )

    paths = view.positions / view.cell_size
    for agent, color in enumerate(UAV_COLORS[: paths.shape[1]]):
        ax.plot(
            paths[:, agent, 0],
            paths[:, agent, 1],
            color=color,
            linewidth=1.05,
            alpha=0.78,
            zorder=7,
        )
        ax.scatter(
            paths[-1, agent, 0],
            paths[-1, agent, 1],
            marker="D",
            s=31,
            c=color,
            edgecolors="black",
            linewidths=0.65,
            zorder=9,
        )

    row, col = view.ignition
    ax.plot(col, row, marker="*", ms=11, mfc="#FFCF33", mec="black", zorder=10)
    weather = SimpleNamespace(
        upwind_direction=view.wind_direction,
        wind_speed_10m=view.wind_speed,
    )
    draw_wind(ax, weather)
    ax.set_title(f"{title}: {100 * view.burned_fraction:.1f}% burned")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, view.landscape.shape[1] - 0.5)
    ax.set_ylim(view.landscape.shape[0] - 0.5, -0.5)


def comparison_figure(scripted, learned):
    """Create the report's paired qualitative behaviour figure."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.15))
    draw_panel(axes[0], scripted, "(a) Scripted")
    draw_panel(axes[1], learned, "(b) MAPPO")
    handles = [
        Patch(facecolor="#5A2A22", alpha=0.72, label="burned area"),
        Line2D([0], [0], color="#FF2D2D", lw=1.4, label="active front"),
        Patch(facecolor="#00B8F0", alpha=0.72, label="water-drop footprint"),
        Line2D(
            [0],
            [0],
            color=UAV_COLORS[0],
            marker="D",
            markeredgecolor="black",
            markersize=5,
            lw=1.1,
            label="UAV path and final position",
        ),
        Line2D(
            [0],
            [0],
            color="none",
            marker="*",
            markerfacecolor="#FFCF33",
            markeredgecolor="black",
            markersize=8,
            label="ignition",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--scenario", type=int, default=DEFAULT_SCENARIO)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"UAV spawn seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    seed = args.seed
    conf = load_config(args.config)

    scripted = run_rollout(conf, "scripted", args.scenario, seed)
    learned = run_rollout(conf, args.checkpoint, args.scenario, seed)
    improvement = 100.0 * (
        scripted.burned_fraction - learned.burned_fraction
    )
    fig = comparison_figure(scripted, learned)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=240, bbox_inches="tight")
    if args.out.suffix.lower() == ".pdf":
        fig.savefig(args.out.with_suffix(".png"), dpi=240, bbox_inches="tight")
    print(
        f"scenario {args.scenario}, seed {seed}: scripted "
        f"{100 * scripted.burned_fraction:.2f}% vs MAPPO "
        f"{100 * learned.burned_fraction:.2f}% burned "
        f"({improvement:+.2f} pp) -> {args.out}"
    )


if __name__ == "__main__":
    main()
