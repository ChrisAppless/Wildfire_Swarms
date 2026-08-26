#!/usr/bin/env python3
"""Plot the report's training-reward figure from the saved scalar logs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "latex" / "figures"

STAGES = (
    {
        "run": ROOT / "runs" / "promising_run_1",
        "title": "(a) Promising stage: 4 UAVs, 3 h",
        "selected_frames": 12_778_560,
    },
    {
        "run": ROOT / "runs" / "final_run",
        "title": "(b) Fine-tuning stage: 8 UAVs, 4 h",
        "selected_frames": 9_270_720,
    },
)


def scalar_file(run_dir: Path, name: str) -> Path:
    matches = list(run_dir.glob(f"*/scalars/{name}.csv"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {name}.csv below {run_dir}, found {len(matches)}")
    return matches[0]


def load_curve(run_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(scalar_file(run_dir, name), delimiter=",")
    counters = np.loadtxt(scalar_file(run_dir, "counters_total_frames"), delimiter=",")
    frames = np.interp(values[:, 0], counters[:, 0], counters[:, 1]) / 1_000_000
    return frames, values[:, 1]


def centred_rolling_mean(x: np.ndarray, y: np.ndarray, window: int = 51) -> tuple[np.ndarray, np.ndarray]:
    window = min(window, len(y) if len(y) % 2 else len(y) - 1)
    weights = np.ones(window) / window
    return x[window // 2 : -(window // 2)], np.convolve(y, weights, mode="valid")


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))

    for ax, stage in zip(axes, STAGES):
        collection_x, collection_y = load_curve(stage["run"], "collection_reward_episode_reward_mean")
        eval_x, eval_y = load_curve(stage["run"], "eval_reward_episode_reward_mean")
        smooth_x, smooth_y = centred_rolling_mean(collection_x, collection_y)
        selected_million = stage["selected_frames"] / 1_000_000

        ax.plot(collection_x, collection_y, color="#4C78A8", alpha=0.18, linewidth=0.65, label="Collection mean")
        ax.plot(smooth_x, smooth_y, color="#4C78A8", linewidth=1.8, label="Collection mean (51-point average)")
        ax.plot(eval_x, eval_y, color="#E45756", marker="o", markersize=2.8, linewidth=1.1, label="Deterministic evaluation")
        ax.axvline(selected_million, color="#333333", linestyle="--", linewidth=1.0, label="Selected checkpoint")
        ax.annotate(
            f"Selected\n{selected_million:.2f} M",
            xy=(selected_million, 0.96),
            xycoords=("data", "axes fraction"),
            xytext=(-4, 0),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=7.5,
        )
        ax.set_title(stage["title"])
        ax.set_xlabel("Environment frames [million]")
        ax.grid(alpha=0.22, linewidth=0.6)
        ax.set_xlim(left=0)

    axes[0].set_ylabel("Mean episodic reward")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "training_reward.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "training_reward.png", dpi=240, bbox_inches="tight")


if __name__ == "__main__":
    main()
