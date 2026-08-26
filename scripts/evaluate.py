"""Evaluate policies on paired scenarios and optionally save per-episode CSV."""
import argparse
import csv
from dataclasses import asdict, dataclass
import pathlib

import numpy as np

from wildfire_swarm.config import DEFAULT_CONFIG, load_config
from wildfire_swarm.env import WildfireEnv
from wildfire_swarm.env.drone import drop_intensity
from wildfire_swarm.env.wildfire_env import FIRE
from wildfire_swarm.policies import make_actor


@dataclass
class EpisodeResult:
    """Objective, reward, and behavioural metrics from one policy/scenario pair."""

    policy: str
    scenario: int
    seed: int
    episode_return: float
    burned_fraction: float
    saved_fraction: float
    saved_cells: int
    real_burned_cells: int
    twin_burned_cells: int
    reward_burn: float
    reward_water: float
    reward_approach: float
    litres_dropped: float
    litres_refilled: float
    effective_wetting: float
    effective_wetting_per_litre: float
    empty_tank_fraction: float
    drop_commands: int
    idle_commands: int
    automatic_refill_events: int
    completed_refill_cycles: int
    boundary_contacts: int
    mean_pairwise_distance_m: float
    min_pairwise_distance_m: float
    mean_desired_speed_mps: float
    mean_actual_speed_mps: float
    loaded_fire_alignment: float
    loaded_fireward_command_fraction: float
    mean_closest_fire_distance_m: float
    drones_reaching_150m: int
    fire_distance_within_150m_fraction: float
    fire_distance_within_300m_fraction: float
    fire_distance_within_600m_fraction: float
    mean_drop_distance_m: float
    median_drop_distance_m: float
    drop_within_150m_fraction: float
    mean_drop_intensity: float

    @property
    def reward_sum(self):
        """Sum of the three logged reward terms."""
        return self.reward_burn + self.reward_water + self.reward_approach

    def csv_row(self):
        """CSV representation, retaining the familiar column name `return`."""
        row = asdict(self)
        row["return"] = row.pop("episode_return")
        return row


class _RewardTracker:
    """Temporarily wrap env._reward and accumulate its exact components."""

    def __init__(self, env):
        self.env = env
        self.original = env._reward
        self.terms = {name: 0.0 for name in ("burn", "water", "approach")}
        self.effective_wetting = 0.0
        self.boundary_contacts = 0

    def __enter__(self):
        self.env._reward = self._logged_reward
        return self

    def __exit__(self, *_):
        self.env._reward = self.original

    def _logged_reward(self, new_burned, twin_new, on_target):
        env = self.env
        touching = np.array([
            np.any(d.pos <= 1e-6) or np.any(d.pos >= env.extent - 1e-6)
            for d in env.drones
        ], np.float32)

        reward = self.original(new_burned, twin_new, on_target)
        self.terms["burn"] += float(
            -env.penalty * (new_burned - twin_new) / env._burnable_total)
        self.terms["water"] += float(np.mean(
            env.water_bonus * on_target / env._water_norm))
        self.terms["approach"] += float(np.mean(
            env.approach_coeff * env._navigation_progress))
        self.effective_wetting += float(np.sum(on_target))
        self.boundary_contacts += int(touching.sum())
        return reward


def parse_args():
    """Command-line options for a paired policy evaluation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policies", nargs="+",
                   help="'none', 'random', 'scripted', or BenchMARL "
                        "checkpoint .pt paths")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed0", type=int, default=1000,
                   help="episode i uses drone-spawn seed seed0+i")
    p.add_argument("--terms", action="store_true",
                   help="print the mean reward-component breakdown")
    p.add_argument("--csv", dest="csv_path",
                   help="write one detailed row per policy and scenario")
    p.add_argument("--select-best", metavar="PATH",
                   help="write a best-checkpoint manifest, selecting only "
                        ".pt policies by mean saved fraction")
    return p.parse_args()


def main():
    """Run every policy on the same scenarios and report paired results."""
    args = parse_args()
    env = WildfireEnv(load_config(args.config))
    pinned = bool(env.scenarios)
    n = min(args.episodes, len(env.scenarios)) if pinned else args.episodes
    if pinned and n < args.episodes:
        print(f"note: config pins {n} scenarios, running all of them")

    by_policy = {}
    for spec in args.policies:
        key = str(spec)
        rows = [run_evaluation_episode(
            env, spec, seed=args.seed0 + i,
            scenario=i if pinned else None, episode_index=i)
            for i in range(n)]
        by_policy[key] = rows
        _report(key, rows, args.terms)

    _report_paired(by_policy)
    if args.csv_path:
        _write_csv(args.csv_path, by_policy)
    if args.select_best:
        _write_best_checkpoint(
            args.select_best, by_policy, args.config, n, args.seed0)


def run_evaluation_episode(env, spec, seed, scenario=None, episode_index=0):
    """Run one episode and return all objective and behavioural metrics."""
    options = None if scenario is None else {"scenario": scenario}
    obs, _ = env.reset(seed=seed, options=options)
    act = make_actor(env, spec)
    total = 0.0
    dropped = refilled = 0.0
    drops = idles = automatic_refills = completed_refills = 0
    empty = decisions = 0
    desired_speed_sum = actual_speed_sum = 0.0
    loaded_alignment_sum = 0.0
    loaded_fireward = loaded_direction_count = 0
    within_150 = within_300 = within_600 = 0
    closest_fire = np.full(len(env.drones), np.inf)
    drop_distances = []
    drop_intensities = []
    awaiting_refill = np.zeros(len(env.drones), dtype=bool)
    pairwise_sum = 0.0
    pairwise_count = 0
    pairwise_min = np.inf

    with _RewardTracker(env) as tracker:
        while env.agents:
            actions = act(obs)
            names = list(env.agents)
            action_array = np.stack([actions[name] for name in names])
            drop = action_array[:, 2]
            before_tank = np.array([d.tank for d in env.drones])

            fire_blocks = np.stack([obs[name]["vec"][FIRE] for name in names])
            fire_present = fire_blocks[:, 3] > 0.5
            fire_distance = (fire_blocks[:, 2]
                             * env.drone_cfg.max_speed * 60.0)
            closest_fire = np.minimum(
                closest_fire, np.where(fire_present, fire_distance, np.inf))
            within_150 += int(np.sum(fire_present & (fire_distance <= 150.0)))
            within_300 += int(np.sum(fire_present & (fire_distance <= 300.0)))
            within_600 += int(np.sum(fire_present & (fire_distance <= 600.0)))

            desired = action_array[:, :2]
            desired_norm = np.hypot(desired[:, 0], desired[:, 1])
            desired_speed_sum += float(
                np.minimum(desired_norm, 1.0).sum() * env.drone_cfg.max_speed)
            actual_speed_sum += float(sum(np.hypot(*d.vel) for d in env.drones))
            loaded_direction = ((before_tank > 0.1 * env.drone_cfg.tank_capacity)
                                & (desired_norm > 0.05) & fire_present)
            alignment = np.sum(desired * fire_blocks[:, :2], axis=1) / (
                desired_norm + 1e-9)
            loaded_alignment_sum += float(alignment[loaded_direction].sum())
            loaded_fireward += int(np.sum(
                loaded_direction & (alignment > 0.0)))
            loaded_direction_count += int(loaded_direction.sum())

            intensities = np.array(
                [drop_intensity(command) for command in drop], np.float32)
            drop_mask = intensities > 0.0
            idle_mask = ~drop_mask
            drops += int(drop_mask.sum())
            idles += int(idle_mask.sum())
            empty += sum(d.tank <= 1e-6 for d in env.drones)
            decisions += len(env.drones)
            drop_distances.extend(fire_distance[drop_mask & fire_present])
            drop_intensities.extend(intensities[drop_mask])

            obs, rewards, _, _, _ = env.step(actions)
            total += float(np.mean(list(rewards.values())))
            after_tank = np.array([d.tank for d in env.drones])
            dropped += float(np.maximum(
                before_tank - after_tank, 0.0)[drop_mask].sum())
            gained = np.maximum(after_tank - before_tank, 0.0)
            refilled += float(gained[idle_mask].sum())
            automatic_refills += int((idle_mask & (gained > 1e-6)).sum())
            awaiting_refill |= (np.maximum(before_tank - after_tank, 0.0)
                                > 1e-6) & drop_mask
            completed = (awaiting_refill & (before_tank < 0.95
                         * env.drone_cfg.tank_capacity)
                         & (after_tank >= 0.95
                            * env.drone_cfg.tank_capacity))
            completed_refills += int(completed.sum())
            awaiting_refill[completed] = False

            positions = np.stack([d.pos for d in env.drones])
            if len(positions) > 1:
                delta = positions[:, None, :] - positions[None, :, :]
                distances = np.hypot(delta[..., 0], delta[..., 1])
                pairs = distances[np.triu_indices(len(positions), 1)]
                pairwise_sum += float(pairs.sum())
                pairwise_count += len(pairs)
                pairwise_min = min(pairwise_min, float(pairs.min()))

    real_burned = int(env._burned_count)
    twin_burned = int(env._twin_burned)
    saved_cells = twin_burned - real_burned
    terms = tracker.terms
    result = EpisodeResult(
        policy=str(spec),
        scenario=episode_index,
        seed=seed,
        episode_return=total,
        burned_fraction=env.fs.burned_fraction(),
        saved_fraction=saved_cells / env._burnable_total,
        saved_cells=saved_cells,
        real_burned_cells=real_burned,
        twin_burned_cells=twin_burned,
        reward_burn=terms["burn"],
        reward_water=terms["water"],
        reward_approach=terms["approach"],
        litres_dropped=dropped,
        litres_refilled=refilled,
        effective_wetting=tracker.effective_wetting,
        effective_wetting_per_litre=(tracker.effective_wetting / dropped
                                     if dropped > 0.0 else 0.0),
        empty_tank_fraction=empty / max(decisions, 1),
        drop_commands=drops,
        idle_commands=idles,
        automatic_refill_events=automatic_refills,
        completed_refill_cycles=completed_refills,
        boundary_contacts=tracker.boundary_contacts,
        mean_pairwise_distance_m=(pairwise_sum / pairwise_count
                                  if pairwise_count else np.nan),
        min_pairwise_distance_m=(pairwise_min if pairwise_count else np.nan),
        mean_desired_speed_mps=desired_speed_sum / max(decisions, 1),
        mean_actual_speed_mps=actual_speed_sum / max(decisions, 1),
        loaded_fire_alignment=(loaded_alignment_sum
                               / max(loaded_direction_count, 1)),
        loaded_fireward_command_fraction=(loaded_fireward
                                          / max(loaded_direction_count, 1)),
        mean_closest_fire_distance_m=float(np.mean(
            np.where(np.isfinite(closest_fire), closest_fire, env._span))),
        drones_reaching_150m=int(np.sum(closest_fire <= 150.0)),
        fire_distance_within_150m_fraction=within_150 / max(decisions, 1),
        fire_distance_within_300m_fraction=within_300 / max(decisions, 1),
        fire_distance_within_600m_fraction=within_600 / max(decisions, 1),
        mean_drop_distance_m=(float(np.mean(drop_distances))
                              if drop_distances else 0.0),
        median_drop_distance_m=(float(np.median(drop_distances))
                                if drop_distances else 0.0),
        drop_within_150m_fraction=(float(np.mean(
            np.asarray(drop_distances) <= 150.0)) if drop_distances else 0.0),
        mean_drop_intensity=(float(np.mean(drop_intensities))
                             if drop_intensities else 0.0),
    )
    if not np.isclose(result.episode_return, result.reward_sum,
                      rtol=1e-5, atol=1e-5):
        raise RuntimeError("reward-term accounting does not sum to episode return: "
                           f"{result.reward_sum} != {result.episode_return}")
    return result


def _report(spec, rows, with_terms):
    """Print aggregate objective and reward metrics for one policy."""
    returns = np.array([r.episode_return for r in rows])
    burns = np.array([r.burned_fraction for r in rows])
    saved = np.array([r.saved_fraction for r in rows])
    print(f"{spec:40s} return {returns.mean():7.2f} +/- {returns.std():5.2f}"
          f"   burned {100 * burns.mean():5.1f}% +/- {100 * burns.std():4.1f}"
          f"   saved {100 * saved.mean():+5.2f} pp")
    if with_terms:
        terms = {
            "burn": np.mean([r.reward_burn for r in rows]),
            "water": np.mean([r.reward_water for r in rows]),
            "approach": np.mean([r.reward_approach for r in rows]),
        }
        print("      " + "  ".join(f"{k}={v:+8.3f}" for k, v in terms.items())
              + f"   (objective share {_share(terms):4.0%})")
        print(
            "      navigation: "
            f"speed={np.mean([r.mean_actual_speed_mps for r in rows]):4.1f}m/s"
            f"  loaded-align={np.mean([r.loaded_fire_alignment for r in rows]):+.2f}"
            f"  reached-150m={np.mean([r.drones_reaching_150m for r in rows]):.1f}"
            f"  drop-distance={np.mean([r.mean_drop_distance_m for r in rows]):.0f}m"
            f"  drop-intensity={np.mean([r.mean_drop_intensity for r in rows]):.2f}"
            f"  refill-cycles={np.mean([r.completed_refill_cycles for r in rows]):.1f}")


def _report_paired(by_policy):
    """Compare every non-scripted policy with scripted on matching scenarios."""
    scripted = by_policy.get("scripted")
    if scripted is None:
        return
    reference = {r.scenario: r for r in scripted}
    for name, rows in by_policy.items():
        if name == "scripted":
            continue
        deltas = np.array([
            100.0 * (reference[r.scenario].burned_fraction - r.burned_fraction)
            for r in rows if r.scenario in reference
        ])
        if not len(deltas):
            continue
        se = deltas.std(ddof=1) / np.sqrt(len(deltas)) if len(deltas) > 1 else 0.0
        wins = int((deltas > 0.0).sum())
        ties = int(np.isclose(deltas, 0.0, atol=1e-9).sum())
        print(f"      vs scripted: {deltas.mean():+6.3f} pp +/- {se:.3f} se"
              f"   median {np.median(deltas):+6.3f} pp"
              f"   W/T/L {wins}/{ties}/{len(deltas) - wins - ties}")


def _write_csv(path, by_policy):
    """Write every per-episode result to one stable-schema CSV file."""
    rows = [result.csv_row() for results in by_policy.values() for result in results]
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} episode rows to {out}")


def _write_best_checkpoint(path, by_policy, config, episodes, seed0):
    """Select checkpoint policies on held-out area saved and write a manifest."""
    candidates = []
    for spec, rows in by_policy.items():
        if pathlib.Path(spec).suffix != ".pt":
            continue
        saved = float(np.mean([row.saved_fraction for row in rows]))
        burned = float(np.mean([row.burned_fraction for row in rows]))
        candidates.append((saved, -burned, spec, burned))
    if not candidates:
        raise ValueError("--select-best requires at least one .pt policy")

    saved, _, checkpoint, burned = max(candidates)
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"checkpoint: {pathlib.Path(checkpoint).resolve()}\n"
        f"selection_metric: mean_saved_fraction\n"
        f"mean_saved_fraction: {saved:.9f}\n"
        f"mean_burned_fraction: {burned:.9f}\n"
        f"episodes: {episodes}\n"
        f"seed0: {seed0}\n"
        f"config: {pathlib.Path(config).resolve()}\n"
    )
    print(f"selected {checkpoint} by held-out saved fraction; wrote {out}")


def _share(terms):
    """Fraction of absolute reward mass contributed by the burn objective."""
    mass = sum(abs(v) for v in terms.values()) or 1.0
    return abs(terms["burn"]) / mass


if __name__ == "__main__":
    main()
