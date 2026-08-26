"""Watch a policy fly one episode in the live viewer."""
import argparse

import matplotlib
matplotlib.use("TkAgg")

from wildfire_swarm.config import DEFAULT_CONFIG, load_config
from wildfire_swarm.env import WildfireEnv
from wildfire_swarm.rollout import run_episode


def main():
    """Roll out one rendered episode and print the team-mean return."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--policy", default="scripted",
                   help="'none', 'random', 'scripted', or a BenchMARL "
                        "checkpoint .pt")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--render-every", type=int, default=15,
                   help="env steps between display updates (higher = faster)")
    p.add_argument("--scenario", type=int,
                   help="index into a config's pinned scenarios "
                        "(configs/benchmark.yaml); omit for a fresh draw")
    args = p.parse_args()

    env = WildfireEnv(load_config(args.config), render_mode="human")
    total, burned = run_episode(env, args.policy, seed=args.seed,
                                scenario=args.scenario,
                                render_every=args.render_every)
    print(f"team-mean return {total:.2f}, burned {100 * burned:.1f}% "
          f"in {env.fs.t / 60:.1f} h")
    env.finish_render()


if __name__ == "__main__":
    main()
