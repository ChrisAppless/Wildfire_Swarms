"""Single-episode rollout shared by the evaluation and viewer scripts."""
import numpy as np

from .policies import make_actor


def run_episode(env, spec, seed, scenario=None, render_every=0):
    """Fly one episode; returns (team-mean return, burned fraction)."""
    # scenario selects a pinned draw from configs/benchmark.yaml; seed drives
    # the drone spawn either way.
    options = None if scenario is None else {"scenario": scenario}
    obs, _ = env.reset(seed=seed, options=options)
    act = make_actor(env, spec)          # after reset: scripted actors are stateful
    total = 0.0
    while env.agents:
        obs, rewards, _, _, _ = env.step(act(obs))
        total += float(np.mean(list(rewards.values())))
        if render_every and env.steps % render_every == 0:
            env.render()
    return total, env.fs.burned_fraction()
