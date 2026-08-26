"""Team actors: hand-coded baselines and trained-checkpoint loading."""
import numpy as np


def make_actor(env, spec):
    """Return an act(obs) -> {agent: action} function for a policy spec."""
    # Call after env.reset(): scripted policies keep per-drone state.
    if spec == "none":
        zero = np.zeros(3, np.float32)
        return lambda obs: {a: zero for a in obs}
    if spec == "random":
        return lambda obs: {a: env.action_space(a).sample() for a in obs}
    if spec == "scripted":
        return _scripted_actor(env)
    return _benchmarl_actor(env, spec)


def _scripted_actor(env):
    """Team actor running one ScriptedPolicy per drone."""
    from .scripted import ScriptedPolicy
    from ..env.wildfire_env import FIRE

    pols = {name: ScriptedPolicy(env.drone_cfg.max_speed, env.dt)
            for name in env.possible_agents}

    def act(obs):
        actions = {}
        for name in obs:
            # Privileged, so the baseline stays valid when fire_vector is off.
            ob = np.array(obs[name]["vec"], copy=True)
            drone = env.drones[env.possible_agents.index(name)]
            ob[FIRE] = env.fire_target_vec(drone.pos)
            actions[name] = pols[name].act(ob)
        return actions

    return act


_POLICY_CACHE = {}
_POLICY_PATCH_CHANNELS = {}


def _load_policy(checkpoint):
    """Load a checkpoint's policy module, memoised by path."""
    # Reloading builds a whole Experiment to reach one network, which dominated
    # evaluation runtime. Safe to share: deterministic forward, no state.
    key = str(checkpoint)
    if key in _POLICY_CACHE:
        return _POLICY_CACHE[key]

    import gc
    import shutil
    import tempfile

    from wildfire_swarm.experiment import WildfireExperiment

    # save_folder MUST be redirected: Experiment.__init__ rewrites config.pkl
    # from the patched config, so loading a policy would corrupt the saved run.
    scratch = tempfile.mkdtemp(prefix="wildfire-actor-")
    # Everything on CPU: BenchMARL builds the models on train_device, and this
    # actor feeds them CPU tensors.
    exp = None
    try:
        exp = WildfireExperiment.reload_from_file(
            str(checkpoint),
            experiment_patch={"save_folder": scratch,
                              "on_policy_n_envs_per_worker": 1,
                              "parallel_collection": False,
                              "train_device": "cpu", "sampling_device": "cpu",
                              "buffer_device": "cpu",
                              "restore_map_location": "cpu",
                              "evaluation": False, "loggers": [],
                              "create_json": False})
        policy = exp.policy
        patch_channels = None
        if hasattr(exp, "task"):
            from ..env.wildfire_env import LEGACY_PATCH_CHANNELS, PATCH_CHANNELS
            mode = exp.task.config["env"].get(
                "actor_observation_mode", "legacy_v1")
            patch_channels = (PATCH_CHANNELS if mode == "terrain_fuel_v1"
                              else LEGACY_PATCH_CHANNELS)
    finally:
        try:
            if exp is not None:
                exp.close()
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    # Experiment and callback objects contain reference cycles. Release them
    # now rather than retaining a collector, environments, and replay buffers
    # until an arbitrary cyclic-GC pass during evaluation.
    del exp
    gc.collect()
    _POLICY_CACHE[key] = policy
    if patch_channels is not None:
        _POLICY_PATCH_CHANNELS[key] = patch_channels
    return _POLICY_CACHE[key]


def _benchmarl_actor(env, checkpoint):
    """Deterministic team actor from a BenchMARL checkpoint (.pt)."""
    import torch
    from tensordict import TensorDict
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    from ..marl import GROUP

    policy = _load_policy(checkpoint)
    expected_channels = _POLICY_PATCH_CHANNELS.get(str(checkpoint))
    agents = list(env.possible_agents)

    def act(obs):
        arrays = {}
        for key in ("vec", "fine", "coarse"):
            value = np.stack([obs[a][key] for a in agents])
            if key != "vec" and expected_channels is not None:
                if value.shape[-1] < expected_channels:
                    raise ValueError(
                        f"checkpoint expects {expected_channels} {key} channels, "
                        f"but environment supplies {value.shape[-1]}")
                value = value[..., :expected_channels]
            arrays[key] = value
        td = TensorDict(
            {GROUP: TensorDict(
                {("observation", k): torch.as_tensor(
                    arrays[k]) for k in ("vec", "fine", "coarse")},
                batch_size=[len(agents)])},
            batch_size=[])
        with torch.no_grad(), \
                set_exploration_type(ExplorationType.DETERMINISTIC):
            policy(td)
        acts = td[GROUP, "action"].cpu().numpy()
        return {a: acts[i] for i, a in enumerate(agents)}

    return act
