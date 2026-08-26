"""BenchMARL task for WildfireEnv: centralized critic, decentralized actors."""
import copy
import functools
import math
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torchrl.data import Composite
from torchrl.envs import EnvBase
from torchrl.envs.libs.pettingzoo import PettingZooWrapper

from benchmarl.environments.common import Task, TaskClass
from benchmarl.utils import DEVICE_TYPING

from .env import WildfireEnv

GROUP = "drones"
EPISODE_STREAM = 0
POOL_STREAM = 1


def _seed_word(value: int) -> int:
    """Put arbitrary Python integers into SeedSequence's uint32 domain."""
    return int(value) % (2 ** 32)


def worker_seed(experiment_seed: int, worker_id: int, stream: int,
                *, landscape_seed: int = 0) -> int:
    """Derive a stable, independent uint32 seed for one worker RNG stream."""
    entropy = [_seed_word(experiment_seed), _seed_word(landscape_seed),
               _seed_word(worker_id), _seed_word(stream)]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


class WildfireClass(TaskClass):
    """Wires WildfireEnv into BenchMARL's task interface."""

    def get_env_fun(
        self,
        num_envs: int,
        continuous_actions: bool,
        seed: Optional[int],
        device: DEVICE_TYPING,
    ) -> Callable[[], EnvBase]:
        """Factory for one TorchRL-wrapped copy of the environment."""
        conf = copy.deepcopy(self.config)

        def make(worker_id=0):
            # The worker ID is supplied in the parent process before this
            # factory is serialized. It therefore survives both fork and spawn
            # without depending on process startup order.
            seed_root = conf["landscape"]["seed"] if seed is None else seed
            pool_seed = worker_seed(
                seed_root, worker_id, POOL_STREAM,
                landscape_seed=conf["landscape"]["seed"])
            base = WildfireEnv(conf, worker_id=worker_id, pool_seed=pool_seed)
            if seed is not None:
                episode_seed = worker_seed(
                    seed, worker_id, EPISODE_STREAM,
                    landscape_seed=conf["landscape"]["seed"])
                base.reset(seed=episode_seed)
            return PettingZooWrapper(
                env=base,
                group_map={GROUP: list(base.possible_agents)},
                categorical_actions=False,
                return_state=True,
                device=device,
            )

        return make

    def get_env_funs(
        self,
        num_envs: int,
        continuous_actions: bool,
        seed: Optional[int],
        device: DEVICE_TYPING,
    ) -> List[Callable[[], EnvBase]]:
        """Return one factory with an immutable ID for every collector worker."""
        make = self.get_env_fun(num_envs, continuous_actions, seed, device)
        return [functools.partial(make, worker_id=i) for i in range(num_envs)]

    def supports_continuous_actions(self) -> bool:
        """Drones take continuous [desired vx, desired vy, drop] actions."""
        return True

    def supports_discrete_actions(self) -> bool:
        """No discrete action variant of this task."""
        return False

    def has_render(self, env: EnvBase) -> bool:
        """Rendering is driven by scripts/watch.py, not by BenchMARL."""
        return False

    def max_steps(self, env: EnvBase) -> int:
        """Episode length in env steps, from the config's horizon and dt."""
        e = self.config["env"]
        return int(e["episode_hours"] * 3600 / e["dt"])

    def group_map(self, env: EnvBase) -> Dict[str, List[str]]:
        """All drones share one group, hence one set of shared parameters."""
        return env.group_map

    def state_spec(self, env: EnvBase) -> Optional[Composite]:
        """The shared spatial state; the custom critic also reads local vec."""
        return Composite({"state": env.observation_spec["state"].clone()})

    def action_mask_spec(self, env: EnvBase) -> Optional[Composite]:
        """No actions are ever masked."""
        return None

    def observation_spec(self, env: EnvBase) -> Composite:
        """Per-group observations: the vec/fine/coarse composite, minus state."""
        observation_spec = env.observation_spec.clone()
        del observation_spec["state"]
        return observation_spec

    def info_spec(self, env: EnvBase) -> Optional[Composite]:
        """The env reports no extra per-step info to the learner."""
        return None

    def action_spec(self, env: EnvBase) -> Composite:
        """The wrapper's action spec, unchanged."""
        return env.full_action_spec

    @staticmethod
    def log_info(batch):
        """Log exploration scale and base-Normal entropy per action axis."""
        scale = batch.get((GROUP, "scale"), None)
        if scale is None:
            return {}
        if scale.shape[-1] != 3:
            raise ValueError(
                f"expected three action scales [vx, vy, drop], got {scale.shape}")

        scale = scale.detach().to(torch.float).reshape(-1, 3)
        names = ("velocity_x", "velocity_y", "drop")
        result = {}
        entropy_constant = 0.5 * math.log(2.0 * math.pi * math.e)
        for index, name in enumerate(names):
            values = scale[:, index]
            prefix = f"collection/policy_scale/{name}"
            result[f"{prefix}_mean"] = values.mean().item()
            result[f"{prefix}_median"] = values.median().item()
            result[f"{prefix}_min"] = values.min().item()
            result[f"{prefix}_max"] = values.max().item()
            # TanhNormal has no cheap analytic per-axis entropy. Its base
            # Normal entropy is still a stable, directly comparable measure of
            # exploration collapse, and complements PPO's total entropy log.
            entropy = entropy_constant + values.clamp_min(1e-8).log()
            result[f"collection/base_entropy/{name}"] = entropy.mean().item()
        return result

    @staticmethod
    def env_name() -> str:
        """Name BenchMARL uses for config lookup and run folders."""
        return "wildfire"


class WildfireTask(Task):
    """Enum of wildfire tasks (there is only one)."""

    WILDFIRE = None

    @staticmethod
    def associated_class():
        """The TaskClass implementing this task."""
        return WildfireClass
