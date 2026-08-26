"""BenchMARL experiment adapter with wildfire-specific training safeguards."""
import math
import pickle
from pathlib import Path

import torch
from benchmarl.experiment import Experiment
from benchmarl.utils import _add_rnn_transforms
from torchrl.envs import ParallelEnv, SerialEnv, TransformedEnv
from torchrl.envs.transforms import Compose


def lr_multiplier(schedule, final_fraction, step, total_steps):
    """Return the LR multiplier at one collection/update iteration."""
    if schedule not in {"constant", "linear", "cosine"}:
        raise ValueError(
            f"algorithm.lr_schedule must be constant, linear, or cosine; "
            f"got {schedule!r}")
    if not 0.0 <= final_fraction <= 1.0:
        raise ValueError("algorithm.lr_final_fraction must be in [0, 1]")
    if schedule == "constant":
        return 1.0

    progress = min(max(step / max(total_steps - 1, 1), 0.0), 1.0)
    if schedule == "linear":
        weight = 1.0 - progress
    else:
        weight = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final_fraction + (1.0 - final_fraction) * weight


class WildfireExperiment(Experiment):
    """Experiment with deterministic workers and configurable PPO safeguards."""

    def _setup_task(self):
        """Retain BenchMARL setup, replacing only its replicated train factory."""
        super()._setup_task()
        if self.test_env.batch_size != ():
            return

        num_envs = self.config.n_envs_per_worker(self.on_policy)
        env_funs = self.task.get_env_funs(
            num_envs=num_envs,
            continuous_actions=self.continuous_actions,
            seed=self.seed,
            device=self.config.sampling_device,
        )

        # BenchMARL applies these transforms outside the vector environment.
        # Rebuild the same training transform stack around our per-worker list.
        raw_test_env = self.test_env.base_env
        transforms_training = Compose(*(
            self.task.get_env_transforms(raw_test_env)
            + [self.task.get_reward_sum_transform(raw_test_env)]
        ))

        if self.model_config.is_rnn:
            env_funs = [
                _add_rnn_transforms(
                    env_fun, self.group_map, self.model_config
                )
                for env_fun in env_funs
            ]

        env_class = (SerialEnv if not self.config.parallel_collection
                     else ParallelEnv)
        self.env_func = lambda: TransformedEnv(
            env_class(num_envs, env_funs), transforms_training.clone())

    def _setup_algorithm(self):
        """Set distinct optimizer rates and optional per-update LR schedules."""
        super()._setup_algorithm()
        settings = self.task.config["algorithm"]
        common_lr = float(settings["lr"])
        actor_lr = float(settings.get("actor_lr", common_lr))
        critic_lr = float(settings.get("critic_lr", common_lr))
        if actor_lr <= 0.0 or critic_lr <= 0.0:
            raise ValueError("algorithm actor_lr and critic_lr must be positive")

        self._target_kl = settings.get("target_kl")
        if self._target_kl is not None:
            self._target_kl = float(self._target_kl)
            if self._target_kl <= 0.0:
                raise ValueError("algorithm.target_kl must be positive or null")
        self._actor_halted = {}

        schedule = settings.get("lr_schedule", "constant")
        final_fraction = float(settings.get("lr_final_fraction", 1.0))
        total_steps = self.config.get_max_n_iters(self.on_policy)
        # Validate even for a one-step smoke run and before constructing any
        # schedule state, so a misspelled setting fails immediately.
        lr_multiplier(schedule, final_fraction, 0, total_steps)

        self._wildfire_lr_schedule = schedule
        self._wildfire_lr_final_fraction = final_fraction
        self._wildfire_lr_total_steps = total_steps
        self._wildfire_base_lrs = {}
        for group, optimizers in self.optimizers.items():
            self._wildfire_base_lrs[group] = {}
            for loss_name, optimizer in optimizers.items():
                initial_lr = (actor_lr if loss_name == "loss_objective"
                              else critic_lr)
                self._wildfire_base_lrs[group][loss_name] = initial_lr
                for param_group in optimizer.param_groups:
                    param_group["lr"] = initial_lr
                    param_group["initial_lr"] = initial_lr

    def _set_learning_rates(self, iteration):
        """Set rates from collection-iteration progress, not optimizer steps."""
        multiplier = lr_multiplier(
            self._wildfire_lr_schedule,
            self._wildfire_lr_final_fraction,
            iteration,
            self._wildfire_lr_total_steps,
        )
        for group, optimizers in self.optimizers.items():
            for loss_name, optimizer in optimizers.items():
                rate = self._wildfire_base_lrs[group][loss_name] * multiplier
                for param_group in optimizer.param_groups:
                    param_group["lr"] = rate

    def _on_batch_collected(self, batch):
        """A KL stop applies only to actor updates from the current rollout."""
        self._actor_halted = {
            group: False for group in self.train_group_map
        }
        super()._on_batch_collected(batch)

    def _optimizer_loop(self, group):
        """Run one minibatch, halting actor steps after excessive PPO KL."""
        subdata = self.replay_buffers[group].sample().to(self.config.train_device)
        loss_vals = self.losses[group](subdata)
        training_td = loss_vals.detach()
        loss_vals = self.algorithm.process_loss_vals(group, loss_vals)

        target_kl = self._target_kl
        triggered = False
        if target_kl is not None and "kl_approx" in training_td.keys():
            triggered = training_td["kl_approx"].mean().item() > target_kl
            self._actor_halted[group] |= triggered
        actor_step = not self._actor_halted.get(group, False)
        training_td.set(
            "actor_step_applied",
            torch.tensor(float(actor_step), device=self.config.train_device),
        )
        training_td.set(
            "kl_stop_triggered",
            torch.tensor(float(triggered), device=self.config.train_device),
        )

        for loss_name, loss_value in loss_vals.items():
            if loss_name not in self.optimizers[group]:
                continue
            optimizer = self.optimizers[group][loss_name]
            if loss_name == "loss_objective" and not actor_step:
                optimizer.zero_grad()
                training_td.set(
                    f"grad_norm_{loss_name}",
                    torch.zeros((), device=self.config.train_device),
                )
                continue

            loss_value.backward()
            grad_norm = self._grad_clip(optimizer)
            training_td.set(
                f"grad_norm_{loss_name}",
                torch.tensor(grad_norm, device=self.config.train_device),
            )
            optimizer.step()
            optimizer.zero_grad()

        self.replay_buffers[group].update_tensordict_priority(subdata)
        if self.target_updaters[group] is not None:
            self.target_updaters[group].step()

        callback_loss = self._on_train_step(subdata, group)
        if callback_loss is not None:
            training_td.update(callback_loss)
        return training_td

    def _on_train_end(self, training_td, group):
        """Log rates used for the update, then advance the LR schedule once."""
        rates = {}
        for loss_name, optimizer in self.optimizers[group].items():
            label = "actor" if loss_name == "loss_objective" else "critic"
            rates[f"train/{group}/{label}_lr"] = optimizer.param_groups[0]["lr"]
        if rates:
            self.logger.log(rates, step=self.n_iters_performed)

        # One wildfire task has one train group. Updating all rates here makes
        # the schedule follow rollout progress even if the KL gate suppressed
        # every actor optimizer step in this iteration.
        self._set_learning_rates(self.n_iters_performed + 1)
        super()._on_train_end(training_td, group)

    def state_dict(self):
        """Include optimizer and LR state that upstream BenchMARL omits."""
        state = super().state_dict()
        state["wildfire_optimizers"] = {
            group: {name: optimizer.state_dict()
                    for name, optimizer in optimizers.items()}
            for group, optimizers in self.optimizers.items()
        }
        state["wildfire_lr_schedule"] = {
            "schedule": self._wildfire_lr_schedule,
            "final_fraction": self._wildfire_lr_final_fraction,
            "iteration": self.n_iters_performed,
            "total_steps": self._wildfire_lr_total_steps,
        }
        return state

    def load_state_dict(self, state):
        """Restore Phase 2 state while remaining compatible with old runs."""
        super().load_state_dict(state)
        for group, optimizers in state.get("wildfire_optimizers", {}).items():
            for name, optimizer_state in optimizers.items():
                if group in self.optimizers and name in self.optimizers[group]:
                    self.optimizers[group][name].load_state_dict(optimizer_state)
        # Keep the originally planned decay horizon when --resume extends a
        # run. Otherwise a policy at its final low LR would unexpectedly warm
        # back up merely because max_n_frames increased.
        saved_schedule = state.get("wildfire_lr_schedule", {})
        self._wildfire_lr_total_steps = saved_schedule.get(
            "total_steps", self._wildfire_lr_total_steps)
        # The absolute collection iteration is the remaining scheduler state.
        self._set_learning_rates(self.n_iters_performed)

    @staticmethod
    def reload_from_file(restore_file, experiment_patch=None):
        """Reload a checkpoint through this adapter, including older runs."""
        experiment_folder = Path(restore_file).parent.parent.resolve()
        config_file = experiment_folder / "config.pkl"
        if not config_file.exists():
            raise ValueError("config.pkl file not found in experiment folder.")

        with config_file.open("rb") as stream:
            task = pickle.load(stream)
            task_config = pickle.load(stream)
            algorithm_config = pickle.load(stream)
            model_config = pickle.load(stream)
            seed = pickle.load(stream)
            experiment_config = pickle.load(stream)
            critic_model_config = pickle.load(stream)
            callbacks = pickle.load(stream)

        task.config = task_config
        experiment_config.restore_file = restore_file
        if experiment_patch is not None:
            for key, value in experiment_patch.items():
                if not hasattr(experiment_config, key):
                    raise ValueError(
                        f"Experiment config does not have attribute {key}")
                setattr(experiment_config, key, value)

        experiment = WildfireExperiment(
            task=task,
            algorithm_config=algorithm_config,
            model_config=model_config,
            seed=seed,
            config=experiment_config,
            callbacks=callbacks,
            critic_model_config=critic_model_config,
        )
        print(f"\nReloaded experiment {experiment.name} from {restore_file}.")
        return experiment
