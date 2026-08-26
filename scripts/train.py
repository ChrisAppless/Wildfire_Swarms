"""Train MAPPO via BenchMARL: centralized critic, one shared decentralized actor."""
import argparse
import pathlib

import torch.nn as nn
from benchmarl.algorithms import IppoConfig, MappoConfig
from benchmarl.experiment import ExperimentConfig
from benchmarl.models.cnn import CnnConfig

from wildfire_swarm.actor import TerrainActorConfig
from wildfire_swarm.config import DEFAULT_CONFIG, load_config
from wildfire_swarm.critic import AgentConditionedCriticConfig
from wildfire_swarm.experiment import WildfireExperiment
from wildfire_swarm.marl import WildfireTask
from wildfire_swarm.env.wildfire_env import N_VEC, TEAMMATE_STRIDE

RUNS = pathlib.Path(__file__).parents[1] / "runs"


def _cuda():
    """True when a GPU is available for the SGD phase."""
    import torch
    return torch.cuda.is_available()


def parse_args():
    """Command-line options for a training run."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    # Frames are env steps, not per-drone samples.
    p.add_argument("--frames", type=int, default=5_000_000,
                   help="total env frames to collect")
    p.add_argument("--n-envs", type=int, default=12,
                   help="parallel copies of the environment")
    p.add_argument("--no-parallel", dest="parallel", action="store_false",
                   help="serial env stepping instead of one process per copy")
    p.add_argument("--device", default="cuda" if _cuda() else "cpu",
                   help="'cpu' or 'cuda' for the SGD phase and batch buffer")
    # CPU even with a GPU: collection runs a few drones through small nets, so
    # transfers cost more than the compute saves.
    p.add_argument("--sampling-device", default="cpu",
                   help="device for the policy during collection")
    p.add_argument("--checkpoint-every", type=int, default=250_000,
                   help="frames between checkpoints")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--algorithm", choices=["mappo", "ippo"], default="mappo",
                   help="mappo: one critic on the global map. ippo: each drone "
                        "gets a critic on its own observation")
    p.add_argument("--resume", default=None,
                   help="checkpoint .pt to continue; --frames then means "
                        "ADDITIONAL frames")
    p.add_argument("--init-from", default=None,
                   help="checkpoint .pt to copy actor/critic weights from into "
                        "a fresh run built from --config")
    p.add_argument("--eval-every", type=int, default=250_000,
                   help="frames between deterministic evaluations (0 disables)")
    # Burned fraction varies 3x across scenario draws, so a short eval is noise.
    p.add_argument("--eval-episodes", type=int, default=24)
    args = p.parse_args()
    if args.resume and args.init_from:
        p.error("--resume continues a saved run unchanged; it cannot be "
                "combined with --init-from (which starts a fresh one)")
    return args


def _cnn(num_cells, mlp_cells):
    """Strided CNN trunk with a LayerNorm MLP head."""
    m = CnnConfig.get_from_yaml()
    m.cnn_num_cells = list(num_cells)
    m.cnn_kernel_sizes = 3
    m.cnn_strides = 2
    m.cnn_paddings = 1
    m.cnn_activation_class = nn.ReLU
    m.mlp_num_cells = list(mlp_cells)
    m.mlp_activation_class = nn.Tanh
    # The features have badly mixed scales (flight-minutes ~0-7 vs wetness 0-1).
    m.mlp_norm_class = nn.LayerNorm
    m.mlp_norm_kwargs = {"normalized_shape": mlp_cells[0]}
    return m


def actor_cnn():
    """Legacy actor over stacked fine/coarse maps, retained for old runs."""
    return _cnn([32, 64, 64], [256, 256])


def actor_model(conf):
    """Use the Phase 5 multi-branch actor for versioned new observations."""
    if conf["env"].get("actor_observation_mode") == "terrain_fuel_v1":
        return TerrainActorConfig()
    return actor_cnn()


def critic_cnn():
    """Critic trunk over the 40x40 global state: deeper, for the larger input."""
    return _cnn([32, 64, 64, 64], [256, 256])


def critic_model(args, conf):
    """Choose the versioned critic while preserving IPPO and old configs."""
    if (args.algorithm == "mappo"
            and conf["env"].get("critic_state_mode") in {
                "agent_conditioned_v1", "agent_conditioned_v2"}):
        local_features = N_VEC + TEAMMATE_STRIDE * conf["env"]["teammate_slots"]
        return AgentConditionedCriticConfig(local_features=local_features)
    return actor_model(conf) if args.algorithm == "ippo" else critic_cnn()


def experiment_config(args, conf):
    """Translate the command line into a BenchMARL ExperimentConfig."""
    cfg = ExperimentConfig.get_from_yaml()
    _set_collection(cfg, args, conf)
    _set_evaluation(cfg, args, conf)
    _set_logging(cfg)
    _set_checkpointing(cfg, args, conf)
    return cfg


def _set_collection(cfg, args, conf):
    """Devices, batch sizes and the PPO update schedule."""
    a = conf["algorithm"]
    cfg.sampling_device = args.sampling_device
    cfg.train_device = args.device
    # A batch is ~2.7 GB, so the rollout stays in host memory and only
    # minibatches go to the GPU.
    cfg.buffer_device = "cpu"
    cfg.parallel_collection = args.parallel
    cfg.gamma = a["gamma"]
    cfg.lr = a["lr"]
    cfg.max_n_frames = args.frames
    cfg.max_n_iters = None
    cfg.on_policy_collected_frames_per_batch = a["frames_per_batch"]
    cfg.on_policy_n_envs_per_worker = args.n_envs
    cfg.on_policy_n_minibatch_iters = a["epochs"]
    cfg.on_policy_minibatch_size = a["minibatch"]


def _set_evaluation(cfg, args, conf):
    """Periodic deterministic evaluation, or none when --eval-every is 0."""
    cfg.evaluation = args.eval_every > 0
    cfg.render = False
    if not cfg.evaluation:
        return
    cfg.evaluation_interval = _round_to_batch(args.eval_every, conf)
    cfg.evaluation_episodes = args.eval_episodes
    cfg.evaluation_deterministic_actions = True
    # The same seeded episodes every time, so the curve measures the policy
    # and not the episode draw.
    cfg.evaluation_static = True


def _set_logging(cfg):
    """CSV always, tensorboard when it is installed."""
    cfg.create_json = False
    cfg.loggers = ["csv"]
    try:
        import tensorboard  # noqa: F401
        cfg.loggers.append("tensorboard")
    except ImportError:
        print("tensorboard not installed, skipping learning-curve logging "
              "(uv add --dev tensorboard to enable)")


def _set_checkpointing(cfg, args, conf):
    """Where checkpoints land and how often."""
    RUNS.mkdir(exist_ok=True)
    cfg.save_folder = str(RUNS)
    cfg.checkpoint_interval = _round_to_batch(args.checkpoint_every, conf)
    cfg.checkpoint_at_end = True
    cfg.keep_checkpoints_num = None
    # PPO refills its buffer every iteration, so saving it only bloats the file
    # (840 MB -> 5 MB) and pins a device that a later resume may not have.
    cfg.exclude_buffer_from_checkpoint = True


def _round_to_batch(frames, conf):
    """Round a frame interval to a whole number of collection batches."""
    # BenchMARL errors if these intervals are not exact multiples.
    batch = conf["algorithm"]["frames_per_batch"]
    return max(1, round(frames / batch)) * batch


def init_from(exp, checkpoint):
    """Copy a checkpoint's actor/critic weights into a fresh experiment."""
    # Unlike --resume, the env, optimizer and frame counter all start over.
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for group, loss in exp.losses.items():
        loss.load_state_dict(state[f"loss_{group}"])
    print(f"initialized actor/critic weights from {checkpoint}")


def resume(checkpoint, extra_frames):
    """Continue a saved run for extra_frames more frames."""
    # max_n_frames counts from the start of the original run and silently
    # completes in zero iterations if the target is already met.
    import torch

    done = torch.load(checkpoint, map_location="cpu",
                      weights_only=False)["state"]["total_frames"]
    print(f"resuming at {done} frames, training to {done + extra_frames}")
    run(WildfireExperiment.reload_from_file(
        str(checkpoint),
        experiment_patch={"max_n_frames": done + extra_frames}))


def run(exp, normalize_advantage=True):
    """Run the experiment; checkpoint on Ctrl-C (BenchMARL only closes)."""
    # BenchMARL hardcodes normalize_advantage=False, and our per-step rewards
    # are small fractions, so raw advantages come out ~1e-3 and barely move the
    # policy. Set here rather than in the config so --resume gets it too.
    for loss in exp.losses.values():
        loss.normalize_advantage = normalize_advantage
    print(f"logging to {exp.folder_name}")
    try:
        exp.run()
    except KeyboardInterrupt:
        print("interrupted -- saving checkpoint")
        exp._save_experiment()
    print(f"checkpoints in {exp.folder_name / 'checkpoints'}")


def main():
    """Assemble the BenchMARL experiment and run it."""
    args = parse_args()
    if args.resume:
        resume(pathlib.Path(args.resume).resolve(), args.frames)
        return

    conf = load_config(args.config)
    exp = WildfireExperiment(
        task=WildfireTask.WILDFIRE.get_task(config=conf),
        algorithm_config=_algorithm_config(args, conf),
        model_config=actor_model(conf),
        critic_model_config=critic_model(args, conf),
        seed=args.seed,
        config=experiment_config(args, conf),
    )
    if args.init_from:
        init_from(exp, pathlib.Path(args.init_from).resolve())
    run(exp, conf["algorithm"]["normalize_advantage"])


def _algorithm_config(args, conf):
    """PPO hyperparameters, read from the config's algorithm block."""
    a = conf["algorithm"]
    algo = {"mappo": MappoConfig, "ippo": IppoConfig}[args.algorithm].get_from_yaml()
    if args.algorithm == "mappo" and "share_param_critic" in a:
        algo.share_param_critic = a["share_param_critic"]
    for field in ("lmbda", "clip_epsilon", "entropy_coef", "critic_coef",
                  "loss_critic_type", "scale_mapping",
                  "minibatch_advantage"):
        setattr(algo, field, a[field])
    return algo


if __name__ == "__main__":
    main()
