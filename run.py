import argparse
import glob
import math
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENV_CLASSES = {
    "fixed_circle_iwd": "FixedCircleIWDEnv",
    "eight_drift_iwd": "EightDriftIWDEnv",
    "state_tracker_iwd": "StateTrackerIWDEnv",
    "continuous_drift_iwd": "ContinuousDriftIWDEnv",
}
TYRE_RANGES = {
    None: {},
    "big": {"B": [0.2, 3.0], "C": [0.5, 3.0], "D": [0.1, 0.5]},
    "small": {"B": [0.8, 1.0], "C": [2.0, 2.5], "D": [0.3, 0.4]},
}
RELATIVE_TYRE_VARIATION = {"small": 0.1, "big": 0.3}
XCAR_MASS_KG = 4.84
CLEANRL_ALGORITHMS = ("ppo", "sac", "td3")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("train_or_test", choices=("train", "test"))
    parser.add_argument("env", choices=ENV_CLASSES)
    parser.add_argument(
        "--vehicle-model", choices=("planar", "14dof"),
        help="Defaults to 14dof for fixed_circle_iwd and planar for other tasks",
    )
    parser.add_argument("--algorithm", choices=CLEANRL_ALGORITHMS, help="14dof algorithm (default: ppo)")
    parser.add_argument("--buffer-size", type=int, help="SAC/TD3 replay capacity in transitions (default: 262144)")
    parser.add_argument("--batch-size", type=int, help="SAC/TD3 replay sample size (default: 256)")
    parser.add_argument("--learning-starts", type=int, help="SAC/TD3 random warmup transitions (default: 4096)")
    parser.add_argument("--car-preset", help="Defaults to xcar for 14dof and racecar for planar")
    parser.add_argument("--solver", help="Defaults to rk4 for 14dof and euler for planar")
    parser.add_argument("--substeps", type=int, help="14dof RK4 substeps per step (default: 2)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--rnn", action="store_true")
    parser.add_argument("--disturbed", action="store_true")
    parser.add_argument("--randomize-tyre", nargs="?", const="big", choices=("big", "small"))
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--exp-name", default="default")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--num-parallel", type=int, help="Defaults to 1024 for PPO, 64 for SAC/TD3, 100000 for planar")
    parser.add_argument("--lr-schedule", help="Defaults to adaptive for PPO and constant for SAC/TD3")
    parser.add_argument("--mini-epochs", type=int, default=5, help="PPO optimizer passes per rollout")
    parser.add_argument("--mlp-size-last", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--horizon", type=int, help="Defaults to 32 for 14dof and 200 for planar")
    parser.add_argument("--score-to-win", type=int, default=20000, help="PPO return threshold for early stopping")
    parser.add_argument("--save-freq", type=int, default=10)
    parser.add_argument("--epoch-index", type=int, default=-1, help="For test only, -1 for using latest")
    parser.add_argument("--checkpoint", type=Path, help="14dof checkpoint to load for test")
    parser.add_argument("--max-eval-steps", type=int, help="Optional step limit for 14dof test")
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="14dof evaluation rollout directory")
    parser.add_argument("--latent-size", type=int, default=8)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--aux-reward-decay-steps", type=int, default=0)
    parser.add_argument("--aux-reward-coef", type=float, default=1.0)
    parser.add_argument("--env-variant", default="")
    parser.add_argument("--ref-mode", default="hybrid")
    args = parser.parse_args(argv)

    if args.vehicle_model is None:
        args.vehicle_model = "14dof" if args.env == "fixed_circle_iwd" else "planar"
    if args.vehicle_model == "14dof" and args.env != "fixed_circle_iwd":
        parser.error("14dof is only available for fixed_circle_iwd")
    is_14dof = args.vehicle_model == "14dof"
    if not is_14dof and args.algorithm is not None:
        parser.error("--algorithm is only available with --vehicle-model 14dof")
    if is_14dof and args.algorithm is None:
        args.algorithm = "ppo"
    off_policy = args.algorithm in ("sac", "td3")
    if off_policy:
        args.buffer_size = 262144 if args.buffer_size is None else args.buffer_size
        args.batch_size = 256 if args.batch_size is None else args.batch_size
        args.learning_starts = 4096 if args.learning_starts is None else args.learning_starts
        if not 0 < args.batch_size <= args.buffer_size:
            parser.error("--batch-size must be positive and no greater than --buffer-size")
        if args.learning_starts < 0:
            parser.error("--learning-starts must be nonnegative")
    elif any(value is not None for value in (args.buffer_size, args.batch_size, args.learning_starts)):
        parser.error("replay options require --algorithm sac or --algorithm td3")
    if args.lr_schedule is None:
        args.lr_schedule = "constant" if off_policy else "adaptive"
    if args.car_preset is None:
        args.car_preset = "xcar" if is_14dof else "racecar"
    if args.num_parallel is None:
        args.num_parallel = 100000 if not is_14dof else (64 if off_policy else 1024)
    if args.horizon is None:
        args.horizon = 32 if is_14dof else 200
    if args.train_or_test == "test":
        args.disturbed = False
        args.randomize_tyre = None

    if is_14dof:
        if args.solver is None:
            args.solver = "rk4"
        if args.solver not in ("rk4", "dopri5"):
            parser.error("14dof --solver must be rk4 or dopri5")
        if args.substeps is None:
            args.substeps = 2
        if args.rnn:
            parser.error("the fixed-circle 14dof runners support MLP policies")
        if off_policy and args.lr_schedule != "constant":
            parser.error("SAC and TD3 use a constant learning rate")
        if args.lr_schedule not in ("adaptive", "linear", "constant"):
            parser.error("14dof --lr-schedule must be adaptive, linear or constant")
        if not math.isfinite(args.dt) or args.dt <= 0:
            parser.error("--dt must be finite and positive")
        if not 0 <= args.gamma <= 1:
            parser.error("--gamma must be between 0 and 1")
        for field in ("epochs", "num_parallel", "horizon", "mini_epochs", "mlp_size_last", "substeps", "max_eval_steps"):
            value = getattr(args, field)
            if value is not None and value <= 0:
                parser.error(f"--{field.replace('_', '-')} must be positive")
        if args.save_freq < 0:
            parser.error("--save-freq must be nonnegative")
        if args.epoch_index != -1 and args.epoch_index <= 0:
            parser.error("--epoch-index must be -1 or positive")
    elif any((args.checkpoint, args.max_eval_steps is not None, args.substeps is not None,
              args.output_dir != Path("data"))):
        parser.error("--checkpoint, --max-eval-steps, --substeps and --output-dir require --vehicle-model 14dof")
    if args.train_or_test == "train" and (args.checkpoint or args.max_eval_steps is not None):
        parser.error("--checkpoint and --max-eval-steps apply to test")
    if args.checkpoint and args.epoch_index != -1:
        parser.error("select a checkpoint with either --checkpoint or --epoch-index")
    return parser, args


def make_env(args, **overrides):
    is_14dof = args.vehicle_model == "14dof"
    env_config = {
        "dt": args.dt,
        "disturbance_param": (0.97, 0.03) if args.disturbed else None,
        "randomize_param": {} if is_14dof else TYRE_RANGES[args.randomize_tyre],
        "random_seed": args.seed,
        "quiet": args.quiet,
        "aux_reward_decay_steps": args.aux_reward_decay_steps,
        "aux_reward_coef": args.aux_reward_coef,
        "gamma": args.gamma,
        "train": args.train_or_test == "train",
    }
    if args.solver is not None:
        env_config["solver"] = args.solver
    if args.env == "fixed_circle_iwd":
        env_config["vehicle_model"] = args.vehicle_model
        if is_14dof:
            env_config["rk4_substeps"] = args.substeps
    elif args.env == "state_tracker_iwd":
        modes = {
            "hybrid": "hybrid",
            "fixed": "fixed_circle_ccw",
            "fixed_cw": "fixed_circle_cw",
            "eight": "eight_drift",
        }
        if args.train_or_test == "train":
            env_config["ref_mode"] = "hybrid"
        elif args.env_variant in modes:
            env_config["ref_mode"] = modes[args.env_variant]
        else:
            raise ValueError(f"Unknown env variant {args.env_variant}")
    elif args.env == "continuous_drift_iwd":
        env_config["ref_mode"] = args.ref_mode
    env_config.update(overrides)

    env_module = import_module(f"envs.{args.env}")
    env_class = getattr(env_module, ENV_CLASSES[args.env])
    num_parallel = args.num_parallel if args.train_or_test == "train" else 1
    env = env_class(args.car_preset, num_parallel, args.device, **env_config)
    if is_14dof and args.randomize_tyre and "randomize_param" not in overrides:
        variation = RELATIVE_TYRE_VARIATION[args.randomize_tyre]
        env.randomize_param = {
            key: (nominal * (1.0 - variation), nominal * (1.0 + variation))
            for key, nominal in zip(("B", "C", "D"), env.p_tyre[0, :3].tolist())
        }
    if is_14dof and args.disturbed and "disturbance_param" not in overrides:
        decay, force_std = env.disturbance_param
        # Keep the per-wheel force perturbation comparable relative to weight.
        env.disturbance_param = (decay, force_std * env.p_body[0, 2].item() / XCAR_MASS_KG)
    return env


def load_runner_config():
    import yaml

    with (ROOT / "runner_config.yaml").open() as config:
        return yaml.safe_load(config)


def run_legacy(args):
    sys.path.append(str(ROOT / "rl_games"))
    try:
        from rl_games.common import env_configurations, vecenv
        from rl_games.torch_runner import Runner
    except ModuleNotFoundError as exc:
        if exc.name.startswith("rl_games"):
            raise ValueError("The planar workflows require the legacy rl_games installation") from exc
        raise

    from utils.rlgame_utils import RLGPUAlgoObserver, RLGPUEnv

    vecenv.register("RLGPU", lambda config_name, num_actors, **kwargs: RLGPUEnv(config_name, num_actors, **kwargs))
    env_configurations.register("rlgpu", {
        "vecenv_type": "RLGPU",
        "env_creator": lambda **env_config: make_env(args, **env_config),
    })
    full_experiment_name = f"{args.env}_{args.exp_name}"
    runner_config = load_runner_config()
    params = runner_config["params"]
    params["seed"] = args.seed
    params["config"].update({
        "num_actors": args.num_parallel,
        "max_epochs": args.epochs,
        "minibatch_size": args.num_parallel,
        "games_to_track": args.num_parallel,
        "mini_epochs": args.mini_epochs,
        "lr_schedule": args.lr_schedule,
        "gamma": args.gamma,
        "horizon_length": args.horizon,
        "score_to_win": args.score_to_win,
        "name": args.env,
        "full_experiment_name": full_experiment_name,
        "save_frequency": args.save_freq,
        "device_name": args.device,
    })
    params["network"]["mlp"]["units"] = [args.mlp_size_last * i for i in (4, 2, 1)]
    if not args.rnn:
        params["network"].pop("rnn")

    runner = Runner(RLGPUAlgoObserver())
    if args.quiet:
        with open(os.devnull, "w") as stream, redirect_stdout(stream), redirect_stderr(stream):
            runner.load(runner_config)
    else:
        runner.load(runner_config)

    if args.train_or_test == "train":
        runner.run({"train": True})
        return

    checkpoint_dir = Path("runs") / full_experiment_name / "nn"
    if args.epoch_index == -1:
        checkpoint_name = checkpoint_dir / f"{args.env}.pth"
    else:
        pattern = f"last_{args.env}_ep_{args.epoch_index}_rew_*.pth"
        checkpoints = glob.glob(str(checkpoint_dir / pattern))
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoint matched {checkpoint_dir / pattern}")
        checkpoint_name = max(checkpoints, key=os.path.getctime)
    runner.run({"train": False, "play": True, "checkpoint": str(checkpoint_name)})


def main(argv=None):
    parser, args = parse_args(argv)
    try:
        if args.vehicle_model == "14dof":
            sys.path.insert(0, str(ROOT / "cleanrl"))
            module = "vehicle_ppo" if args.algorithm == "ppo" else "vehicle_offpolicy"
            runner = import_module(f"cleanrl.{module}")
            env = make_env(args)
            if args.train_or_test == "train":
                runner.train(args, env, load_runner_config()["params"]["config"])
            else:
                runner.evaluate(args, env)
        else:
            run_legacy(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
