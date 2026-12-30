import argparse
import math
import sys
from importlib import import_module
from pathlib import Path

from .config import ALGORITHMS, PROJECT_ROOT, load_config, merge_config, read_yaml, restore_algorithm_config
from .environments import ENV_CLASSES, make_env
from .experiments import RUNS_ROOT, allocate_directory, read_run, resolve_evaluation, save_run


RUN_DEFAULTS = {
    "car_preset": "sport_sedan_ev",
    "solver": "rk4",
    "substeps": None,
    "integration_dt": None,
    "device": "cuda:0",
    "dt": 0.01,
    "preview_points": None,
    "preview_dt": None,
    "preview_horizon": None,
    "replan_period": .5,
    "disturbed": False,
    "randomize_tyre": None,
    "seed": 2025,
    "exp_name": "default",
    "max_eval_steps": None,
    "quiet": False,
    "workbench": False,
    "workbench_period": 0.5,
    "checkpoint": None,
}
DEFAULT_TASK = "trajectory_tracking"


def parse_args(algorithm, argv=None):
    backend = ALGORITHMS[algorithm]
    parser = argparse.ArgumentParser(
        description=f"Train or evaluate a {algorithm.upper()} policy",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("train_or_test", choices=("train", "test"))
    parser.add_argument("env", nargs="?", default=None, choices=ENV_CLASSES)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--config", type=Path, default=None, help=f"YAML overrides for {algorithm}.yaml")
    sources.add_argument("--reproduce", type=Path, default=None, help="Reuse an experiment's run.yaml")
    if backend.replay:
        parser.add_argument("--buffer-size", type=int, help="Replay capacity in transitions")
        parser.add_argument("--batch-size", type=int, help="Replay sample size")
        parser.add_argument("--learning-starts", type=int, help="Random warmup transitions")
    if algorithm in ("ppo", "rarl"):
        parser.add_argument("--mini-epochs", type=int, help="Optimizer passes per rollout")
    if algorithm == "rarl":
        parser.add_argument("--adv-groups", nargs="+", help="Select a, b, c, a combination such as ac, or none")
        parser.add_argument("--agent-iterations", type=int, help="Protagonist updates per epoch")
        parser.add_argument("--adversary-iterations", type=int, help="Adversary updates per epoch")
    if algorithm == "ppo":
        parser.add_argument("--score-to-win", type=int, help="Return threshold for early stopping")
    parser.add_argument("--car-preset", help=f"Vehicle preset (default: {RUN_DEFAULTS['car_preset']})")
    parser.add_argument("--solver", choices=("rk4", "dopri5"))
    integration = parser.add_mutually_exclusive_group()
    integration.add_argument("--substeps", type=int, help="Legacy equal RK4 subdivisions per control step")
    integration.add_argument("--integration-dt", type=float, help="Nominal RK4 integration step in seconds")
    parser.add_argument("--device")
    parser.add_argument("--control-dt", "--dt", dest="dt", type=float, help="Policy control period in seconds")
    parser.add_argument("--preview-points", type=int, help="Future poses excluding current pose (default 8)")
    parser.add_argument("--preview-dt", type=float, help="Interval between preview poses in seconds")
    parser.add_argument("--preview-horizon", type=float, help="Total preview horizon in seconds (default 4)")
    parser.add_argument("--replan-period", type=float, help="Training planner refresh interval in seconds")
    parser.add_argument("--disturbed", action="store_true")
    parser.add_argument("--no-disturbed", dest="disturbed", action="store_false")
    parser.add_argument("--randomize-tyre", nargs="?", const="big", choices=("big", "small", "off"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--exp-name", help="Experiment label stored in its configuration")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--num-parallel", type=int, help="Number of parallel training environments")
    parser.add_argument("--lr-schedule", choices=backend.lr_schedules)
    parser.add_argument("--mlp-size-last", type=int,
                        help="Base width for tracking encoders (64 by default), legacy MLP scale for fixed tasks")
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--horizon", type=int, help="Environment steps per training rollout")
    parser.add_argument("--save-freq", type=int)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_ROOT, help="Root shared by all experiment outputs")
    parser.add_argument("--epoch-index", type=int, default=-1, help="For test only, -1 for using latest")
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--checkpoint", type=Path, help="Checkpoint to load for test")
    checkpoints.add_argument("--run-dir", type=Path, default=None, help="Training experiment directory to evaluate")
    parser.add_argument("--max-eval-steps", type=int, help="Optional step limit for test")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-quiet", dest="quiet", action="store_false")
    parser.add_argument("--workbench", action="store_true", help="Publish live browser telemetry during training")
    parser.add_argument("--no-workbench", dest="workbench", action="store_false")
    parser.add_argument("--workbench-period", type=float, help="Seconds between live snapshots")
    explicit = vars(parser.parse_args(argv))

    try:
        config = load_config(algorithm, explicit["config"])
        parameters = {**RUN_DEFAULTS, **config["defaults"]}
        preset_config = None
        saved_parameters = {}
        saved = read_run(explicit["reproduce"]) if explicit["reproduce"] else None
        explicit_task = explicit.pop("env")
        task = explicit_task or (saved["task"] if saved else DEFAULT_TASK)
        if task not in ENV_CLASSES:
            raise ValueError(f"Unsupported experiment task: {task}")
        if saved:
            if (saved["task"], saved["mode"], saved["algorithm"]) != (task, explicit["train_or_test"], algorithm):
                raise ValueError("The task, command and runner must match the saved experiment")
            saved_parameters = saved["parameters"].copy()
            if saved_parameters.get("checkpoint"):
                saved_parameters["checkpoint"] = explicit["reproduce"].resolve().parent / saved_parameters["checkpoint"]
            if explicit.get("car_preset", saved_parameters["car_preset"]) == saved_parameters["car_preset"]:
                preset_config = saved["vehicle"]["preset_data"]
            restore_algorithm_config(
                config["algorithm"], saved["hyperparameters"], "hyperparameters", saved_parameters["dt"],
            )
        values = {**parameters, **saved_parameters, **explicit}
        args = argparse.Namespace(**values, algorithm=algorithm, env=task, preset_config=preset_config)
        args.runs_dir = args.runs_dir.resolve()
        if args.checkpoint and args.run_dir:
            raise ValueError("Select either --run-dir or --checkpoint")
        if args.checkpoint and args.epoch_index != -1:
            raise ValueError("Use --epoch-index with --run-dir or the latest matching experiment")
        if args.train_or_test == "train":
            if args.checkpoint or args.run_dir or args.epoch_index != -1 or args.max_eval_steps is not None:
                raise ValueError("Checkpoint and evaluation options apply to test")
            training_directory = None
        else:
            if args.workbench:
                raise ValueError("--workbench applies to train")
            args.disturbed = False
            args.randomize_tyre = None
            training_directory = resolve_evaluation(
                args, saved_parameters.keys() | explicit.keys(), infer_task=not (explicit_task or saved),
            )
            if args.env not in ENV_CLASSES:
                raise ValueError(f"Unsupported experiment task: {args.env}")
        if algorithm == "rarl":
            if args.train_or_test == "test" and not saved and "adv_groups" not in explicit:
                args.adv_groups = "none"
            groups = "".join(args.adv_groups).replace(",", "").lower()
            if groups != "none":
                if not groups or not set(groups) <= set("abc"):
                    raise ValueError("--adv-groups must select a, b, c, a combination, or none")
                groups = "".join(sorted(set(groups)))
            args.adv_groups = groups
        if "integration_dt" in explicit:
            args.substeps = None
        elif "substeps" in explicit:
            args.integration_dt = None
        if args.env == "trajectory_tracking":
            from envs.tracking_observation import preview_grid

            args.preview_points, args.preview_dt = preview_grid(args.preview_points, args.preview_dt, args.preview_horizon)
            args.preview_horizon = args.preview_points * args.preview_dt
            if args.solver == "rk4" and args.integration_dt is None and args.substeps is None:
                args.integration_dt = min(.005, args.dt)
        if args.integration_dt is None and args.substeps is None:
            args.substeps = 2
        validate_args(args, backend)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return parser, args, config["algorithm"], training_directory


def validate_args(args, backend):
    if backend.replay:
        if not 0 < args.batch_size <= args.buffer_size:
            raise ValueError("--batch-size must be positive and no greater than --buffer-size")
        if args.learning_starts < 0:
            raise ValueError("--learning-starts must be nonnegative")
    if not math.isfinite(args.workbench_period) or args.workbench_period <= 0:
        raise ValueError("--workbench-period must be finite and positive")
    if args.lr_schedule not in backend.lr_schedules:
        raise ValueError(f"{args.algorithm.upper()} --lr-schedule must be one of {', '.join(backend.lr_schedules)}")
    if not math.isfinite(args.dt) or args.dt <= 0:
        raise ValueError("--dt must be finite and positive")
    if args.integration_dt is not None and (args.solver != "rk4" or not 0 < args.integration_dt <= args.dt):
        raise ValueError("--integration-dt requires RK4 and must be positive and no larger than --control-dt")
    if args.env == "trajectory_tracking" and not args.dt <= args.replan_period <= args.preview_horizon:
        raise ValueError("--replan-period must lie between --control-dt and the preview horizon")
    if not 0 <= args.gamma <= 1:
        raise ValueError("--gamma must be between 0 and 1")
    if not 0 <= args.seed < 2**32:
        raise ValueError("--seed must be between 0 and 4294967295")
    for field in ("epochs", "num_parallel", "horizon", "mini_epochs", "mlp_size_last", "substeps",
                  "max_eval_steps", "agent_iterations", "adversary_iterations"):
        value = getattr(args, field, None)
        if value is not None and value <= 0:
            raise ValueError(f"--{field.replace('_', '-')} must be positive")
    if args.save_freq < 0:
        raise ValueError("--save-freq must be nonnegative")
    if args.epoch_index != -1 and args.epoch_index <= 0:
        raise ValueError("--epoch-index must be -1 or positive")
    if args.randomize_tyre == "off":
        args.randomize_tyre = None


def main(algorithm, argv=None):
    parser, args, config, training_directory = parse_args(algorithm, argv)
    try:
        sys.path.insert(0, str(PROJECT_ROOT / "cleanrl"))
        runner = import_module(ALGORITHMS[algorithm].module)
        env = make_env(args)
        if args.train_or_test == "train" and hasattr(env, "observation_groups"):
            from cleanrl.vehicle_network import network_spec

            args.network = network_spec(env)
            print(f"Tracking fusion | feedback, preview, history = {env.observation_groups}", flush=True)
        evaluation_options = {}
        if algorithm == "rarl":
            if args.train_or_test == "test":
                checkpoint = runner.load_checkpoint(args, env)
                args.mlp_size_last = checkpoint["hidden_size"]
                evaluation_options["checkpoint"] = checkpoint
                if not args.reproduce:
                    restore_algorithm_config(config, checkpoint["config"], "checkpoint.config", args.dt)
                    if args.config:
                        merge_config(config, read_yaml(args.config).get("algorithm", {}), "algorithm")
            env.configure_adversary(args.adv_groups, config["adversary"])
            if evaluation_options:
                mask = checkpoint["active_mask"]
                if mask.shape != env.adversary.mask.shape or (env.adversary.mask & ~mask).any():
                    raise ValueError("Evaluation can only enable channels trained in the RARL checkpoint")
        if args.train_or_test == "test" and args.max_eval_steps is None:
            args.max_eval_steps = env.max_steps
        directory, started_at = allocate_directory(args, training_directory)
        save_run(directory, started_at, args, config, env)
        print(f"Run directory: {directory}", flush=True)
        if args.workbench:
            from workbench.telemetry import ObservedEnvironment

            env = ObservedEnvironment(env, args, config, directory)
            status = "interrupted"
            try:
                runner.train(args, env, config, directory)
                status = "finished"
            except Exception:
                status = "failed"
                raise
            finally:
                env.close(status)
        elif args.train_or_test == "train":
            runner.train(args, env, config, directory)
        else:
            runner.evaluate(args, env, directory, **evaluation_options)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
