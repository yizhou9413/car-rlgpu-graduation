"""Allocate experiment directories and store the resolved configuration."""

import platform
import subprocess
from datetime import datetime, timezone
from os.path import relpath

from .config import PROJECT_ROOT, read_yaml


RUNS_ROOT = PROJECT_ROOT / "runs"
RUN_CONFIG = "run.yaml"
ENVIRONMENT_KEYS = ("car_preset", "solver", "substeps", "integration_dt", "dt", "device", "seed",
                    "preview_points", "preview_dt", "preview_horizon", "replan_period")
SELECTION_KEYS = ("config", "reproduce", "runs_dir", "run_dir", "epoch_index", "preset_config")


def read_run(path):
    run = read_yaml(path)
    if run.get("version") != 1 or not all(
        isinstance(run.get(key), dict) for key in ("parameters", "hyperparameters", "vehicle")
    ):
        raise ValueError(f"Invalid experiment configuration: {path}")
    return run


def checkpoint_for(directory, epoch_index):
    name = "latest.pt" if epoch_index == -1 else f"epoch_{epoch_index}.pt"
    return directory / "checkpoints" / name


def find_training_run(args, explicit):
    matches = []
    for manifest in args.runs_dir.glob(f"{args.env}-{args.algorithm}-*/{RUN_CONFIG}"):
        try:
            run = read_run(manifest)
        except (OSError, ValueError):
            continue
        parameters = run["parameters"]
        if (run["mode"] == "train" and run["task"] == args.env and run["algorithm"] == args.algorithm
                and parameters["car_preset"] == args.car_preset
                and ("exp_name" not in explicit or parameters["exp_name"] == args.exp_name)
                and checkpoint_for(manifest.parent, args.epoch_index).is_file()):
            matches.append((run["started_at_utc"], manifest.parent))
    if not matches:
        raise FileNotFoundError(f"No matching experiment in {args.runs_dir}. Select --run-dir or --checkpoint.")
    return max(matches)[1]


def resolve_evaluation(args, explicit, *, infer_task=False):
    directory = args.run_dir
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
        parent = args.checkpoint.parent
        if parent.name == "checkpoints" and (parent.parent / RUN_CONFIG).is_file():
            directory = parent.parent
    elif directory is None:
        directory = find_training_run(args, explicit)
    if directory is not None:
        directory = directory.resolve()
        run = read_run(directory / RUN_CONFIG)
        if infer_task:
            args.env = run["task"]
        if run.get("mode") != "train" or run.get("algorithm") != args.algorithm or run.get("task") != args.env:
            raise ValueError(f"Experiment {directory} does not match the requested training task and algorithm")
        source = run["parameters"]
        for key in ENVIRONMENT_KEYS:
            if key not in explicit and key in source:
                setattr(args, key, source[key])
        if args.preset_config is None and args.car_preset == source["car_preset"]:
            args.preset_config = run["vehicle"]["preset_data"]
        if args.checkpoint is None:
            args.checkpoint = checkpoint_for(directory, args.epoch_index)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    args.num_parallel = 1
    return directory


def allocate_directory(args, training_directory):
    if training_directory is None:
        root = args.runs_dir
        prefix = f"{args.env}-{args.algorithm}-n{args.num_parallel}-seed{args.seed}-"
    else:
        root = training_directory / "evaluations"
        prefix = ""
    while True:
        now = datetime.now(timezone.utc)
        directory = root / (prefix + now.strftime("%Y%m%dT%H%M%S%fZ"))
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            continue
        return directory, now.isoformat(timespec="microseconds")


def git_output(*arguments):
    try:
        return subprocess.check_output(
            ("git", *arguments), cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_run(directory, started_at, args, config, env):
    import torch
    import yaml

    parameters = {
        key: value for key, value in vars(args).items()
        if key not in (*SELECTION_KEYS, "algorithm", "env", "train_or_test")
    }
    if args.checkpoint is not None:
        checkpoint_root = args.checkpoint.parent.parent
        if directory.parent == checkpoint_root / "evaluations":
            parameters["checkpoint"] = relpath(args.checkpoint, directory)
        else:
            parameters["checkpoint"] = str(args.checkpoint)
    status = git_output("status", "--porcelain")
    result = {
        "version": 1,
        "started_at_utc": started_at,
        "mode": args.train_or_test,
        "task": args.env,
        "algorithm": args.algorithm,
        "parameters": parameters,
        "hyperparameters": config,
        "vehicle": {
            "model": env.vehicle_model,
            "preset_data": env.preset_data,
            "action_scale": env.action_scale.tolist(),
            "tyre_randomization": {key: list(bounds) for key, bounds in env.randomize_param.items()},
            "disturbance": list(env.disturbance_param) if env.disturbance_param else None,
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "git_commit": git_output("rev-parse", "HEAD"),
            "git_dirty": bool(status) if status is not None else None,
        },
        "input_config": str(args.config.resolve()) if args.config else None,
        "reproduced_from": str(args.reproduce.resolve()) if args.reproduce else None,
    }
    if env.adversary is not None:
        result["vehicle"]["adversary"] = env.adversary.resolved_parameters()
    temporary = directory / ".run.yaml.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(result, stream, sort_keys=False, allow_unicode=True)
    temporary.replace(directory / RUN_CONFIG)
