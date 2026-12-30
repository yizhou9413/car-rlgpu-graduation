from importlib import import_module


ENV_CLASSES = {
    "trajectory_tracking": "TrajectoryTrackingEnv",
    "fixed_circle_iwd": "FixedCircleIWDEnv",
    "moose": "MooseIWDEnv",
    "singlelane": "SingleLaneChangeStabilityIWDEnv",
}
RELATIVE_TYRE_VARIATION = {"small": 0.1, "big": 0.3}
XCAR_MASS_KG = 4.84


def make_env(args):
    env_module = import_module(f"envs.{args.env}")
    env_class = getattr(env_module, ENV_CLASSES[args.env])
    train = args.train_or_test == "train"
    num_parallel = args.num_parallel if train else 1
    options = {}
    if args.env == "trajectory_tracking":
        options = {key: getattr(args, key) for key in
                   ("preview_points", "preview_dt", "preview_horizon", "replan_period") if hasattr(args, key)}
    env = env_class(
        args.car_preset, num_parallel, args.device, vehicle_model="14dof", preset_config=args.preset_config,
        dt=args.dt, solver=args.solver, rk4_substeps=args.substeps,
        integration_dt=getattr(args, "integration_dt", None), random_seed=args.seed,
        disturbance_param=(0.97, 0.03) if args.disturbed else None, train=train, **options,
    )
    if args.randomize_tyre:
        variation = RELATIVE_TYRE_VARIATION[args.randomize_tyre]
        env.randomize_param = {
            key: (nominal * (1.0 - variation), nominal * (1.0 + variation))
            for key, nominal in zip(("B", "C", "D"), env.p_tyre[0, :3].tolist())
        }
    if args.disturbed:
        decay, force_std = env.disturbance_param
        # Keep the per-wheel force perturbation comparable relative to weight.
        env.disturbance_param = (decay, force_std * env.p_body[0, 2].item() / XCAR_MASS_KG)
    return env
