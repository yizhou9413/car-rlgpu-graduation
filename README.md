# XCAR RL Drift Control 🏎️

<img width="962" alt="Image" src="https://github.com/user-attachments/assets/55ce48ad-ee49-40f6-8071-91fe5aa969e7" />

A PyTorch-based framework for training autonomous drifting policies for vehicles using reinforcement learning. This framework provides high-performance vectorized environments for drift control tasks and several baseline implementations.

[**Installation**](#installation-) | [**Quick Start**](#quick-start-) | [**Environments**](#environments-) | [**Training**](#training-) | [**Technical Details**](#technical-details-) | [**Code Structure**](#code-structure-)

## Key Features ⭐
- **High-Performance Training** - GPU-accelerated parallel simulation reduces training time from hours to minutes through vectorized environment implementations
- **Vehicle Dynamics** - 14-DOF model with front steering, independent wheel torque, and active suspension control
- **Domain Randomization** - Systematic randomization of vehicle dynamics and environmental parameters to bridge the simulation-to-reality gap
- **Diverse Drift Tasks** - Comprehensive suite of drift scenarios from basic circular paths to challenging variable-curvature tracks and figure-eight patterns
- **Real-time Control** - Computationally efficient implementation suitable for embedded systems and real-world deployment
- **Comprehensive Analysis** - Extensive tools for visualizing and analyzing drift control performance across different trajectory patterns

## Installation 📂

### Requirements 🛠️
- NVIDIA GPU with CUDA support (Tested on NVIDIA RTX 3080, reduce parallel instances for lower-end GPUs)
- CUDA 11.8 or later
- PyTorch 2.0.1 or later

Create a conda environment using the provided environment.yml file:

```bash
conda env create -f environment.yml
```

## Quick Start 🚀

Train the default rolling trajectory tracker with RARL. The tracker encodes vehicle feedback, local trajectory previews and measured history separately before fusing the features. See the [network and planner interface](envs/README.md).

```bash
python training/runners/run_rarl.py train trajectory_tracking --num-parallel 1024 --adv-groups abc
python training/runners/run_rarl.py test trajectory_tracking --seed 408 --adv-groups abc
```

Evaluation data is saved under `runs/<training-folder>/evaluations/<timestamp>/`.

## Environments 🌍

All four runners support `trajectory_tracking` (default), `fixed_circle_iwd`, `moose` and `singlelane` with the 14-DOF model. The figure-eight, state-tracking and continuous-drift modules remain separate.

| Environment | Description | Code |
|------------|-------------|------|
| Trajectory Tracking | Follow per-vehicle rolling plans with 130 inputs by default (8 timed previews, current feedback and two motion history samples) and 9 actuator commands | [trajectory_tracking.py](envs/trajectory_tracking.py) |
| Fixed Circle | Drift in a circular trajectory | [fixed_circle_iwd.py](envs/fixed_circle_iwd.py) |
| Moose | Double lane change, returning to the original lane | [moose.py](envs/moose.py) |
| Single Lane | Single lane change and stabilization | [singlelane.py](envs/singlelane.py) |
| Eight-Shaped | Drift in a figure-eight pattern | [eight_drift_iwd.py](envs/eight_drift_iwd.py) |
| State Tracker | Track reference states for drifting | [state_tracker_iwd.py](envs/state_tracker_iwd.py) |
| Continuous Drift | Follow continuous drift trajectories | [continuous_drift_iwd.py](envs/continuous_drift_iwd.py) |

## Training 🎯

Choose a script from [`training/runners/`](training/runners/). The filename selects the algorithm and its default YAML.

| Algorithm | Runner | Default configuration |
|---|---|---|
| RARL | [`run_rarl.py`](training/runners/run_rarl.py) | [`rarl.yaml`](training/configs/rarl.yaml) |
| PPO | [`run_ppo.py`](training/runners/run_ppo.py) | [`ppo.yaml`](training/configs/ppo.yaml) |
| SAC | [`run_sac.py`](training/runners/run_sac.py) | [`sac.yaml`](training/configs/sac.yaml) |
| TD3 | [`run_td3.py`](training/runners/run_td3.py) | [`td3.yaml`](training/configs/td3.yaml) |

### Lane changes

Place the task name immediately after `train` or `test`. Without a task name, `test --run-dir` reads the task from the saved run. A managed `--checkpoint` inside that run also supports this lookup.

```bash
python training/runners/run_ppo.py train moose --num-parallel 1024 --workbench
python training/runners/run_ppo.py test moose
python training/runners/run_rarl.py train singlelane --adv-groups abc --workbench
python training/runners/run_rarl.py test singlelane --adv-groups abc
```

Both tasks target 20 m/s. The road follows cosine transitions between straight sections.

| Task | Road length | Lane changes along X | Finish condition |
|---|---:|---|---|
| `moose` | 97 m | 22–40 m to Y = 3.2 m, 51–67 m back to Y = 0 | X ≥ 92 m and absolute steer < 0.035 rad |
| `singlelane` | 70 m | 20–40 m to Y = 3.5 m | X ≥ 67 m and absolute steer < 0.035 rad |

A safety violation takes precedence over success. Passing the finish threshold by 0.3 m without straightening the wheels or reaching the step limit counts as a timeout. Training starts near the origin and resets completed rows to sampled positions along the reference. Evaluation starts at the origin with rolling wheels. The protagonist steering command passes through a 10.5 rad/s rate limiter and a 0.03 s low-pass filter before RARL actuator biases.

[The shared lane-change environment](envs/lane_change.py) scales 32 policy inputs. They include lateral and heading errors, reference pairs 1, 3 and 5 m ahead, velocities, speed and sideslip, nine applied commands, body heave, roll and pitch with their rates, front and rear load transfer, and world X and Y. PTH metadata stores the observation scales and full reference path. The CSV and PTH `tracking` signals include physical errors, progress, axle load transfer, four tyre utilization ratios and terminal flags. Plot an evaluation with `python experiments/fixed_circle_iwd/plot.py --run-dir <training-folder>`.

### Fixed-circle drifting with the 14-DOF model

Use the same runner to train and evaluate a checkpoint. Select `fixed_circle_iwd` explicitly for this baseline. The default vehicle is `sport_sedan_ev`. Select `xcar`, `compact_ev`, `sport_sedan_ev`, `track_supercar_ev`, `luxury_suv_ev`, or `loaded_van_ev` with `--car-preset`.

```bash
python training/runners/run_ppo.py train fixed_circle_iwd --num-parallel 1024 --epochs 500
python training/runners/run_ppo.py test fixed_circle_iwd
python experiments/fixed_circle_iwd/plot.py
```

A one-epoch SAC smoke test can run with eight CPU environments.

```bash
python training/runners/run_sac.py train --device cpu --num-parallel 8 \
    --horizon 8 --epochs 1 --batch-size 16 --learning-starts 0
python training/runners/run_sac.py test --device cpu --max-eval-steps 10
```

Edit [presets.yaml](xcar-simulation/presets.yaml) to change a vehicle. Each 14-DOF preset defines `parameters` for the body and tyre curve, `chassis` for suspension, inertia, geometry and resistance, and `actuators` for physical command limits. Use SI units. The model uses `rF` as the common rolling radius for all four wheels. For unsprung mass, spring, damping and vertical tyre parameters, specify per-wheel values in front and rear order.

At initialization, [vehicle_parameters.py](xcar-simulation/vehicle_parameters.py) validates the selected preset and builds `env.chassis` on the simulation device. Each field has one row per environment. Wheel parameters expand to FR, FL, RR, RL. Set `lateral_tyre` to `null` for radial combined slip or supply `[By, Cy, Ey]` for a separate lateral curve.

The environment accepts steering in radians, four wheel torques in N·m, and four active suspension forces in N. The wheel order is front right, front left, rear right, rear left. The rolling tracker defaults to a 0.5 s planning period, 0.5 s waypoint spacing, a 10 ms control period and 5 ms RK4 integration steps. Set these independently with `--replan-period`, `--preview-dt`, `--control-dt` and `--integration-dt`. See [timing and delayed planner outputs](envs/README.md) for the request and update API. Evaluation writes CSV and PTH files with the physical commands, vehicle states, and tyre and suspension diagnostics.

### Inspecting and tuning rewards

For all four tasks, `step()` returns the reward in training and evaluation. Each
`info["reward_<group>_<term>"]` tensor holds one weighted contribution per vehicle.
Sum these tensors to recover the step reward. The 14-DOF evaluation CSV uses the
same column names. The PTH stores them in `columns["rewards"]` with values in
`rewards`. These names replace the older `reward_rew_*` keys. Compare policies
under the same reward version when interpreting episode returns.

The [rolling tracker reward](envs/README.md) includes mechanical work. The table below covers the three fixed-route baselines.

| Group | Lane changes | Fixed circle |
|---|---|---|
| `tracking` | Signed ΔX divided by the distance expected at 20 m/s, clipped to ±1 and weighted by 1.5. Separate costs for lateral, heading and speed errors. | Signed counterclockwise tangential speed, radius error, velocity direction and low speed. |
| `stability` | Sideslip, peak absolute axle load transfer above 0.60 and per-wheel friction utilization above 0.90. | — |
| `settling` | Steering and yaw-rate penalties grow linearly from the end of the last lane change to the finish. | — |
| `drift` | — | Forward motion scales the bonus for sideslip near −1 rad. Costs cover yaw-rate error relative to tangential speed divided by reference radius, and front longitudinal slip. |
| `ride` | Roll, pitch and sprung-mass vertical acceleration in g. | Same |
| `control` | Changes in applied steering, wheel torques and suspension forces, plus separate torque and suspension effort. Each uses the preset's actuator limits. | Same |
| `terminal` | Success adds 30. Failure replaces all other terms with −50. Timeouts keep the ordinary step reward. | Same failure and timeout handling. |

Tune the lane priorities in [moose.py](envs/moose.py) and
[singlelane.py](envs/singlelane.py). Double lane changes emphasize lateral
accuracy. Single lane changes put more weight on sideslip and settling.
[lane_change.py](envs/lane_change.py) and [fixed_circle_iwd.py](envs/fixed_circle_iwd.py)
define the task formulas. [rewards.py](envs/rewards.py) shares ride and control
terms across 14-DOF tasks. Run `python -m unittest discover -s tests -v` for the
reward regression tests.

### RARL with physical disturbances

The RARL runner adapts the alternating PPO game from
`safe-control-gym/rarl/rarl.py`. Both policies observe the same batched state.
Each epoch collects fresh rollouts for `agent_iterations` protagonist updates,
then `adversary_iterations` adversary updates. The opponent samples actions with
fixed weights. The adversary receives the negative task reward.

[rarl.yaml](training/configs/rarl.yaml) sets the physical bounds under
`algorithm.adversary.limits`. Single groups and pairs use these full bounds.
Selecting `abc` applies `abc_scale` to A, B and C respectively (0.6, 0.8, 0.6).
A zero bound or a disabled group excludes that channel from both physics and
the PPO probability ratio. Check the bounds when switching vehicles. For
example, XCar requires a much smaller sprung mass offset. The simulator rejects
B bounds that could produce nonpositive friction, stiffness, height or sprung mass.

| Group | Adversary channels in order | Units and application |
|---|---|---|
| A | Body lateral force, yaw, roll and pitch moments | N and N·m. Wind acts at the CG. Roll and pitch also contribute equivalent tyre compression by converting their balanced vertical load shifts through the tyre spring rates. |
| B | Left and right friction offsets, Bx and By relative changes, CG height and sprung mass offsets | Add to nominal D on each side, multiply Bx and By by 1 + change, add metres to roll and pitch lever arms and kg to sprung and total mass. Offsets use the current domain-randomized base each step. |
| C | Front axle angle, four wheel torques, four active suspension forces | Add rad, N·m and N to the protagonist's physical command and enforce the vehicle actuator limits. Wheel order is FR, FL, RR, RL. |

The 19-channel policy produces a single batch of bounded actions. A uniform
strength tensor of shape `[N, 1]` scales the whole action of each environment.
The default `strength_sampling: episode` resamples only reset rows and clears
their filter history. Select `step` to draw new strengths each control step or
`none` to set k to 1. Each channel has a time constant in seconds under
`algorithm.adversary.tau`. The separate `algorithm.tau` controls PPO GAE.
Once per control step, the simulator computes `alpha = dt / (tau + dt)` and
updates `d = (1 - alpha) * d_prev + alpha * (k * d_max) * action`. All RK stages
use that same disturbance. Each `run.yaml` records effective per-channel
`d_max` and `alpha` under `vehicle.adversary`.

By default, height and sprung mass offsets use a 2 s time constant. With
`algorithm.adversary.hold_height_mass: true`, the first action after each reset
sets those offsets to `k * d_max * action` before integration. They stay fixed
until that environment resets, even with step-wise strength sampling. PPO
scores these two channels only on the first step of an episode.

```bash
python training/runners/run_rarl.py train --adv-groups ac --workbench
python training/runners/run_rarl.py train --adv-groups abc --agent-iterations 2 --adversary-iterations 1
python training/runners/run_rarl.py test --run-dir "$training_dir"
python training/runners/run_rarl.py test --run-dir "$training_dir" --adv-groups ac
```

Set `training_dir` to the path printed by the desired training run. Use
`a`, `b`, `c`, `ab`, `ac`, `bc`, `abc` or `none`. Evaluation defaults to clean
driving and accepts any subset of the trained channels. The checkpoint stores
both policies, their active mask and the bounds. PTH and CSV include the
protagonist command, normalized adversary action, sampled strength, filtered
physical disturbances and final actuator command. The independent
`--disturbed` and `--randomize-tyre` flags can be combined with RARL.

### Algorithm configuration

PPO, SAC, TD3 and RARL each have a file in [`training/configs/`](training/configs/). `defaults` sets options such as rollout horizon and parallel environments. `algorithm` sets optimizer and algorithm parameters such as learning rate and TD3 exploration noise.

`--config path/to/experiment.yaml` overlays the selected algorithm's YAML. Command-line flags override YAML `defaults`. For example, a SAC override file can set the rollout length and learning rate.

```yaml
defaults:
  horizon: 64
algorithm:
  learning_rate: 0.0001
```

Register new algorithms in [`training/config.py`](training/config.py), then add a matching YAML and runner script. The implementation module exposes `train(args, env, config, directory)` and `evaluate(args, env, directory)`. The RARL runner additionally passes the loaded checkpoint to evaluation so bounds are resolved before writing the experiment manifest.

Common training flags:
- `--car-preset` selects a 14-DOF vehicle preset
- `--device`: Computing device
- `--num-parallel`: Number of parallel environments
- `--epochs`: Number of training epochs
- `--disturbed`: Enable disturbance modeling
- `--randomize-tyre`: Randomize tire parameters

### Experiment directories

The shared output root is the repository's `runs/` directory. Each training run creates a new folder named `<task>-<algorithm>-n<parallel>-seed<seed>-<UTC time>`. The timestamp includes microseconds. Use `--runs-dir` to select a different shared root.

```text
runs/fixed_circle_iwd-ppo-n1024-seed2025-20261225T231530123456Z/
├── run.yaml             # Resolved options, algorithm and vehicle parameters, and runtime versions
├── checkpoints/         # epoch_N.pt and latest.pt
├── events.out.tfevents…  # PPO and RARL TensorBoard logs
├── workbench/           # Live telemetry when enabled
└── evaluations/
    └── 20261225T233045123456Z/
        ├── run.yaml      # Evaluation settings and selected checkpoint
        └── …            # PTH, CSV, and plots
```

Use `test --run-dir <training-folder>` to evaluate a specific run. The runner inherits that experiment's vehicle and simulation settings unless overridden. Without a selector, it evaluates the most recent checkpoint for the task, algorithm and vehicle. Use `--epoch-index N` to select a saved epoch. A standalone checkpoint supplied via `--checkpoint` produces its own experiment directory if outside a managed run.

To rerun a saved experiment, pass its `run.yaml` to the same runner. The saved options, hyperparameters and vehicle preset are applied, and the rerun gets a new output folder. The simulator reads the saved `vehicle.preset_data` even if the local presets have changed. For older snapshots, track and height overrides set to `null` use `T` and `h`. A saved fallback wheel radius applies only when `rF` is absent or zero.

```bash
python training/runners/run_ppo.py train --reproduce runs/<training-folder>/run.yaml
python training/runners/run_ppo.py test --run-dir runs/<training-folder>
python experiments/fixed_circle_iwd/plot.py --run-dir runs/<training-folder>
```

### Live simulation workbench

Run the dashboard on the training server with `python -m workbench`, then add `--workbench` to any training runner. Forward port `8765` in VS Code Remote SSH or with `ssh -N -L 8765:127.0.0.1:8765 user@server`. The page shows up to 100 sampled environments, training returns, vehicle signals, tyre randomization, and sampled CSV export. See the [workbench guide](workbench/README.md).

## Technical Details 🔧

The project consists of several key components:

- **Core Simulation Platform** (`xcar-simulation`):
  - The PyTorch-based simulation is implemented in `gpu_vectorized_car_env.py`
  - `IWDCarDynamics`: A PyTorch module for individual wheel drive vehicle dynamics that takes current state `s`, control input `u`, and model parameters `p` as inputs and outputs state derivatives
  - `GPUVectorizedCarEnv`: A parallelized Gym environment where parameter `n` indicates the number of parallel instances; `obs`, `reward`, and `done` are PyTorch tensors with shape `(n, ?)`
  - The `step` function utilizes `IWDCarDynamics` and PyTorch's differential equation solver [torchdiffeq](https://github.com/rtqichen/torchdiffeq) to compute the next state
  - Base implementation provides raw state as `obs`, zero `reward`, and `False` for `done`, which can be overridden by specific tasks

- **Environment Implementation** (`envs`):
  - Task-specific environments inherit from `GPUVectorizedCarEnv`
  - Override `obs` and `reward` interfaces based on task requirements

- **Additional Components**:
  - `cleanrl/`: PPO, SAC, TD3 and RARL implementations
  - `utils/`: Racetrack generation
  - `training/`: Training and evaluation entry points, algorithm registry, and configuration

## Code Structure 📝

```
├── envs/                    # Environment implementations
│   ├── fixed_circle_iwd.py  # Fixed circle drifting
│   ├── lane_change.py       # Shared path tracking, observations, reset and stability costs
│   ├── moose.py             # Double lane change
│   ├── singlelane.py        # Single lane change
│   ├── eight_drift_iwd.py   # Eight-shaped drifting
│   ├── continuous_drift_iwd.py  # Continuous drifting
│   └── state_tracker_iwd.py  # State tracking for drifting
├── experiments/            # Training scripts and visualizations
│   ├── fixed_circle_iwd/
│   ├── eight_drift_iwd/
│   ├── continuous_drift_iwd/
│   └── state_tracker_iwd/
├── cleanrl/                # Policy implementations
├── training/
│   ├── configs/            # Per-algorithm YAML files
│   └── runners/            # run_ppo.py, run_sac.py, run_td3.py, run_rarl.py
├── utils/                  # Utility functions
│   └── generate_segment_racetrack.py
└── xcar-simulation/        # Core simulation components
    ├── gpu_vectorized_car_env.py
    ├── IWDCarDynamics.py
    ├── vehicle_parameters.py
    └── presets.yaml
```

## Contributing 🤝

Contributions are welcome! Please feel free to submit a Pull Request.

## License 📄

This project is licensed under the MIT License - see the LICENSE file for details.
