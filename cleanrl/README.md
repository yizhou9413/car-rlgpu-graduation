# CleanRL for continuous control

This checkout retains the continuous-action PyTorch PPO, SAC, and TD3
implementations from upstream CleanRL at commit `fe8d8a0`.
[MIT license and attribution](LICENSE) · [Upstream project](https://github.com/vwxyzjn/cleanrl)

For research that uses these implementations, cite Huang et al. (2022),
[CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms](https://www.jmlr.org/papers/v23/21-1342.html).

## Vehicle training

Run these commands from the vehicle project root using its Python environment.
Select `run_ppo.py`, `run_sac.py`, `run_td3.py` or `run_rarl.py` in
[`training/runners/`](../training/runners/) and use the same script for training and evaluation.

```sh
python training/runners/run_sac.py train --epochs 1 --horizon 8 --num-parallel 4 --buffer-size 256 --batch-size 16 --learning-starts 0
python training/runners/run_sac.py test --max-eval-steps 30
```

The vehicle runner imports `cleanrl.vehicle_ppo` for PPO and
`cleanrl.vehicle_offpolicy` for SAC and TD3. Both modules expose
`train(args, env, config, directory)` and `evaluate(args, env, directory)`, and use the existing
PyTorch installation and batched Torch environment.

The [vehicle RARL runner](../README.md#rarl-with-physical-disturbances) adapts
the alternating zero-sum updates in `safe-control-gym/rarl/rarl.py` to two
batched vehicle PPO policies. Each epoch adds one full rollout per update
of either policy.

PPO, SAC and TD3 collect `epochs * horizon * env.n` transitions. The replay capacity,
warmup, and batch size are measured in transitions. After warmup, the learner
samples with replacement and takes one critic update per vector step. SAC
updates its policy and temperature at every update. TD3 updates its policy and
target networks every second critic update by default. Learning rate and
algorithm-specific options are configured in [SAC](../training/configs/sac.yaml)
and [TD3](../training/configs/td3.yaml).

The default vehicle is `sport_sedan_ev`. Each training run stores its resolved
settings in `run.yaml` and policy weights in `checkpoints/` inside its own
experiment directory under `runs/`. Evaluate a particular run with
`--run-dir` and select a saved epoch with `--epoch-index N`. Rollouts and their
settings are saved together under the run's `evaluations/` directory.
[Experiment directory guide](../README.md#experiment-directories)

## Gymnasium references

Install the reference dependencies from this checkout in an environment that
already has the desired PyTorch build.

```sh
python -m pip install -e '.[gym]'
python -m cleanrl.ppo_continuous_action --env-id MountainCarContinuous-v0 --total-timesteps 64 --num-steps 64 --no-cuda
python -m cleanrl.sac_continuous_action --env-id MountainCarContinuous-v0 --total-timesteps 64 --learning-starts 8 --no-cuda
python -m cleanrl.td3_continuous_action --env-id MountainCarContinuous-v0 --total-timesteps 64 --learning-starts 8 --no-cuda
```

Use `.[gym,mujoco]` for the references' default MuJoCo tasks. Include the
`video` extra to use `--capture-video`.
