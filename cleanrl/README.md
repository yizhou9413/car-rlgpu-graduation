# CleanRL for continuous control

This checkout retains the continuous-action PyTorch PPO, SAC, and TD3
implementations from upstream CleanRL at commit `fe8d8a0`.
[MIT license and attribution](LICENSE) · [Upstream project](https://github.com/vwxyzjn/cleanrl)

For research that uses these implementations, cite Huang et al. (2022),
[CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms](https://www.jmlr.org/papers/v23/21-1342.html).

## Vehicle training

Run these commands from the vehicle project root using its Python environment.
The fixed-circle task defaults to PPO. Use `--algorithm sac` or `--algorithm td3`
for off-policy training and select the same algorithm during evaluation.

```sh
python run.py train fixed_circle_iwd --algorithm sac --epochs 1 --horizon 8 --num-parallel 4 --buffer-size 256 --batch-size 16 --learning-starts 0
python run.py test fixed_circle_iwd --algorithm sac --max-eval-steps 30 --output-dir data
```

The vehicle runner imports `cleanrl.vehicle_ppo` for PPO and
`cleanrl.vehicle_offpolicy` for SAC and TD3. Both modules expose
`train(args, env, config)` and `evaluate(args, env)`, and use the existing
PyTorch installation and batched Torch environment.

Training collects `epochs * horizon * env.n` transitions. The replay capacity,
warmup, and batch size are measured in transitions. After warmup, the learner
samples with replacement and takes one critic update per vector step. SAC
updates its policy and temperature at every update. TD3 updates its policy and
target networks every second critic update. Both use the runner's
`learning_rate` at a constant rate.

Evaluation loads `latest.pt` by default. PPO keeps the directory
`runs/<env>_<exp-name>/cleanrl_14dof/<car-preset>/`. SAC and TD3 each use
their own `<algorithm>/` subdirectory.
Select `epoch_N.pt` with `--epoch-index N` or supply `--checkpoint /path/to/model.pt`.
Checkpoints contain policy weights and the environment metadata needed for evaluation.
The runner writes PTH and CSV rollout files under `--output-dir`.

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
