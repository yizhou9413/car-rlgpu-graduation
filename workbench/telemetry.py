"""Throttled snapshots of a live batched environment, before terminal rows reset."""

import json
import math
import random
import sys
import time
from collections import deque
from threading import Condition, Thread

import torch

from . import PROTOCOL_VERSION
from .capture import CAPTURES


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    temp.replace(path)


class SnapshotWriter:
    """Write the newest pending frame without blocking the rollout on disk I/O."""

    def __init__(self, path):
        self.path = path
        self.condition = Condition()
        self.pending = None
        self.closed = False
        self.thread = Thread(target=self._write, daemon=True)
        self.thread.start()

    def submit(self, data):
        with self.condition:
            self.pending = data
            self.condition.notify()

    def _write(self):
        warned = False
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending is not None or self.closed)
                data = self.pending
                self.pending = None
            if data is None:
                return
            try:
                write_json(self.path, data)
            except OSError as exc:
                if not warned:
                    print(f"Workbench telemetry could not write {self.path}: {exc}", file=sys.stderr)
                    warned = True
            else:
                warned = False

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join()


METRICS = {
    "mean_reward": {"label": "平均单步奖励", "color": "#4f58e9"},
    "episode_return": {"label": "平均回合回报", "color": "#118b71"},
    "completed": {"label": "已结束回合", "color": "#62718d"},
    "timeout_rate": {"label": "到达时限比例", "color": "#a35622"},
}


def finite(value):
    return value if math.isfinite(value) else None


class ObservedEnvironment:
    """Proxy the existing runner API and omit all telemetry when not enabled."""

    def __init__(self, env, args, config, directory):
        if args.env not in CAPTURES:
            raise ValueError(f"Workbench telemetry is unavailable for {args.env}")
        self.env = env
        self.period = args.workbench_period
        self.planned_steps = args.epochs * args.horizon
        self.groups_enabled = env.adversary.groups if env.adversary is not None else ""
        metrics = METRICS.copy()
        if env.adversary is not None:
            updates = args.agent_iterations + (args.adversary_iterations if self.groups_enabled else 0)
            self.planned_steps *= updates
            metrics["adversary_return"] = {"label": "对手回合回报", "color": "#c54750"}
        self.scene, self.groups, self.signals = CAPTURES[args.env](env)
        if "success" in self.groups.get("tracking", {}).get("columns", ()):
            metrics["success_rate"] = {"label": "累计成功率", "color": "#188267"}
        self.random = random.Random()
        self.directory = directory / "workbench"
        self.directory.mkdir(parents=True)
        self.selection = None
        self.select_rows()
        run_keys = (
            "network", "preview_points", "preview_dt", "preview_horizon", "replan_period",
            "seed", "solver", "dt", "integration_dt", "substeps", "epochs", "horizon", "gamma", "mlp_size_last",
            "lr_schedule", "mini_epochs", "buffer_size", "batch_size", "learning_starts",
            "adv_groups", "agent_iterations", "adversary_iterations",
        )
        self.metadata = {
            "version": PROTOCOL_VERSION,
            "id": directory.name,
            "name": args.exp_name,
            "algorithm": args.algorithm,
            "task": args.env,
            "preset": args.car_preset,
            "vehicle_model": "14dof",
            "num_envs": env.n,
            "dt": env.dt,
            "epochs": args.epochs,
            "horizon": args.horizon,
            "device": str(env.device),
            "created_at": time.time(),
            "period": self.period,
            "features": {
                "domain_randomization": args.randomize_tyre,
                "stochastic_force": args.disturbed,
                "adversarial": bool(self.groups_enabled),
                "adv_groups": self.groups_enabled,
            },
            "hyperparameters": config,
            "run_parameters": {key: vars(args)[key] for key in run_keys if key in vars(args)},
            "scene": self.scene,
            "groups": self.groups,
            "metrics": metrics,
            "planned_global_steps": self.planned_steps * env.n,
        }
        self.writer = SnapshotWriter(self.directory / "snapshot.json")
        self.history = deque(maxlen=300)
        self.last_frame = None
        self.last_publish = -math.inf
        print(f"Workbench run {args.exp_name} ({args.algorithm.upper()}): {self.directory}")

    def __getattr__(self, name):
        return getattr(self.env, name)

    def select_rows(self):
        ids = sorted(self.random.sample(range(self.env.n), min(100, self.env.n)))
        self.indices = torch.tensor(ids, device=self.env.device, dtype=torch.long)
        self.ids = ids

    def reset(self, *args, **kwargs):
        obs = self.env.reset(*args, **kwargs)
        self.returns = obs.new_zeros(self.env.n)
        self.episodes = torch.ones(self.env.n, device=self.env.device, dtype=torch.int64)
        self.totals = obs.new_zeros(5, dtype=torch.float64)
        self.window = torch.zeros_like(self.totals)
        self.window_steps = 0
        return obs

    @torch.no_grad()
    def step(self, *args, **kwargs):
        result = self.env.step(*args, **kwargs)
        _, reward, done, info = result
        self.returns.add_(reward)
        timeout = info["time_outs"]
        done = done.bool()
        success = info.get("success")
        self.window.add_(torch.stack((
            reward.sum(), torch.where(done, self.returns, 0).sum(), done.sum(), timeout.sum(),
            success.sum() if success is not None else reward.new_zeros(()),
        )))
        self.window_steps += 1
        now = time.monotonic()
        if now - self.last_publish >= self.period or self.env.total_step_count == self.planned_steps:
            self.publish(now, reward, done, timeout, success)
        self.episodes.add_(done)
        self.returns.masked_fill_(done, 0)
        return result

    def check_selection(self):
        try:
            modified = (self.directory / "resample.json").stat().st_mtime_ns
        except FileNotFoundError:
            return
        if modified != self.selection:
            self.selection = modified
            self.select_rows()

    def collect_metrics(self, global_step):
        self.totals.add_(self.window)
        window, totals = torch.stack((self.window, self.totals)).tolist()
        transition_count = self.window_steps * self.env.n
        metrics = {
            "mean_reward": finite(window[0] / transition_count),
            "episode_return": finite(window[1] / window[2]) if window[2] else None,
            "completed": int(totals[2]),
            "timeout_rate": totals[3] / totals[2] if totals[2] else None,
        }
        if "success_rate" in self.metadata["metrics"]:
            metrics["success_rate"] = totals[4] / totals[2] if totals[2] else None
        if self.env.adversary is not None:
            value = metrics["episode_return"]
            metrics["adversary_return"] = -value if value is not None else None
        self.history.append({"step": global_step, **metrics})
        self.window.zero_()
        self.window_steps = 0
        return metrics

    def publish(self, now, reward, done, timeout, success):
        self.check_selection()
        signals = self.signals()
        # The first transition establishes the task's reward schema. Advertise
        # the run only once all columns are known, including optional groups.
        components = getattr(self.env, "reward_components", {})
        if components:
            signals["rewards"] = torch.stack(tuple(components.values()), dim=1)
        if self.last_frame is None:
            if components:
                self.groups["rewards"] = {
                    "label": "加权奖励分项", "columns": [f"reward_{key}" for key in components],
                }
            write_json(self.directory / "run.json", self.metadata)
        step = self.env.total_step_count
        global_step = step * self.env.n
        metrics = self.collect_metrics(global_step)
        outcome = done + timeout.long()
        if success is not None:
            outcome = outcome.masked_fill(success, 3)
        core = torch.stack((reward, self.returns, self.episodes, self.env.step_count, outcome), dim=1)
        tensors = [core, *signals.values()]
        sampled = torch.cat([tensor.index_select(0, self.indices) for tensor in tensors], dim=1)
        widths = [tensor.shape[1] for tensor in tensors]
        previous = {row["id"]: row for row in self.last_frame["envs"]} if self.last_frame else {}
        rows = []
        for env_id, values in zip(self.ids, sampled.tolist()):
            reward_value, episode_return, episode, episode_step, outcome = values[:widths[0]]
            row = {
                "id": env_id, "reward": finite(reward_value), "return": finite(episode_return),
                "episode": int(episode), "episode_step": int(episode_step), "outcome": int(outcome),
            }
            offset = widths[0]
            for name, width in zip(signals, widths[1:]):
                row[name] = [finite(value) for value in values[offset:offset + width]]
                offset += width
            # Preserve sampled XY history for new clients and completed runs.
            # Build a fresh list because the writer may still own the last frame.
            prior = previous.get(env_id)
            trail = prior["trail"][-31:] if prior and prior["episode"] == row["episode"] else []
            xy = row["state"][:2]
            row["trail"] = trail + [xy] if None not in xy else []
            rows.append(row)
        self.last_frame = {
            "version": PROTOCOL_VERSION,
            "status": "running",
            "captured_at": time.time(),
            "step": step,
            "global_step": global_step,
            "metrics": metrics,
            "history": list(self.history),
            "envs": rows,
        }
        self.writer.submit(self.last_frame)
        self.last_publish = now

    def close(self, status):
        if self.last_frame is None:
            write_json(self.directory / "run.json", self.metadata)
            self.last_frame = {"version": PROTOCOL_VERSION, "step": 0, "global_step": 0,
                               "envs": [], "metrics": {}, "history": []}
        final_step = self.env.total_step_count * self.env.n
        final_frame = {
            **self.last_frame, "status": status, "ended_at": time.time(),
            "final_global_step": final_step,
        }
        if getattr(self, "window_steps", 0):
            final_frame["metrics"] = self.collect_metrics(final_step)
            final_frame["history"] = list(self.history)
        self.writer.submit(final_frame)
        self.writer.close()
