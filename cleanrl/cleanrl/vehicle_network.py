"""Vehicle policy and value networks with separate tracking feature encoders."""

import math

import torch
from torch import nn


def network_spec(env):
    groups = getattr(env, "observation_groups", None)
    if groups is None:
        return None
    if len(groups) != 3 or min(groups) <= 0 or sum(groups) != env.num_states:
        raise ValueError("Tracking input groups must cover the entire observation")
    return {"type": "tracking_fusion", "groups": list(groups)}


def checkpoint_network(env, checkpoint):
    # Older checkpoints contain flat networks. Only evaluation uses this fallback.
    spec = checkpoint.get("network")
    if spec is not None and spec != network_spec(env):
        raise ValueError("Checkpoint network does not match the environment's observation groups")
    return spec


def _layers(input_size, widths, gain):
    # Keep the algorithms' existing activations and initialization conventions.
    layers = []
    for width in widths:
        layer = nn.Linear(input_size, width)
        if gain is not None:
            nn.init.orthogonal_(layer.weight, math.sqrt(2.0))
            nn.init.zeros_(layer.bias)
        layers.extend((layer, nn.Tanh() if gain is not None else nn.ReLU()))
        input_size = width
    return layers


def make_mlp(input_size, output_size, hidden_sizes, output_gain=None, *, network=None):
    if network is not None:
        return TrackingFusion(network["groups"], hidden_sizes[0], output_size, output_gain,
                              action_size=input_size - sum(network["groups"]))
    layers = _layers(input_size, hidden_sizes, output_gain)
    output = nn.Linear(hidden_sizes[-1], output_size)
    if output_gain is not None:
        nn.init.orthogonal_(output.weight, output_gain)
        nn.init.zeros_(output.bias)
    return nn.Sequential(*layers, output)


class TrackingFusion(nn.Module):
    """Encode feedback, preview and measured history before joining any Q actions."""

    def __init__(self, groups, width, output_size, gain, action_size=0):
        super().__init__()
        if width <= 0 or width % 4 or action_size < 0:
            raise ValueError("Invalid tracking fusion dimensions")
        current, preview, history = groups
        self.splits = (*groups, action_size) if action_size else tuple(groups)
        half, quarter = width // 2, width // 4
        self.current = nn.Sequential(*_layers(current, (half, half), gain))
        self.preview = nn.Sequential(*_layers(preview, (half, half), gain))
        self.history = nn.Sequential(*_layers(history, (quarter, quarter), gain))
        self.fusion = make_mlp(2 * half + quarter + action_size, output_size, (width, half), gain)

    def forward(self, inputs):
        current, preview, history, *actions = inputs.split(self.splits, dim=-1)
        features = (self.current(current), self.preview(preview), self.history(history), *actions)
        return self.fusion(torch.cat(features, dim=-1))
