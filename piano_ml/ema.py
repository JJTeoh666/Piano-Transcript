"""Exponential moving average of recognizer weights (V16.1).

Only floating-point parameters are averaged. Buffers are copied straight from the live model:
averaging them would corrupt integer counters such as ``num_batches_tracked`` and would
double-smooth ``FrequencyBandNorm`` running statistics, which are already moving averages.
"""

import copy

import torch


class ModelEMA:
    """Keep an EMA copy of a model's floating-point parameters.

    The decay warms up as ``min(decay, (1 + updates) / (10 + updates))``, so the average does
    not drag early epochs back toward the random initialisation."""

    def __init__(self, model, decay=0.999, updates=0, state=None):
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not 0 < decay < 1:
            raise ValueError("EMA decay must be between 0 and 1 (exclusive); use 0 to disable EMA.")
        self.decay = float(decay)
        self.updates = int(updates)
        self.shadow = {name: parameter.detach().clone().float()
                       for name, parameter in model.named_parameters() if parameter.is_floating_point()}
        if state is not None:
            self.load_state_dict(state)

    def current_decay(self):
        return min(self.decay, (1 + self.updates) / (10 + self.updates))

    @torch.no_grad()
    def update(self, model):
        decay = self.current_decay()
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(parameter.detach().float(), 1 - decay)
        self.updates += 1

    def state_dict(self):
        return {"decay": self.decay, "updates": self.updates,
                "shadow": {name: value.detach().cpu().clone() for name, value in self.shadow.items()}}

    def load_state_dict(self, state):
        if set(state["shadow"]) != set(self.shadow):
            raise ValueError("EMA state does not match this model's parameters.")
        self.decay = float(state["decay"])
        self.updates = int(state["updates"])
        for name, value in state["shadow"].items():
            self.shadow[name].copy_(value.to(self.shadow[name].device, torch.float32))

    def model_state(self, model):
        """Full ``state_dict`` of ``model`` with EMA parameters and the live buffers."""
        state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        for name, value in self.shadow.items():
            state[name] = value.to(state[name].dtype).clone()
        return state

    def averaged_copy(self, model):
        """A detached copy of ``model`` carrying the EMA weights, for validation."""
        averaged = copy.deepcopy(model)
        averaged.load_state_dict(self.model_state(model))
        return averaged
