from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Literal

import torch
from torch import nn


@contextmanager
def message_gate_surgery(
    model: nn.Module,
    *,
    layers: Iterable[int] = (9, 10, 11),
    mode: Literal["native", "msg_scale", "bypass_both"] = "msg_scale",
    gamma: float = 0.0,
    channels: Iterable[str] = ("q", "k", "v", "mlp"),
) -> Iterator[None]:
    """Temporarily scale message contributions or bypass the message and forget gates."""
    if mode not in {"native", "msg_scale", "bypass_both"}:
        raise ValueError(f"Unknown message gate mode: {mode}")
    if mode == "native" or (mode == "msg_scale" and gamma == 1.0):
        yield
        return

    def replace(gate, args, kwargs, output):
        h = (args[0] if args else kwargs["hidden_states"]).float()
        if mode == "bypass_both":
            return h
        m = (args[1] if len(args) > 1 else kwargs["message"]).float()
        features = torch.cat((gate.norm(h), gate.norm(m)), dim=-1)
        features = gate.down_proj(features.to(gate.down_proj.weight.dtype)).float()
        retained = (1 - gate.forget_gate_proj(features).tanh()) * h
        return retained if gamma == 0.0 else retained + gamma * gate.message_gate_proj(features).tanh() * m

    channels = tuple(channels)
    handles = []
    try:
        for layer_index in layers:
            for channel in channels:
                gate = getattr(model.model.layers[layer_index], f"{channel}_message_gate")
                handles.append(gate.register_forward_hook(replace, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
