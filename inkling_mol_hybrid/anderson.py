from typing import overload

import torch
from torch import Tensor


@overload
def aa1_extrapolate(
    x_a: Tensor, x_b: Tensor, x_c: Tensor, beta: float = 1.0, clamp: float = 1.5
) -> tuple[Tensor, Tensor]: ...


@overload
def aa1_extrapolate(
    x_a: tuple[Tensor, Tensor],
    x_b: tuple[Tensor, Tensor],
    x_c: tuple[Tensor, Tensor],
    beta: float = 1.0,
    clamp: float = 1.5,
) -> tuple[tuple[Tensor, Tensor], Tensor]: ...


def aa1_extrapolate(x_a, x_b, x_c, beta=1.0, clamp=1.5):
    """Mix three iterates; paired (hidden, loop blocks) states use a joint residual per token."""
    h_a, h_b, h_c = (x_a, x_b, x_c) if isinstance(x_a, Tensor) else (x_a[0], x_b[0], x_c[0])
    dtype = torch.promote_types(h_c.dtype, torch.float32)
    def vector(state):
        if isinstance(state, Tensor):
            return state.to(dtype)
        hidden, blocks = state
        return torch.cat((hidden.to(dtype), blocks.flatten(-2).to(dtype)), dim=-1)

    a, b, c = map(vector, (x_a, x_b, x_c))
    r_a = b - a
    r_b = c - b
    delta = r_b - r_a
    theta = ((r_b * delta).sum(-1, keepdim=True) /
             delta.square().sum(-1, keepdim=True).clamp_min(1e-8)).clamp(-clamp, clamp)

    def mix(a, b, c, weight):
        c_dtype = c.dtype
        work_dtype = torch.promote_types(c_dtype, torch.float32)
        a, b, c = a.to(work_dtype), b.to(work_dtype), c.to(work_dtype)
        return ((1 - weight) * (b + beta * (c - b)) + weight * (a + beta * (b - a))).to(c_dtype)

    hidden = mix(h_a, h_b, h_c, theta)
    if isinstance(x_a, Tensor):
        return hidden, theta.squeeze(-1)
    return (hidden, mix(x_a[1], x_b[1], x_c[1], theta.unsqueeze(-2))), theta.squeeze(-1)
