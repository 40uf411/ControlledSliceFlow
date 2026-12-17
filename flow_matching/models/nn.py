"""Various utilities for neural networks."""

from __future__ import annotations

import math

import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint


# PyTorch 1.7 has SiLU, but we support PyTorch 1.5.
class SiLU(nn.Module):
    def forward(self, x):
        return x * th.sigmoid(x)


class GroupNorm32(nn.GroupNorm):
    def __init__(self, *args, bf16_norm: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.bf16_norm = bool(bf16_norm)

    def forward(self, x):
        if self.bf16_norm:
            # Turn autocast off so PyTorch runs GroupNorm on the input dtype
            # (e.g. bf16) without allocating full-volume fp32 activation copies;
            # mean/var are still accumulated in fp32 inside the CUDA kernel.
            with th.autocast(device_type=x.device.type, enabled=False):
                w = self.weight.to(x.dtype) if self.weight is not None else None
                b = self.bias.to(x.dtype) if self.bias is not None else None
                return F.group_norm(x, self.num_groups, w, b, self.eps)
        return super().forward(x.float()).type(x.dtype)


def conv_nd(dims, *args, **kwargs):
    """Create a 1D, 2D, or 3D convolution module."""
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")


def linear(*args, **kwargs):
    """Create a linear module."""
    return nn.Linear(*args, **kwargs)


def avg_pool_nd(dims, *args, **kwargs):
    """Create a 1D, 2D, or 3D average pooling module."""
    if dims == 1:
        return nn.AvgPool1d(*args, **kwargs)
    elif dims == 2:
        return nn.AvgPool2d(*args, **kwargs)
    elif dims == 3:
        return nn.AvgPool3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")


def update_ema(target_params, source_params, rate=0.99):
    """Update target parameters to be closer to those of source parameters using an exponential
    moving average.

    :param target_params: the target parameter sequence.
    :param source_params: the source parameter sequence.
    :param rate: the EMA rate (closer to 1 means slower).
    """
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src, alpha=1 - rate)


def zero_module(module):
    """Zero out the parameters of a module and return it."""
    for p in module.parameters():
        p.detach().zero_()
    return module


def scale_module(module, scale):
    """Scale the parameters of a module and return it."""
    for p in module.parameters():
        p.detach().mul_(scale)
    return module


def mean_flat(tensor):
    """Take the mean over all non-batch dimensions."""
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def normalization(channels):
    """Make a standard normalization layer.

    :param channels: number of input channels.
    :return: an nn.Module for normalization.
    """
    return GroupNorm32(48, channels)


def timestep_embedding(timesteps, dim, max_period=10000):
    """Create sinusoidal timestep embeddings.

    :param timesteps: a 1-D Tensor of N indices, one per batch element. These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = th.exp(
        -math.log(max_period) * th.arange(start=0, end=half, dtype=th.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = th.cat([th.cos(args), th.sin(args)], dim=-1)
    if dim % 2:
        embedding = th.cat([embedding, th.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def checkpoint(func, inputs, params, flag, use_nonreentrant: bool = False):
    """Evaluate a function without caching intermediate activations, allowing for reduced memory at
    the expense of extra compute in the backward pass.

    :param func: the function to evaluate.
    :param inputs: the argument sequence to pass to `func`.
    :param params: a sequence of parameters `func` depends on but does not
                   explicitly take as arguments.
    :param flag: if False, disable gradient checkpointing.
    :param use_nonreentrant: if True, use PyTorch's non-reentrant
                             ``torch.utils.checkpoint.checkpoint`` (skipped under no_grad).
    """
    if flag:
        if use_nonreentrant:
            if not th.is_grad_enabled():
                return func(*inputs)
            return _torch_checkpoint(func, *inputs, use_reentrant=False)
        args = tuple(inputs) + tuple(params)
        return CheckpointFunction.apply(func, len(inputs), *args)
    else:
        return func(*inputs)


class CheckpointFunction(th.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, length, *args):
        ctx.run_function = run_function
        ctx.input_tensors = list(args[:length])
        ctx.input_params = list(args[length:])

        # Save autocast state from the original forward
        ctx.device_type = None
        ctx.autocast_enabled = False
        ctx.autocast_dtype = None

        if len(ctx.input_tensors) > 0 and isinstance(ctx.input_tensors[0], th.Tensor):
            ctx.device_type = ctx.input_tensors[0].device.type

            if ctx.device_type == "cuda":
                ctx.autocast_enabled = th.is_autocast_enabled()
                ctx.autocast_dtype = th.get_autocast_gpu_dtype()
            elif ctx.device_type == "cpu":
                # depending on torch version, these may be deprecated but still work
                ctx.autocast_enabled = th.is_autocast_cpu_enabled()
                ctx.autocast_dtype = th.get_autocast_cpu_dtype()

        with th.no_grad():
            output_tensors = ctx.run_function(*ctx.input_tensors)

        return output_tensors

    @staticmethod
    def backward(ctx, *output_grads):
        ctx.input_tensors = [x.detach().requires_grad_(True) for x in ctx.input_tensors]

        with th.enable_grad():
            # Avoid storage aliasing issue on detached tensors
            shallow_copies = [x.view_as(x) for x in ctx.input_tensors]

            # Recompute under the SAME autocast context as forward
            if ctx.device_type in ("cuda", "cpu"):
                with th.autocast(
                    device_type=ctx.device_type,
                    enabled=ctx.autocast_enabled,
                    dtype=ctx.autocast_dtype,
                ):
                    output_tensors = ctx.run_function(*shallow_copies)
            else:
                output_tensors = ctx.run_function(*shallow_copies)

        input_grads = th.autograd.grad(
            output_tensors,
            ctx.input_tensors + ctx.input_params,
            output_grads,
            allow_unused=True,
        )

        del ctx.input_tensors
        del ctx.input_params
        del output_tensors

        return (None, None) + input_grads