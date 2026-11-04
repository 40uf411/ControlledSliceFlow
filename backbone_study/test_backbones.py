"""CPU checks for the backbone study. Run from the repo root:

    python -m pytest backbone_study/test_backbones.py -q
    (or: python backbone_study/test_backbones.py)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_matching.models import UNetModel  # noqa: E402
from flow_matching.models.backbones import (  # noqa: E402
    GRN3d, AttentionBlock, ChannelNorm, build_flow, build_flow_from_args, describe_global_ops,
    load_flow_from_checkpoint, set_grad_checkpoint, write_backbone_json,
)
from backbone_study.arms import ARMS, arm_kwargs  # noqa: E402

SHAPE = (1, 64, 64, 64)


def _n(m):
    return sum(p.numel() for p in m.parameters())


def _randomise(model, scale=0.05, seed=0):
    """Untrained blocks are identities (zero-initialised last layers); give every
    parameter a random value so gradients and outputs are non-trivial."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return model


def test_base_keys_match_original_construction():
    old = UNetModel(SHAPE, num_channels=48, num_res_blocks=2, num_classes=1, class_cond=False, dims=3,
                    attention_resolutions="999999", use_checkpoint=False, use_fp16=False, dropout=0.0,
                    resblock_updown=False, use_scale_shift_norm=False)
    new = build_flow(SHAPE, "unet_base", num_channels=48, num_res_blocks=2)
    a, b = old.state_dict(), new.state_dict()
    assert list(a) == list(b)
    assert all(a[k].shape == b[k].shape for k in a)
    new.load_state_dict(a, strict=True)
    x, t = torch.randn(1, *SHAPE[:1], 16, 16, 16), torch.full((1,), 0.3)
    _randomise(old)
    new.load_state_dict(old.state_dict())
    with torch.no_grad():
        assert torch.allclose(old(t=t, x=x, y=None), new(t=t, x=x, y=None))


def test_unet_local_has_no_whole_volume_layers():
    m = build_flow(SHAPE, "unet_local", norm="layer", bottleneck_attn=False, padding_mode="replicate")
    ops = describe_global_ops(m)
    assert ops["group_norm"] == 0 and ops["attention"] == 0 and ops["grn"] == 0
    assert ops["zero_padded_convs"] == 0
    assert not any(isinstance(x, AttentionBlock) for x in m.modules())
    base = build_flow(SHAPE, "unet_base")
    assert describe_global_ops(base)["group_norm"] > 0 and describe_global_ops(base)["attention"] == 1
    keep = build_flow(SHAPE, "unet_local", bottleneck_attn=True)
    assert _n(keep) == _n(base)            # same layout, norm swapped one-for-one


def test_unet_local_any_width():
    for w in (16, 32, 64):
        m = build_flow((1, 32, 32, 32), "unet_local", num_channels=w)
        assert describe_global_ops(m)["group_norm"] == 0
        with torch.no_grad():
            assert m(t=torch.zeros(1), x=torch.randn(1, 1, 16, 16, 16)).shape == (1, 1, 16, 16, 16)


def test_convnext_channels_last_is_same_maths():
    torch.manual_seed(2)
    m = _randomise(build_flow((1, 32, 32, 32), "convnext_v2", depths=(1, 1, 1, 1), mid_depth=1))
    x, t = torch.randn(2, 1, 16, 16, 16), torch.tensor([0.1, 0.7])
    with torch.no_grad():
        for blk in m.modules():
            if hasattr(blk, "channels_last"):
                blk.dw_impl, blk.channels_last = "conv", True
        a = m(t=t, x=x)
        for blk in m.modules():
            if hasattr(blk, "channels_last"):
                blk.channels_last = False
        b = m(t=t, x=x)
    assert torch.allclose(a, b, atol=1e-5), float((a - b).abs().max())


def test_fft_depthwise_matches_conv3d_and_grads():
    import torch.nn.functional as F
    from flow_matching.models.backbones import fft_depthwise_conv3d
    torch.manual_seed(4)
    for shape, k in (((2, 4, 16, 16, 16), 7), ((1, 3, 12, 20, 9), 5)):
        C = shape[1]
        x1 = torch.randn(*shape, requires_grad=True)
        w1 = torch.randn(C, 1, k, k, k, requires_grad=True)
        b1 = torch.randn(C, requires_grad=True)
        x2, w2, b2 = (v.detach().clone().requires_grad_(True) for v in (x1, w1, b1))
        ref = F.conv3d(x1, w1, b1, padding=k // 2, groups=C)
        out = fft_depthwise_conv3d(x2, w2, b2)
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-4), float((out - ref).abs().max())
        g = torch.randn_like(ref)
        ref.backward(g); out.backward(g)
        for a, b in ((x1, x2), (w1, w2), (b1, b2)):
            assert torch.allclose(a.grad, b.grad, atol=1e-2, rtol=1e-4), float((a.grad - b.grad).abs().max())
    m = _randomise(build_flow((1, 32, 32, 32), "convnext_v2", depths=(1, 1, 1, 1), mid_depth=1,
                              dw_impl="conv"))
    xx, tt = torch.randn(1, 1, 16, 16, 16), torch.tensor([0.3])
    with torch.no_grad():
        a = m(t=tt, x=xx)
        for blk in m.modules():
            if hasattr(blk, "dw_impl"):
                blk.dw_impl = "fft"
        b = m(t=tt, x=xx)
    assert all(b.dw_impl == "fft" for b in m.modules() if hasattr(b, "dw_impl"))
    auto = build_flow((1, 32, 32, 32), "convnext_v2", depths=(1, 1, 1, 1), mid_depth=1)
    assert all(b.dw_impl == "fft" for b in auto.modules() if hasattr(b, "dw_impl"))   # 7^3 -> fft
    k3 = build_flow((1, 32, 32, 32), "convnext_v2", depths=(1, 1, 1, 1), mid_depth=1, kernel_size=3)
    assert all(b.dw_impl == "conv" for b in k3.modules() if hasattr(b, "dw_impl"))
    assert torch.allclose(a, b, atol=1e-3), float((a - b).abs().max())


def test_grn_matches_reference():
    torch.manual_seed(3)
    grn = GRN3d(8)
    with torch.no_grad():
        grn.gamma.normal_(); grn.beta.normal_()
    x = torch.randn(2, 5, 6, 7, 8)
    gx = torch.linalg.vector_norm(x, ord=2, dim=(1, 2, 3), keepdim=True)
    ref = grn.gamma * (x * (gx / (gx.mean(dim=-1, keepdim=True) + 1e-6))) + grn.beta + x
    assert torch.allclose(grn(x), ref, atol=1e-5)


def test_channel_norm_is_layernorm_over_channels():
    x = torch.randn(2, 6, 3, 4, 5)
    cn = ChannelNorm(6, "layer", eps=1e-6)
    ln = nn.LayerNorm(6, eps=1e-6)
    ref = ln(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
    assert torch.allclose(cn(x), ref, atol=1e-5)
    # no spatial statistics: one voxel's output depends on that voxel only
    y = x.clone(); y[..., 0, 0, 0] += 10.0
    d = (cn(y) - cn(x)).abs().sum(1)
    assert d[..., 0, 0, 0].min() > 0 and float(d.flatten(1)[:, 1:].abs().max()) == 0.0


def test_grn_is_size_invariant_for_tiled_input():
    torch.manual_seed(0)
    grn = GRN3d(8)
    with torch.no_grad():
        grn.gamma.normal_(); grn.beta.normal_()
    x = torch.randn(1, 4, 4, 4, 8)
    big = x.repeat(1, 2, 2, 2, 1)
    assert torch.allclose(grn(big), grn(x).repeat(1, 2, 2, 2, 1), atol=1e-5)


def test_forward_backward_every_arm():
    for name in ARMS:
        torch.manual_seed(0)
        m = _randomise(build_flow(SHAPE, **arm_kwargs(name, use_checkpoint=True)))
        m.train()
        for s in (16, 24):                # any side divisible by 8 (training size 64, sampling 128 and 256)
            x = torch.randn(2, 1, s, s, s, requires_grad=True)
            out = m(t=torch.tensor([0.0, 0.5]), x=x, y=None)
            assert out.shape == x.shape, (name, out.shape)
            out.square().mean().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all(), name
            assert all(p.grad is not None for p in m.parameters() if p.requires_grad), name
            m.zero_grad(set_to_none=True)


def test_checkpoint_off_matches_on():
    for name in ARMS:
        torch.manual_seed(1)
        m = _randomise(build_flow(SHAPE, **arm_kwargs(name, use_checkpoint=False)))
        x = torch.randn(1, 1, 16, 16, 16)
        t = torch.full((1,), 0.25)
        ref = m(t=t, x=x.clone().requires_grad_(True), y=None)
        set_grad_checkpoint(m, True)
        xc = x.clone().requires_grad_(True)
        out = m(t=t, x=xc, y=None)
        assert torch.allclose(ref, out, atol=1e-5), name
        out.sum().backward()
        assert torch.isfinite(xc.grad).all()


def test_checkpoint_roundtrip_full_and_bare():
    for name in ARMS:
        args = dict(ARMS[name]["train_args"])
        m = _randomise(build_flow_from_args(args, SHAPE, use_checkpoint=False), seed=3)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            torch.save({"epoch": 1, "global_step": 1, "model_state_dict": m.state_dict(),
                        "ema_state_dict": m.state_dict(), "args": {**args, "sigma_dc": 0.14},
                        "input_shape": SHAPE}, d / "ckpt_epoch_0001.pth")
            m2, info = load_flow_from_checkpoint(d / "ckpt_epoch_0001.pth")
            assert info["backbone"] == args.get("backbone", "unet_base") and info["ckpt_sigma_dc"] == 0.14
            torch.save(m.state_dict(), d / "ckpt_ema.pth")
            write_backbone_json(d / "backbone.json", {**args, "sigma_dc": 0.14}, SHAPE)
            m3, info3 = load_flow_from_checkpoint(d / "ckpt_ema.pth")
            assert info3["backbone"] == info["backbone"] and info3["ckpt_sigma_dc"] == 0.14
            x, t = torch.randn(1, 1, 16, 16, 16), torch.full((1,), 0.6)
            with torch.no_grad():
                assert torch.allclose(m(t=t, x=x), m2(t=t, x=x), atol=1e-6)
                assert torch.allclose(m(t=t, x=x), m3(t=t, x=x), atol=1e-6)


def test_old_checkpoint_without_backbone_is_base():
    base = _randomise(build_flow(SHAPE, "unet_base"), seed=5)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "reflow_final.pth"
        torch.save({"ema_state_dict": base.state_dict(), "args": {"unet_num_channels": 48, "sigma_dc": 0.14},
                    "input_shape": SHAPE}, p)
        _, info = load_flow_from_checkpoint(p)
        assert info["backbone"] == "unet_base"


def test_parameter_budget():
    base = _n(build_flow(SHAPE, **arm_kwargs("A_unet_base")))
    for name in ARMS:
        ratio = _n(build_flow(SHAPE, **arm_kwargs(name))) / base
        assert 0.9 <= ratio <= 1.1, (name, ratio)


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f(); print(f"ok    {k}")
            except Exception as e:  # noqa: BLE001
                fails += 1; print(f"FAIL  {k}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
