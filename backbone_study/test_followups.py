"""CPU unit tests for the follow-up engineering changes:
  1. ChannelNorm 'chunked' parity (forward + backward, layer + rms, chunked vs unchunked)
  2. SDPA attention parity (QKVAttentionLegacy + QKVAttention + full unet_base)
  3. ConditionalInpaintFlow step-0 bit-identity, 1-ch unconditional compat, masks,
     seam-crossing slice extraction, checkpoint export & reload round-trip
  4. train.py ScriptArguments defaults preserved (backwards-compatible flags)

Run with:
    python backbone_study/test_followups.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flow_matching.models.backbones import (  # noqa: E402
    ChannelNorm,
    build_flow,
    load_flow_from_checkpoint,
    set_channel_norm_impl,
    set_sdpa_attention,
)
from flow_matching.models.inpaint_cond import (  # noqa: E402
    ConditionalInpaintFlow,
    extract_seam_and_unknown_slices,
    inpaint_cond_rollout,
    is_inpaint_cond_model,
    make_seam_weight,
    random_octahedral_augment,
    sample_inpaint_masks,
)
from flow_matching.models.unet import QKVAttention, QKVAttentionLegacy  # noqa: E402


def _randomise(model, scale=0.04, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return model


def test_channel_norm_chunked_matches_legacy_fwd_and_bwd():
    torch.manual_seed(0)
    for kind in ("layer", "rms"):
        # Trigger chunking explicitly via small chunk_elems
        x1 = torch.randn(2, 12, 8, 6, 6, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        c_leg = ChannelNorm(12, kind=kind, eps=1e-6, impl="legacy")
        c_chk = ChannelNorm(12, kind=kind, eps=1e-6, impl="chunked", chunk_elems=2 * 12 * 3 * 6 * 6)
        with torch.no_grad():
            c_leg.weight.normal_(1.0, 0.2); c_leg.bias.normal_(0.0, 0.2)
            c_chk.load_state_dict(c_leg.state_dict())
        y_leg = c_leg(x1)
        y_chk = c_chk(x2)
        assert torch.allclose(y_leg, y_chk, atol=1e-5), (kind, float((y_leg - y_chk).abs().max()))
        g = torch.randn_like(y_leg)
        y_leg.backward(g); y_chk.backward(g)
        assert torch.allclose(x1.grad, x2.grad, atol=1e-4), (kind, float((x1.grad - x2.grad).abs().max()))
        assert torch.allclose(c_leg.weight.grad, c_chk.weight.grad, atol=1e-4)
        assert torch.allclose(c_leg.bias.grad, c_chk.bias.grad, atol=1e-4)
        # No-grad chunked path (writes into preallocated empty_like)
        with torch.no_grad():
            y_ng = c_chk(x2.detach())
            assert torch.allclose(y_leg.detach(), y_ng, atol=1e-5)
            # bf16 input stays bf16 output
            xb = x1.detach().to(torch.bfloat16)
            yb = c_chk(xb)
            assert yb.dtype == torch.bfloat16


def test_unet_local_channel_norm_switch_and_parity():
    torch.manual_seed(1)
    m = _randomise(build_flow((1, 64, 64, 64), "unet_local", num_channels=16, num_res_blocks=1))
    assert all(mod.impl == "legacy" for mod in m.modules() if isinstance(mod, ChannelNorm))
    x = torch.randn(1, 1, 16, 16, 16)
    t = torch.tensor([0.3])
    with torch.no_grad():
        y_leg = m(t=t, x=x)
        n = set_channel_norm_impl(m, "chunked", chunk_elems=8 * 16 * 16)
        assert n > 0
        y_chk = m(t=t, x=x)
    assert torch.allclose(y_leg, y_chk, atol=1e-5), float((y_leg - y_chk).abs().max())


def test_sdpa_matches_legacy_attention_and_unet_base():
    torch.manual_seed(2)
    for cls in (QKVAttentionLegacy, QKVAttention):
        mod = cls(n_heads=4, use_sdpa=False)
        qkv = torch.randn(2, 4 * 3 * 16, 64)
        with torch.no_grad():
            ref = mod(qkv)
            mod.use_sdpa = True
            got = mod(qkv)
        assert torch.allclose(ref, got, atol=1e-5), (cls.__name__, float((ref - got).abs().max()))

    m = _randomise(build_flow((1, 64, 64, 64), "unet_base", num_channels=48, num_res_blocks=1))
    x = torch.randn(1, 1, 16, 16, 16)
    t = torch.tensor([0.5])
    with torch.no_grad():
        ref = m(t=t, x=x)
        n = set_sdpa_attention(m, True)
        assert n == 1
        got = m(t=t, x=x)
    assert torch.allclose(ref, got, atol=1e-5), float((ref - got).abs().max())


def test_inpaint_cond_step0_identity_and_roundtrip():
    torch.manual_seed(3)
    for bb, kw in (("unet_base", {"num_channels": 48, "num_res_blocks": 1}),
                   ("unet_local", {"num_channels": 16, "num_res_blocks": 1})):
        base = _randomise(build_flow((1, 64, 64, 64), bb, **kw), seed=7)
        x = torch.randn(2, 1, 16, 16, 16)
        t = torch.tensor([0.2, 0.8])
        m = torch.zeros_like(x); m[:, :, :8] = 1.0
        xk = torch.where(torch.randn_like(x) < 0, -1.0, 1.0) * m

        with torch.no_grad():
            ref = base(t=t, x=x)
            cond = ConditionalInpaintFlow(base, extra_channels=2)
            assert is_inpaint_cond_model(cond)
            # Exact bit-identity at step 0 for both 3-ch conditional and 1-ch unconditional
            assert torch.equal(ref, cond(t=t, x=x, cond_known=xk, cond_mask=m))
            assert torch.equal(ref, cond(t=t, x=x))

        # Round-trip save & load via backbone.json + load_flow_from_checkpoint
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            torch.save(cond.base.state_dict(), td / "ckpt.pth")
            cfg = {"backbone": bb, **kw, "input_shape": [1, 64, 64, 64], "sigma_dc": 0.14,
                   "inpaint_cond": True, "inpaint_extra_channels": 2}
            (td / "backbone.json").write_text(json.dumps(cfg), encoding="utf-8")
            reloaded, info = load_flow_from_checkpoint(td / "ckpt.pth")
            assert info["inpaint_cond"] is True
            with torch.no_grad():
                assert torch.equal(ref, reloaded(t=t, x=x))
                out = inpaint_cond_rollout(reloaded, xk, m, torch.randn_like(x), steps=2)
                assert torch.allclose(out[:, :, :8], xk[:, :, :8])


def test_masks_seam_weights_and_slice_extraction():
    gen = torch.Generator().manual_seed(0)
    masks, specs = sample_inpaint_masks(20, (16, 16, 16), torch.device("cpu"),
                                        slab_range=(6, 10), l_range=(4, 8), generator=gen)
    kinds = {s["kind"] for s in specs}
    assert "empty" in kinds and "slab" in kinds and "lshape" in kinds
    w = make_seam_weight(masks, boundary_radius=2, seam_weight=2.0)
    for b, sp in enumerate(specs):
        if sp["kind"] == "empty":
            assert float(w[b].min()) == 1.0 and float(w[b].max()) == 1.0
        else:
            # Known voxels have zero FM weight; near-seam unknown voxels have weight 2.0
            assert float((w[b] * masks[b]).max()) == 0.0
            assert float(w[b].max()) == 2.0

    vols = torch.randn(4, 1, 16, 16, 16)
    aug = random_octahedral_augment(vols, generator=gen)
    assert aug.shape == vols.shape
    sl, pids = extract_seam_and_unknown_slices(vols, masks[:4], specs[:4], slices_per_plane=2)
    assert sl.shape == (4 * 3 * 2, 1, 16, 16)
    assert set(pids.tolist()) == {0, 1, 2}


def test_train_defaults_backwards_compatible():
    # Parse ScriptArguments defaults via AST (no comet_ml dependency needed)
    import ast
    tree = ast.parse((ROOT / "train.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScriptArguments")
    defaults = {}
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defaults[node.target.id] = ast.literal_eval(node.value)
    assert defaults["export_every"] == 0
    assert defaults["keep_only_latest_ckpt"] is False
    assert defaults["stop_after_epoch"] == 0
    assert defaults["bb_norm_impl"] == "legacy"


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f(); print(f"ok    {k}")
            except Exception as e:  # noqa: BLE001
                fails += 1; print(f"FAIL  {k}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
