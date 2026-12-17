"""CuTe-DSL MLA decode and MX quantize kernels persist through the CuTe-DSL disk cache."""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

pytest.importorskip("cutlass")

from flashinfer.cute_dsl.attention.fusion.variant import (  # noqa: E402
    AttentionWithSink,
    SoftCappingAttention,
    StandardAttention,
)
from flashinfer.cute_dsl.attention.wrappers import batch_mla  # noqa: E402


def test_builtin_variant_tag_keys_compile_state():
    std = batch_mla._builtin_variant_tag(StandardAttention())
    assert std == batch_mla._builtin_variant_tag(StandardAttention())
    sinks = torch.zeros(128)
    # Sink values are read at launch: equal shapes share one artifact.
    assert batch_mla._builtin_variant_tag(
        AttentionWithSink(sinks)
    ) == batch_mla._builtin_variant_tag(AttentionWithSink(sinks + 1))
    assert batch_mla._builtin_variant_tag(AttentionWithSink(sinks)) != std
    assert batch_mla._builtin_variant_tag(
        SoftCappingAttention(30.0)
    ) != batch_mla._builtin_variant_tag(SoftCappingAttention(50.0))


def test_user_variant_is_not_persisted():
    class UserVariant(StandardAttention):
        pass

    assert batch_mla._builtin_variant_tag(UserVariant()) is None


_SCRIPT = textwrap.dedent(
    """
    import sys
    import torch
    import cutlass.cute as cute
    from flashinfer.jit import env as jit_env

    # flashinfer-jit-cache ships some of these kernels; test the disk cache.
    jit_env.FLASHINFER_AOT_PROVIDERS = ()

    if sys.argv[1] == "forbid_compile":
        def _boom(*args, **kwargs):
            raise AssertionError("compiled instead of reloading from disk")
        cute.compile = _boom

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    B, H, L, R, page, seq = 2, 128, 512, 64, 64, 256
    q = torch.randn(B, 1, H, L + R, generator=g, device=dev, dtype=torch.bfloat16)
    kv = torch.randn(B * seq // page, page, L + R, generator=g, device=dev,
                     dtype=torch.bfloat16)
    bt = torch.arange(B * seq // page, dtype=torch.int32, device=dev).view(B, -1)
    sl = torch.full((B,), seq, dtype=torch.int32, device=dev)
    ws = torch.zeros(64 * 1024 * 1024, dtype=torch.int8, device=dev)

    from flashinfer.cute_dsl.attention import cute_dsl_mla_decode
    from flashinfer.quantization.kernels.mxfp4_quantize import mxfp4_quantize_cute_dsl
    from flashinfer.quantization.kernels.mxfp8_quantize import mxfp8_quantize_cute_dsl

    outs = []
    for impl, kw in (
        ("monolithic", {}),
        ("modular", {}),
        ("modular", {"sinks": torch.zeros(H, device=dev)}),
    ):
        out = cute_dsl_mla_decode(
            query=q, kv_cache=kv, workspace_buffer=ws, kv_lora_rank=L,
            qk_rope_head_dim=R, block_tables=bt, seq_lens=sl, max_seq_len=seq,
            softmax_scale=0.04, output_scale=1.0, cute_dsl_impl=impl, **kw,
        )
        outs.append(out[0] if isinstance(out, tuple) else out)
    x = torch.randn(40, 2048, generator=g, device=dev, dtype=torch.bfloat16)
    for swizzled in (True, False):
        outs.extend(mxfp8_quantize_cute_dsl(x, is_sf_swizzled_layout=swizzled))
    outs.extend(mxfp4_quantize_cute_dsl(x))
    outs = [o.cpu() for o in outs]
    if sys.argv[1] == "compile":
        torch.save(outs, sys.argv[2])
    else:
        for got, ref in zip(outs, torch.load(sys.argv[2]), strict=True):
            assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
    """
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires an SM100-family GPU",
)
def test_second_process_reloads_without_compiling(tmp_path):
    """A second process loads every exported kernel without compiling."""
    env = {**os.environ, "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "ws")}
    env.pop("FLASHINFER_CUTE_DSL_DISABLE_CACHE", None)
    script = tmp_path / "mla_quant.py"
    script.write_text(_SCRIPT)
    ref = tmp_path / "ref.pt"
    subprocess.run([sys.executable, script, "compile", ref], env=env, check=True)
    for module in (
        "cute_dsl_mla_decode_monolithic",
        "cute_dsl_mla_decode_modular",
        "mxfp8_quantize",
        "mxfp4_quantize",
    ):
        assert list((tmp_path / "ws").rglob(f"{module}_*/*.o")), module
    subprocess.run([sys.executable, script, "forbid_compile", ref], env=env, check=True)
