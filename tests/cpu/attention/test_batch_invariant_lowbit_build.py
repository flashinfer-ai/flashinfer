# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Builds of the low-bit-KV row-body kernels of the batch-invariant attention, without a device: the kernel is traced and
compiled with an explicit shared-memory capacity, so an operand the body takes but the low-bit setup does not provide fails
here, where no GPU is needed."""

import pytest

pytest.importorskip("cutlass")

from flashinfer.attention.batch_invariant.blocks import compile as row_compile

SMEM_CAP = (
    227 << 10
)  # the kernels' shared-memory budget, stated so that no device is asked for it


@pytest.mark.parametrize(
    "kv_fmt,page,options",
    [
        ("e4m3", 16, {}),
        ("nvfp4", 1, {}),
        ("e4m3th", 16, {}),
        (
            "nvfp4",
            16,
            dict(v_sf_swizzled=True, mask_mode="non_causal", sinks=True, fixed=True),
        ),
    ],
    ids=["e4m3", "nvfp4-page1", "e4m3th", "nvfp4-swizzled-noncausal-sink-cg"],
)
def test_lowbit_row_body_builds_without_a_device(kv_fmt, page, options, monkeypatch):
    monkeypatch.setattr(
        row_compile.jit,
        "build_and_load",
        lambda module, name, compile_fn: compile_fn(),
    )
    from cutlass.cutlass_dsl.cutlass import CuTeDSL

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100a")
    envar = CuTeDSL._get_dsl().envar
    arch_field = "_arch" if "_arch" in vars(envar) else "arch"
    monkeypatch.setattr(envar, arch_field, "sm_100a")
    real_compile = row_compile.cute.compile

    def compile_for_sm100a(fn, *args, **kwargs):
        options_str = kwargs.get("options") or ""
        kwargs["options"] = f"{options_str} --gpu-arch sm_100a".strip()
        return real_compile(fn, *args, **kwargs)

    monkeypatch.setattr(row_compile.cute, "compile", compile_for_sm100a)
    kernel = row_compile.get_compiled_attention.__wrapped__(
        128, 4, page, 4, 1, False, False, False, SMEM_CAP, kv_fmt=kv_fmt, **options
    )
    assert kernel is not None
