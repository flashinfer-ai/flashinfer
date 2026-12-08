# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synchronization of the SM120 FP8 TMA FMHA prefill kernel
(flashinfer/cute_dsl/attention/fmha/sm120/fmha_prefill_fp8_tma.py), checked in
its generated ``sm_120a`` PTX.

Compute warps read TMA-populated K/V shared-memory stages with generic-proxy
``ldmatrix`` and release them via ``mbar_consumed`` so the load warp can refill
the same bytes with async-proxy ``cp.async.bulk.tensor``. Under the PTX memory
model, every compute lane must fence its shared-memory reads across the
generic/async proxy boundary and arrive on ``mbar_consumed`` itself (count 1
per lane, rather than one elected lane arriving with count 32).
"""

import re
import shlex
from pathlib import Path

import pytest

_CTA_PROXY_FENCE = "fence.proxy.async.shared::cta"
_READ_PROXY_FENCE = (
    "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster"
)
_ARRIVE = re.compile(
    r"(?:(@!?%\w+)\s+)?mbarrier\.arrive(?:\.\w+)*\.shared(?:::cta)?\.b64\s+(.*)"
)


def _compile_sm120_fmha_ptx(
    head_dim: int,
    kv_tile: int,
    q_tile: int,
    use_paged_kv: bool,
    is_causal: bool,
    use_skip_softmax: bool,
    dump_dir: Path,
) -> str:
    from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available

    if not is_cute_dsl_experimental_available():
        pytest.skip("nvidia-cutlass-dsl with cutlass.experimental is not available.")
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    from flashinfer.cute_dsl.attention.fmha.sm120.fmha_prefill_fp8_tma import (
        SM120FusedMultiHeadAttentionFP8ForwardTMA,
    )

    fmha = SM120FusedMultiHeadAttentionFP8ForwardTMA(
        in_dtype=cutlass.Float8E4M3FN,
        out_dtype=cutlass.BFloat16,
        is_causal=is_causal,
        head_tile=head_dim,
        kv_tile=kv_tile,
        q_tile=q_tile,
        use_paged_kv=use_paged_kv,
        num_tokens_per_page=16 if use_paged_kv else None,
    )

    sym_total_q = cute.sym_int()
    sym_cu = cute.sym_int()
    fake_q = make_fake_compact_tensor(
        cutlass.Float8E4M3FN,
        (sym_total_q, 8, head_dim),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )
    fake_o = make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_total_q, 8, head_dim),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )
    fake_cu_q = make_fake_compact_tensor(Int32, (sym_cu,), assumed_align=4)
    fake_skip = (
        make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4)
        if use_skip_softmax
        else None
    )
    if use_paged_kv:
        sym_pages = cute.sym_int()
        sym_b = cute.sym_int()
        sym_max_pages = cute.sym_int()
        fake_k = make_fake_compact_tensor(
            cutlass.Float8E4M3FN,
            (sym_pages, 2, 16, head_dim),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        )
        fake_v = make_fake_compact_tensor(
            cutlass.Float8E4M3FN,
            (sym_pages, 2, 16, head_dim),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        )
        fake_seqlens_kv = make_fake_compact_tensor(Int32, (sym_b,), assumed_align=4)
        fake_block_tables = make_fake_compact_tensor(
            Int32, (sym_b, sym_max_pages), stride_order=(1, 0), assumed_align=4
        )
        fake_cu_k = None
    else:
        sym_total_k = cute.sym_int()
        fake_k = make_fake_compact_tensor(
            cutlass.Float8E4M3FN,
            (sym_total_k, 2, head_dim),
            stride_order=(2, 1, 0),
            assumed_align=16,
        )
        fake_v = make_fake_compact_tensor(
            cutlass.Float8E4M3FN,
            (sym_total_k, 2, head_dim),
            stride_order=(2, 1, 0),
            assumed_align=16,
        )
        fake_seqlens_kv = None
        fake_block_tables = None
        fake_cu_k = make_fake_compact_tensor(Int32, (sym_cu,), assumed_align=4)

    dump_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        fmha,
        fake_q,
        fake_k,
        fake_v,
        fake_o,
        None,
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        fake_skip,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        fake_seqlens_kv,
        fake_cu_q,
        fake_block_tables,
        fake_cu_k,
        cutlass.Int32(1),
        True,
        options=f"--gpu-arch sm_120a --keep-ptx --dump-dir {shlex.quote(str(dump_dir))}",
    )
    assert compiled.__ptx__ is not None
    return compiled.__ptx__


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((64, 64, 64, False, False, False), id="d64-two-buffer-ragged"),
        pytest.param(
            (128, 128, 128, False, False, False), id="d128-direct-ring-ragged"
        ),
        pytest.param(
            (256, 128, 128, False, False, False), id="d256-distributed-ring-ragged"
        ),
        pytest.param((128, 128, 128, True, False, False), id="d128-direct-ring-paged"),
        pytest.param(
            (128, 128, 128, False, True, True), id="d128-direct-ring-causal-skip"
        ),
    ],
)
def ptx(request, tmp_path_factory) -> str:
    return _compile_sm120_fmha_ptx(*request.param, tmp_path_factory.mktemp("fmha_ptx"))


def _assert_consumer_stage_releases(
    ptx: str, fences: tuple[str, ...] = (_CTA_PROXY_FENCE, _READ_PROXY_FENCE)
) -> None:
    instructions = [
        code for line in ptx.splitlines() if (code := line.partition("//")[0].strip())
    ]
    releases = [
        (index, arrive)
        for index, instruction in enumerate(instructions)
        if "expect_tx" not in instruction and (arrive := _ARRIVE.fullmatch(instruction))
    ]
    assert len(releases) >= 2, "Expected K and V consumer stage releases"

    for index, arrive in releases:
        assert arrive[1] is None and arrive[2].count(",") == 1, (
            f"Expected unconditional mbarrier.arrive with implicit count 1: {arrive[0]}"
        )
        # The release helper emits the fence and arrive as consecutive
        # instructions so that no shared-memory read can follow the fence.
        preceding = instructions[index - 1]
        assert preceding.endswith(";") and preceding[:-1].rstrip() in fences, (
            f"Expected an unconditional async-proxy fence before {arrive[0]}, "
            f"found {preceding}"
        )

    # The TMA producer also uses elect.sync. Inspect the compute section from
    # its first shared-memory matrix load through its final stage release.
    first_load = next(
        (index for index, line in enumerate(instructions) if "ldmatrix." in line),
        len(instructions),
    )
    assert first_load < releases[0][0], "Expected shared-memory loads before release"
    assert not any(
        "elect.sync" in line for line in instructions[first_load : releases[-1][0]]
    ), "Unexpected lane election in the consumer stage-release code"

    # An election before the first load can still gate a later release. Compare
    # the release sites reached by both forward paths, allowing producer-only
    # elections whose paths rejoin before the consumer releases.
    labels = {line[:-1]: i for i, line in enumerate(instructions) if line.endswith(":")}
    elected = set(re.findall(r"elect\.sync\s+\S+\|(%\w+)", ptx))
    release_bits = {index: 1 << bit for bit, (index, _) in enumerate(releases)}
    reachable = [0] * (len(instructions) + 1)
    for index in range(len(instructions) - 1, -1, -1):
        line = instructions[index]
        branch = re.fullmatch(r"(?:@!?(%\w+)\s+)?bra(?:\.uni)?\s+(\S+);", line)
        paths = reachable[index + 1]
        if branch:
            target = labels[branch[2]]
            # A back edge starts another iteration of the stage-release code.
            taken = reachable[target] if target > index else 0
            if branch[1] in elected:
                assert taken == paths, "Lane election controls a consumer stage release"
            paths = taken | paths if branch[1] else taken
        elif line in ("ret;", "exit;"):
            paths = 0
        reachable[index] = release_bits.get(index, 0) | paths


def test_consumer_stage_releases(ptx):
    _assert_consumer_stage_releases(ptx)


@pytest.mark.parametrize("branch_before_load", [False, True])
def test_consumer_stage_release_checker_rejects_incoming_election(branch_before_load):
    load = "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r1,%r2,%r3,%r4}, [%r5];"
    branch = "@!%p1 bra $L_done;"
    prefix = f"{branch}\n{load}" if branch_before_load else f"{load}\n{branch}"
    broken = f"""
    $L_entry:
        elect.sync %r0|%p1, -1;
        {prefix}
    $L_release:
        fence.proxy.async.shared::cta;
        mbarrier.arrive.shared.b64 %rd1, [%r6];
        fence.proxy.async.shared::cta;
        mbarrier.arrive.shared.b64 %rd2, [%r7];
    $L_done:
    """
    with pytest.raises(AssertionError, match="Lane election"):
        _assert_consumer_stage_releases(broken)


@pytest.mark.parametrize("producer_election", [False, True])
def test_consumer_stage_release_checker_accepts_rejoined_control(producer_election):
    predicate = (
        "elect.sync %r0|%p1, -1;" if producer_election else "setp.ne.b32 %p1, %r0, 0;"
    )
    _assert_consumer_stage_releases(f"""
    $L_entry:
        {predicate}
        @!%p1 bra $L_compute;
        add.s32 %r0, %r0, 1;
    $L_compute:
        ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r1,%r2,%r3,%r4}}, [%r5];
        fence.proxy.async.shared::cta;
        mbarrier.arrive.shared.b64 %rd1, [%r6];
        fence.proxy.async.shared::cta;
        mbarrier.arrive.shared.b64 %rd2, [%r7];
    """)


def test_cuda_lt_13_4_fallback_emits_cta_async_proxy_fence(monkeypatch, tmp_path):
    from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available

    if not is_cute_dsl_experimental_available():
        pytest.skip("nvidia-cutlass-dsl with cutlass.experimental is not available.")
    import cutlass

    monkeypatch.setattr(cutlass, "CUDA_VERSION", type(cutlass.CUDA_VERSION)("13.2"))
    fallback_ptx = _compile_sm120_fmha_ptx(
        128, 128, 128, False, False, False, tmp_path / "fallback_13_2"
    )
    _assert_consumer_stage_releases(fallback_ptx, fences=(_CTA_PROXY_FENCE,))


if __name__ == "__main__":
    pytest.main([__file__])
