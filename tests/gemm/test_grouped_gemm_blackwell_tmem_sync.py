# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX verification for tcgen05.wait::ld in Blackwell CuTe-DSL grouped GEMM kernels."""

import re
from pathlib import Path

import pytest
import torch

from flashinfer.cute_dsl.availability import is_cute_dsl_available
from flashinfer.tllm_enums import ActivationType
from flashinfer.utils import get_compute_capability

_REG_RE = re.compile(r"%[a-zA-Z_][a-zA-Z0-9_]*")
_TCGEN05_LD_RE = re.compile(r"\btcgen05\.ld\.[^;{]*\{([^}]+)\}")
_TCGEN05_WAIT_LD_RE = re.compile(r"^tcgen05\.wait::ld\b")
_MOV_ALIAS_RE = re.compile(
    r"^mov\.b(?:64|128)\s+(%[a-zA-Z_][a-zA-Z0-9_]*)\s*,\s*(\{[^}]+\})\s*;$"
)
_BARRIER_OR_CONTROL_RE = re.compile(
    r"\b(?:mbarrier\.arrive|bar(?:rier)?\.(?:cta\.)?sync|"
    r"tcgen05\.(?:commit|dealloc)|bra|ret)\b"
)


def _skip_unless_sm100(*, allow_sm107: bool = False):
    if not is_cute_dsl_available():
        pytest.skip("Please `pip install nvidia-cutlass-dsl`")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    allowed = ((10, 0), (10, 3), (10, 7)) if allow_sm107 else ((10, 0), (10, 3))
    if get_compute_capability(torch.device("cuda")) not in allowed:
        pytest.skip(
            "Grouped GEMM TMEM sync tests require SM100/SM103"
            + ("/SM107" if allow_sm107 else "")
        )


def _extract_ptx(compiled, dump_dir: Path) -> str:
    ptx = getattr(compiled, "__ptx__", None)
    if ptx:
        return ptx
    ptx_files = sorted(dump_dir.glob("*.ptx"))
    assert ptx_files, f"Expected compiled PTX in {dump_dir}"
    return "\n".join(path.read_text() for path in ptx_files)


def _iter_ptx_statements(ptx: str):
    buf = []
    for raw_line in ptx.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line or line in ("{", "}") or line.startswith("."):
            continue
        if not buf and line.endswith(":"):
            yield line
            continue
        if ";" not in line:
            buf.append(line)
            continue
        parts = line.split(";")
        for part in parts[:-1]:
            piece = part.strip()
            if buf:
                buf.append(piece)
                stmt = " ".join(buf).strip()
                buf.clear()
            else:
                stmt = piece
            if stmt:
                yield f"{stmt};"
        tail = parts[-1].strip()
        if tail:
            if tail.endswith(":"):
                yield tail
            else:
                buf.append(tail)
    if buf:
        yield " ".join(buf)


def _assert_every_tmem_load_waited(ptx: str, *, min_waits: int = 1) -> None:
    pending_regs: set[str] = set()
    ld_count = 0
    wait_count = 0
    drained_groups = 0

    for stmt in _iter_ptx_statements(ptx):
        if _TCGEN05_WAIT_LD_RE.match(stmt) is not None:
            if pending_regs:
                drained_groups += 1
                pending_regs.clear()
            wait_count += 1
            continue

        if "tcgen05.ld" in stmt:
            ld_match = _TCGEN05_LD_RE.search(stmt)
            assert ld_match is not None, (
                f"Unrecognized tcgen05.ld syntax (cannot verify destinations): {stmt}"
            )
            if pending_regs:
                src_used = set(_REG_RE.findall(stmt[ld_match.end() :])) & pending_regs
                assert not src_used, (
                    f"Pending tcgen05.ld register(s) {sorted(src_used)[:4]} used as "
                    f"source before tcgen05.wait::ld: {stmt}"
                )
            dest_regs = set(_REG_RE.findall(ld_match.group(1)))
            assert dest_regs, f"Failed to parse destination registers from: {stmt}"
            waw = dest_regs & pending_regs
            assert not waw, (
                f"Overlapping tcgen05.ld destination register(s) {sorted(waw)[:4]} "
                f"written before tcgen05.wait::ld: {stmt}"
            )
            pending_regs.update(dest_regs)
            ld_count += 1
            continue

        if pending_regs:
            if stmt.endswith(":"):
                raise AssertionError(
                    f"Control-flow label {stmt!r} reached with pending tcgen05.ld "
                    f"registers {sorted(pending_regs)[:4]} before tcgen05.wait::ld"
                )
            if _BARRIER_OR_CONTROL_RE.search(stmt):
                raise AssertionError(
                    f"Barrier or control instruction reached before tcgen05.wait::ld "
                    f"for {sorted(pending_regs)[:4]}: {stmt}"
                )
            mov_match = _MOV_ALIAS_RE.match(stmt)
            if mov_match is not None:
                # Propagate taint through NVPTX vector-pack moves before tcgen05.wait::ld.
                dest_regs = set(_REG_RE.findall(mov_match.group(1)))
                waw = dest_regs & pending_regs
                assert not waw, (
                    f"Pending tcgen05.ld register(s) {sorted(waw)[:4]} overwritten "
                    f"before tcgen05.wait::ld: {stmt}"
                )
                src_regs = set(_REG_RE.findall(mov_match.group(2)))
                if src_regs & pending_regs:
                    pending_regs.update(dest_regs)
                continue
            used = set(_REG_RE.findall(stmt)) & pending_regs
            assert not used, (
                f"Register(s) {sorted(used)[:4]} from tcgen05.ld consumed before "
                f"tcgen05.wait::ld: {stmt}"
            )

    assert ld_count > 0, "Expected at least one tcgen05.ld instruction in PTX"
    assert wait_count >= min_waits, (
        f"Expected at least {min_waits} tcgen05.wait::ld instructions, got {wait_count}"
    )
    assert drained_groups >= min_waits, (
        f"Expected at least {min_waits} drained tcgen05.ld groups, got {drained_groups}"
    )
    assert not pending_regs, (
        f"Unwaited tcgen05.ld registers at end of PTX: {sorted(pending_regs)[:4]}"
    )


def test_ptx_tmem_wait_checker_catches_missing_wait():
    valid_ptx = """
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r1, %r2}, [%r10];
        mov.b64 %rd1, {%r1, %r2};
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r3, %r4}, [%r11];
        mov.b64 %rd2, {%r3, %r4};
        tcgen05.wait::ld.sync.aligned;
        mul.f32x2 %rd3, %rd1, %rd2;
        mbarrier.arrive.shared.b64 %rd4, [%r12];
    """
    _assert_every_tmem_load_waited(valid_ptx, min_waits=1)

    unwaited_use = """
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r1, %r2}, [%r10];
        mul.f32 %f1, %r1, %f2;
        tcgen05.wait::ld.sync.aligned;
    """
    with pytest.raises(AssertionError, match="consumed before tcgen05.wait::ld"):
        _assert_every_tmem_load_waited(unwaited_use)

    unwaited_packed_use = """
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r1, %r2}, [%r10];
        mov.b64 %rd1, {%r1, %r2};
        mul.f32x2 %rd2, %rd1, %rd3;
        tcgen05.wait::ld.sync.aligned;
    """
    with pytest.raises(AssertionError, match="consumed before tcgen05.wait::ld"):
        _assert_every_tmem_load_waited(unwaited_packed_use)

    unwaited_barrier = """
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r1, %r2}, [%r10];
        mbarrier.arrive.shared.b64 %rd1, [%r12];
    """
    with pytest.raises(AssertionError, match="Barrier or control instruction"):
        _assert_every_tmem_load_waited(unwaited_barrier)

    scalar_mov_before_wait = """
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r1, %r2}, [%r10];
        mov.b32 %r50, %r1;
        tcgen05.wait::ld.sync.aligned;
    """
    with pytest.raises(AssertionError, match="consumed before tcgen05.wait::ld"):
        _assert_every_tmem_load_waited(scalar_mov_before_wait)

    waw_unpack_overwrite = """
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r1, %r2}, [%r10];
        mov.b64 {%r1, %r2}, %rd99;
        tcgen05.wait::ld.sync.aligned;
    """
    with pytest.raises(AssertionError, match="consumed before tcgen05.wait::ld"):
        _assert_every_tmem_load_waited(waw_unpack_overwrite)

    waw_overlapping_ld = """
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r1, %r2}, [%r10];
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r2, %r3}, [%r11];
        tcgen05.wait::ld.sync.aligned;
    """
    with pytest.raises(AssertionError, match="Overlapping tcgen05.ld destination"):
        _assert_every_tmem_load_waited(waw_overlapping_ld)

    predicated_wait = """
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r1, %r2}, [%r10];
        @%p1 tcgen05.wait::ld.sync.aligned;
        mul.f32 %f1, %r1, %f2;
    """
    with pytest.raises(AssertionError, match="consumed before tcgen05.wait::ld"):
        _assert_every_tmem_load_waited(predicated_wait)

    same_line_consumer_and_wait = """
        tcgen05.ld.sync.aligned.32x32b.x16.b32 {%r1, %r2}, [%r10];
        mul.f32 %f1, %r1, %f2; tcgen05.wait::ld.sync.aligned;
    """
    with pytest.raises(AssertionError, match="consumed before tcgen05.wait::ld"):
        _assert_every_tmem_load_waited(same_line_consumer_and_wait)

    unbraced_ld = """
        tcgen05.ld.sync.aligned.32x32b.x1.b32 %r1, [%r10];
        tcgen05.wait::ld.sync.aligned;
    """
    with pytest.raises(AssertionError, match="Unrecognized tcgen05.ld syntax"):
        _assert_every_tmem_load_waited(unbraced_ld)


@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated_swiglu"])
def test_grouped_gemm_masked_blackwell_tmem_load_wait(gated, tmp_path):
    _skip_unless_sm100()
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    from flashinfer.gemm.kernels.grouped_gemm_masked_blackwell import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    m, n, k, l = 128, 256, 256, 2
    sf_vec_size = 32
    c_n = n // 2 if gated else n
    sfa_size = l * ((m + 127) // 128) * 128 * ((k // sf_vec_size + 3) // 4) * 4
    sfb_size = l * ((n + 127) // 128) * 128 * ((k // sf_vec_size + 3) // 4) * 4

    gemm = Sm100BlockScaledPersistentDenseGemmKernel(
        sf_vec_size=sf_vec_size,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        sm_version="sm_100",
        activation_type=ActivationType.Swiglu if gated else None,
    )
    a = make_fake_tensor(
        cutlass.Float8E4M3FN, (m, k, l), (k, 1, m * k), assumed_align=16
    )
    b = make_fake_tensor(
        cutlass.Float8E4M3FN, (n, k, l), (k, 1, n * k), assumed_align=16
    )
    sfa = make_fake_tensor(cutlass.Float8E8M0FNU, (sfa_size,), (1,), assumed_align=16)
    sfb = make_fake_tensor(cutlass.Float8E8M0FNU, (sfb_size,), (1,), assumed_align=16)
    c = make_fake_tensor(
        cutlass.BFloat16, (m, c_n, l), (c_n, 1, m * c_n), assumed_align=16
    )
    masked_m = make_fake_tensor(cutlass.Int32, (l,), (1,), assumed_align=16)
    alpha = make_fake_tensor(cutlass.Float32, (l,), (1,), assumed_align=16)

    compiled = cute.compile(
        gemm,
        a,
        b,
        sfa,
        sfb,
        c,
        masked_m,
        None,
        alpha,
        None,
        None,
        None,
        None,
        None,
        None,
        148,
        make_fake_stream(),
        options=f"--gpu-arch sm_100a --keep-ptx --dump-dir {tmp_path}",
    )
    ptx = _extract_ptx(compiled, tmp_path)
    _assert_every_tmem_load_waited(ptx, min_waits=1)


@pytest.mark.parametrize(
    "k,expected_fused_epi,expected_scale_kg,min_waits",
    [
        (128, True, 1, 1),
        (384, False, 1, 2),
        (512, False, 4, 2),
    ],
    ids=["k128_fused_epi", "k384_scale_kg1_epi_warps", "k512_scale_kg4_epi_warps"],
)
def test_grouped_gemm_contiguous_blackwell_tmem_load_wait(
    k, expected_fused_epi, expected_scale_kg, min_waits, tmp_path
):
    _skip_unless_sm100()
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    from flashinfer.gemm.kernels.grouped_gemm_contiguous_blackwell import (
        _build,
        _opt_level,
        _pick_config,
        _t,
        _t_fp8,
    )

    m, n, num_groups = 256, 256, 2
    cfg = _pick_config(m, n, k, num_groups)
    gemm = _build(m, n, k, num_groups, cfg)
    assert gemm.fused_epi is expected_fused_epi
    assert gemm.scale_kg == expected_scale_kg
    assert gemm.no_epi_warps is expected_fused_epi

    device = torch.device("cuda")
    a = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    b = torch.empty((num_groups, n, k), dtype=torch.float8_e4m3fn, device=device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    a_scale = torch.empty((m, k // 128), dtype=torch.float32, device=device)
    b_scale = torch.empty(
        (num_groups, n // 128, k // 128), dtype=torch.float32, device=device
    )
    m_indices = torch.zeros((m,), dtype=torch.int32, device=device)

    compiled = cute.compile(
        gemm,
        _t_fp8(a.unsqueeze(-1)),
        _t_fp8(b.permute(1, 2, 0)),
        _t(out.unsqueeze(-1)),
        _t(a_scale.unsqueeze(-1)),
        _t(b_scale.permute(1, 2, 0)),
        from_dlpack(m_indices).mark_layout_dynamic(),
        148,
        make_fake_stream(),
        options=f"--opt-level {_opt_level()} --gpu-arch sm_100a --keep-ptx --dump-dir {tmp_path}",
    )
    ptx = _extract_ptx(compiled, tmp_path)
    _assert_every_tmem_load_waited(ptx, min_waits=min_waits)


def test_grouped_gemm_masked_rubin_tmem_load_wait(tmp_path):
    _skip_unless_sm100(allow_sm107=True)
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    from flashinfer.gemm.kernels.grouped_gemm_masked_rubin import (
        Sm107BlockScaledPersistentDenseGemmKernel,
    )

    m, n, k, l = 256, 256, 256, 2
    sf_vec_size = 32
    sfa_size = l * ((m + 127) // 128) * 128 * ((k // sf_vec_size + 3) // 4) * 4
    sfb_size = l * ((n + 127) // 128) * 128 * ((k // sf_vec_size + 3) // 4) * 4

    gemm = Sm107BlockScaledPersistentDenseGemmKernel(
        sf_vec_size=sf_vec_size,
        mma_inst_shape=(256, 128, 64),
        mma_tiler=(256, 128, 128),
        cluster_shape_mn=(2, 1),
    )
    a = make_fake_tensor(
        cutlass.Float8E4M3FN, (m, k, l), (k, 1, m * k), assumed_align=16
    )
    b = make_fake_tensor(
        cutlass.Float8E4M3FN, (n, k, l), (k, 1, n * k), assumed_align=16
    )
    sfa = make_fake_tensor(cutlass.Float8E8M0FNU, (sfa_size,), (1,), assumed_align=16)
    sfb = make_fake_tensor(cutlass.Float8E8M0FNU, (sfb_size,), (1,), assumed_align=16)
    c = make_fake_tensor(cutlass.BFloat16, (m, n, l), (n, 1, m * n), assumed_align=16)
    masked_m = make_fake_tensor(cutlass.Int32, (l,), (1,), assumed_align=16)
    alpha = make_fake_tensor(cutlass.Float32, (l,), (1,), assumed_align=16)

    compiled = cute.compile(
        gemm,
        a,
        b,
        sfa,
        sfb,
        c,
        masked_m,
        None,
        alpha,
        148,
        make_fake_stream(),
        options=f"--gpu-arch sm_107a --keep-ptx --dump-dir {tmp_path}",
    )
    ptx = _extract_ptx(compiled, tmp_path)
    _assert_every_tmem_load_waited(ptx, min_waits=1)


if __name__ == "__main__":
    pytest.main([__file__])
