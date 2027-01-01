# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Regression tests for MXFP8 shared BF16 Triton staging."""

from types import SimpleNamespace

import pytest
import torch

from flashinfer.moe_ep.backends.mega.kernel import shared_expert as common_shared_expert


def _require_cuda_triton():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("triton")
    from flashinfer.quantization.mxfp8_shared_staging import stage_shared_bf16

    return torch.device("cuda"), stage_shared_bf16


def _quantize_mxfp8_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch MXFP8 E4M3 reference matching the standalone staging policy."""
    fp32 = x.to(torch.float32)
    blocked = fp32.reshape(*fp32.shape[:-1], -1, 32)
    absmax = blocked.abs().amax(dim=-1)
    finite = torch.nan_to_num(absmax * (1.0 / 448.0), nan=0.0, posinf=0.0, neginf=0.0)
    bits = finite.clamp_min(2.0**-126).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exponent = exponent.clamp(-126, 127)
    scale = ((exponent + 127) << 23).view(torch.float32)
    data = (blocked / scale.unsqueeze(-1)).reshape(fp32.shape).to(torch.float8_e4m3fn)
    sf = (exponent + 127).to(torch.uint8)
    return data.view(torch.uint8), sf


def _to_blocked_ref(scale_2d: torch.Tensor) -> torch.Tensor:
    rows, cols = scale_2d.shape
    rb = (rows + 127) // 128
    cb = (cols + 3) // 4
    padded_rows, padded_cols = rb * 128, cb * 4
    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros(
            (padded_rows, padded_cols), dtype=scale_2d.dtype, device=scale_2d.device
        )
        padded[:rows, :cols] = scale_2d
    else:
        padded = scale_2d
    blocks = padded.view(rb, 128, cb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1)


def _make_workspace(
    staged_rows: int, hidden: int, device: torch.device, *, fill_sentinel: bool = True
) -> SimpleNamespace:
    padded_rows = (staged_rows + 127) // 128 * 128
    sf_cols = hidden // 32
    padded_sf_cols = (sf_cols + 3) // 4 * 4
    ws = SimpleNamespace(
        config=SimpleNamespace(shared_expert=SimpleNamespace(kind="mxfp8_e4m3")),
        shared_x=torch.empty(
            (staged_rows, hidden), device=device, dtype=torch.float8_e4m3fn
        ),
        shared_x_sf_linear=torch.empty(
            (staged_rows, sf_cols), device=device, dtype=torch.float8_e8m0fnu
        ),
        shared_x_sf=torch.empty(
            padded_rows * padded_sf_cols, device=device, dtype=torch.float8_e8m0fnu
        ),
    )
    if fill_sentinel:
        for name in ("shared_x", "shared_x_sf_linear", "shared_x_sf"):
            getattr(ws, name).view(torch.uint8).fill_(197)
    return ws


def _verify_tile(
    x: torch.Tensor,
    ws: SimpleNamespace,
    tile_idx: int,
    live_rows: int,
    staged_rows: int,
) -> None:
    """Verify exact data, linear_sf, and blocked_sf bytes for one 128-row tile."""
    row_start = tile_idx * 128
    row_end = row_start + 128
    hidden = ws.shared_x.shape[1]
    sf_cols = hidden // 32
    cb = sf_cols // 4

    staged_in_tile = max(0, min(staged_rows, row_end) - row_start)
    live_in_tile = max(0, min(live_rows, row_end) - row_start)

    exp_data = torch.zeros((staged_in_tile, hidden), device=x.device, dtype=torch.uint8)
    exp_sf_tile = torch.zeros((128, sf_cols), device=x.device, dtype=torch.uint8)
    if live_in_tile > 0:
        q_data, q_sf = _quantize_mxfp8_ref(x[row_start : row_start + live_in_tile])
        exp_data[:live_in_tile] = q_data
        exp_sf_tile[:live_in_tile] = q_sf

    if staged_in_tile > 0:
        act_data = ws.shared_x.view(torch.uint8)[row_start : row_start + staged_in_tile]
        act_sf = ws.shared_x_sf_linear.view(torch.uint8)[
            row_start : row_start + staged_in_tile
        ]
        assert torch.equal(act_data, exp_data), f"shared_x mismatch at tile {tile_idx}"
        assert torch.equal(act_sf, exp_sf_tile[:staged_in_tile]), (
            f"shared_x_sf_linear mismatch at tile {tile_idx}"
        )

    tile_bytes = cb * 512
    act_blocked = ws.shared_x_sf.view(torch.uint8)[
        tile_idx * tile_bytes : (tile_idx + 1) * tile_bytes
    ]
    exp_blocked = _to_blocked_ref(exp_sf_tile)
    assert torch.equal(act_blocked, exp_blocked), (
        f"shared_x_sf mismatch at tile {tile_idx}"
    )


@pytest.mark.parametrize(
    "live_rows,staged_rows,hidden",
    [
        (0, 128, 128),
        (17, 129, 128),
        (64, 128, 2048),
        (130, 200, 1536),
    ],
)
def test_stage_shared_bf16_small_and_padding(live_rows, staged_rows, hidden):
    device, stage_shared_bf16 = _require_cuda_triton()
    x = torch.randn((live_rows, hidden), device=device, dtype=torch.bfloat16)
    ws = _make_workspace(staged_rows, hidden, device)

    stage_shared_bf16(x, ws, staged_rows)
    torch.cuda.synchronize()

    num_tiles = (staged_rows + 127) // 128
    for tile_idx in range(num_tiles):
        _verify_tile(x, ws, tile_idx, live_rows, staged_rows)


def test_stage_shared_bf16_rows_exceed_grid_y_limit():
    """Regression test: staged_rows > 65408 previously overflowed CUDA gridDim.y (65535)."""
    device, stage_shared_bf16 = _require_cuda_triton()
    rows, hidden = 65536, 4096
    required_bytes = rows * hidden * 3 + 256 * 1024**2
    if torch.cuda.mem_get_info()[0] < required_bytes:
        pytest.skip("Not enough free GPU memory for (65536, 4096) staging test")

    x = ws = None
    try:
        x = torch.zeros((rows, hidden), device=device, dtype=torch.bfloat16)
        # Populate boundary tiles (first tile, across 65408, and final tile).
        for tile_idx in (0, 510, 511):
            r0 = tile_idx * 128
            x[r0 : r0 + 128] = torch.randn(
                (128, hidden), device=device, dtype=torch.bfloat16
            )
        ws = _make_workspace(rows, hidden, device, fill_sentinel=False)

        stage_shared_bf16(x, ws, rows)
        torch.cuda.synchronize()

        for tile_idx in (0, 510, 511):
            _verify_tile(x, ws, tile_idx, rows, rows)
    finally:
        del x, ws
        torch.cuda.empty_cache()


def test_stage_shared_inputs_dispatch_large_rows(monkeypatch):
    """stage_shared_inputs uses the fused path above 65408 rows and falls back past int32 rows."""
    device, stage_shared_bf16 = _require_cuda_triton()
    rows, hidden = 65536, 128
    ws = _make_workspace(rows, hidden, device, fill_sentinel=False)
    x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16)
    tensors = SimpleNamespace(
        hidden_states=x,
        scales=None,
        shared_hidden_states=None,
        shared_scales=None,
        num_tokens=rows,
    )

    called = []

    def spy_stage(inp, workspace, staged_rows):
        called.append(staged_rows)
        stage_shared_bf16(inp, workspace, staged_rows)

    monkeypatch.setattr(common_shared_expert, "_shared_bf16_stager", lambda: spy_stage)
    monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "1")
    common_shared_expert.stage_shared_inputs(
        tensors,
        ws,
        quantize_input=True,
        quantize=lambda *_: (_ for _ in ()).throw(
            AssertionError("unexpected fallback")
        ),
        block_scales=lambda *_: (_ for _ in ()).throw(
            AssertionError("unexpected fallback")
        ),
        staged_rows=rows,
    )
    torch.cuda.synchronize()
    assert called == [rows]
    _verify_tile(x, ws, 0, rows, rows)
    _verify_tile(x, ws, 511, rows, rows)

    # Exceeding int32-padded gridDim.x must fall back without invoking the fused stager.
    small_ws = _make_workspace(137, 128, device, fill_sentinel=True)
    small_x = torch.randn((7, 128), device=device, dtype=torch.bfloat16)
    small_tensors = SimpleNamespace(
        hidden_states=small_x,
        scales=None,
        shared_hidden_states=None,
        shared_scales=None,
        num_tokens=7,
    )
    monkeypatch.setattr(
        common_shared_expert,
        "_shared_bf16_stager",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected fast path")),
    )
    common_shared_expert.stage_shared_inputs(
        small_tensors,
        small_ws,
        quantize_input=True,
        quantize=lambda t, _dtype: (
            _quantize_mxfp8_ref(t)[0].view(torch.float8_e4m3fn),
            _quantize_mxfp8_ref(t)[1].view(torch.float8_e8m0fnu),
        ),
        block_scales=_to_blocked_ref,
        staged_rows=(2**31 - 1) // 128 * 128 + 1,
    )
    _verify_tile(small_x, small_ws, 0, 7, 137)


def test_stage_shared_bf16_large_int64_offsets():
    """Regression test: > 2^31 elements previously overflowed signed int32 offsets."""
    device, stage_shared_bf16 = _require_cuda_triton()
    rows, hidden = 65408, 33792
    assert rows * hidden > 2**31 - 1
    required_bytes = rows * hidden * 3 + 1024**3
    if torch.cuda.mem_get_info()[0] < required_bytes:
        pytest.skip("Not enough free GPU memory for > 2^31 element staging test")

    # 63550 * 33792 < 2^31 < 63551 * 33792 -> tile 496 (rows 63488..63615) straddles 2^31.
    check_tiles = (0, 496, rows // 128 - 1)
    x = ws = None
    try:
        x = torch.zeros((rows, hidden), device=device, dtype=torch.bfloat16)
        for tile_idx in check_tiles:
            r0 = tile_idx * 128
            x[r0 : r0 + 128] = torch.randn(
                (128, hidden), device=device, dtype=torch.bfloat16
            )
        ws = _make_workspace(rows, hidden, device, fill_sentinel=False)

        stage_shared_bf16(x, ws, rows)
        torch.cuda.synchronize()

        for tile_idx in check_tiles:
            _verify_tile(x, ws, tile_idx, rows, rows)
    finally:
        del x, ws
        torch.cuda.empty_cache()
