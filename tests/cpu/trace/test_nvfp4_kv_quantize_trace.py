"""Exercise the NVFP4 KV quantization trace without a CUDA runtime."""

import json

import pytest
import torch

from flashinfer import nvfp4_kv_quantize
from flashinfer.trace.templates.quantize import (
    fp4_quantize_trace,
    nvfp4_kv_quantize_trace,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "global_scale, expected_scale_bytes, expected_middle_pair",
    [(0.5, [0x40, 0x48], 0xC5), (2.0, [0x30, 0x38], 0xC5), (3.0, [0x2B, 0x33], 0xC4)],
)
def test_nvfp4_kv_quantize_reference_exact_bytes(
    global_scale, expected_scale_bytes, expected_middle_pair
):
    block = torch.tensor(
        [[-6, 4, 2.5625, -2, 1.5, -1, 0.5, 0] * 2], dtype=torch.bfloat16
    )
    inputs = torch.cat((block, block * 2), dim=-1)
    packed, scales = nvfp4_kv_quantize_trace.reference(
        inputs, torch.tensor([global_scale], dtype=torch.float32)
    )

    # Scale 3 rounds 1/3 up to 0.34375 in E4M3, so 2.5625 normalizes below
    # the 2.5 midpoint and maps to E2M1 code 4 instead of 5.
    torch.testing.assert_close(
        packed,
        torch.tensor([[0x6F, expected_middle_pair, 0xA3, 0x01] * 4], dtype=torch.uint8),
    )
    torch.testing.assert_close(
        scales.view(torch.uint8),
        torch.tensor([expected_scale_bytes], dtype=torch.uint8),
    )
    assert scales.dtype == torch.uint8


@pytest.mark.parametrize("global_scale", [0.5, 1.0])
def test_nvfp4_kv_quantize_reference_rounds_midpoints_to_even(global_scale):
    # Amax 6 keeps all seven E2M1 midpoints exact after scaling.
    row = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    inputs = torch.cat((row, -row)).unsqueeze(0)
    packed, _ = nvfp4_kv_quantize_trace.reference(inputs, torch.tensor([global_scale]))
    torch.testing.assert_close(
        packed,
        torch.tensor(
            [[0x07, 0x22, 0x44, 0x66, 0x8F, 0xAA, 0xCC, 0xEE]], dtype=torch.uint8
        ),
    )


def test_fp4_quantize_reference_keeps_default_midpoint_rounding():
    inputs = torch.tensor([[6.0, 0.75] * 8])
    packed, _ = fp4_quantize_trace.reference(inputs)
    torch.testing.assert_close(packed, torch.full_like(packed, 0x17))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("reference_path", ["direct", "exported"])
def test_nvfp4_kv_quantize_preserves_signed_zero(dtype, reference_path, tmp_path):
    inputs = torch.tensor(
        [
            [0.0, -0.0] * 16,
            [-0.0, 0.0] * 8 + [-0.0, 6.0, -6.0, -0.0] * 4,
        ],
        dtype=dtype,
    )
    global_scale = torch.tensor([1.0], dtype=torch.float32)
    if reference_path == "exported":
        definition = nvfp4_kv_quantize.fi_trace(
            save_dir=tmp_path, input=inputs, global_scale=global_scale
        )
        definition = json.loads((tmp_path / f"{definition['name']}.json").read_text())
        namespace = {}
        exec(definition["reference"], namespace)  # noqa: S102
        reference = namespace["_nvfp4_kv_quantize_reference"]
    else:
        reference = nvfp4_kv_quantize_trace.reference

    packed, scales = reference(input=inputs, global_scale=global_scale)

    # E2M1 encodes -0 as 8, with the first value in each byte's low nibble.
    torch.testing.assert_close(
        packed,
        torch.tensor([[0x80] * 16, [0x08] * 8 + [0x78, 0x8F] * 4], dtype=torch.uint8),
    )
    torch.testing.assert_close(
        scales, torch.tensor([[0, 0], [0, 0x38]], dtype=torch.uint8)
    )


def test_nvfp4_kv_quantize_trace_saturates_block_scale():
    overflowing_block = [-1536, 896, 672, -448, 336, -224, 112, 0] * 2
    in_range_block = [-768, 512, 256, -256, 192, -128, 64, 0] * 2
    inputs = torch.tensor([overflowing_block + in_range_block], dtype=torch.bfloat16)
    global_scale = torch.tensor([0.5], dtype=torch.float32)
    definition = nvfp4_kv_quantize.fi_trace(input=inputs, global_scale=global_scale)
    namespace = {}
    exec(definition["reference"], namespace)  # noqa: S102
    packed, scales = namespace["_nvfp4_kv_quantize_reference"](
        input=inputs, global_scale=global_scale
    )

    # Unclamped block scales are 512 and 256; E4M3 saturates 512 to 448.
    torch.testing.assert_close(scales, torch.tensor([[0x7E, 0x78]], dtype=torch.uint8))
    # Dividing by 0.5 times the stored scales maps 672 to 3 and 256 to 2.
    # Their E2M1 codes (5 and 4) pair with the code C for -2 in the high nibble.
    torch.testing.assert_close(
        packed,
        torch.tensor(
            [[0x6F, 0xC5, 0xA3, 0x01] * 2 + [0x6F, 0xC4, 0xA3, 0x01] * 2],
            dtype=torch.uint8,
        ),
    )


def test_nvfp4_kv_quantize_export_replays_with_captured_width(tmp_path):
    definition = nvfp4_kv_quantize.fi_trace(
        save_dir=tmp_path,
        input=torch.empty((1, 32), dtype=torch.bfloat16),
        global_scale=torch.empty(1, dtype=torch.float32),
    )
    definition = json.loads((tmp_path / f"{definition['name']}.json").read_text())
    namespace = {}
    exec(definition["init"], namespace)  # noqa: S102
    exec(definition["reference"], namespace)  # noqa: S102
    inputs = namespace["_nvfp4_kv_quantize_init"](M=3, device="cpu", seed=7)
    x = inputs["input"]
    assert x.shape == (3, 32)
    torch.testing.assert_close(
        inputs["global_scale"], x.float().abs().amax().reshape(1) / (448.0 * 6.0)
    )

    packed, scales = namespace["_nvfp4_kv_quantize_reference"](**inputs)
    assert packed.shape == (3, 16)
    assert scales.shape == (3, 2)
    assert definition["outputs"]["sf"]["dtype"] == "uint8"
    assert scales.dtype == torch.uint8
    # The block containing the tensor-wide maximum should use scale 448 (0x7e).
    assert (scales == 0x7E).any()
