# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU JIT routing checks for SM90 16-bit M16 speculative-decoding XQA."""

import pytest
import torch

import flashinfer.jit.xqa as jit_xqa


@pytest.fixture(autouse=True)
def _clear_xqa_arch_caches():
    jit_xqa._has_sm90_target.cache_clear()
    jit_xqa._only_sm90_target.cache_clear()
    yield
    jit_xqa._has_sm90_target.cache_clear()
    jit_xqa._only_sm90_target.cache_clear()


def _mock_archs(monkeypatch, archs: set[tuple[int, str]]) -> None:
    jit_xqa._has_sm90_target.cache_clear()
    jit_xqa._only_sm90_target.cache_clear()
    monkeypatch.setenv(
        "FLASHINFER_CUDA_ARCH_LIST",
        " ".join(f"{maj}.{minor}" for maj, minor in sorted(archs)),
    )


@pytest.mark.parametrize(
    "q_len,gqa,expected",
    [
        # Eligible non-doubling buckets: [1..16], [33..48], [65..80]
        (2, 1, True),
        (2, 8, True),
        (9, 4, True),
        (6, 6, True),
        (6, 8, True),
        (9, 8, True),
        (10, 8, True),
        # Excluded: standard decode, doubling buckets [17..32] / [49..64], >80 cap
        (1, 8, False),
        (3, 8, False),
        (4, 8, False),
        (7, 8, False),
        (8, 8, False),
        (11, 8, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sm90_m16_row_buckets(monkeypatch, q_len, gqa, expected, dtype):
    _mock_archs(monkeypatch, {(9, "0a")})
    assert jit_xqa.sm90_m16_spec_dec_eligible(dtype, dtype, 128, gqa, q_len) is expected


@pytest.mark.parametrize(
    "archs,q_dtype,kv_dtype,head_dim",
    [
        ({(10, "0a")}, torch.bfloat16, torch.bfloat16, 128),
        ({(12, "0a")}, torch.bfloat16, torch.bfloat16, 128),
        ({(9, "0a"), (10, "0a")}, torch.bfloat16, torch.bfloat16, 128),
        ({(9, "0a")}, torch.bfloat16, torch.float8_e4m3fn, 128),
        ({(9, "0a")}, torch.bfloat16, torch.bfloat16, 64),
        ({(9, "0a")}, torch.bfloat16, torch.bfloat16, 256),
    ],
)
def test_sm90_m16_exclusions(monkeypatch, archs, q_dtype, kv_dtype, head_dim):
    _mock_archs(monkeypatch, archs)
    assert not jit_xqa.sm90_m16_spec_dec_eligible(q_dtype, kv_dtype, head_dim, 8, 9)


@pytest.mark.parametrize("use_sliding_window", [False, True])
def test_gen_xqa_module_m16_flags_and_uri(monkeypatch, use_sliding_window):
    _mock_archs(monkeypatch, {(9, "0a")})
    spec_m16 = jit_xqa.gen_xqa_module(
        torch.bfloat16,
        torch.bfloat16,
        64,
        128,
        8,
        use_sliding_window,
        torch.bfloat16,
        q_seq_len=9,
    )
    assert "-DM_TILESIZE=16" in spec_m16.extra_cuda_cflags
    assert spec_m16.name.endswith("_spec_q_seq_len_9_m16")

    # Doubling bucket (rows=64) and standard decode (q_seq_len=1) keep M=32 & AOT URI.
    spec_m32 = jit_xqa.gen_xqa_module(
        torch.bfloat16,
        torch.bfloat16,
        64,
        128,
        8,
        use_sliding_window,
        torch.bfloat16,
        q_seq_len=8,
    )
    assert "-DM_TILESIZE=16" not in spec_m32.extra_cuda_cflags
    assert "_m16" not in spec_m32.name

    spec_q1 = jit_xqa.gen_xqa_module(
        torch.bfloat16,
        torch.bfloat16,
        64,
        128,
        8,
        use_sliding_window,
        torch.bfloat16,
        q_seq_len=1,
    )
    assert "-DM_TILESIZE=16" not in spec_q1.extra_cuda_cflags
    assert spec_q1.name.endswith("_spec_q_seq_len_1")

    # Ragged Q with swap_ab_eligible (rows=16) appends _ragged_q after _m16.
    spec_ragged = jit_xqa.gen_xqa_module(
        torch.bfloat16,
        torch.bfloat16,
        64,
        128,
        8,
        False,
        torch.bfloat16,
        q_seq_len=2,
        use_ragged_q=True,
    )
    assert "-DM_TILESIZE=16" in spec_ragged.extra_cuda_cflags
    assert spec_ragged.name.endswith("_spec_q_seq_len_2_m16_ragged_q")
