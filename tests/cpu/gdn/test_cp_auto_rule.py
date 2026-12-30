# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``use_cp="auto"`` boundaries of ``should_use_cp_host``,
``should_use_cp_sm80_host`` and ``should_use_cp_sm110_host``, the SM110 F/P
ratio, and the SM120 wave-tail CP chunk length.

No CI lane runs SM80 or SM110, so this pins their thresholds without hardware,
and pins the SM100/SM107/SM120 thresholds of ``should_use_cp_host``.
"""

import pytest

from flashinfer.gdn_kernels.delta_rule_dsl.varlen_helper import (
    choose_cp_chunk_len_host,
    cp_short_workload_ratio_host,
    should_use_cp_host,
    should_use_cp_sm80_host,
    should_use_cp_sm110_host,
    wave_tail_chunk_len_host,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "device_name, cc, num_sms, work, expected",
    [
        ("NVIDIA B200", (10, 0), 148, 36, True),
        ("NVIDIA B200", (10, 0), 148, 37, False),
        ("NVIDIA R200", (10, 7), 212, 52, True),
        ("NVIDIA R200", (10, 7), 212, 53, False),
        ("NVIDIA GeForce RTX 5090", (12, 0), 170, 56, True),
        ("NVIDIA GeForce RTX 5090", (12, 0), 170, 57, False),
    ],
)
def test_should_use_cp_host(device_name, cc, num_sms, work, expected) -> None:
    assert should_use_cp_host(work, num_sms, device_name, cc) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cc, work, max_seq_len, mean_seq_len_ceil, expected",
    [
        # The exact longest sequence decides when the host copy gives it.
        ((8, 0), 1, 8192, None, True),
        ((8, 0), 1, 8191, None, False),
        ((8, 0), 16, 8192, None, True),
        ((8, 0), 17, 8192, None, False),
        ((8, 0), 1, 9000, 4550, True),
        # Without it, ceil(total / num_seqs) stands in.
        ((8, 0), 1, None, 8192, True),
        ((8, 0), 1, None, 8191, False),
        ((8, 0), 2, None, 8192, True),
        ((8, 0), 2, None, 4550, False),
        ((8, 0), 17, None, 8192, False),
        # Neither is known, or the device is not compute capability 8.0.
        ((8, 0), 1, None, None, False),
        ((8, 6), 1, 8192, 8192, False),
        ((9, 0), 1, None, 8192, False),
    ],
)
def test_should_use_cp_sm80_host(
    cc, work, max_seq_len, mean_seq_len_ceil, expected
) -> None:
    assert should_use_cp_sm80_host(max_seq_len, work, cc, mean_seq_len_ceil) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cc, work, max_seq_len, expected",
    [
        ((11, 0), 1, 2048, True),
        ((11, 0), 1, 2047, False),
        ((11, 0), 2, 3072, True),
        ((11, 0), 2, 3071, False),
        ((11, 0), 3, 3072, True),
        ((11, 0), 3, 3071, False),
        ((11, 0), 4, 4096, True),
        ((11, 0), 4, 4095, False),
        ((11, 0), 5, 65536, False),
        ((11, 0), 1, None, False),
        ((10, 0), 1, 65536, False),
        (None, 1, 65536, False),
    ],
)
def test_should_use_cp_sm110_host(cc, work, max_seq_len, expected) -> None:
    assert should_use_cp_sm110_host(work, cc, max_seq_len) is expected


@pytest.mark.cpu_only
def test_cp_short_workload_ratio_sm110() -> None:
    assert cp_short_workload_ratio_host((11, 0)) == (4, 5)


_RTX_PRO_6000 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "seqlen, num_heads, num_sms, expected",
    [
        # 3 whole chunks fill 144 of 188 SMs; the tail is at most half a chunk.
        (14976, 48, 188, 4288),
        (20000, 48, 188, 5760),
        (65536, 48, 188, 18752),
        (14976, 48, 170, 4288),
        # No idle SM, or the waiting tail CTAs would need a third round.
        (14976, 48, 192, None),
        (14976, 48, 150, None),
        # Fewer SMs than heads.
        (14976, 200, 188, None),
    ],
)
def test_wave_tail_chunk_len(seqlen, num_heads, num_sms, expected) -> None:
    assert wave_tail_chunk_len_host(seqlen, num_heads, num_sms) == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_heads", [8, 16, 32, 48])
@pytest.mark.parametrize("num_sms", [84, 170, 188])
def test_wave_tail_chunk_len_keeps_tail_within_half_chunk(num_heads, num_sms) -> None:
    whole_chunks = num_sms // num_heads
    for seqlen in range(64, 70000, 97):
        chunk_len = wave_tail_chunk_len_host(seqlen, num_heads, num_sms)
        if chunk_len is None:
            continue
        assert chunk_len % 64 == 0
        num_chunks = -(-seqlen // chunk_len)
        assert num_chunks <= whole_chunks + 1
        if num_chunks == whole_chunks + 1:
            assert seqlen - whole_chunks * chunk_len <= chunk_len // 2


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cc, device_name, num_seqs, expected",
    [
        # One sequence on SM120 takes the wave-tail length.
        ((12, 0), _RTX_PRO_6000, 1, 4288),
        # Several sequences, SM121 (GB10) or another architecture keep the
        # one-wave length.
        ((12, 0), _RTX_PRO_6000, 2, 15360),
        ((12, 1), "NVIDIA GB10", 1, 5120),
        ((10, 0), "NVIDIA B200", 1, 5120),
    ],
)
def test_choose_cp_chunk_len_wave_tail_scope(
    cc, device_name, num_seqs, expected
) -> None:
    chunk_len = choose_cp_chunk_len_host(
        14976,
        48,
        188,
        device_capability=cc,
        total_seqlen=14976 * num_seqs,
        num_seqs=num_seqs,
        device_name=device_name,
    )
    assert chunk_len == expected


@pytest.mark.cpu_only
def test_choose_cp_chunk_len_short_workload_skips_wave_tail() -> None:
    # The short-workload balanced length (192) wins; the wave tail would give 128.
    chunk_len = choose_cp_chunk_len_host(
        1024,
        16,
        188,
        device_capability=(12, 0),
        device_name=_RTX_PRO_6000,
    )
    assert chunk_len == 192
