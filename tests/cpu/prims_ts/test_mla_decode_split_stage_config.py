# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""K/V stage split and quantized-output staging of the native FP8 2CTA MLA config."""

import pytest


def make_config(**kwargs):
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.throughput_2cta.config import (
        make_mla_decode_config,
    )

    base = dict(rope_dim=0, page_size=1, qkv_dtype="e4m3")
    return make_mla_decode_config(**{**base, **kwargs})


@pytest.mark.parametrize(
    "kwargs,stages",
    [
        (dict(), (2, 2)),
        (dict(sparse_kv_stages=5), (2, 3)),
        (dict(sparse_kv_stages=5, sparse_k_stages=3), (3, 2)),
        (
            dict(
                sparse_kv_stages=5,
                fuse_output_quant=True,
                quantized_output_from_registers=True,
            ),
            (2, 3),
        ),
    ],
)
def test_split_kv_stages(kwargs, stages):
    cfg = make_config(**kwargs)
    assert (cfg.load_k_stage, cfg.load_v_stage) == stages


def test_dv_panel_reuse_waits_for_correction():
    for split, panels in ((False, 2), (True, 1)):
        cfg = make_config(split_dv=split, is_persistent=False)
        assert cfg.iterations_pv_n == cfg.mma_o_stage == panels


@pytest.mark.parametrize(
    "kwargs,match",
    [
        # The staged quantized-output tile has no SMEM for extra K/V stages.
        (dict(sparse_kv_stages=5, fuse_output_quant=True), "from_registers"),
        (dict(quantized_output_from_registers=True), "fused output quant"),
        (
            dict(
                qkv_dtype="bf16",
                fuse_output_quant=True,
                quantized_output_from_registers=True,
            ),
            "native FP8 split",
        ),
        (dict(sparse_k_stages=3), "sparse_k_stages"),
        (dict(sparse_kv_stages=5, sparse_k_stages=3, rope_dim=64), "sparse_k_stages"),
        (dict(sparse_kv_stages=4, sparse_k_stages=3), "at least two V stages"),
    ],
)
def test_split_kv_stages_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_config(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        # Grid Z names the panel: persistent tiles, fused quantized output,
        # BF16 Q and the D576 RoPE tail address whole rows.
        dict(),
        dict(is_persistent=False, fuse_output_quant=True),
        dict(is_persistent=False, qkv_dtype="bf16"),
        dict(is_persistent=False, rope_dim=64),
        dict(is_persistent=False, mma_pv_tiler_mn=(128, 128)),
    ],
)
def test_dv_panels_rejected(kwargs):
    with pytest.raises(ValueError, match="split_dv requires"):
        make_config(split_dv=True, **kwargs)


def plan_rules(**kwargs):
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.sparse_selection import (
        SparseMlaProfile,
        tune_native_fp8_2cta_schedule,
    )

    # The planner hands the 2CTA profile over with K2V3 for decode and K2V2
    # (staged output tile) for prefill or a fused quantized output.
    decode = kwargs.get("max_q_len", 1) <= 8
    profile = SparseMlaProfile(
        family="2cta",
        scheduler="static",
        gather_issue_warps=1,
        kv_pipeline_stages=5 if decode and not kwargs.get("fused_output_quant") else 0,
    )
    base = dict(
        compute_capability=(10, 3),
        fused_output_quant=False,
        q_is_fp8=True,
        native_kv=True,
        rope_dim=0,
        max_q_len=1,
        capacity=256,
        rows=384,
        packed_query=False,
        output_block_size=128,
        heads=128,
        sm_count=152,
    )
    return tune_native_fp8_2cta_schedule(profile, **{**base, **kwargs})


# DSv4 Pro planner inputs: HCA prefill 8K (capacity 256) with the fused FP8
# output and CSA decode (SWA 128 + top-k 1024 = capacity 1152) with BF16 output.
HCA_PREFILL = dict(fused_output_quant=True, max_q_len=8192, rows=32768)
CSA_DECODE = dict(capacity=1152, max_q_len=1, rows=384)


@pytest.mark.parametrize(
    "kwargs,registers,stages",
    [
        (HCA_PREFILL, True, (0, 5)),
        (CSA_DECODE, False, (3, 5)),
        # Register stores are measured on SM103 and SM107, K3V2 on SM103 only.
        ({**HCA_PREFILL, "compute_capability": (10, 7)}, True, (0, 5)),
        ({**CSA_DECODE, "compute_capability": (10, 7)}, False, (0, 5)),
        ({**HCA_PREFILL, "compute_capability": (10, 0)}, False, (0, 0)),
        ({**CSA_DECODE, "compute_capability": (10, 0)}, False, (0, 5)),
        # Packed plans may serve decode-like batches of short requests.
        ({**HCA_PREFILL, "packed_query": True}, False, (0, 0)),
        (
            {**HCA_PREFILL, "max_q_len": 9, "rows": 1152, "packed_query": True},
            False,
            (0, 0),
        ),
        # Register stores need >= 1024 rows; SM107 takes any query layout,
        # SM103 (measured on unpacked prefill) needs max_q_len > 8.
        ({**HCA_PREFILL, "max_q_len": 9, "rows": 1024}, True, (0, 5)),
        ({**HCA_PREFILL, "max_q_len": 9, "rows": 576}, False, (0, 0)),
        ({**HCA_PREFILL, "max_q_len": 8, "rows": 1024}, False, (0, 0)),
        ({**HCA_PREFILL, "max_q_len": 1}, False, (0, 0)),
        ({**HCA_PREFILL, "compute_capability": (10, 7), "max_q_len": 1}, True, (0, 5)),
        (
            {
                **HCA_PREFILL,
                "compute_capability": (10, 7),
                "max_q_len": 1,
                "rows": 1024,
            },
            True,
            (0, 5),
        ),
        (
            {
                **HCA_PREFILL,
                "compute_capability": (10, 7),
                "max_q_len": 1,
                "rows": 1023,
            },
            False,
            (0, 0),
        ),
        # More than two KV tiles keep the staged output tile.
        ({**HCA_PREFILL, "capacity": 384}, False, (0, 0)),
        # Decode-sized plans keep the staged output tile; short decode lists
        # keep K2V3.
        ({**HCA_PREFILL, "max_q_len": 6, "rows": 384}, False, (0, 0)),
        ({**CSA_DECODE, "capacity": 896}, False, (0, 5)),
        ({**CSA_DECODE, "capacity": 1024}, False, (3, 5)),
        # K3V2 was measured on decode-sized plans; 1024+ rows (token-flattened
        # prefill) keep K2V3.
        ({**CSA_DECODE, "rows": 1023}, False, (3, 5)),
        ({**CSA_DECODE, "rows": 1024}, False, (0, 5)),
        ({**CSA_DECODE, "packed_query": True}, False, (0, 5)),
        # Other head counts keep the generic schedule.
        ({**CSA_DECODE, "heads": 64}, False, (0, 5)),
        ({**HCA_PREFILL, "heads": 64}, False, (0, 0)),
        # D576, packed KV formats and BF16 Q keep their schedules.
        ({**CSA_DECODE, "rope_dim": 64}, False, (0, 5)),
        ({**CSA_DECODE, "native_kv": False}, False, (0, 5)),
        ({**HCA_PREFILL, "q_is_fp8": False}, False, (0, 0)),
    ],
)
def test_native_fp8_2cta_schedule_rules(kwargs, registers, stages):
    profile = plan_rules(**kwargs)
    assert profile.quantized_output_from_registers is registers
    assert (profile.k_pipeline_stages, profile.kv_pipeline_stages) == stages


# HCA decode 8K: SWA 128 + 64 compressed rows -> capacity 256.
FUSED_DECODE = dict(fused_output_quant=True, capacity=256, max_q_len=1, rows=384)


@pytest.mark.parametrize(
    "kwargs,fold",
    [
        # SM107 folds the row normalization into the fused quantizer on the
        # register-store path only.
        ({**HCA_PREFILL, "compute_capability": (10, 7)}, True),
        (
            {
                **HCA_PREFILL,
                "compute_capability": (10, 7),
                "max_q_len": 1,
                "rows": 1024,
            },
            True,
        ),
        (
            {
                **HCA_PREFILL,
                "compute_capability": (10, 7),
                "max_q_len": 1,
                "rows": 1023,
            },
            False,
        ),
        # The staged tile keeps the separate normalization.
        ({**FUSED_DECODE, "compute_capability": (10, 7)}, False),
        ({**HCA_PREFILL, "compute_capability": (10, 7), "capacity": 384}, False),
        (
            {**HCA_PREFILL, "compute_capability": (10, 7), "packed_query": True},
            False,
        ),
        # Measured with 128-value quantization blocks only.
        (
            {**HCA_PREFILL, "compute_capability": (10, 7), "output_block_size": 32},
            False,
        ),
        # Measured on SM107 only; BF16 outputs have no quantizer.
        (HCA_PREFILL, False),
        (
            {
                **HCA_PREFILL,
                "compute_capability": (10, 7),
                "fused_output_quant": False,
            },
            False,
        ),
    ],
)
def test_native_fp8_2cta_fold_output_norm(kwargs, fold):
    assert plan_rules(**kwargs).fold_output_norm is fold
