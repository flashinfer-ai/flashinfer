"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Tests for flashinfer.fi_trace: definition JSON generation."""

import json
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import cast

import flashinfer
import pytest
import torch

from flashinfer.fi_trace import fi_trace
from flashinfer.trace.templates.gemm import bmm_mxfp8_trace, mm_mxfp8_trace


# ---------------------------------------------------------------------------
# Helper: validate common fields of a definition dict
# ---------------------------------------------------------------------------


def _check_defn(defn, op_type, fi_api_substr):
    assert isinstance(defn, dict), "fi_trace must return a dict"
    assert defn["op_type"] == op_type, f"op_type mismatch: {defn['op_type']!r}"
    assert "name" in defn and isinstance(defn["name"], str) and defn["name"]
    assert "axes" in defn and isinstance(defn["axes"], dict)
    assert "inputs" in defn and isinstance(defn["inputs"], dict)
    assert "outputs" in defn and isinstance(defn["outputs"], dict)
    assert any(fi_api_substr in t for t in defn["tags"]), (
        f"Expected fi_api tag containing {fi_api_substr!r}, got {defn['tags']}"
    )
    # Must be round-trippable through JSON
    json.dumps(defn)


def _mxfp8_scale_buffer_size(rows: int, k: int) -> int:
    padded_rows = (rows + 127) // 128 * 128
    padded_cols = (k // 32 + 3) // 4 * 4
    return padded_rows * padded_cols


def test_trace_default_check():
    from flashinfer.trace import default_check, default_tolerances, standard_check

    assert default_tolerances(torch.bfloat16) == (1e-2, 1e-2)

    ref = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    actual = ref + 1e-6
    assert default_check([ref], [actual])
    assert default_check({"out": ref}, {"out": actual})

    opposite = -ref
    assert not default_check(
        [ref],
        [opposite],
        rtol=10.0,
        atol=10.0,
        max_mismatch_pct=100.0,
        min_cos_sim=0.99,
    )

    ref_int = torch.tensor([1, 2, 3], dtype=torch.int32)
    actual_int = torch.tensor([1, 2, 0], dtype=torch.int32)
    assert default_check([ref_int], [actual_int], max_mismatch_pct=34.0)
    assert standard_check([ref], [actual])


def test_nvfp4_attention_sm120_trace_output_dtype_precedence():
    batch, num_qo_heads, num_kv_heads = 1, 8, 2
    seq_len_q, seq_len_k, head_dim = 256, 384, 128
    kwargs = {
        "q_fp4": torch.empty(
            batch, num_qo_heads, seq_len_q, head_dim // 2, dtype=torch.uint8
        ),
        "k_fp4": torch.empty(
            batch, num_kv_heads, seq_len_k, head_dim // 2, dtype=torch.uint8
        ),
        "v_fp4_t": torch.empty(
            batch, num_kv_heads, head_dim, seq_len_k // 2, dtype=torch.uint8
        ),
        "q_scale": torch.empty(
            batch,
            num_qo_heads,
            seq_len_q,
            head_dim // 16,
            dtype=torch.float8_e4m3fn,
        ),
        "k_scale": torch.empty(
            batch,
            num_kv_heads,
            seq_len_k,
            head_dim // 16,
            dtype=torch.float8_e4m3fn,
        ),
        "v_scale_t": torch.empty(
            batch,
            num_kv_heads,
            head_dim,
            seq_len_k // 16,
            dtype=torch.float8_e4m3fn,
        ),
        "qk_correction": torch.empty(
            batch,
            num_qo_heads,
            seq_len_q // 128,
            seq_len_k,
            dtype=torch.float32,
        ),
        "sm_scale": head_dim**-0.5,
        "causal": False,
        "per_block_mean": True,
    }

    default_defn = flashinfer.nvfp4_attention_sm120_fwd.fi_trace(**kwargs)
    assert default_defn["outputs"]["out"]["dtype"] == "bfloat16"

    dtype_defn = flashinfer.nvfp4_attention_sm120_fwd.fi_trace(
        **kwargs, out_dtype=torch.float16
    )
    assert dtype_defn["outputs"]["out"]["dtype"] == "float16"

    out = torch.empty(batch, num_qo_heads, seq_len_q, head_dim, dtype=torch.bfloat16)
    out_defn = flashinfer.nvfp4_attention_sm120_fwd.fi_trace(
        **kwargs, out=out, out_dtype=torch.float16
    )
    assert out_defn["outputs"]["out"]["dtype"] == "bfloat16"


def test_all_registered_trace_templates_have_check():
    from flashinfer.api_logging import _TRACE_REGISTRY

    import flashinfer.activation  # noqa: F401
    import flashinfer.cascade  # noqa: F401
    import flashinfer.decode  # noqa: F401
    import flashinfer.fused_moe  # noqa: F401
    import flashinfer.gdn_decode  # noqa: F401
    import flashinfer.gdn_prefill  # noqa: F401
    import flashinfer.gemm  # noqa: F401
    import flashinfer.norm  # noqa: F401
    import flashinfer.page  # noqa: F401
    import flashinfer.prefill  # noqa: F401
    import flashinfer.quantization  # noqa: F401
    import flashinfer.rope  # noqa: F401
    import flashinfer.sampling  # noqa: F401

    with suppress(Exception):
        import flashinfer.cudnn  # noqa: F401

    missing = [
        getattr(template, "name_prefix", None) or template.op_type
        for _, template, _ in _TRACE_REGISTRY
        if template.check is None
    ]
    assert not missing


def test_norm_trace_check_tolerances_match_unit_tests():
    from flashinfer.trace.templates.norm import (
        fused_add_rmsnorm_quant_trace,
        layernorm_trace,
        rmsnorm_quant_trace,
        rmsnorm_trace,
    )

    ref = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    assert rmsnorm_trace.check([ref], [ref + 5e-4])
    assert not rmsnorm_trace.check([ref], [ref + 5e-3])

    assert layernorm_trace.check([ref], [ref + 5e-3])
    assert not layernorm_trace.check([ref], [ref + 5e-2])

    assert rmsnorm_quant_trace.check([ref], [ref + 0.5])
    assert not rmsnorm_quant_trace.check([ref], [ref + 4.0])

    residual = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    assert fused_add_rmsnorm_quant_trace.check(
        [ref, residual],
        [ref + 0.5, residual + 5e-4],
    )
    assert not fused_add_rmsnorm_quant_trace.check(
        [ref, residual],
        [ref + 0.5, residual + 5e-3],
    )


def test_gemm_trace_check_tolerances_match_unit_tests():
    from flashinfer.trace.templates.gemm import (
        bmm_mxfp8_trace,
        mm_bf16_trace,
        mm_fp4_trace,
        mm_mxfp8_trace,
    )

    ref = torch.tensor([1.0, 0.0], dtype=torch.float32)
    assert mm_bf16_trace.check([ref], [torch.tensor([1.0, 0.05])])
    assert not mm_bf16_trace.check([ref], [torch.tensor([0.0, 1.0])])

    assert mm_mxfp8_trace.check([ref], [torch.tensor([1.0, 0.15])])
    assert not mm_mxfp8_trace.check([ref], [torch.tensor([1.0, 0.25])])

    assert mm_fp4_trace.check([ref], [torch.tensor([1.0, 0.2])])
    assert not mm_fp4_trace.check([ref], [torch.tensor([1.0, 0.3])])

    assert bmm_mxfp8_trace.check([ref], [torch.tensor([1.0, 0.1])])
    assert not bmm_mxfp8_trace.check([ref], [torch.tensor([1.0, 0.2])])


def test_attention_trace_check_tolerances_match_unit_tests():
    from flashinfer.trace.templates.attention import (
        single_decode_with_kv_cache_trace,
        single_prefill_with_kv_cache_trace,
    )

    ref = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    assert single_decode_with_kv_cache_trace.check([ref], [ref + 5e-4])
    assert not single_decode_with_kv_cache_trace.check([ref], [ref + 5e-3])

    assert single_prefill_with_kv_cache_trace.check([ref], [ref + 5e-4])
    assert not single_prefill_with_kv_cache_trace.check([ref], [ref + 5e-3])


def test_alphamoe_fused_router_fi_trace():
    from flashinfer.fused_moe import AlphaMoERoutePlan, alphamoe_fused_router

    num_tokens, num_experts, top_k, block_m = 32, 512, 8, 16
    logits = torch.randn(num_tokens, num_experts, dtype=torch.float32)
    defn = alphamoe_fused_router.fi_trace(
        logits=logits,
        top_k=top_k,
        block_m=block_m,
        has_shared_expert=False,
    )

    _check_defn(defn, "moe_routing", "alphamoe_fused_router")
    assert defn["name"] == "alphamoe_fused_router_e512_k8_bm16_shared0"
    assert defn["axes"]["num_tokens"]["type"] == "var"
    assert defn["axes"]["num_experts"]["value"] == num_experts
    assert list(defn["outputs"]) == list(AlphaMoERoutePlan._fields)
    assert defn["outputs"]["sorted_token_ids"]["shape"] == ["max_padded_pairs"]
    assert defn["outputs"]["expert_ids"]["shape"] == ["max_route_blocks"]

    init_namespace: dict[str, object] = {}
    exec(defn["init"], init_namespace)
    init = cast(
        Callable[..., dict[str, object]], init_namespace["_alphamoe_fused_router_init"]
    )
    init_inputs = init(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        block_m=block_m,
        has_shared_expert=False,
        max_route_blocks=256,
        max_padded_pairs=4096,
        num_experts_plus_one=513,
        one=1,
        device="cpu",
    )
    assert cast(torch.Tensor, init_inputs["logits"]).shape == (
        num_tokens,
        num_experts,
    )
    assert init_inputs["top_k"] == top_k


def test_recurrent_kda_fi_trace():
    import flashinfer.kda_decode

    batch_size, num_q_heads, num_v_heads, head_dim = 4, 8, 16, 128
    q = torch.empty(batch_size, 1, num_q_heads, head_dim, dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty(batch_size, 1, num_v_heads, head_dim, dtype=torch.bfloat16)
    g = torch.empty_like(v)
    beta = torch.empty(batch_size, 1, num_v_heads, dtype=torch.bfloat16)
    state = torch.empty(
        batch_size, num_v_heads, head_dim, head_dim, dtype=torch.bfloat16
    )
    source = torch.empty(
        batch_size + 2, num_v_heads, head_dim, head_dim, dtype=torch.bfloat16
    )
    source_indices = torch.arange(batch_size, dtype=torch.int32)

    defn = flashinfer.kda_decode.recurrent_kda.fi_trace(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state,
        initial_state_source=source,
        initial_state_indices=source_indices,
        beta_is_logit=True,
    )

    _check_defn(defn, "kda", "flashinfer.kda_decode.recurrent_kda")
    assert defn["inputs"]["initial_state_source"]["shape"] == [
        "source_pool_size",
        "num_v_heads",
        "head_dim",
        "head_dim",
    ]
    assert defn["inputs"]["initial_state_indices"]["shape"] == ["num_sequences"]
    assert defn["axes"]["head_dim"]["value"] == head_dim


def test_recurrent_kda_facades_trace_under_distinct_names():
    """Two public APIs must not share one trace label.

    The ``fi_api`` tag always told them apart, but the name did not, so a
    trace inventory could not attribute a definition to a facade.
    """
    import flashinfer.kda
    import flashinfer.kda_decode

    batch_size, num_q_heads, num_v_heads, head_dim = 4, 8, 16, 128
    q = torch.empty(batch_size, 1, num_q_heads, head_dim, dtype=torch.bfloat16)
    v = torch.empty(batch_size, 1, num_v_heads, head_dim, dtype=torch.bfloat16)
    call = dict(
        q=q,
        k=torch.empty_like(q),
        v=v,
        g=torch.empty_like(v),
        beta=torch.empty(batch_size, 1, num_v_heads, dtype=torch.bfloat16),
    )

    canonical = flashinfer.kda.recurrent_kda.fi_trace(**call)
    deprecated = flashinfer.kda_decode.recurrent_kda.fi_trace(**call)

    assert canonical["name"] == "recurrent_kda_q8_v16_d128"
    assert deprecated["name"] == "recurrent_kda_decode_q8_v16_d128"

    # The canonical facade serves both phases; the decode facade serves one.
    assert "stage:prefill" in canonical["tags"]
    assert "stage:decode" in canonical["tags"]
    assert "stage:prefill" not in deprecated["tags"]
    assert "stage:decode" in deprecated["tags"]


def test_ssd_combined_trace_dispatch_exposes_exact_finite_matrix():
    from flashinfer.trace.templates.mamba import ssd_combined_trace_dispatch

    templates = ssd_combined_trace_dispatch.templates
    assert len(templates) == 84
    assert len({id(template) for template in templates}) == 84
    # A final-state pool (varlen_slots / varlen_fslots) is written only when
    # final states are returned. A slot schema names its state dtype and its
    # seq_idx dtype; the dense names carry neither.
    assert {template.name_prefix for template in templates} == {
        f"ssd_combined_{mode}_d_{d_layout}_{final_suffix}"
        for mode in (
            "batched",
            "varlen",
            *(
                f"{slots}_{state}_sidx_{seq_idx}"
                for slots in ("varlen_islots", "varlen_slots", "varlen_fslots")
                for state in ("bf16", "f16", "f32")
                for seq_idx in ("i32", "i64")
            ),
        )
        for d_layout in ("none", "vector", "matrix")
        for final_suffix in ("no_final", "final")
        if final_suffix == "final"
        or not mode.startswith(("varlen_slots_", "varlen_fslots_"))
    }


@pytest.mark.parametrize(
    ("mode", "d_layout", "return_final_states"),
    [
        (mode, d_layout, return_final_states)
        for mode in ("batched", "varlen")
        for d_layout in ("none", "vector", "matrix")
        for return_final_states in (False, True)
    ],
)
def test_ssd_combined_fi_trace_exact_variants_are_json_finite(
    mode,
    d_layout,
    return_final_states,
):
    module = __import__(
        "flashinfer.mamba.ssd_combined",
        fromlist=["ssd_combined_fwd"],
    )
    batch_size, seqlen, nheads, headdim, ngroups, dstate = 2, 128, 8, 64, 8, 128
    kwargs = {
        "x": torch.empty(batch_size, seqlen, nheads, headdim, dtype=torch.bfloat16),
        "dt": torch.empty(batch_size, seqlen, nheads, dtype=torch.float32),
        "A": torch.empty(nheads, dtype=torch.float32),
        "B": torch.empty(batch_size, seqlen, ngroups, dstate, dtype=torch.bfloat16),
        "C": torch.empty(batch_size, seqlen, ngroups, dstate, dtype=torch.bfloat16),
        "dt_limit": (0.0, float("inf")),
        "return_final_states": return_final_states,
    }
    if d_layout == "vector":
        kwargs["D"] = torch.empty(nheads, dtype=torch.bfloat16)
        # Caller-owned output storage is token-major, like the returned out.
        kwargs["out"] = torch.empty(
            batch_size, seqlen, nheads, headdim, dtype=torch.bfloat16
        )
    elif d_layout == "matrix":
        kwargs["D"] = torch.empty(nheads, headdim, dtype=torch.bfloat16)

    expected_state_dtype = "bfloat16"
    if mode == "varlen":
        num_sequences, num_logical_chunks = 3, 4
        kwargs.update(
            initial_states=torch.empty(
                num_sequences,
                nheads,
                headdim,
                dstate,
                dtype=torch.float16,
            ),
            seq_idx=torch.empty(batch_size, seqlen, dtype=torch.int32),
            chunk_indices=torch.empty(num_logical_chunks, dtype=torch.int32),
            chunk_offsets=torch.empty(num_logical_chunks, dtype=torch.int32),
            seq_chunk_cumsum=torch.empty(num_sequences + 1, dtype=torch.int32),
        )
        expected_state_dtype = "float16"
    elif d_layout == "matrix" and return_final_states:
        kwargs.update(
            checkpoint_token_indices=torch.empty(batch_size, dtype=torch.int32),
            checkpoint_state_slots=torch.empty(batch_size, dtype=torch.int32),
            checkpoint_states=torch.empty(
                2, nheads, headdim, dstate, dtype=torch.float16
            ),
        )
        expected_state_dtype = "float16"

    definition = module.ssd_combined_fwd.fi_trace(**kwargs)

    final_suffix = "final" if return_final_states else "no_final"
    assert definition["name"].startswith(
        f"ssd_combined_{mode}_d_{d_layout}_{final_suffix}_"
    )
    assert ("D" in definition["inputs"]) == (d_layout != "none")
    assert ("seq_idx" in definition["inputs"]) == (mode == "varlen")
    assert definition["inputs"]["out"]["optional"] is True
    assert definition["inputs"]["out"]["shape"] == [
        "batch_size",
        "seqlen",
        "nheads",
        "headdim",
    ]
    assert definition["inputs"]["out"]["dtype"] == "bfloat16"
    assert "nchunks" not in definition["axes"]
    # Dense state tensors stay optional inputs.
    assert definition["inputs"]["initial_states"]["optional"] is True
    assert definition["inputs"]["final_states"]["optional"] is True
    assert "param" not in definition["outputs"]["out"]
    assert definition["outputs"]["checkpoint_states"]["optional"] is True
    assert definition["outputs"]["checkpoint_states"]["param"] == "checkpoint_states"
    assert ("seq_chunk_cumsum" in definition["outputs"]) == (mode == "varlen")
    if mode == "varlen":
        assert definition["outputs"]["seq_chunk_cumsum"]["optional"] is True
        assert definition["outputs"]["seq_chunk_cumsum"]["param"] == "seq_chunk_cumsum"
    assert ("final_states" in definition["outputs"]) == return_final_states
    # The base revision's positional destination order; the API's
    # (out, final_states) tuple binds by name.
    assert list(definition["outputs"]) == [
        "out",
        "checkpoint_states",
        *(["seq_chunk_cumsum"] if mode == "varlen" else []),
        *(["final_states"] if return_final_states else []),
    ]
    if return_final_states:
        assert definition["outputs"]["final_states"]["dtype"] == expected_state_dtype
        assert definition["outputs"]["final_states"]["param"] == "final_states"
    json.dumps(definition, allow_nan=False)


@pytest.mark.parametrize(
    ("initial_pool", "final_pool", "return_final_states", "null_slot_id"),
    (
        (True, True, True, 0),
        (True, False, False, 0),
        # A dense state side requires null_slot_id=-1.
        (True, False, True, -1),
        (False, True, True, -1),
    ),
    ids=("both_pools", "initial_pool_no_final", "initial_pool", "final_pool"),
)
@pytest.mark.parametrize("d_layout", ("none", "vector", "matrix"))
def test_ssd_combined_fi_trace_state_slot_pools(
    d_layout, initial_pool, final_pool, return_final_states, null_slot_id
):
    """A call reading or writing states through slot vectors traces a packed
    varlen slot schema: a state tensor given with its slot vector (a strided
    column here) is a required pool with its own row axis, the other state
    side keeps one optional row per sequence (a returned dense final state is
    allocated unless the caller gives final_states, not written into a caller
    pool), the flags have one entry per sequence, ``null_slot_id`` is an int32
    scalar (-1 when a state side is dense, as the API requires) and the
    checkpoint pool has its own row axis."""

    module = __import__(
        "flashinfer.mamba.ssd_combined",
        fromlist=["ssd_combined_fwd"],
    )
    seqlen, nheads, headdim, ngroups, dstate = 256, 8, 64, 8, 128
    num_sequences, initial_rows, final_rows = 3, 7, 5
    state_shape = (nheads, headdim, dstate)
    kwargs = {
        "x": torch.empty(1, seqlen, nheads, headdim, dtype=torch.bfloat16),
        "dt": torch.empty(1, seqlen, nheads, dtype=torch.float32),
        "A": torch.empty(nheads, dtype=torch.float32),
        "B": torch.empty(1, seqlen, ngroups, dstate, dtype=torch.bfloat16),
        "C": torch.empty(1, seqlen, ngroups, dstate, dtype=torch.bfloat16),
        "dt_limit": (0.0, float("inf")),
        "cu_seqlens": torch.tensor([0, 100, 200, seqlen], dtype=torch.int32),
        "null_slot_id": null_slot_id,
        "checkpoint_token_indices": torch.tensor([50, -1, 210], dtype=torch.int32),
        "checkpoint_state_slots": torch.tensor([5, 0, 6], dtype=torch.int32),
        "checkpoint_states": torch.empty(
            initial_rows, *state_shape, dtype=torch.float16
        ),
        "return_final_states": return_final_states,
    }
    if initial_pool:
        kwargs.update(
            initial_states=torch.empty(initial_rows, *state_shape, dtype=torch.float16),
            initial_state_slots=torch.tensor(
                [[4, 9], [-1, 9], [0, 9]], dtype=torch.int32
            )[:, 0],
            initial_state_flags=torch.tensor([True, False, True]),
        )
    else:
        kwargs["initial_states"] = torch.empty(
            num_sequences, *state_shape, dtype=torch.float16
        )
    if final_pool:
        kwargs.update(
            final_states=torch.empty(final_rows, *state_shape, dtype=torch.float16),
            final_state_slots=torch.tensor([1, 3, -1], dtype=torch.int32),
        )
    if d_layout == "vector":
        kwargs["D"] = torch.empty(nheads, dtype=torch.bfloat16)
    elif d_layout == "matrix":
        kwargs["D"] = torch.empty(nheads, headdim, dtype=torch.bfloat16)

    definition = module.ssd_combined_fwd.fi_trace(**kwargs)

    modes = {
        (True, True): "varlen_slots",
        (True, False): "varlen_islots",
        (False, True): "varlen_fslots",
    }
    mode = modes[initial_pool, final_pool]
    final_suffix = "final" if return_final_states else "no_final"
    assert definition["name"].startswith(
        f"ssd_combined_{mode}_f16_sidx_i64_d_{d_layout}_{final_suffix}_"
    )
    axes = definition["axes"]
    assert axes["cu_seqlens_size"]["type"] == "var"
    assert ("initial_state_rows" in axes) == initial_pool
    assert ("final_state_rows" in axes) == final_pool
    inputs = definition["inputs"]
    pool_axes = ["nheads", "headdim", "dstate"]
    initial_axis = "initial_state_rows" if initial_pool else "num_sequences"
    final_axis = "final_state_rows" if final_pool else "num_sequences"
    assert inputs["initial_states"]["shape"] == [initial_axis, *pool_axes]
    assert inputs["final_states"]["shape"] == [final_axis, *pool_axes]
    # A slot vector requires its pool.
    assert inputs["initial_states"].get("optional", False) is (not initial_pool)
    assert inputs["final_states"].get("optional", False) is (not final_pool)
    assert inputs["out"]["shape"] == ["batch_size", "seqlen", "nheads", "headdim"]
    for name, pool in (
        ("initial_state_slots", initial_pool),
        ("final_state_slots", final_pool),
    ):
        assert (name in inputs) == pool, name
        if pool:
            assert inputs[name]["shape"] == ["num_sequences"], name
            assert inputs[name]["dtype"] == "int32", name
            assert inputs[name]["optional"] is True, name
    # The flags gate reads of initial pool rows only.
    assert ("initial_state_flags" in inputs) == initial_pool
    if initial_pool:
        assert inputs["initial_state_flags"]["shape"] == ["num_sequences"]
        # The caller's bool flags are traced as their uint8 view.
        assert inputs["initial_state_flags"]["dtype"] == "uint8"
        assert inputs["initial_state_flags"]["optional"] is True
    assert inputs["null_slot_id"]["dtype"] == "int32"
    assert inputs["null_slot_id"]["optional"] is True
    assert inputs["checkpoint_states"]["shape"] == ["num_checkpoints", *pool_axes]
    assert "null_slot_id" in inputs["checkpoint_state_slots"].get("description", "")
    assert inputs["cu_seqlens"]["shape"] == ["cu_seqlens_size"]
    assert inputs["cu_seqlens"]["dtype"] == "int32"
    for name in ("cu_seqlens", "seq_idx", "chunk_indices", "chunk_offsets"):
        assert inputs[name]["optional"] is True, name
    assert ("final_states" in definition["outputs"]) == return_final_states
    # The dense positional destination order; the API's (out, final_states)
    # tuple binds by name.
    assert list(definition["outputs"]) == [
        "out",
        "checkpoint_states",
        "seq_chunk_cumsum",
        *(["final_states"] if return_final_states else []),
    ]
    # The cu_seqlens form runs the int64 seq_idx runner.
    assert inputs["seq_idx"]["dtype"] == "int64"
    if return_final_states:
        final = definition["outputs"]["final_states"]
        assert final["shape"] == [final_axis, *pool_axes]
        assert final["dtype"] == "float16"
        # The caller's pool, or the caller's dense [num_sequences, ...]
        # final_states when given (else a fresh tensor is returned).
        assert final["param"] == "final_states"
    json.dumps(definition, allow_nan=False)


def test_ssd_combined_fi_trace_state_slots_unaligned_seqlen():
    """The slot schemas (Cake only) take any positive sequence length: no
    ``seqlen % chunk_size`` constraint, unlike the dense schemas, which
    keep it."""

    module = __import__(
        "flashinfer.mamba.ssd_combined",
        fromlist=["ssd_combined_fwd"],
    )
    seqlen, nheads, headdim, ngroups, dstate = 130, 8, 64, 8, 128
    tensors = {
        "x": torch.empty(1, seqlen, nheads, headdim, dtype=torch.bfloat16),
        "dt": torch.empty(1, seqlen, nheads, dtype=torch.float32),
        "A": torch.empty(nheads, dtype=torch.float32),
        "B": torch.empty(1, seqlen, ngroups, dstate, dtype=torch.bfloat16),
        "C": torch.empty(1, seqlen, ngroups, dstate, dtype=torch.bfloat16),
        "dt_limit": (0.0, float("inf")),
    }
    pool = torch.empty(4, nheads, headdim, dstate, dtype=torch.bfloat16)
    definition = module.ssd_combined_fwd.fi_trace(
        **tensors,
        cu_seqlens=torch.tensor([0, seqlen], dtype=torch.int32),
        initial_states=pool,
        initial_state_slots=torch.tensor([2], dtype=torch.int32),
        final_states=pool,
        final_state_slots=torch.tensor([2], dtype=torch.int32),
    )
    assert definition["name"].startswith(
        "ssd_combined_varlen_slots_bf16_sidx_i64_d_none_final_"
    )
    assert definition["axes"]["seqlen"]["type"] == "var"
    assert definition["axes"]["chunk_size"]["value"] == 128
    assert "seqlen % chunk_size == 0" not in definition["constraints"]
    for constraint in (
        "nheads % ngroups == 0",
        "chunk_size == 128",
        "headdim == 64",
        "dstate == 128",
    ):
        assert constraint in definition["constraints"], constraint
    json.dumps(definition, allow_nan=False)

    dense = module.ssd_combined_fwd.fi_trace(**tensors)
    assert dense["name"].startswith("ssd_combined_batched_d_none_final_")
    assert "seqlen % chunk_size == 0" in dense["constraints"]


def test_packed_kda_decode_fi_trace_resolves_singleton_without_output():
    import flashinfer.kda_decode

    batch_size, num_heads, head_dim = 4, 12, 128
    hidden_size = num_heads * head_dim
    defn = flashinfer.kda_decode.packed_kda_decode.fi_trace(
        mixed_qkv=torch.empty(batch_size, 3 * hidden_size, dtype=torch.bfloat16),
        raw_gate=torch.empty(batch_size, hidden_size, dtype=torch.bfloat16),
        raw_beta=torch.empty(batch_size, num_heads, dtype=torch.bfloat16),
        A_log=torch.empty(num_heads, dtype=torch.float32),
        dt_bias=torch.empty(hidden_size, dtype=torch.float32),
        state=torch.empty(
            batch_size, num_heads, head_dim, head_dim, dtype=torch.bfloat16
        ),
        state_indices=torch.arange(batch_size, dtype=torch.int32),
    )

    _check_defn(defn, "kda", "flashinfer.kda_decode.packed_kda_decode")
    assert defn["name"] == "packed_kda_decode_h12_d128"
    assert defn["axes"]["singleton"] == {
        "type": "const",
        "value": 1,
        "description": "Fixed single-token output dimension.",
    }
    assert defn["outputs"]["output"]["shape"] == [
        "batch_size",
        "singleton",
        "num_heads",
        "head_dim",
    ]


# ---------------------------------------------------------------------------
# rmsnorm
# ---------------------------------------------------------------------------


def test_rmsnorm_fi_trace():
    import flashinfer.norm

    hidden = torch.randn(32, 4096, dtype=torch.bfloat16)
    weight = torch.ones(4096, dtype=torch.bfloat16)

    # Access via the function attribute
    defn = flashinfer.norm.rmsnorm.fi_trace(input=hidden, weight=weight)
    _check_defn(defn, "rmsnorm", "flashinfer.norm.rmsnorm")

    axes = defn["axes"]
    assert axes["batch_size"]["type"] == "var"
    assert axes["hidden_size"]["type"] == "const"
    assert axes["hidden_size"]["value"] == 4096

    assert defn["inputs"]["hidden_states"]["shape"] == ["batch_size", "hidden_size"]
    assert defn["inputs"]["weight"]["shape"] == ["hidden_size"]
    assert defn["outputs"]["output"]["shape"] == ["batch_size", "hidden_size"]
    assert defn["outputs"]["output"]["dtype"] == "bfloat16"
    assert "check" in defn
    assert "def _norm_check" in defn["check"]


def test_rmsnorm_fi_trace_via_helper():
    import flashinfer.norm

    hidden = torch.randn(16, 7168, dtype=torch.bfloat16)
    weight = torch.ones(7168, dtype=torch.bfloat16)

    defn = fi_trace(flashinfer.norm.rmsnorm, input=hidden, weight=weight)
    _check_defn(defn, "rmsnorm", "flashinfer.norm.rmsnorm")
    assert defn["axes"]["hidden_size"]["value"] == 7168


def test_fused_add_rmsnorm_fi_trace():
    import flashinfer.norm

    x = torch.randn(8, 5120, dtype=torch.bfloat16)
    res = torch.randn(8, 5120, dtype=torch.bfloat16)
    weight = torch.ones(5120, dtype=torch.bfloat16)

    defn = flashinfer.norm.fused_add_rmsnorm.fi_trace(
        input=x, residual=res, weight=weight
    )
    _check_defn(defn, "rmsnorm", "flashinfer.norm.fused_add_rmsnorm")
    assert defn["axes"]["hidden_size"]["value"] == 5120
    assert "residual" in defn["inputs"]
    assert "residual" in defn["outputs"]


def test_gated_residual_rmsnorm_fi_trace():
    import flashinfer.norm

    branch = torch.empty(2, 8192, dtype=torch.bfloat16)
    residual = torch.empty(2, 8192, dtype=torch.float32)
    weight = torch.empty(8192, dtype=torch.bfloat16)
    gate = torch.empty(8192, dtype=torch.float32)
    defn = flashinfer.norm.gated_residual_rmsnorm.fi_trace(
        branch=branch,
        residual=residual,
        weight=weight,
        alpha=gate,
        beta=gate,
        eps=1e-6,
        gain_center=1.0,
    )
    _check_defn(
        defn, "gated_residual_rmsnorm", "flashinfer.norm.gated_residual_rmsnorm"
    )
    assert defn["axes"]["hidden_size"]["value"] == 8192
    assert defn["outputs"]["output"]["dtype"] == "float32"


@pytest.mark.parametrize("post_input_scale", [False, True])
@pytest.mark.parametrize("alpha", [None, 1.0, 0.5])
def test_gated_residual_next_rmsnorm_fi_trace(post_input_scale, alpha):
    import flashinfer.norm

    branch = torch.empty(2, 8192, dtype=torch.bfloat16)
    residual = torch.empty(2, 8192, dtype=torch.float32)
    next_weight = torch.empty(8192, dtype=torch.bfloat16)
    gate = torch.empty(8192, dtype=torch.float32)
    kwargs = {}
    if post_input_scale:
        kwargs = {"post_weight": next_weight, "post_gain_center": 1.0}
    defn = flashinfer.norm.gated_residual_next_rmsnorm.fi_trace(
        branch=branch,
        residual=residual,
        next_weight=next_weight,
        alpha=gate if alpha is None else alpha,
        beta=gate,
        post_eps=1e-8,
        next_eps=1e-5,
        next_gain_center=1.0,
        **kwargs,
    )
    _check_defn(
        defn,
        "gated_residual_next_rmsnorm",
        "flashinfer.norm.gated_residual_next_rmsnorm",
    )
    assert defn["axes"]["hidden_size"]["value"] == 8192
    assert defn["outputs"]["residual_out"]["dtype"] == "float32"
    assert defn["outputs"]["ffn_input"]["dtype"] == "bfloat16"
    if alpha is not None:
        assert defn["inputs"]["alpha"] == {"shape": None, "dtype": "float32"}
        assert defn["name"] == "gated_residual_next_rmsnorm_scalar_alpha_h8192"
    if post_input_scale:
        assert defn["inputs"]["post_weight"]["dtype"] == "bfloat16"


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_gated_residual_next_rmsnorm_scalar_init_standalone(alpha):
    from flashinfer.norm import gated_residual_next_rmsnorm

    inputs = gated_residual_next_rmsnorm.fi_init(num_rows=2, alpha=alpha, device="cpu")
    assert inputs["alpha"] == alpha
    defn = gated_residual_next_rmsnorm.fi_trace(**inputs)
    namespace = {}
    exec(defn["init"], namespace)
    restored = namespace["_gated_residual_next_rmsnorm_scalar_init"](
        num_rows=2, alpha=alpha, device="cpu"
    )
    assert restored["alpha"] == alpha
    assert gated_residual_next_rmsnorm.fi_trace(**restored) == defn


def test_rmsnorm_sigmoid_gate_fi_trace():
    import flashinfer.norm

    x = torch.empty(2, 32, 64, dtype=torch.bfloat16)
    gate = torch.empty_like(x)
    defn = flashinfer.norm.rmsnorm_sigmoid_gate.fi_trace(input=x, gate=gate, eps=1e-5)
    _check_defn(defn, "rmsnorm_sigmoid_gate", "flashinfer.norm.rmsnorm_sigmoid_gate")
    assert defn["axes"]["head_dim"]["value"] == 64
    assert defn["outputs"]["output"]["dtype"] == "bfloat16"


@pytest.mark.parametrize("expert_weights_dtype", [torch.bfloat16, torch.float32])
def test_tp_moe_finalize_rmsnorm_fi_trace(expert_weights_dtype):
    import flashinfer.comm

    if not hasattr(flashinfer.comm, "tp_moe_finalize_rmsnorm"):
        pytest.skip("TP MoE finalize dependencies are unavailable")
    gemm2_permuted = torch.empty(19, 4128, dtype=torch.bfloat16)
    expert_weights = torch.empty(2, 8, dtype=expert_weights_dtype)
    expanded_idx_to_permuted_idx = torch.empty(2, 8, dtype=torch.int32)
    norm_weight = torch.empty(4096, dtype=torch.bfloat16)
    output = torch.empty(2, 4096, dtype=torch.bfloat16)
    defn = flashinfer.comm.tp_moe_finalize_rmsnorm.fi_trace(
        gemm2_permuted=gemm2_permuted,
        expert_weights=expert_weights,
        expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        norm_weight=norm_weight,
        output=output,
        eps=1e-8,
        gain_center=1.0,
        weight_before_norm=True,
    )
    _check_defn(
        defn,
        "tp_moe_finalize_rmsnorm",
        "flashinfer.comm.tp_moe_finalize_rmsnorm",
    )
    assert defn["axes"]["num_experts"]["value"] == 8
    assert defn["axes"]["hidden_size"]["value"] == 4096
    assert defn["axes"]["hidden_size_padded"]["value"] == 4128
    assert defn["inputs"]["expert_weights"]["dtype"] == str(
        expert_weights_dtype
    ).removeprefix("torch.")


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


def test_top_k_sampling_fi_trace():
    import flashinfer.sampling

    probs = torch.rand(64, 128256, dtype=torch.float32)
    top_k = torch.full((64,), 50, dtype=torch.int32)

    defn = flashinfer.sampling.top_k_sampling_from_probs.fi_trace(
        probs=probs, top_k=top_k
    )
    _check_defn(defn, "sampling", "top_k_sampling_from_probs")
    assert defn["axes"]["vocab_size"]["value"] == 128256
    assert defn["inputs"]["probs"]["shape"] == ["batch_size", "vocab_size"]
    assert defn["outputs"]["samples"]["dtype"] == "int64"


def test_top_p_sampling_fi_trace():
    import flashinfer.sampling

    probs = torch.rand(32, 151936, dtype=torch.float32)
    top_p = torch.full((32,), 0.9, dtype=torch.float32)

    defn = flashinfer.sampling.top_p_sampling_from_probs.fi_trace(
        probs=probs, top_p=top_p
    )
    _check_defn(defn, "sampling", "top_p_sampling_from_probs")
    assert defn["axes"]["vocab_size"]["value"] == 151936


def test_top_k_top_p_sampling_fi_trace():
    import flashinfer.sampling

    probs = torch.rand(16, 129280, dtype=torch.float32)
    top_k = torch.full((16,), 100, dtype=torch.int32)
    top_p = torch.full((16,), 0.9, dtype=torch.float32)

    defn = flashinfer.sampling.top_k_top_p_sampling_from_probs.fi_trace(
        probs=probs, top_k=top_k, top_p=top_p
    )
    _check_defn(defn, "sampling", "top_k_top_p_sampling_from_probs")
    assert defn["axes"]["vocab_size"]["value"] == 129280
    assert "top_k" in defn["inputs"]
    assert "top_p" in defn["inputs"]


# ---------------------------------------------------------------------------
# gemm
# ---------------------------------------------------------------------------


def test_mm_bf16_fi_trace():
    import flashinfer.gemm

    a = torch.randn(128, 4096, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, dtype=torch.bfloat16)

    defn = flashinfer.gemm.mm_bf16.fi_trace(a=a, b=b)
    _check_defn(defn, "gemm_bf16", "mm_bf16")
    assert defn["axes"]["N"]["value"] == 4096
    assert defn["axes"]["K"]["value"] == 4096
    assert defn["axes"]["M"]["type"] == "var"
    assert defn["inputs"]["A"]["shape"] == ["M", "K"]
    assert defn["inputs"]["B"]["shape"] == ["K", "N"]
    assert defn["outputs"]["C"]["shape"] == ["M", "N"]


def test_mm_tf32_fi_trace_output_dtype_and_reference():
    """C's dtype is the given ``out``'s, and fp32 without one whatever A's dtype. The reference takes a bf16 A (the result
    of its fp32 copy) and reads both operands as TF32, rounding ties to even."""
    from flashinfer.trace.templates.gemm import mm_tf32_trace

    a, b = torch.randn(16, 256), torch.randn(64, 256).T
    out16 = torch.empty(16, 64, dtype=torch.bfloat16)
    for kwargs, dtype in (
        (dict(a=a, b=b), "float32"),
        (dict(a=a.bfloat16(), b=b, batch_invariant=True), "float32"),
        (dict(a=a, b=b, out=out16, batch_invariant=True), "bfloat16"),
    ):
        defn = flashinfer.mm_tf32.fi_trace(**kwargs)
        _check_defn(defn, "gemm_tf32", "mm_tf32")
        assert defn["outputs"]["C"]["dtype"] == dtype
    ref = mm_tf32_trace.reference(a.bfloat16(), b)
    assert ref.dtype == torch.float32
    assert torch.equal(ref, mm_tf32_trace.reference(a.bfloat16().float(), b))
    u = 2.0**-11  # half a TF32 ulp at 1
    ties = torch.tensor([[1 + u], [1 + 3 * u], [-(1 + 3 * u)]])
    even = torch.tensor([[1.0], [1 + 4 * u], [-(1 + 4 * u)]])
    assert torch.equal(mm_tf32_trace.reference(ties, torch.ones(1, 1)), even)


def test_mxfp8_trace_uses_physical_scale_buffer_shapes():
    batch_size, m, n, k = 2, 3, 5, 32
    a_scale_size = _mxfp8_scale_buffer_size(m, k)
    b_scale_size = _mxfp8_scale_buffer_size(n, k)

    a = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
    weight = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
    a_descale = torch.full((a_scale_size,), 127, dtype=torch.uint8)
    b_descale = torch.full((b_scale_size,), 127, dtype=torch.uint8)
    mm_defn = mm_mxfp8_trace.build_fi_trace_fn("flashinfer.gemm.mm_mxfp8")(
        a=a,
        b=weight.T,
        a_descale=a_descale,
        b_descale=b_descale,
    )

    assert mm_defn["inputs"]["a_descale"]["shape"] == ["A_scale_size"]
    assert mm_defn["inputs"]["b_descale"]["shape"] == ["B_scale_size"]
    assert mm_defn["axes"]["A_scale_size"]["type"] == "var"
    assert mm_defn["axes"]["B_scale_size"]["value"] == b_scale_size

    batched_a = a.unsqueeze(0).expand(batch_size, -1, -1)
    batched_weight = weight.unsqueeze(0).expand(batch_size, -1, -1)
    batched_a_scale = a_descale.repeat(batch_size)
    batched_b_scale = b_descale.repeat(batch_size)
    bmm_defn = bmm_mxfp8_trace.build_fi_trace_fn("flashinfer.gemm.bmm_mxfp8")(
        A=batched_a,
        B=batched_weight.transpose(-2, -1),
        A_scale=batched_a_scale,
        B_scale=batched_b_scale,
        dtype=torch.bfloat16,
    )

    assert bmm_defn["inputs"]["A_scale"]["shape"] == ["A_scale_size"]
    assert bmm_defn["inputs"]["B_scale"]["shape"] == ["B_scale_size"]
    assert bmm_defn["axes"]["A_scale_size"]["type"] == "var"
    assert bmm_defn["axes"]["B_scale_size"]["type"] == "var"


def test_mxfp8_trace_references_are_self_contained():
    m, n, k = 1, 1, 32
    scale_size = _mxfp8_scale_buffer_size(m, k)
    a = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
    weight = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
    scale = torch.full((scale_size,), 127, dtype=torch.uint8)
    mm_defn = mm_mxfp8_trace.build_fi_trace_fn("flashinfer.gemm.mm_mxfp8")(
        a=a,
        b=weight.T,
        a_descale=scale,
        b_descale=scale,
    )
    mm_namespace: dict[str, object] = {}
    exec(mm_defn["reference"], mm_namespace)
    mm_reference = cast(
        Callable[..., torch.Tensor], mm_namespace["_mm_mxfp8_reference"]
    )
    assert mm_reference(a, weight.T, scale, scale).shape == (m, n)

    batch_size = 2
    batched_a = a.unsqueeze(0).expand(batch_size, -1, -1)
    batched_weight = weight.unsqueeze(0).expand(batch_size, -1, -1)
    batched_scale = scale.repeat(batch_size)
    bmm_defn = bmm_mxfp8_trace.build_fi_trace_fn("flashinfer.gemm.bmm_mxfp8")(
        A=batched_a,
        B=batched_weight.transpose(-2, -1),
        A_scale=batched_scale,
        B_scale=batched_scale,
        dtype=torch.bfloat16,
    )
    bmm_namespace: dict[str, object] = {}
    exec(bmm_defn["reference"], bmm_namespace)
    bmm_reference = cast(
        Callable[..., torch.Tensor], bmm_namespace["_bmm_mxfp8_reference"]
    )
    assert bmm_reference(
        batched_a,
        batched_weight.transpose(-2, -1),
        batched_scale,
        batched_scale,
        torch.bfloat16,
    ).shape == (batch_size, m, n)


def test_bmm_mxfp8_trace_init_quantizes_each_batch(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[tuple[int, ...]] = []

    def fake_mxfp8_quantize(
        input: torch.Tensor,
        is_sf_swizzled_layout: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert is_sf_swizzled_layout
        calls.append(tuple(input.shape))
        scale_size = _mxfp8_scale_buffer_size(input.shape[0], input.shape[1])
        value = torch.zeros(input.shape, dtype=torch.float8_e4m3fn)
        scale = torch.full((scale_size,), 127, dtype=torch.uint8)
        return value, scale

    monkeypatch.setattr(flashinfer, "mxfp8_quantize", fake_mxfp8_quantize)
    init = cast(Callable[..., dict[str, object]], bmm_mxfp8_trace.init)
    inputs = init(
        batch_size=2,
        M=3,
        N=5,
        K=32,
        A_scale_size=0,
        B_scale_size=0,
        device="cpu",
    )

    assert tuple(calls) == ((3, 32), (3, 32), (5, 32), (5, 32))
    assert cast(torch.Tensor, inputs["A_scale"]).shape == (1024,)
    assert cast(torch.Tensor, inputs["B_scale"]).shape == (1024,)
    assert cast(torch.Tensor, inputs["B"]).stride(-2) == 1
    assert inputs["dtype"] is torch.bfloat16


# ---------------------------------------------------------------------------
# quantization
# ---------------------------------------------------------------------------


def test_nvfp4_kv_dequantize_paged_fi_trace():
    import flashinfer

    batch_size = 2
    max_seq_len = 7
    num_pages = 8
    page_size = 4
    num_heads = 2
    k_head_dim = 64
    v_head_dim = 128

    for kv_layout in ("NHD", "HND"):
        if kv_layout == "NHD":
            k_cache_shape = (num_pages, page_size, num_heads, k_head_dim // 2)
            v_cache_shape = (num_pages, page_size, num_heads, v_head_dim // 2)
            k_scale_shape = (num_pages, page_size, num_heads, k_head_dim // 16)
            v_scale_shape = (num_pages, page_size, num_heads, v_head_dim // 16)
            expected_cache_shape = [
                "num_pages",
                "page_size",
                "num_heads",
                "k_packed_dim",
            ]
            expected_name = "nvfp4_kv_dequantize_paged"
            expected_init_name = "_nvfp4_kv_dequantize_paged_nhd_init"
        else:
            k_cache_shape = (num_pages, num_heads, page_size, k_head_dim // 2)
            v_cache_shape = (num_pages, num_heads, page_size, v_head_dim // 2)
            k_scale_shape = (num_pages, num_heads, page_size, k_head_dim // 16)
            v_scale_shape = (num_pages, num_heads, page_size, v_head_dim // 16)
            expected_cache_shape = [
                "num_pages",
                "num_heads",
                "page_size",
                "k_packed_dim",
            ]
            expected_name = "nvfp4_kv_dequantize_paged_hnd"
            expected_init_name = "_nvfp4_kv_dequantize_paged_hnd_init"

        k_cache = torch.empty(k_cache_shape, dtype=torch.uint8)
        v_cache = torch.empty(v_cache_shape, dtype=torch.uint8)
        k_scales = torch.empty(k_scale_shape, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        v_scales = torch.empty(v_scale_shape, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        block_tables = torch.zeros(batch_size, 2, dtype=torch.int32)
        seq_lens = torch.full((batch_size,), max_seq_len, dtype=torch.int32)
        k_scale = torch.ones(1, dtype=torch.float32)
        v_scale = torch.ones(1, dtype=torch.float32)
        output_k = torch.empty(
            batch_size, max_seq_len, num_heads, k_head_dim, dtype=torch.bfloat16
        )
        output_v = torch.empty(
            batch_size, max_seq_len, num_heads, v_head_dim, dtype=torch.bfloat16
        )

        defn = flashinfer.nvfp4_kv_dequantize_paged.fi_trace(
            paged_kv_cache=(k_cache, v_cache),
            kv_cache_sf=(k_scales, v_scales),
            block_tables=block_tables,
            seq_lens=seq_lens,
            k_scale=k_scale,
            v_scale=v_scale,
            output_k=output_k,
            output_v=output_v,
            kv_layout=kv_layout,
        )
        _check_defn(defn, "dequantize_fp4", "nvfp4_kv_dequantize_paged")
        assert defn["name"].startswith(expected_name)
        axes = defn["axes"]
        assert axes["num_heads"]["value"] == num_heads
        assert axes["k_head_dim"]["value"] == k_head_dim
        assert axes["v_head_dim"]["value"] == v_head_dim
        assert axes["page_size"]["value"] == page_size
        assert axes["batch_size"]["type"] == "var"

        assert defn["inputs"]["paged_k_cache"]["shape"] == expected_cache_shape
        assert defn["outputs"]["output_k"]["dtype"] == "bfloat16"
        assert "block_table_stride * page_size >= max_seq_len" in defn["constraints"]
        assert "init" in defn

        init_namespace = {}
        exec(defn["init"], init_namespace)
        dumped_init = init_namespace[expected_init_name]
        dumped_init_inputs = dumped_init(
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            num_heads=num_heads,
            k_head_dim=k_head_dim,
            v_head_dim=v_head_dim,
            num_pages=num_pages,
            page_size=page_size,
            device="cpu",
        )
        dumped_init_k_cache, dumped_init_v_cache = dumped_init_inputs["paged_kv_cache"]
        dumped_init_k_scales, dumped_init_v_scales = dumped_init_inputs["kv_cache_sf"]
        assert dumped_init_inputs["kv_layout"] == kv_layout
        assert dumped_init_k_cache.shape == k_cache_shape
        assert dumped_init_v_cache.shape == v_cache_shape
        assert dumped_init_k_scales.shape == k_scale_shape
        assert dumped_init_v_scales.shape == v_scale_shape

        init_inputs = flashinfer.nvfp4_kv_dequantize_paged.fi_init(
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            num_heads=num_heads,
            k_head_dim=k_head_dim,
            v_head_dim=v_head_dim,
            num_pages=num_pages,
            page_size=page_size,
            kv_layout=kv_layout,
            device="cpu",
        )
        init_k_cache, init_v_cache = init_inputs["paged_kv_cache"]
        init_k_scales, init_v_scales = init_inputs["kv_cache_sf"]
        assert init_inputs["kv_layout"] == kv_layout
        assert init_k_cache.shape == k_cache_shape
        assert init_v_cache.shape == v_cache_shape
        assert init_k_scales.shape == k_scale_shape
        assert init_v_scales.shape == v_scale_shape


# ---------------------------------------------------------------------------
# GQA paged decode
# ---------------------------------------------------------------------------


def test_gqa_paged_decode_fi_trace():
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

    batch_size = 32
    num_qo_heads = 32
    num_kv_heads = 8
    head_dim = 128
    num_pages = 512
    page_size = 16

    q = torch.randn(batch_size, num_qo_heads, head_dim, dtype=torch.bfloat16)
    k_cache = torch.randn(
        num_pages, page_size, num_kv_heads, head_dim, dtype=torch.bfloat16
    )
    v_cache = torch.randn(
        num_pages, page_size, num_kv_heads, head_dim, dtype=torch.bfloat16
    )

    defn = BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(
        q=q, paged_kv_cache=(k_cache, v_cache)
    )
    _check_defn(defn, "gqa_paged", "BatchDecodeWithPagedKVCacheWrapper")
    axes = defn["axes"]
    assert axes["num_qo_heads"]["value"] == num_qo_heads
    assert axes["num_kv_heads"]["value"] == num_kv_heads
    assert axes["head_dim"]["value"] == head_dim
    assert axes["page_size"]["value"] == page_size
    assert axes["batch_size"]["type"] == "var"
    assert axes["num_pages"]["type"] == "var"

    assert "k_cache" in defn["inputs"]
    assert "v_cache" in defn["inputs"]
    assert defn["inputs"]["k_cache"]["shape"] == [
        "num_pages",
        "page_size",
        "num_kv_heads",
        "head_dim",
    ]


# ---------------------------------------------------------------------------
# GQA ragged prefill
# ---------------------------------------------------------------------------


def test_gqa_ragged_prefill_fi_trace():
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

    total_q = 256
    total_kv = 512
    num_qo_heads = 32
    num_kv_heads = 8
    head_dim = 128

    q = torch.randn(total_q, num_qo_heads, head_dim, dtype=torch.bfloat16)
    k = torch.randn(total_kv, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v = torch.randn(total_kv, num_kv_heads, head_dim, dtype=torch.bfloat16)

    defn = BatchPrefillWithRaggedKVCacheWrapper.run.fi_trace(q=q, k=k, v=v)
    _check_defn(defn, "gqa_ragged", "BatchPrefillWithRaggedKVCacheWrapper")
    axes = defn["axes"]
    assert axes["num_qo_heads"]["value"] == num_qo_heads
    assert axes["num_kv_heads"]["value"] == num_kv_heads
    assert axes["head_dim"]["value"] == head_dim
    assert axes["total_q"]["type"] == "var"
    assert axes["total_kv"]["type"] == "var"

    assert "constraints" in defn


# ---------------------------------------------------------------------------
# MLA paged
# ---------------------------------------------------------------------------


def test_mla_paged_fi_trace():
    from flashinfer.mla import BatchMLAPagedAttentionWrapper

    batch_size = 16
    num_qo_heads = 16
    head_dim_ckv = 512
    head_dim_kpe = 64
    num_pages = 256
    page_size = 64

    q_nope = torch.randn(batch_size, num_qo_heads, head_dim_ckv, dtype=torch.bfloat16)
    q_pe = torch.randn(batch_size, num_qo_heads, head_dim_kpe, dtype=torch.bfloat16)
    ckv_cache = torch.zeros(
        num_pages, page_size, head_dim_ckv, dtype=torch.float8_e4m3fn
    )
    kpe_cache = torch.zeros(
        num_pages, page_size, head_dim_kpe, dtype=torch.float8_e4m3fn
    )
    ckv_scale_arr = torch.ones(
        num_pages, page_size, head_dim_ckv // 128, dtype=torch.float32
    )

    defn = BatchMLAPagedAttentionWrapper.run.fi_trace(
        q_nope=q_nope,
        q_pe=q_pe,
        ckv_cache=ckv_cache,
        kpe_cache=kpe_cache,
        ckv_scale_arr=ckv_scale_arr,
        kpe_scale=1.0,
    )
    expected_fi_api = "flashinfer.mla._core.BatchMLAPagedAttentionWrapper.run"
    assert f"fi_api:{expected_fi_api}" in defn["tags"]
    _check_defn(defn, "mla_paged", expected_fi_api)
    axes = defn["axes"]
    assert axes["num_qo_heads"]["value"] == num_qo_heads
    assert axes["head_dim_ckv"]["value"] == head_dim_ckv
    assert axes["head_dim_kpe"]["value"] == head_dim_kpe
    assert axes["page_size"]["value"] == page_size
    assert axes["ckv_scale_groups"]["type"] == "var"
    ckv_scale_arr_defn = defn["inputs"]["ckv_scale_arr"]
    assert ckv_scale_arr_defn["shape"] == [
        "num_pages",
        "page_size",
        "ckv_scale_groups",
    ]
    assert ckv_scale_arr_defn["dtype"] == "float32"
    assert ckv_scale_arr_defn["optional"] is True
    assert defn["inputs"]["q_nope"]["shape"] == [
        "batch_size",
        "num_qo_heads",
        "head_dim_ckv",
    ]
    assert defn["inputs"]["q_pe"]["shape"] == [
        "batch_size",
        "num_qo_heads",
        "head_dim_kpe",
    ]
    assert defn["inputs"]["ckv_cache"]["shape"] == [
        "num_pages",
        "page_size",
        "head_dim_ckv",
    ]
    assert defn["inputs"]["kpe_cache"]["shape"] == [
        "num_pages",
        "page_size",
        "head_dim_kpe",
    ]
    assert defn["outputs"]["output"]["shape"] == [
        "batch_size",
        "num_qo_heads",
        "head_dim_ckv",
    ]
    assert defn["outputs"]["lse"]["shape"] == ["batch_size", "num_qo_heads"]


def test_mla_paged_fi_trace_accepts_packed_structural_inputs():
    from flashinfer.mla import BatchMLAPagedAttentionWrapper

    packed_query = torch.empty(2, 4, 11, dtype=torch.bfloat16)
    packed_kv = torch.empty(5, 7, 11, dtype=torch.bfloat16)
    definition = BatchMLAPagedAttentionWrapper.run.fi_trace(
        query=packed_query,
        kv_cache=packed_kv,
        head_dim_ckv=8,
        head_dim_kpe=3,
    )

    assert definition["axes"]["num_qo_heads"]["value"] == 4
    assert definition["axes"]["head_dim_ckv"]["value"] == 8
    assert definition["axes"]["head_dim_kpe"]["value"] == 3
    assert definition["axes"]["page_size"]["value"] == 7
    assert definition["inputs"]["q_nope"]["dtype"] == "bfloat16"
    assert definition["inputs"]["q_pe"]["dtype"] == "bfloat16"


def test_mla_paged_fi_trace_uses_planned_contract_widths():
    from flashinfer.mla import BatchMLAPagedAttentionWrapper
    from flashinfer.mla._batch_mla._contracts import MLAInputContract

    class _PlannedWrapper:
        _input_contract = MLAInputContract(
            lse_mode="none",
            output_dtype=torch.bfloat16,
            output_scale="none",
            scale_mode="default",
            head_dim_ckv=8,
            head_dim_kpe=3,
        )

    definition = BatchMLAPagedAttentionWrapper.run.fi_trace(
        self=_PlannedWrapper(),
        query=torch.empty(2, 4, 11, dtype=torch.bfloat16),
        kv_cache=torch.empty(5, 7, 11, dtype=torch.bfloat16),
    )

    assert definition["axes"]["head_dim_ckv"]["value"] == 8
    assert definition["axes"]["head_dim_kpe"]["value"] == 3


# ---------------------------------------------------------------------------
# GDN decode
# ---------------------------------------------------------------------------


def test_gdn_decode_fi_trace():
    import flashinfer.gdn_decode

    B, H, HV, K = 4, 8, 16, 128

    q = torch.randn(B, 1, H, K, dtype=torch.bfloat16)
    k = torch.randn(B, 1, H, K, dtype=torch.bfloat16)
    v = torch.randn(B, 1, HV, K, dtype=torch.bfloat16)
    state = torch.zeros(B, HV, K, K, dtype=torch.float32)
    A_log = torch.zeros(HV, dtype=torch.float32)
    a = torch.zeros(B, 1, HV, dtype=torch.bfloat16)
    dt_bias = torch.zeros(HV, dtype=torch.float32)
    b = torch.zeros(B, 1, HV, dtype=torch.bfloat16)

    defn = flashinfer.gdn_decode.gated_delta_rule_decode.fi_trace(
        q=q, k=k, v=v, state=state, A_log=A_log, a=a, dt_bias=dt_bias, b=b
    )
    _check_defn(defn, "gdn", "gated_delta_rule_decode")
    axes = defn["axes"]
    assert axes["seq_len"]["value"] == 1
    assert axes["num_q_heads"]["value"] == H
    assert axes["num_v_heads"]["value"] == HV
    assert axes["head_size"]["value"] == K
    assert axes["batch_size"]["type"] == "var"


@pytest.mark.parametrize("pretranspose", [False, True])
@pytest.mark.parametrize("normalize,scale", [(True, None), (False, 0.25), (True, 0.0)])
def test_gdn_decode_trace_replays_direct_state(pretranspose, normalize, scale):
    from flashinfer.gdn_decode import (
        gated_delta_rule_decode,
        gated_delta_rule_decode_pretranspose,
    )

    # The two layouts have identical shapes. Use a nonsymmetric state and
    # non-unit q and k so both the orientation and normalization are observable.
    q = torch.zeros(1, 1, 1, 128, dtype=torch.bfloat16)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    q[..., 0], k[..., 1], v[..., 0] = 2, 3, 4
    state = torch.zeros(1, 1, 128, 128)
    state[..., 0, 1], state[..., 1, 0] = 6, 2
    gate = torch.zeros(1, 1, 1, dtype=q.dtype)
    args = dict(
        q=q,
        k=k,
        v=v,
        state=state,
        A_log=torch.zeros(1),
        a=gate,
        dt_bias=torch.zeros(1),
        b=gate,
        scale=scale,
    )
    if not normalize:
        args["use_qk_l2norm"] = False
    if pretranspose:
        args["state"] = state.transpose(-1, -2).contiguous()
        api = gated_delta_rule_decode_pretranspose
        ref_name = "_gdn_decode_pretranspose_reference"
    else:
        api = gated_delta_rule_decode
        ref_name = "_gdn_decode_reference"
    definition = api.fi_trace(**args)
    namespace = {}
    exec(definition["reference"], namespace)
    output, updated = namespace[ref_name](**args)

    # Both decay and beta are 1/2. Only row 1 receives the delta update.
    q0, k1 = (1, 1) if normalize else (2, 3)
    expected = state * 0.5
    expected[..., 1, 0] += k1 * 0.5 * (4 - k1)
    if pretranspose:
        expected = expected.transpose(-1, -2)
    torch.testing.assert_close(updated, expected)
    result = torch.zeros_like(q)
    result[..., 1] = 3 * q0 * (128**-0.5 if scale is None else scale)
    torch.testing.assert_close(output, result)
    assert "use_qk_l2norm" in definition["inputs"]
    prefix = "gdn_decode_pretranspose" if pretranspose else "gdn_decode"
    assert definition["name"].startswith(prefix + "_qk")


@pytest.mark.parametrize("pretranspose", [False, True])
def test_gdn_decode_trace_output_buffer_dtype(pretranspose):
    from flashinfer.gdn_decode import (
        gated_delta_rule_decode,
        gated_delta_rule_decode_pretranspose,
    )

    decode = (
        gated_delta_rule_decode_pretranspose
        if pretranspose
        else gated_delta_rule_decode
    )
    args = decode.fi_init(batch_size=2, device="cpu")
    for name in ("q", "k", "v"):
        args[name] = args[name].half()
    output = torch.empty_like(args["v"])
    assert (
        decode.fi_trace(**args, output=output)["outputs"]["output"]["dtype"]
        == "float16"
    )
    assert decode.fi_trace(**args, output=output.bfloat16()) == {}


@pytest.mark.parametrize("pretranspose", [False, True])
def test_gdn_decode_trace_skips_rectangular_state(pretranspose):
    from flashinfer.gdn_decode import (
        gated_delta_rule_decode,
        gated_delta_rule_decode_pretranspose,
    )

    decode = (
        gated_delta_rule_decode_pretranspose
        if pretranspose
        else gated_delta_rule_decode
    )
    args = decode.fi_init(batch_size=2, device="cpu")
    assert decode.fi_trace(**args)
    batch, _, heads, _ = args["v"].shape
    key_size = args["q"].shape[-1]
    value_size = 2 * key_size
    args["v"] = args["v"].new_empty(batch, 1, heads, value_size)
    dims = (value_size, key_size) if pretranspose else (key_size, value_size)
    args["state"] = args["state"].new_empty(batch, heads, *dims)
    assert decode.fi_trace(**args) == {}


def test_gdn_pretranspose_skips_calls_without_a_direct_single_token_update():
    from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose as decode

    args = decode.fi_init(batch_size=2, device="cpu")
    assert decode.fi_trace(**args, disable_state_update=True) == {}
    pool = args.pop("state")
    assert (
        decode.fi_trace(
            **args,
            state=None,
            initial_state=pool,
            initial_state_indices=torch.arange(2, dtype=torch.int32),
        )
        == {}
    )
    args["q"] = args["q"].expand(-1, 2, -1, -1)
    assert decode.fi_trace(**args, state=pool) == {}


# ---------------------------------------------------------------------------
# Named tensor layer: verify refine_names is applied
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Module-level fi_trace helper: bound method support
# ---------------------------------------------------------------------------


def test_fi_trace_helper_bound_method():
    """fi_trace() helper must work with a bound method via __func__ unwrapping."""
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

    q = torch.randn(64, 32, 128, dtype=torch.bfloat16)
    k = torch.randn(128, 8, 128, dtype=torch.bfloat16)
    v = torch.randn(128, 8, 128, dtype=torch.bfloat16)

    # Create a dummy instance — we don't call run(), only fi_trace()
    class _FakeWrapper:
        run = BatchPrefillWithRaggedKVCacheWrapper.run

    instance = _FakeWrapper()
    # Accessing instance.run gives a bound method; fi_trace() must handle it
    defn = fi_trace(instance.run, q=q, k=k, v=v)
    _check_defn(defn, "gqa_ragged", "BatchPrefillWithRaggedKVCacheWrapper")


# ---------------------------------------------------------------------------
# End-to-end use case: simulate a Llama-3.1-8B decode step and produce a
# complete flashinfer-bench definition file ready to save to disk.
# ---------------------------------------------------------------------------


def test_usecase_llama31_decode_step(tmp_path):
    """
    Use case: profiling a Llama-3.1-8B decode step.

    A developer wants to benchmark their model's attention kernel. They run a
    forward pass with representative tensors, call fi_trace on the wrapper's
    .run method, and get back a JSON definition they can pass directly to
    flashinfer-bench -- without manually figuring out axis names or shapes.

    Model config (TP=1):
      num_qo_heads=32, num_kv_heads=8, head_dim=128, page_size=16
    Runtime:
      batch_size=64, num_pages=8192 (across all sequences in the batch)
    """
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

    # ── Shapes matching a Llama-3.1-8B decode at batch_size=64 ──────────────
    batch_size = 64
    num_qo_heads = 32
    num_kv_heads = 8
    head_dim = 128
    num_pages = 8192
    page_size = 16

    q = torch.randn(batch_size, num_qo_heads, head_dim, dtype=torch.bfloat16)
    k_cache = torch.randn(
        num_pages, page_size, num_kv_heads, head_dim, dtype=torch.bfloat16
    )
    v_cache = torch.randn(
        num_pages, page_size, num_kv_heads, head_dim, dtype=torch.bfloat16
    )

    # ── Generate the definition and write it to disk in one call ─────────────
    traces_dir = tmp_path / "benchmark_traces"
    defn = BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(
        save_dir=traces_dir,
        q=q,
        paged_kv_cache=(k_cache, v_cache),
    )

    # ── Validate the definition matches the flashinfer-bench schema ──────────
    _check_defn(defn, "gqa_paged", "BatchDecodeWithPagedKVCacheWrapper")

    # Variable axes have no "value"; const axes carry the model config.
    assert defn["axes"]["batch_size"]["type"] == "var"
    assert defn["axes"]["num_pages"]["type"] == "var"
    assert defn["axes"]["num_qo_heads"] == {"type": "const", "value": num_qo_heads}
    assert defn["axes"]["num_kv_heads"] == {"type": "const", "value": num_kv_heads}
    assert defn["axes"]["head_dim"] == {"type": "const", "value": head_dim}
    assert defn["axes"]["page_size"] == {"type": "const", "value": page_size}

    # Input shapes use axis names, not raw integers.
    assert defn["inputs"]["q"]["shape"] == ["batch_size", "num_qo_heads", "head_dim"]
    assert defn["inputs"]["k_cache"]["shape"] == [
        "num_pages",
        "page_size",
        "num_kv_heads",
        "head_dim",
    ]
    assert defn["inputs"]["k_cache"]["dtype"] == "bfloat16"

    # Output mirrors the query shape.
    assert defn["outputs"]["output"]["shape"] == [
        "batch_size",
        "num_qo_heads",
        "head_dim",
    ]
    assert defn["outputs"]["output"]["dtype"] == "bfloat16"
    assert defn["outputs"]["lse"]["shape"] == ["batch_size", "num_qo_heads"]
    assert defn["outputs"]["lse"]["dtype"] == "float32"

    # ── The JSON file was written to disk ────────────────────────────────────
    json_file = traces_dir / f"{defn['name']}.json"
    assert json_file.exists(), f"Expected definition file at {json_file}"
    on_disk = json.loads(json_file.read_text())
    assert on_disk["axes"]["num_qo_heads"]["value"] == num_qo_heads

    assert json.loads(json_file.read_text())["axes"]["num_qo_heads"]["value"] == 32


def test_usecase_deepseek_mla_decode():
    """
    Use case: profiling a DeepSeek-V3 MLA decode step (TP=8).

    Model config (TP=8):
      num_qo_heads=16, head_dim_ckv=512, head_dim_kpe=64, page_size=64
    """
    from flashinfer.mla import BatchMLAPagedAttentionWrapper

    batch_size = 128  # tokens in the decode batch
    num_qo_heads = 16  # after TP=8 split
    head_dim_ckv = 512
    head_dim_kpe = 64
    num_pages = 4096
    page_size = 64

    q_nope = torch.randn(batch_size, num_qo_heads, head_dim_ckv, dtype=torch.bfloat16)
    q_pe = torch.randn(batch_size, num_qo_heads, head_dim_kpe, dtype=torch.bfloat16)
    ckv_cache = torch.randn(num_pages, page_size, head_dim_ckv, dtype=torch.bfloat16)
    kpe_cache = torch.randn(num_pages, page_size, head_dim_kpe, dtype=torch.bfloat16)

    defn = BatchMLAPagedAttentionWrapper.run.fi_trace(
        q_nope=q_nope,
        q_pe=q_pe,
        ckv_cache=ckv_cache,
        kpe_cache=kpe_cache,
    )

    _check_defn(defn, "mla_paged", "BatchMLAPagedAttentionWrapper")

    assert defn["axes"]["num_qo_heads"]["value"] == num_qo_heads
    assert defn["axes"]["head_dim_ckv"]["value"] == head_dim_ckv
    assert defn["axes"]["head_dim_kpe"]["value"] == head_dim_kpe
    assert defn["axes"]["page_size"]["value"] == page_size
    assert defn["axes"]["batch_size"]["type"] == "var"

    # The output uses the CKV head dimension (not KPE).
    assert defn["outputs"]["output"]["shape"] == [
        "batch_size",
        "num_qo_heads",
        "head_dim_ckv",
    ]

    # Enrich with model metadata, then round-trip through JSON.
    defn["tags"] += ["model:deepseek-v3", "model:deepseek-r1", "tp:8", "stage:decode"]
    assert json.loads(json.dumps(defn))["axes"]["head_dim_ckv"]["value"] == 512


def test_usecase_sampling_vocab_discovery():
    """
    Use case: automatically discover the vocabulary size from live tensors.
    """
    import flashinfer.sampling

    # Qwen3 vocabulary size
    vocab_size = 151936
    batch_size = 32

    probs = torch.rand(batch_size, vocab_size, dtype=torch.float32)
    top_k = torch.full((batch_size,), 40, dtype=torch.int32)
    top_p = torch.full((batch_size,), 0.95, dtype=torch.float32)

    defn = flashinfer.sampling.top_k_top_p_sampling_from_probs.fi_trace(
        probs=probs, top_k=top_k, top_p=top_p
    )

    # vocab_size is automatically discovered from the probs tensor shape.
    assert defn["axes"]["vocab_size"]["type"] == "const"
    assert defn["axes"]["vocab_size"]["value"] == vocab_size

    # The definition name embeds the const axes values.
    assert str(vocab_size) in defn["name"]

    # Confirm the JSON is ready for flashinfer-bench.
    parsed = json.loads(json.dumps(defn))
    assert parsed["inputs"]["probs"]["dtype"] == "float32"
    assert parsed["outputs"]["samples"]["dtype"] == "int64"


def test_trtllm_batch_decode_mla_fi_trace_dense_and_ragged():
    import flashinfer.mla

    common = {
        "kv_cache": torch.empty(4, 64, 576, dtype=torch.bfloat16),
        "workspace_buffer": torch.empty(1024, dtype=torch.int8),
        "qk_nope_head_dim": 512,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "block_tables": torch.zeros(2, 1, dtype=torch.int32),
        "seq_lens": torch.full((2,), 64, dtype=torch.int32),
        "max_seq_len": 64,
    }

    dense = flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace(
        query=torch.empty(2, 3, 128, 576, dtype=torch.bfloat16),
        **common,
    )
    _check_defn(
        dense,
        "mla_paged",
        "flashinfer.mla._core.trtllm_batch_decode_with_kv_cache_mla",
    )
    assert dense["name"].startswith("trtllm_batch_decode_mla_dense")
    assert dense["inputs"]["query"]["shape"] == [
        "batch_size",
        "q_len_per_request",
        "num_heads",
        "head_dim_qk",
    ]
    assert dense["outputs"]["output"]["shape"] == [
        "batch_size",
        "q_len_per_request",
        "num_heads",
        "kv_lora_rank",
    ]

    ragged = flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace(
        query=torch.empty(5, 128, 576, dtype=torch.bfloat16),
        cum_seq_lens_q=torch.tensor([0, 2, 5], dtype=torch.int32),
        max_q_len=3,
        **common,
    )
    _check_defn(
        ragged,
        "mla_paged",
        "flashinfer.mla._core.trtllm_batch_decode_with_kv_cache_mla",
    )
    assert ragged["name"].startswith("trtllm_batch_decode_mla_ragged")
    assert ragged["inputs"]["query"]["shape"] == [
        "num_tokens",
        "num_heads",
        "head_dim_qk",
    ]
    assert ragged["outputs"]["output"]["shape"] == [
        "num_tokens",
        "num_heads",
        "kv_lora_rank",
    ]
    assert ragged["inputs"]["max_q_len"]["shape"] is None

    flagged = flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace(
        query=torch.empty(2, 1, 128, 576, dtype=torch.bfloat16),
        sparse_mla_top_k=1,
        batch_invariant=True,
        **common,
    )
    assert flagged == {}


@pytest.mark.parametrize("layout", ["dense", "ragged", "sparse"])
@pytest.mark.parametrize("return_lse_base", ["basee", "base2", None])
def test_trtllm_mla_fi_trace_lse_base(layout, return_lse_base, tmp_path):
    import flashinfer.mla
    from flashinfer.trace.templates import attention

    # Small CPU tensors exercise schema dispatch and the reference without a kernel.
    kwargs = {
        "query": torch.ones(1, 1, 2, 6),
        "kv_cache": torch.ones(1, 1, 2, 6),
        "workspace_buffer": torch.empty(1, dtype=torch.uint8),
        "qk_nope_head_dim": 4,
        "kv_lora_rank": 4,
        "qk_rope_head_dim": 2,
        "block_tables": torch.zeros(1, 1, dtype=torch.int32),
        "seq_lens": torch.tensor([2], dtype=torch.int32),
        "max_seq_len": 2,
        "return_lse_base": return_lse_base,
    }
    if layout == "ragged":
        kwargs["query"] = kwargs["query"].reshape(1, 2, 6)
        kwargs["cum_seq_lens_q"] = torch.tensor([0, 1], dtype=torch.int32)
        kwargs["max_q_len"] = 1
    elif layout == "sparse":
        kwargs["block_tables"] = kwargs["block_tables"].reshape(1, 1, 1)
        kwargs["sparse_mla_top_k"] = 1

    definition = flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace(
        save_dir=tmp_path, **kwargs
    )
    assert definition["name"].startswith(f"trtllm_batch_decode_mla_{layout}")
    serialized = json.loads((tmp_path / f"{definition['name']}.json").read_text())
    assert "return_lse_base_on_e" not in serialized["inputs"]
    option = serialized["inputs"]["return_lse_base"]
    assert option["shape"] is None
    assert option["dtype"] == "string"
    assert option["optional"] is True

    # These templates currently model only the attention output, which must
    # remain unchanged when the requested LSE base changes.
    template = getattr(attention, f"trtllm_batch_decode_mla_{layout}_trace")
    output = template.reference(**kwargs)
    torch.testing.assert_close(output, torch.ones(*kwargs["query"].shape[:-1], 4))


@pytest.mark.parametrize(
    ("qk_rope_head_dim", "explicit_lengths", "expected"),
    [
        pytest.param(64, None, [0, 2, 2, 4], id="qk576-implicit"),
        pytest.param(64, [2, 0, 1, 2], [4, 0, 2, 4], id="qk576-explicit"),
        pytest.param(0, None, [4, 4, 4, 4], id="qk512-implicit"),
    ],
)
def test_trtllm_mla_sparse_fi_trace_selected_prefix(
    qk_rope_head_dim, explicit_lengths, expected, tmp_path
):
    from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla
    from flashinfer.trace.templates.attention import (
        trtllm_batch_decode_mla_trace_dispatch,
    )
    from flashinfer.trace_apply.adapt import build_candidate_kwargs

    kv_lora_rank = 512
    head_dim_qk = kv_lora_rank + qk_rope_head_dim
    # Zero queries assign equal weight to each active token. The two values
    # distinguish an empty row, a one-token prefix, and the full selection.
    kv_cache = torch.zeros(1, 1, 2, head_dim_qk, dtype=torch.bfloat16)
    kv_cache[0, 0, 0, :kv_lora_rank] = 2
    kv_cache[0, 0, 1, :kv_lora_rank] = 6
    kwargs = {
        "query": torch.zeros(2, 2, 1, head_dim_qk, dtype=torch.bfloat16),
        "kv_cache": kv_cache,
        "workspace_buffer": torch.empty(1, dtype=torch.uint8),
        "qk_nope_head_dim": 192 if qk_rope_head_dim else 512,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": qk_rope_head_dim,
        "block_tables": torch.tensor([0, 1], dtype=torch.int32).repeat(2, 2, 1),
        "seq_lens": torch.tensor([1, 2], dtype=torch.int32),
        "max_seq_len": 2,
        "sparse_mla_top_k": 2,
    }
    if explicit_lengths is not None:
        kwargs["sparse_mla_top_k_lens"] = torch.tensor(
            explicit_lengths, dtype=torch.int32
        )

    definition = trtllm_batch_decode_with_kv_cache_mla.fi_trace(
        save_dir=tmp_path, **kwargs
    )
    serialized = json.loads((tmp_path / f"{definition['name']}.json").read_text())
    namespace: dict[str, object] = {}
    exec(serialized["reference"], namespace)
    reference = cast(
        Callable[..., torch.Tensor],
        namespace["_trtllm_batch_decode_mla_sparse_reference"],
    )
    template = trtllm_batch_decode_mla_trace_dispatch(**kwargs)
    replayed = build_candidate_kwargs(template, kwargs)
    actual = reference(**replayed)
    expected_output = (
        torch.tensor(expected, dtype=torch.bfloat16)
        .reshape(2, 2, 1, 1)
        .expand(2, 2, 1, kv_lora_rank)
    )
    torch.testing.assert_close(actual, expected_output)

    if explicit_lengths is None:
        assert serialized["name"].startswith("trtllm_batch_decode_mla_sparse_h")
        assert "sparse_mla_top_k_lens" not in template.inputs
        assert "sparse_mla_top_k_lens" not in serialized["inputs"]
    else:
        assert serialized["name"].startswith(
            "trtllm_batch_decode_mla_sparse_with_lengths_h"
        )
        lengths = serialized["inputs"]["sparse_mla_top_k_lens"]
        assert lengths["shape"] == ["num_query_rows"]
        assert lengths["dtype"] == "int32"
        assert lengths["optional"] is True
        exec(serialized["init"], namespace)
        init = cast(
            Callable[..., dict[str, object]],
            namespace["_trtllm_batch_decode_mla_sparse_init"],
        )
        initialized = init(
            batch_size=2,
            q_len_per_request=2,
            num_query_rows=4,
            num_heads=1,
            qk_nope_head_dim=192,
            num_pages=1,
            page_size=2,
            sparse_mla_top_k=2,
            workspace_size=1,
            device="cpu",
        )
        torch.testing.assert_close(
            initialized["sparse_mla_top_k_lens"],
            torch.tensor([2, 1, 2, 1], dtype=torch.int32),
        )
        regenerated = trtllm_batch_decode_with_kv_cache_mla.fi_trace(**initialized)
        assert regenerated["name"] == serialized["name"]


@pytest.mark.parametrize("explicit_lengths", [False, True])
def test_sparse_mla_exported_init_matches_definition(explicit_lengths):
    from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla

    prefix = "trtllm_batch_decode_mla_sparse"
    if explicit_lengths:
        prefix += "_with_lengths"
    path = (
        Path(__file__).parent
        / "fi_trace_out"
        / f"{prefix}_h64_d_qk576_ckv512_kpe64_nope192_ps32_topk2048.json"
    )
    definition = json.loads(path.read_text())
    namespace = {}
    exec(definition["init"], namespace)
    axes = dict(batch_size=2, q_len_per_request=3, num_pages=2, workspace_size=4096)
    if explicit_lengths:
        axes["num_query_rows"] = 6
    inputs = namespace["_trtllm_batch_decode_mla_sparse_init"](device="cpu", **axes)
    assert inputs["query"].shape == (2, 3, 64, 576)
    assert inputs["kv_cache"].shape == (2, 1, 32, 576)
    assert inputs["qk_nope_head_dim"] == 192
    assert trtllm_batch_decode_with_kv_cache_mla.fi_trace(**inputs) == definition


@pytest.mark.parametrize(
    ("qk_rope_head_dim", "rows", "backend"),
    [(64, 127, "cudnn"), (64, 128, "auto"), (0, 127, "auto")],
)
def test_sparse_mla_explicit_length_init_replay_route(qk_rope_head_dim, rows, backend):
    from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla
    from flashinfer.trace.templates.attention import (
        trtllm_batch_decode_mla_sparse_with_lengths_trace,
    )

    inputs = trtllm_batch_decode_mla_sparse_with_lengths_trace.init(
        batch_size=rows,
        q_len_per_request=1,
        num_query_rows=rows,
        num_heads=64,
        head_dim_qk=512 + qk_rope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=192 if qk_rope_head_dim else 512,
        num_pages=1,
        page_size=32,
        sparse_mla_top_k=4,
        workspace_size=1 << 20,
        device="cpu",
    )
    if backend == "cudnn":
        # On CPU, the real explicit dispatch reaches cuDNN's device gate. Auto
        # skips cuDNN below the crossover and rejects the QK576 lengths instead.
        with pytest.raises(
            ValueError, match="cudnn sparse MLA requires an SM100 or SM103 GPU"
        ):
            trtllm_batch_decode_with_kv_cache_mla(**inputs)
    assert inputs.get("backend", "auto") == backend


def test_trtllm_mla_prefill_fi_trace_only_changes_public_api_tag():
    import flashinfer.mla
    import flashinfer.prefill

    kwargs = {
        "query": torch.empty(2, 3, 128, 576, dtype=torch.bfloat16),
        "kv_cache": torch.empty(4, 64, 576, dtype=torch.bfloat16),
        "workspace_buffer": torch.empty(1024, dtype=torch.int8),
        "qk_nope_head_dim": 512,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "block_tables": torch.zeros(2, 1, dtype=torch.int32),
        "seq_lens": torch.full((2,), 64, dtype=torch.int32),
        "max_seq_len": 64,
    }
    decode_api = flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla
    prefill_api = flashinfer.prefill.trtllm_prefill_with_kv_cache_mla

    assert callable(decode_api.fi_trace)
    assert callable(prefill_api.fi_trace)
    decode_tag = "fi_api:flashinfer.mla._core.trtllm_batch_decode_with_kv_cache_mla"
    prefill_tag = "fi_api:flashinfer.mla._core.trtllm_prefill_with_kv_cache_mla"
    cases = [
        kwargs,
        {
            **kwargs,
            "query": torch.empty(5, 128, 576, dtype=torch.bfloat16),
            "cum_seq_lens_q": torch.tensor([0, 2, 5], dtype=torch.int32),
            "max_q_len": 3,
        },
    ]

    for case in cases:
        decode = decode_api.fi_trace(**case)
        prefill = prefill_api.fi_trace(**case)

        assert decode_tag in decode["tags"]
        assert prefill_tag in prefill["tags"]

        prefill_with_decode_tag = {
            **prefill,
            "tags": [
                decode_tag if tag == prefill_tag else tag for tag in prefill["tags"]
            ],
        }
        assert prefill_with_decode_tag == decode


# ---------------------------------------------------------------------------
# JSON file output
# ---------------------------------------------------------------------------


def test_fi_trace_writes_json_file(tmp_path):
    """fi_trace writes a <name>.json file when save_dir is given."""
    import flashinfer.norm

    hidden = torch.randn(16, 4096, dtype=torch.bfloat16)
    weight = torch.ones(4096, dtype=torch.bfloat16)

    defn = flashinfer.norm.rmsnorm.fi_trace(
        save_dir=tmp_path, input=hidden, weight=weight
    )

    expected_file = tmp_path / f"{defn['name']}.json"
    assert expected_file.exists(), f"Expected JSON file at {expected_file}"

    on_disk = json.loads(expected_file.read_text())
    assert on_disk == defn


def test_fi_trace_helper_writes_json_file(tmp_path):
    """The module-level fi_trace() helper threads save_dir through correctly."""
    import flashinfer.norm

    hidden = torch.randn(8, 7168, dtype=torch.bfloat16)
    weight = torch.ones(7168, dtype=torch.bfloat16)

    defn = fi_trace(
        flashinfer.norm.rmsnorm,
        save_dir=tmp_path,
        input=hidden,
        weight=weight,
    )

    expected_file = tmp_path / f"{defn['name']}.json"
    assert expected_file.exists()
    on_disk = json.loads(expected_file.read_text())
    assert on_disk["axes"]["hidden_size"]["value"] == 7168


def test_fi_trace_env_var_writes_json_file(tmp_path, monkeypatch):
    """FLASHINFER_TRACE_DUMP_DIR env-var (shared with logging) triggers file writing without save_dir."""
    import flashinfer.sampling

    # Use the real env-var; the template reads os.environ at call time.
    monkeypatch.setenv("FLASHINFER_TRACE_DUMP_DIR", str(tmp_path))

    probs = torch.rand(4, 128256, dtype=torch.float32)
    top_k = torch.full((4,), 50, dtype=torch.int32)

    defn = flashinfer.sampling.top_k_sampling_from_probs.fi_trace(
        probs=probs, top_k=top_k
    )

    expected_file = tmp_path / f"{defn['name']}.json"
    assert expected_file.exists(), f"Expected file {expected_file}"
    assert json.loads(expected_file.read_text())["op_type"] == "sampling"


def test_fi_trace_creates_nested_save_dir(tmp_path):
    """save_dir is created automatically even if it doesn't exist yet."""
    import flashinfer.norm

    nested = tmp_path / "traces" / "rmsnorm"
    assert not nested.exists()

    hidden = torch.randn(4, 2048, dtype=torch.bfloat16)
    weight = torch.ones(2048, dtype=torch.bfloat16)

    defn = flashinfer.norm.rmsnorm.fi_trace(
        save_dir=nested, input=hidden, weight=weight
    )

    assert nested.exists()
    files = list(nested.glob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text())["name"] == defn["name"]


def test_const_extract_axis_appears_only_when_derived():
    """``Const(extract=)`` leaves the definition untouched when it yields None."""
    from flashinfer.trace.template import Const, TraceTemplate, Tensor, Var

    tmpl = TraceTemplate(
        op_type="probe",
        axes={
            "rows": Var(),
            "cols": Const(abbrev="c"),
            "flag": Const(
                abbrev="f",
                extract=lambda kw: None if kw.get("flag") is None else int(kw["flag"]),
            ),
        },
        inputs={"x": Tensor(["rows", "cols"])},
        outputs={"y": Tensor(["rows", "cols"], dtype="bfloat16")},
    )
    trace = tmpl.build_fi_trace_fn("probe.api")
    x = torch.empty(4, 8, device="meta")

    absent = trace(x=x)
    assert absent["name"] == "probe_c8"
    assert "flag" not in absent["axes"]

    present = trace(x=x, flag=0)
    assert present["name"] == "probe_c8_f0"
    assert present["axes"]["flag"]["value"] == 0


def test_cutlass_fused_moe_fi_trace_nvfp4_4over6_axis():
    """The recipe axis records the wire code: unset omits it, ``None`` is 0."""
    from flashinfer.quantization.nvfp4_quantization_utils import (
        NVFP44Over6Config,
        nvfp4_4over6_code,
    )

    e, h, i, k, s = 4, 256, 512, 2, 16
    kwargs = dict(
        input=torch.empty(s, h, dtype=torch.bfloat16, device="meta"),
        token_selected_experts=torch.empty(s, k, dtype=torch.int32, device="meta"),
        token_final_scales=torch.empty(s, k, dtype=torch.float32, device="meta"),
        fc1_expert_weights=torch.empty(
            e, 2 * i, h, dtype=torch.bfloat16, device="meta"
        ),
        fc2_expert_weights=torch.empty(e, h, i, dtype=torch.bfloat16, device="meta"),
        output_dtype=torch.bfloat16,
        quant_scales=[],
    )
    trace = flashinfer.fused_moe.cutlass_fused_moe.fi_trace

    unset = trace(**kwargs)
    assert "nvfp4_4over6" not in unset["axes"]
    assert unset["name"] == "cutlass_fused_moe_e4_h256_i512_topk2"

    off = trace(**kwargs, nvfp4_4over6=None)
    assert off["axes"]["nvfp4_4over6"]["value"] == 0
    assert off["name"] == "cutlass_fused_moe_e4_h256_i512_topk2_r4o60"

    recipe = NVFP44Over6Config(e4m3_max=256)
    pinned = trace(**kwargs, nvfp4_4over6=recipe)
    assert pinned["axes"]["nvfp4_4over6"]["value"] == nvfp4_4over6_code(recipe)
    assert pinned["name"].endswith(f"_r4o6{nvfp4_4over6_code(recipe)}")


def test_cutlass_fused_moe_fi_trace_output_dtype():
    """The output is described by ``output_dtype`` and by a caller's buffer."""
    e, h, i, k, s = 4, 256, 512, 2, 16

    def meta(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device="meta")

    kwargs = dict(
        input=meta(s, h),
        token_selected_experts=meta(s, k, dtype=torch.int32),
        token_final_scales=meta(s, k, dtype=torch.float32),
        fc1_expert_weights=meta(e, 2 * i, h),
        fc2_expert_weights=meta(e, h, i),
        quant_scales=[],
    )
    trace = flashinfer.fused_moe.cutlass_fused_moe.fi_trace
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        name = str(dtype).removeprefix("torch.")
        for buffer in (None, meta(s, h, dtype=dtype)):
            defn = trace(**kwargs, output_dtype=dtype, output=buffer)
            assert defn["outputs"]["output"]["dtype"] == name


def test_fi_trace_filename_matches_definition_name(tmp_path):
    """The written filename is exactly '<definition_name>.json'."""
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

    q = torch.randn(4, 32, 128, dtype=torch.bfloat16)
    k_cache = torch.randn(64, 16, 8, 128, dtype=torch.bfloat16)
    v_cache = torch.randn(64, 16, 8, 128, dtype=torch.bfloat16)

    defn = BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(
        save_dir=tmp_path,
        q=q,
        paged_kv_cache=(k_cache, v_cache),
    )

    expected_name = defn["name"]
    expected_file = tmp_path / f"{expected_name}.json"
    assert expected_file.exists()
    assert json.loads(expected_file.read_text())["name"] == expected_name


def test_nvfp4_append_trace_json_init_is_self_contained():
    trace_dir = Path(__file__).parent / "fi_trace_out"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cases = [
        (
            "nvfp4_quantize_append_paged_kv_cache_kv2_d64_pd32_sd4_ps4.json",
            "_nvfp4_quantize_append_paged_kv_cache_init",
        ),
        (
            "nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_kv2_d64_pd32_sd4_ps4.json",
            "_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_init",
        ),
    ]
    for filename, init_name in cases:
        source = json.loads((trace_dir / filename).read_text())["init"]
        namespace = {}
        exec(source, namespace)
        assert init_name in namespace
        try:
            result = namespace[init_name](nnz_kv=1, device=device)
        except (RuntimeError, NotImplementedError, ValueError, ImportError) as exc:
            if device == "cpu":
                pytest.skip(f"{filename} init unsupported on CPU: {exc}")
            raise
        assert isinstance(result, dict)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("op", ["k_sum_v_amax", "q_grouped_amax", "k_grouped_amax"])
def test_ulysses_lowp_trace_json_init_is_self_contained(head_dim, op):
    suffix = "" if op == "k_sum_v_amax" else "_p8"
    path = (
        Path(__file__).parent
        / "fi_trace_out"
        / (f"ulysses_lowp_{op}_h8_d{head_dim}{suffix}.json")
    )
    definition = json.loads(path.read_text())
    namespace = {}
    exec(definition["init"], namespace)
    inputs = namespace[f"_ulysses_lowp_{op}_init"](
        batch=1, local_sequence=65, device="cpu"
    )
    tensor = inputs["q" if op == "q_grouped_amax" else "k"]
    assert tensor.shape == (1, 65, 8, head_dim)
    assert tensor.dtype == torch.bfloat16
    from flashinfer.comm import _ulysses_lowp as lowp

    regenerated = getattr(lowp, op).fi_trace(**inputs)
    assert regenerated["init"] == definition["init"]


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("num_heads,world_size", [(8, 2), (16, 4)])
@pytest.mark.parametrize("op", ["k_sum_v_amax", "q_grouped_amax", "k_grouped_amax"])
def test_ulysses_lowp_trace_init_binds_const_axes(op, head_dim, num_heads, world_size):
    from flashinfer.comm import _ulysses_lowp as lowp
    from flashinfer.trace.templates import comm

    init = getattr(comm, f"_ulysses_lowp_{op}_init")
    original_defaults = dict(init.__kwdefaults__)
    template = getattr(comm, f"ulysses_lowp_{op}_trace")
    api = getattr(lowp, op)
    source_inputs = init(
        batch=1,
        local_sequence=65,
        num_heads=num_heads,
        head_dim=head_dim,
        device="cpu",
    )
    if op != "k_sum_v_amax":
        source_inputs["world_size"] = world_size
    definition = api.fi_trace(**source_inputs)
    namespace = {}
    exec(definition["init"], namespace)
    # Change the Var axes; the definition's Const axes must remain bound.
    replay_inputs = namespace[init.__name__](batch=2, local_sequence=97, device="cpu")
    tensor = replay_inputs["q" if op == "q_grouped_amax" else "k"]
    assert tensor.shape == (2, 97, num_heads, head_dim)
    if op != "k_sum_v_amax":
        assert replay_inputs["world_size"] == world_size
    if op == "k_grouped_amax":
        assert replay_inputs["k_mean_global"].shape == (2, num_heads, head_dim)
    regenerated = api.fi_trace(**replay_inputs)
    assert regenerated["axes"] == definition["axes"]
    assert regenerated["init"] == definition["init"]
    assert init.__kwdefaults__ == original_defaults
    assert template.init is init


def test_trace_init_const_binding_is_opt_in():
    import inspect

    from flashinfer.trace.template import _render_init_source
    from flashinfer.trace.templates.comm import _pcie_ipc_all_reduce_init

    init = _pcie_ipc_all_reduce_init
    original_source = _render_init_source(init)
    assert original_source.endswith(inspect.getsource(init))
    assert _render_init_source(init, {"hidden_dim": 64}) == original_source


@pytest.mark.parametrize("head_dim", [64, 128])
def test_ulysses_lowp_trace_head_dim(head_dim):
    from flashinfer.comm import _ulysses_lowp as lowp

    q = torch.empty(1, 65, 8, head_dim, dtype=torch.bfloat16)
    mean = torch.empty(1, 8, head_dim, dtype=q.dtype)
    spec = lowp.payload_spec(
        batch_size=1, local_sequence=65, num_heads=8, head_dim=head_dim, world_size=8
    )
    calls = (
        (lowp.k_sum_v_amax, dict(k=q, v=q)),
        (lowp.q_grouped_amax, dict(q=q, rank=0, world_size=8)),
        (lowp.k_grouped_amax, dict(k=q, k_mean_global=mean, rank=0, world_size=8)),
        (
            lowp.quant_qkv_pack,
            dict(
                q=q,
                k=q,
                v=q,
                k_mean_global=mean,
                q_amax_final=torch.empty(1, 8, 3),
                k_amax_final=torch.empty(1, 8, 2),
                v_scale_global=mean.float(),
                rank=0,
                world_size=8,
            ),
        ),
        (
            lowp.unpack_for_sage,
            dict(
                recv_u8=torch.empty(8, spec["chunk_bytes"], dtype=torch.uint8),
                batch_size=1,
                local_sequence=65,
                local_heads=1,
                head_dim=head_dim,
                world_size=8,
            ),
        ),
    )
    for fn, kwargs in calls:
        definition = fn.fi_trace(**kwargs)
        _check_defn(definition, "comm", f"flashinfer.comm._ulysses_lowp.{fn.__name__}")
        assert definition["axes"]["head_dim"]["value"] == head_dim
        assert f"_d{head_dim}" in definition["name"]
        path = Path(__file__).parent / "fi_trace_out" / f"{definition['name']}.json"
        assert json.loads(path.read_text()) == definition


def test_gdn_replayssm_commit_fi_trace():
    from flashinfer.gdn_decode import gated_delta_rule_replayssm_commit
    from flashinfer.trace.templates.gdn import gdn_replayssm_commit_trace

    args = gdn_replayssm_commit_trace.init(device="cpu")
    defn = gated_delta_rule_replayssm_commit.fi_trace(**args)
    _check_defn(defn, "gdn", "gated_delta_rule_replayssm_commit")
    assert defn["axes"]["num_k_heads"]["value"] == 2
    assert defn["inputs"]["accept_lens"]["dtype"] == "int32"
    assert defn["outputs"]["checkpoint_state"]["dtype"] == "float32"


def test_gdn_mtp_replayssm_fi_trace():
    from flashinfer.gdn_decode import gated_delta_rule_mtp
    from flashinfer.trace.templates.gdn import gdn_mtp_trace

    args = gdn_mtp_trace.init(
        batch_size=2,
        pool_size=4,
        num_q_heads=2,
        num_k_heads=2,
        num_v_heads=8,
        device="cpu",
    )
    t = args["q"].shape[1]
    args.update(
        cache_replayssm=True,
        disable_state_update=True,
        replayssm_rawv=torch.empty(4, 8, t, 128, dtype=torch.bfloat16),
        replayssm_rawk=torch.empty(4, 2, t, 128, dtype=torch.bfloat16),
        replayssm_g=torch.empty(4, 8, t),
        replayssm_beta=torch.empty(4, 8, t),
    )
    defn = gated_delta_rule_mtp.fi_trace(**args)
    _check_defn(defn, "gdn", "gated_delta_rule_mtp")
    for name in ("replayssm_rawv", "replayssm_rawk", "replayssm_g", "replayssm_beta"):
        assert defn["outputs"][name]["shape"] == defn["inputs"][name]["shape"]
