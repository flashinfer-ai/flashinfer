"""The routed MoE takes its routing decision in a tuple or as one packed tensor.

Both inference engines that call these five entry points compute the top-k
themselves. vLLM passes ``topk_ids=(ids, weights)``; SGLang passes the same
argument as either an ``(ids, weights)`` tuple or one packed int32 tensor whose
low 16 bits hold the weight, depending on the model. The templates described
only the packed form, so a tuple call dumped a Definition whose ``topk_ids``
had ``dtype: "unknown"``, no K axis in its name, and no weight input at all —
an artifact nothing can replay.

These tests drive ``build_fi_trace_fn`` directly, which renders a Definition
from kwargs and runs no kernel, so they need no GPU.
"""

from __future__ import annotations

import pytest
import torch

from flashinfer.trace.template import _get_tensor
from flashinfer.trace.templates.moe import (
    trtllm_bf16_routed_moe_trace,
    trtllm_fp4_block_scale_routed_moe_trace,
    trtllm_fp8_block_scale_routed_moe_trace,
    trtllm_fp8_per_tensor_scale_routed_moe_trace,
)

SEQ_LEN, EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 4, 8, 2, 256, 128


def _fp4_kwargs():
    return dict(
        routing_bias=None,
        hidden_states=torch.zeros((SEQ_LEN, HIDDEN // 2), dtype=torch.uint8),
        hidden_states_scale=torch.zeros(
            (SEQ_LEN, HIDDEN // 16), dtype=torch.float8_e4m3fn
        ),
        gemm1_weights=torch.zeros(
            (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2), dtype=torch.uint8
        ),
        gemm1_weights_scale=torch.zeros(
            (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 16), dtype=torch.float8_e4m3fn
        ),
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=torch.zeros(
            (EXPERTS, HIDDEN, INTERMEDIATE // 2), dtype=torch.uint8
        ),
        gemm2_weights_scale=torch.zeros(
            (EXPERTS, HIDDEN, INTERMEDIATE // 16), dtype=torch.float8_e4m3fn
        ),
        gemm2_bias=None,
        num_experts=EXPERTS,
        top_k=TOP_K,
        local_expert_offset=0,
        routed_scaling_factor=None,
        activation_type=3,
    )


def _render(template, api, **kwargs):
    return template.build_fi_trace_fn(api)(**kwargs)


def _packed():
    return torch.zeros((SEQ_LEN, TOP_K), dtype=torch.int32)


def _pair(dtype=torch.bfloat16):
    return (
        torch.zeros((SEQ_LEN, TOP_K), dtype=torch.int32),
        torch.zeros((SEQ_LEN, TOP_K), dtype=dtype),
    )


# ---------------------------------------------------------------------------
# The tuple form is now described
# ---------------------------------------------------------------------------


def test_fp4_tuple_call_declares_the_weights_and_keeps_the_ids_int32():
    definition = _render(
        trtllm_fp4_block_scale_routed_moe_trace,
        "flashinfer.fused_moe.core.trtllm_fp4_block_scale_routed_moe",
        topk_ids=_pair(),
        **_fp4_kwargs(),
    )
    inputs = definition["inputs"]
    assert inputs["topk_ids"]["dtype"] == "int32"
    assert inputs["topk_weights"]["dtype"] == "bfloat16"
    assert inputs["topk_weights"]["shape"] == ["seq_len", "top_k"]
    assert inputs["topk_weights"]["optional"] is True


def test_fp4_tuple_call_names_the_definition_with_top_k():
    """`top_k` is a const axis whose only tensor source is the routing input.
    While a tuple resolved to nothing the axis lost its value and the name lost
    its `topk` segment; a correct dump keeps it."""
    definition = _render(
        trtllm_fp4_block_scale_routed_moe_trace,
        "flashinfer.fused_moe.core.trtllm_fp4_block_scale_routed_moe",
        topk_ids=_pair(),
        **_fp4_kwargs(),
    )
    assert "topk2" in definition["name"]
    assert "e8" in definition["name"]


def test_a_float32_call_keeps_float32_weights():
    """The declared bfloat16 is a fallback for the packed call, not an
    override: a live tensor's own dtype wins."""
    definition = _render(
        trtllm_fp4_block_scale_routed_moe_trace,
        "flashinfer.fused_moe.core.trtllm_fp4_block_scale_routed_moe",
        topk_ids=_pair(torch.float32),
        **_fp4_kwargs(),
    )
    assert definition["inputs"]["topk_weights"]["dtype"] == "float32"


def test_fp4_packed_call_still_names_the_same_way():
    """The packed form keeps working, and renders the same Definition name: the
    two call shapes describe one problem, so a package matches either."""
    packed = _render(
        trtllm_fp4_block_scale_routed_moe_trace,
        "flashinfer.fused_moe.core.trtllm_fp4_block_scale_routed_moe",
        topk_ids=_packed(),
        **_fp4_kwargs(),
    )
    pair = _render(
        trtllm_fp4_block_scale_routed_moe_trace,
        "flashinfer.fused_moe.core.trtllm_fp4_block_scale_routed_moe",
        topk_ids=_pair(),
        **_fp4_kwargs(),
    )
    assert packed["name"] == pair["name"]
    assert packed["inputs"]["topk_ids"]["dtype"] == "int32"
    # Carried inside the packed tensor, so the separate input is absent.
    assert packed["inputs"]["topk_weights"]["optional"] is True


@pytest.mark.parametrize(
    ("template", "api"),
    [
        (
            trtllm_fp8_block_scale_routed_moe_trace,
            "flashinfer.fused_moe.core.trtllm_fp8_block_scale_routed_moe",
        ),
        (
            trtllm_fp8_per_tensor_scale_routed_moe_trace,
            "flashinfer.fused_moe.core.trtllm_fp8_per_tensor_scale_routed_moe",
        ),
    ],
)
def test_every_routed_template_has_the_same_gap_closed(template, api):
    """All of them take the same `topk_ids`, so all of them carry the pair."""
    definition = _render(template, api, **_fp4_kwargs(), topk_ids=_pair())
    assert definition["inputs"]["topk_ids"]["dtype"] == "int32"
    assert definition["inputs"]["topk_weights"]["dtype"] == "bfloat16"


def test_bf16_routed_declares_the_pair_too():
    kwargs = dict(
        topk_ids=_pair(),
        hidden_states=torch.zeros((SEQ_LEN, HIDDEN), dtype=torch.bfloat16),
        gemm1_weights=torch.zeros(
            (EXPERTS, 2 * INTERMEDIATE, HIDDEN), dtype=torch.bfloat16
        ),
        gemm2_weights=torch.zeros(
            (EXPERTS, HIDDEN, INTERMEDIATE), dtype=torch.bfloat16
        ),
        num_experts=EXPERTS,
        top_k=TOP_K,
        local_expert_offset=0,
    )
    definition = _render(
        trtllm_bf16_routed_moe_trace,
        "flashinfer.fused_moe.core.trtllm_bf16_routed_moe",
        **kwargs,
    )
    assert definition["inputs"]["topk_weights"]["dtype"] == "bfloat16"


# ---------------------------------------------------------------------------
# The lookup change, and what it must not do
# ---------------------------------------------------------------------------


def test_a_plain_tensor_binds_a_tuple_index_zero_declaration():
    packed = torch.zeros((SEQ_LEN, TOP_K), dtype=torch.int32)
    bound = _get_tensor({"topk_ids": packed}, "topk_ids", 0, True)
    assert bound is packed


def test_a_plain_tensor_never_binds_a_higher_tuple_index():
    """The packed tensor carries the weight inside itself; it is not also the
    weights half."""
    packed = torch.zeros((SEQ_LEN, TOP_K), dtype=torch.int32)
    assert _get_tensor({"topk_ids": packed}, "topk_ids", 1, True) is None


def test_a_plain_tensor_stays_absent_where_the_api_takes_no_tensor_form():
    """A paged KV parameter's combined form is a distinct layout, not the
    single-tensor spelling of the declaration, so it must not bind k_cache.
    The 4-D form is the one a rank check would wrongly accept: it has the same
    rank as the declared half."""
    combined_4d = torch.zeros((8, 2, 32, 128))
    combined_5d = torch.zeros((8, 2, 1, 32, 128))
    assert _get_tensor({"kv_cache": combined_4d}, "kv_cache", 0, False) is None
    assert _get_tensor({"kv_cache": combined_4d}, "kv_cache", 1, False) is None
    assert _get_tensor({"kv_cache": combined_5d}, "kv_cache", 0, False) is None


def test_the_pair_still_binds_by_index():
    k_cache = torch.zeros((8, 16, 4, 128))
    v_cache = torch.zeros((8, 16, 4, 128))
    pair = (k_cache, v_cache)
    assert _get_tensor({"kv_cache": pair}, "kv_cache", 0, False) is k_cache
    assert _get_tensor({"kv_cache": pair}, "kv_cache", 1, False) is v_cache


def test_the_tensor_form_is_the_descriptor_that_opts_in():
    """The routed topk_ids declarations opt in; the paged KV ones do not. This
    is what keeps a combined cache out of a declaration it does not describe."""
    from flashinfer.trace.templates.moe import trtllm_fp4_block_scale_routed_moe_trace
    from flashinfer.trace.templates.page import (
        nvfp4_quantize_append_paged_kv_cache_trace,
    )

    routed = trtllm_fp4_block_scale_routed_moe_trace.inputs["topk_ids"]
    assert routed.tensor_ok is True
    assert routed.tuple_idx == 0

    paged = nvfp4_quantize_append_paged_kv_cache_trace.inputs["paged_k_cache"]
    assert paged.tensor_ok is False
    assert paged.tuple_idx == 0


# ---------------------------------------------------------------------------
# The references take the weights the call actually passed
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Replay reads the same declarations the trace wrote
# ---------------------------------------------------------------------------


def test_replay_hands_a_packed_call_its_topk_ids():
    """A solution is called with the Definition's input names. When the caller
    passed the packed form, topk_ids is one tensor; replay must still hand it
    over instead of dropping it because the declaration names a tuple index."""
    from flashinfer.trace_apply.adapt import build_candidate_kwargs

    template = trtllm_fp4_block_scale_routed_moe_trace
    packed = torch.zeros((SEQ_LEN, TOP_K), dtype=torch.int32)
    kwargs = build_candidate_kwargs(template, {"topk_ids": packed})

    assert kwargs["topk_ids"] is packed
    # Carried inside the packed tensor, so the separate half stays absent.
    assert "topk_weights" not in kwargs


def test_replay_hands_a_tuple_call_both_halves():
    from flashinfer.trace_apply.adapt import build_candidate_kwargs

    template = trtllm_fp4_block_scale_routed_moe_trace
    ids = torch.zeros((SEQ_LEN, TOP_K), dtype=torch.int32)
    weights = torch.zeros((SEQ_LEN, TOP_K), dtype=torch.bfloat16)
    kwargs = build_candidate_kwargs(template, {"topk_ids": (ids, weights)})

    assert kwargs["topk_ids"] is ids
    assert kwargs["topk_weights"] is weights


def test_replay_leaves_a_paged_kv_cache_alone():
    """The same resolver serves the paged-KV declarations, which take a pair
    and must not start binding a combined tensor as one half."""
    from flashinfer.trace_apply.adapt import build_candidate_kwargs
    from flashinfer.trace.templates.page import (
        nvfp4_quantize_append_paged_kv_cache_trace,
    )

    template = nvfp4_quantize_append_paged_kv_cache_trace
    combined = torch.zeros((8, 2, 32, 128))
    kwargs = build_candidate_kwargs(template, {"paged_kv_cache": combined})
    assert "paged_k_cache" not in kwargs
    assert "paged_v_cache" not in kwargs

    k_cache = torch.zeros((8, 16, 4, 128))
    v_cache = torch.zeros((8, 16, 4, 128))
    kwargs = build_candidate_kwargs(template, {"paged_kv_cache": (k_cache, v_cache)})
    assert kwargs["paged_k_cache"] is k_cache
    assert kwargs["paged_v_cache"] is v_cache


def test_positional_replay_keeps_the_packed_tensor_in_place():
    """C++/CUDA solutions are called positionally, so the slot must hold the
    tensor rather than None."""
    from flashinfer.trace_apply.adapt import ordered_input_values

    template = trtllm_fp4_block_scale_routed_moe_trace
    packed = torch.zeros((SEQ_LEN, TOP_K), dtype=torch.int32)
    values = ordered_input_values(template, {"topk_ids": packed})
    keys = list(template.inputs)
    assert values[keys.index("topk_ids")] is packed
    assert values[keys.index("topk_weights")] is None


def test_references_accept_the_split_weights():
    """The template hands a replay `topk_weights` under its own name, so every
    routed reference has to accept it rather than swallowing it in a kwargs
    bag."""
    import inspect

    from flashinfer.trace.templates import moe

    for name in (
        "_trtllm_fp4_block_scale_routed_moe_reference",
        "_trtllm_fp8_block_scale_routed_moe_reference",
        "_trtllm_fp8_per_tensor_scale_routed_moe_reference",
        "_trtllm_bf16_routed_moe_reference",
    ):
        signature = inspect.signature(getattr(moe, name))
        assert "topk_weights" in signature.parameters, name
