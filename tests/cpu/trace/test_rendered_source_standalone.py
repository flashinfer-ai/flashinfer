"""Verify dumped ``init``/``reference`` source strings are runnable standalone.

Dump-time verification calls the live module functions, whose helpers resolve
via module globals — so a rendered string that misses an inlined dependency
(e.g. ``_trtllm_kv_from_cache``) still "works" at dump time and only breaks
for downstream consumers that ``exec()`` the JSON. These tests exec the
rendered strings in a fresh namespace and invoke them once on CPU.
"""

import json
from pathlib import Path

import pytest
import torch

FI_TRACE_OUT = Path(__file__).resolve().parents[2] / "trace/fi_trace_out"
BLOCK_SPARSE_JSON = (
    FI_TRACE_OUT / "trtllm_batch_decode_block_sparse_h16_kv2_d128_ps16.json"
)

_INIT_KWARGS = dict(
    num_tokens=4,
    num_heads=16,
    num_kv_heads=2,
    head_dim=128,
    page_size=16,
    batch_size=4,
    max_pages_per_seq=8,
    device="cpu",
)


def _exec_in_fresh_namespace(source: str) -> dict:
    namespace: dict = {}
    exec(source, namespace)  # noqa: S102
    return namespace


@pytest.mark.cpu_only
def test_block_sparse_json_init_and_reference_standalone():
    """The committed block-sparse JSON must exec and run without flashinfer."""
    doc = json.loads(BLOCK_SPARSE_JSON.read_text())

    init_ns = _exec_in_fresh_namespace(doc["init"])
    init_fn = init_ns["_trtllm_batch_decode_block_sparse_init"]
    inputs = init_fn(**_INIT_KWARGS)
    assert inputs["enable_block_sparse_attention"] is True
    assert inputs["block_tables"].shape == (2, 4, 8)
    assert inputs["seq_lens"].shape == (2, 4)

    ref_ns = _exec_in_fresh_namespace(doc["reference"])
    ref_fn = ref_ns["_trtllm_batch_decode_block_sparse_reference"]
    output = ref_fn(**inputs)
    assert output.shape == inputs["query"].shape
    assert output.dtype == inputs["query"].dtype
    assert torch.isfinite(output.float()).all()


@pytest.mark.cpu_only
def test_dcp_token_json_init_uses_schema_head_dim():
    """The saved DCP trace must initialize its constant width without an override."""
    doc = json.loads(
        (FI_TRACE_OUT / "decode_cp_a2a_lse_reduce_tokens_d512.json").read_text()
    )
    init_ns = _exec_in_fresh_namespace(doc["init"])
    init_fn = init_ns["_decode_cp_a2a_lse_reduce_token_init"]
    inputs = init_fn(batch=4, heads=2, cp_size=8, workspace_bytes=16, device="cpu")

    head_dim = doc["axes"]["head_dim"]["value"]
    assert inputs["partial_o"].shape == (4, 8, 2, head_dim)
    assert inputs["partial_lse"].shape == (4, 8, 2)
    assert inputs["partial_lse"].dtype == torch.float32
    assert inputs["mask"].shape == (4,)
    assert inputs["mask"].dtype == torch.bool

    ref_ns = _exec_in_fresh_namespace(doc["reference"])
    output = ref_ns["_decode_cp_a2a_lse_reduce_reference"](**inputs)
    assert output.shape == (4, 2, head_dim)
    assert output.dtype == inputs["partial_o"].dtype
    assert torch.isfinite(output.float()).all()


@pytest.mark.cpu_only
def test_dcp_trace_dispatch_selects_template_for_fi_init():
    """fi_init passes axis values, so dispatch must not require partial_o."""
    from flashinfer.trace.templates.comm import (
        decode_cp_a2a_lse_reduce_token_trace,
        decode_cp_a2a_lse_reduce_trace,
        decode_cp_a2a_lse_reduce_trace_dispatch,
    )

    tpl = decode_cp_a2a_lse_reduce_trace_dispatch(batch=4, heads=2, cp_size=8)
    assert tpl is decode_cp_a2a_lse_reduce_token_trace
    inputs = tpl.init(batch=4, heads=2, cp_size=8, device="cpu")
    assert inputs["partial_o"].shape == (4, 8, 2, 512)
    assert inputs["mask"].shape == (4,)

    tpl = decode_cp_a2a_lse_reduce_trace_dispatch(heads=2, cp_size=8)
    assert tpl is decode_cp_a2a_lse_reduce_trace
    inputs = tpl.init(heads=2, cp_size=8, device="cpu")
    assert inputs["partial_o"].shape == (8, 2, 128)


@pytest.mark.cpu_only
def test_dense_trtllm_decode_reference_renders_standalone():
    """The dense decode reference shares helpers; its rendered source must too."""
    from flashinfer.trace.template import _render_reference_source
    from flashinfer.trace.templates.attention import (
        _trtllm_batch_decode_init,
        _trtllm_batch_decode_reference,
    )

    source = _render_reference_source(_trtllm_batch_decode_reference)
    namespace = _exec_in_fresh_namespace(source)
    assert "_trtllm_kv_from_cache" in namespace
    assert "_trtllm_paged_attention_reference" in namespace

    inputs = _trtllm_batch_decode_init(**_INIT_KWARGS)
    output = namespace["_trtllm_batch_decode_reference"](**inputs)
    assert output.shape == inputs["query"].shape
    assert torch.isfinite(output.float()).all()


@pytest.mark.cpu_only
def test_trtllm_gen_routing_init_renders_standalone():
    """The routing init must not leak flashinfer names into the dumped source.

    ``routing_method`` is the trap here: writing ``RoutingMethodType.Renormalize``
    dumps fine (the live module resolves it) but leaves a NameError for anyone
    exec'ing the JSON, so the init emits the plain enum value instead.
    """
    from flashinfer.trace.template import _render_init_source
    from flashinfer.trace.templates.moe import _trtllm_gen_routing_init

    namespace = _exec_in_fresh_namespace(_render_init_source(_trtllm_gen_routing_init))
    inputs = namespace["_trtllm_gen_routing_init"](
        num_tokens=4, num_experts=8, top_k=2, device="cpu"
    )
    assert inputs["routing_logits"].shape == (4, 8)
    assert inputs["routing_method"] == 1  # RoutingMethodType.Renormalize
    assert inputs["top_k"] == 2


PAGED_MQA_FP4_JSON = FI_TRACE_OUT / "fp4_paged_mqa_logits_nn2_H64_Dp64_bs64.json"
PAGED_MQA_FP8_JSON = FI_TRACE_OUT / "fp8_paged_mqa_logits_nn2_H64_D128_bs64.json"

# num_heads / head_dim are fixed by the FP4 kernel; keep the rest small so the
# pure-torch reference stays quick on CPU.
_PMQA_INIT_KWARGS = dict(
    batch_size=1,
    next_n=1,
    num_heads=64,
    head_dim=128,
    block_size=64,
    max_seq_len=256,
    device="cpu",
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "json_path,prefix",
    [
        (PAGED_MQA_FP4_JSON, "_fp4_paged_mqa_logits"),
        (PAGED_MQA_FP8_JSON, "_fp8_paged_mqa_logits"),
    ],
    ids=["fp4", "fp8"],
)
def test_paged_mqa_logits_json_init_and_reference_standalone(json_path, prefix):
    """The committed paged-MQA JSONs must exec and run without flashinfer.

    A rendered string that omits an inlined dependency still "works" at dump
    time, because the live module globals resolve it -- so this only shows up
    for a consumer that exec()s the JSON. The committed FP4 artifact previously
    called _pack_ue8m0_to_int() without defining it (and emitted
    _quantize_to_fp4_e2m1 twice), which this test now catches.
    Regression for PR #4365 review r3825110225.
    """
    doc = json.loads(json_path.read_text())

    init_ns = _exec_in_fresh_namespace(doc["init"])
    init_fn = init_ns[f"{prefix}_init"]
    inputs = init_fn(**_PMQA_INIT_KWARGS)

    ref_ns = _exec_in_fresh_namespace(doc["reference"])
    ref_fn = ref_ns[f"{prefix}_reference"]
    out = ref_fn(**inputs)

    rows = _PMQA_INIT_KWARGS["batch_size"] * _PMQA_INIT_KWARGS["next_n"]
    assert out.shape == (rows, _PMQA_INIT_KWARGS["max_seq_len"])
    # dtype comes from the reference's own default; it must match what the
    # artifact's output schema advertises.
    assert str(out.dtype).rsplit(".", 1)[-1] == doc["outputs"]["logits"]["dtype"]
    assert torch.isfinite(out.float()[out.float() > float("-inf")]).all()


@pytest.mark.cpu_only
def test_fp4_e2m1_trace_reference_rounds_midpoints_to_even():
    """FP4 E2M1 trace references must use IEEE-754 round-to-nearest-even (#9828)."""
    from flashinfer.trace.templates.quantize import fp4_quantize_trace

    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    midpoints = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32
    )
    lower = torch.nextafter(midpoints, torch.zeros_like(midpoints))
    upper = torch.nextafter(midpoints, torch.full_like(midpoints, torch.inf))

    magnitudes = torch.cat((levels, lower, midpoints, upper))
    expected_pos_codes = torch.tensor(
        list(range(8)) + list(range(7)) + [0, 2, 2, 4, 4, 6, 6] + list(range(1, 8)),
        dtype=torch.uint8,
    )
    # Exclude -0.0 so sign bit is strictly determined by block < 0.
    neg_mask = magnitudes > 0
    neg_magnitudes = -magnitudes[neg_mask]
    neg_codes = expected_pos_codes[neg_mask] | 0x08

    all_vals = torch.cat((magnitudes, neg_magnitudes))
    all_codes = torch.cat((expected_pos_codes, neg_codes))

    # Block size 16 with element [1] = 6.0 pins block scale to 1.0 (0x38 in E4M3)
    # and high nibble of byte 0 to 0x7.
    inputs = torch.zeros((all_vals.numel(), 16), dtype=torch.float32)
    inputs[:, 0] = all_vals
    inputs[:, 1] = 6.0
    expected_packed = torch.zeros((all_vals.numel(), 8), dtype=torch.uint8)
    expected_packed[:, 0] = 0x70 | all_codes

    packed, scales = fp4_quantize_trace.reference(inputs, global_scale=torch.ones(1))
    assert torch.equal(packed, expected_packed)
    assert (scales.view(torch.uint8) == 0x38).all()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "json_name,fn_name,mode",
    [
        ("fp4_quantize_k4096.json", "_fp4_quantize_reference", "fp4"),
        ("fp4_quantize_k7168.json", "_fp4_quantize_reference", "fp4"),
        ("nvfp4_quantize_k4096.json", "_nvfp4_quantize_reference", "nvfp4"),
        ("mxfp4_quantize_k4096.json", "_mxfp4_quantize_reference", "mxfp4"),
        (
            "silu_and_mul_nvfp4_quantize_k16384.json",
            "_silu_and_mul_nvfp4_quantize_reference",
            "silu_nvfp4",
        ),
    ],
)
def test_fp4_quantize_json_references_standalone_and_rne(json_name, fn_name, mode):
    """Committed FP4 quantize JSONs must run standalone and round 0.75 -> 1.0 (#9828)."""
    doc = json.loads((FI_TRACE_OUT / json_name).read_text())
    ref_fn = _exec_in_fresh_namespace(doc["reference"])[fn_name]

    for first, expected_byte in ((0.5, 0x71), (0.75, 0x72), (1.0, 0x72)):
        block_size = 32 if mode == "mxfp4" else 16
        x = torch.zeros((1, block_size), dtype=torch.float16)
        x[0, 0] = first
        # For MXFP4 (UE8M0 power-of-two scale), amax=6.0 gives floor(log2(1.0))=0 -> scale=1.0.
        x[0, 1] = 6.0
        if mode == "fp4":
            packed, _ = ref_fn(x, global_scale=torch.ones(1))
        elif mode == "nvfp4":
            packed, _ = ref_fn(x, torch.ones(1))
        elif mode == "mxfp4":
            packed, _ = ref_fn(x)
        else:
            # sigmoid(32.0) == 1.0 in FP32, so SiLU(32.0) * (x / 32.0) == x.
            x_f32 = x.to(torch.float32)
            fused = torch.cat((torch.full_like(x_f32, 32.0), x_f32 / 32.0), dim=-1)
            packed, _ = ref_fn(fused, global_scale=torch.ones(1))
        assert packed[0, 0].item() == expected_byte
