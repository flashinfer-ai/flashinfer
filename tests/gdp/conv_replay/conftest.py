# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # tests/gdp/conv_replay/ (reference, fixtures)


def pytest_addoption(parser):
    """--full: upstream FlashInfer's tier option (scripts/infra/test_sharding/pytest_options.py registers it, with this
    guard, for the FlashInfer tree); registered here only if nothing registered it yet, so the tests run the same
    standalone and in the FlashInfer tree."""
    if getattr(parser, "_flashinfer_full_registered", False):
        return
    parser.getgroup("flashinfer").addoption(
        "--full",
        dest="full",
        action="store_true",
        default=False,
        help="run full parameter matrices instead of regular subsets",
    )
    parser._flashinfer_full_registered = True


def full_tier(config):
    """The full tier: --full."""
    return bool(config.getoption("--full", default=False))


# The default tier's GPU cases: a smoke set of a few minutes from a cold JIT cache on one B200. Per test function
# ("file::function"), the parameter ids it keeps (ALL: every case not marked full / slow). A GPU case not listed here
# (and every full / slow case) runs with --full only; CPU cases (the contract and argument checks, the dispatch tables,
# the kernel overview) always run. The set covers each kernel path (fused, the separate conv -> GDP pair), history
# layout (banked, canonical), gated-norm placement, state dtype (FP16, BF16, FP32), materialize, gate prep, the
# framework pool layouts, and the contract checks that launch, mostly at T 8 / 4 / 1 so the cases share compiles.
# Tests with a state_dtype parameter (fixtures.STATE_DTYPES) list their fp16 and fp8 ids; float8_e4m3fn-only tests
# (test_fp8.py, test_work_table.py) have their own rows.
ALL = None
SMOKE = {
    "test_gdp_conv_replay.py::test_step_matches_reference": {"8-1", "4-56", "1-100"},
    "test_gdp_conv_replay.py::test_fused_matches_pair_chained": {"8-16-80"},
    "test_gdp_conv_replay.py::test_chain": {"8-4-True"},
    "test_gdp_conv_replay.py::test_stochastic_rounding_seed": ALL,
    "test_gdp_conv_replay.py::test_fused_zero_inactive_out": {"8-4"},
    "test_gdp_conv_replay.py::test_conv_rows_need_not_divide_hist_slots": ALL,
    "test_hist_layout.py::test_banked_matches_canonical": {
        "fp16-8-16-True-False-padded",
        "fp8-8-16-True-False-padded",
        "fp16-4-16-False-False-padded",
        "fp8-4-16-False-False-padded",
    },
    "test_hist_layout.py::test_banked_input_checks": ALL,
    "test_hist_layout.py::test_two_layouts_one_process": {"True"},
    "test_bf16_state.py::test_bf16_step_matches_reference": {"8-64-80-None"},
    "test_bf16_state.py::test_bf16_roundingbits": {"8-4-True"},
    "test_bf16_state.py::test_bf16_nonflush_matches_fp16_bytes": {"4-64-False"},
    "test_fp32_state.py::test_fp32_step_matches_reference": {"8-16-80-minimal"},
    "test_fp32_state.py::test_fp32_fused_not_implemented": ALL,
    "test_fp32_state.py::test_fp32_bad_state_changes_nothing": ALL,
    "test_fp32_state.py::test_fp32_banked_matches_canonical": {"8-16-padded"},
    "test_gated_norm.py::test_gated_norm": {
        "1-4-True-banked-True-epilogue_lanes",
        "1-4-True-banked-True-standalone",
        "1-4-True-banked-True-epilogue_smem_rows",
        "3-9-False-canonical-True-epilogue_lanes",
    },
    "test_gated_norm.py::test_placement_dispatch": ALL,
    "test_gated_norm.py::test_cuda_graph": {"1-4-epilogue_lanes"},
    "test_gated_norm.py::test_launch_dependents_dependent_reads_final_out": {
        "1-4-True-None"
    },
    "test_gated_norm.py::test_gated_rmsnorm_fp64": {"7-6"},
    "test_gated_norm.py::test_gated_rmsnorm_rows_dynamic": ALL,
    "test_materialize.py::test_matches_oracle": {
        "4-banked-16-float16",
        "4-canonical-16-bfloat16",
        "4-canonical-16-float32",
    },
    "test_materialize.py::test_chain_boundaries_and_restart": {"4-banked-16-float16"},
    "test_materialize.py::test_input_checks": ALL,
    "test_materialize.py::test_stochastic_rounding_bits": {"banked-float16"},
    "test_materialize.py::test_fp8_matches_standard": {
        "8-banked-16-sr-lsq",
        "8-banked-16-rn-norm",
    },
    "test_materialize.py::test_fp8_matches_decode_flush": {
        "4-banked-False",
        "8-canonical-True",
    },
    "test_materialize.py::test_fp8_input_checks": ALL,
    "test_materialize.py::test_fp8_scale_tables_match_pools": ALL,
    "test_fp8_state.py::test_gpu_and_graph": ALL,
    "test_fp8_state.py::test_dequantize_rounds_once": ALL,
    "test_gate_prep.py::test_gate_prep_identity": {"8-1-80"},
    "test_gate_prep.py::test_gate_prep_launch_configs": {"cfg0-canonical-False"},
    "test_gate_prep.py::test_gate_prep_misaligned": {"cfg0-canonical-logits"},
    "test_gate_prep.py::test_gate_prep_softplus_log1p": {"1-600-8"},
    "test_pool_resize.py::test_pool_resize_one_compile": {"8-16-True-banked-None"},
    "test_framework_layouts.py::test_framework_layout_bytes": {
        "8-4-True-vllm",
        "8-4-True-trt",
    },
    "test_framework_layouts.py::test_framework_layout_canonical": {"8-4-True-vllm"},
    "test_framework_layouts.py::test_bad_pool_layouts_rejected": {"0-True", "0-False"},
    "test_framework_layouts.py::test_handoff_reference_matches_vllm_update": {"4-8-2"},
    "test_framework_layouts.py::test_handoff_zero_metadata": {"8-4-10-True-banked"},
    "test_contract.py::test_single_request": {"1-8-1-23-True0", "1-8-1-0-False0"},
    "test_contract.py::test_input_validation": ALL,
    "test_contract.py::test_hist_wrap": {"8-4"},
    "test_contract.py::test_heads": {"8-8-1"},
    "test_contract.py::test_no_pdl": {"8-16"},
    "test_contract.py::test_pdl_off_keeps_internal_chaining": {"True-None"},
    "test_contract.py::test_graph_replay": {"8-4-fp16", "8-4-fp8"},
    "test_contract.py::test_fast_path_matches_full_path": {"8-4-None-canonical"},
    "test_contract.py::test_fast_path_rejects_like_full_path": {"8-4-True"},
    "test_contract.py::test_u_scale_after_warm_call_raises": ALL,
    "test_contract.py::test_short_history_pool_after_warm_call_raises": ALL,
    "test_contract.py::test_zero_line_pools_after_warm_call_raise": ALL,
    "test_contract.py::test_run_time_batch": {"8-batches0-True"},
    "test_contract.py::test_workspace": {"8-4-True"},
    "test_contract.py::test_heads_not_multiple_of_4": {"8-6-4-None"},
    "test_contract.py::test_padding_conv_state_indices_negative": {"8-4-None"},
    "test_contract.py::test_fused_required_above_one_wave": ALL,
    "test_contract.py::test_flush_min_edge_accepted": ALL,
    "test_contract.py::test_silu_forms": {"ex2rcp-8-4"},
    "test_contract.py::test_flush_min": {"8-5"},
    "test_contract.py::test_hist_slots_any": {"8-4-24"},
    "test_contract.py::test_mixed_tokens": ALL,
    "test_contract.py::test_fused_separate_alternation": {"8-16"},
    "test_contract.py::test_minimal_hist": {"8-3-None"},
    "test_contract.py::test_undersized_hist_raise": {"8"},
    "test_contract.py::test_oversized_hist_raise": ALL,
    "test_contract.py::test_all_padding": {"8-4-fp16", "8-4-fp8"},
    "test_contract.py::test_padding_garbage_metadata": {"8-4"},
    "test_contract.py::test_null_block_id": {"8-4-True-fp16", "8-4-True-fp8"},
    "test_contract.py::test_null_block_id_compile_keys": ALL,
    "test_contract.py::test_inproj_layout": {"8-4-compact"},
    "test_contract.py::test_deterministic": {"8-16-fp16", "8-16-fp8"},
    "test_contract.py::test_device_arch": ALL,
    "test_contract.py::test_shared_value_without_rand_seed_raises": ALL,
    "test_contract.py::test_unused_rand_seed_ignored": ALL,
    "test_contract.py::test_stochastic_rounding_modes_match_forced_flag": {
        "8-4-True-dtype0"
    },
    "test_lower_bound.py::test_lower_bound_matches_reference": {"8-16-True-dtype0"},
    "test_lower_bound.py::test_lower_bound_load_first_gate_prep": ALL,
    "test_lower_bound.py::test_lower_bound_norm_on": {"4-16-True-standalone"},
    "test_validate.py::test_validate_metadata": ALL,
    "test_validate.py::test_validate_banked": ALL,
    "test_validate.py::test_validate_padding_rows_unchecked": ALL,
    "test_validate.py::test_validate_out_overlap": ALL,
    "test_validate.py::test_validate_workspace_overlap": ALL,
    "test_validate.py::test_validate_valid_call_bytes": ALL,
    "test_validate.py::test_flush_min_type_after_warm_call": ALL,
    # float8_e4m3fn: the FP8-only checks (test_fp8.py: quantizer bits, the FP8 standard on steps and chains, the FP8
    # dispatch tables; test_work_table.py), one representative each.
    "test_fp8.py::test_bits_conv": {"8-16-80"},
    "test_fp8.py::test_bits_u": {"8-16-80"},
    "test_fp8.py::test_bits_state_fixture": {"7-False", "7-True"},
    "test_fp8.py::test_bits_state_multi": ALL,
    "test_fp8.py::test_kq_fixed_scale_guard": ALL,
    "test_fp8.py::test_q_code_mul_guard": ALL,
    "test_fp8.py::test_fp8_launcher_reuse": ALL,
    "test_fp8.py::test_kq_fixed_gate_saturation": ALL,
    # FP8 state flavours: the default tier runs the default one only (stochastic rounding, least-squares fit,
    # "sr-lsq"); --full runs RNE and the norm fit too.
    "test_fp8.py::test_step": {"8-16-80-sr-lsq", "4-4-80-sr-lsq"},
    "test_fp8.py::test_gated_norm": {"8-64-80-epilogue_lanes"},
    "test_fp8.py::test_edge_rows": {"zero_rows-1600"},
    "test_fp8.py::test_chain_lockstep": {"8-False-100-8-6-sr-lsq"},
    "test_fp8.py::test_strided_pools_match_dense": {"8-16"},
    "test_fp8.py::test_d_range": {"16000.0-True"},
    "test_fp8.py::test_fold_matches_emulator": {"8-16-80"},
    "test_fp8.py::test_conv_rate_x2_exact": ALL,
    "test_fp8.py::test_fp8_plan_delta": ALL,
    "test_fp8.py::test_fp8_norm_on_table": ALL,
    "test_fp8.py::test_fp8_table_plan_keys_and_seeds": ALL,
    "test_fp8.py::test_fp8_path_order_knob": {"1-512-80-False-True-True"},
    "test_fp8.py::test_fp8_run_time_batch": {"T4-fused", "T4-separate"},
    "test_fp8.py::test_fp8_graph_run_time_batch": ALL,
    "test_fp8.py::test_fp8_batch_limit": ALL,
    "test_fp8.py::test_conv_g_log1p": {"1-600-8"},
    "test_fp8.py::test_fused_chain": {"8-False-8-80-4"},
    "test_fp8.py::test_negative_scale": ALL,
    "test_fp8.py::test_flush_range": ALL,
    "test_fp8.py::test_fused_default_and_regs": ALL,
    "test_fp8.py::test_fp8_fused_flush_min_ct": ALL,
    "test_fp8.py::test_fp8_fused_family": ALL,
    "test_fp8.py::test_fp8_fused_phase_bytes": {"4-96-8-split-None"},
    "test_fp8.py::test_fp8_fused_phase_needs_order": ALL,
    "test_fp8.py::test_validation": ALL,
    "test_fp8.py::test_l2qv_discard_matches_demote": ALL,
    "test_work_table.py::test_work_table_bytes": {
        "8-160-8-True-perm",
        "4-64-8-False-rec",
    },
    "test_work_table.py::test_perm_table_large": {"8-1152"},
    "test_work_table.py::test_work_table_banked_conv_row": {"7-24-8-rec"},
    "test_work_table.py::test_work_table_rejects": ALL,
    "test_work_table.py::test_work_table_hist_len_field": ALL,
    "test_work_table.py::test_fused_work_table_rule": ALL,
}
GPU_REASON = (
    "needs an sm_100 / sm_103 GPU"  # fixtures.GPU's (and test_benchmark's) skip reason
)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "full: a case outside the default tier (a dispatch row, dtype or layout variant "
        "the default tier covers with a representative); runs with --full",
    )
    config.addinivalue_line(
        "markers", "slow: a large-memory or long case; runs with --full"
    )


def _needs_gpu(item):
    return any(
        m.kwargs.get("reason") == GPU_REASON for m in item.iter_markers("skipif")
    )


def _in_smoke(item):
    """A GPU case the SMOKE table keeps."""
    key = f"{Path(str(item.fspath)).name}::{item.originalname}"
    if key not in SMOKE:
        return False
    ids = SMOKE[key]
    callspec = getattr(item, "callspec", None)
    return ids is ALL or (callspec is not None and callspec.id in ids)


def pytest_collection_modifyitems(config, items):
    """The default tier deselects the full and slow cases and the GPU cases outside the SMOKE table; --full runs every
    case. Session-wide hook: only this directory's tests are deselected (in the FlashInfer tree, other tests are
    untouched)."""
    if full_tier(config):
        return
    keep, drop = [], []
    for item in items:
        mine = HERE in Path(str(item.fspath)).resolve().parents
        out = (
            item.get_closest_marker("full")
            or item.get_closest_marker("slow")
            or (_needs_gpu(item) and not _in_smoke(item))
        )
        (drop if mine and out else keep).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


@pytest.fixture(autouse=True)
def _host_threads():
    """Limit torch's intra-op threads during each of these tests (GDP_TESTS_THREADS, default 8) and restore the
    previous setting afterward, so other test directories in the same session keep theirs. The host-side work (input
    draws, the FP64 reference) gains little beyond a few threads, and torch's default of one thread per core
    oversubscribes the host when several test processes share it. Inter-op threads are not used here."""
    threads = int(os.environ.get("GDP_TESTS_THREADS", "8"))
    if threads < 1:
        raise ValueError(f"GDP_TESTS_THREADS must be >= 1, got {threads}")
    try:
        import torch
    except ImportError:  # collection without torch
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def _fresh_launchers():
    """Every test starts and ends without cached launchers (gdp_conv_replay_kernels.op._clear_launchers), so no test
    takes a launcher validated by another test's tensors or patched kernels."""
    try:
        from flashinfer.gdp_conv_replay_kernels import op
    except Exception:  # noqa: BLE001 (collection without the package's dependencies)
        yield
        return
    op._clear_launchers()
    yield
    op._clear_launchers()
