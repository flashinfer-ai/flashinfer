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

"""CPU tests for unified PrimTS AttentionTuning and softmax_rescale_threshold_log2."""

import dataclasses
import inspect
import math
from types import SimpleNamespace

import pytest
import torch

from flashinfer.attention.prims_ts import (
    AttentionTuning,
    BatchDecodePagedTSWrapper,
    BatchMLADecodePagedTSWrapper,
    BatchPrefillPagedTSWrapper,
    BatchPrefillTSWrapper,
    BatchSparseMLADecodePagedTSWrapper,
    BlockSparsePagedTSWrapper,
    BlockSparseTSWrapper,
    MLAAttentionTuning,
    QTokenKvBlockSparsePagedTSWrapper,
    batch_decode_with_paged_kv_cache,
    batch_mla_decode_with_paged_kv_cache,
    batch_prefill,
    batch_prefill_with_paged_kv_cache,
    batch_sparse_mla_decode_with_paged_kv_cache,
    block_sparse_attention,
    block_sparse_attention_with_paged_kv_cache,
    q_token_kv_block_sparse_attention_with_paged_kv_cache,
)
from flashinfer.attention.prims_ts.common.tuning import (
    DEFAULT_SOFTMAX_RESCALE_THRESHOLD_LOG2,
    canonicalize_softmax_rescale_threshold_log2,
    format_softmax_rescale_threshold_trace_parts,
    max_softmax_rescale_threshold_log2,
    resolve_attention_tuning,
)
from flashinfer.attention.prims_ts.variants.block_sparse.config import (
    BlockSparseCompileKey,
    resolve_block_sparse_softmax_rescale_threshold_log2,
)
from flashinfer.attention.prims_ts.variants.context import compile as context_compile
from flashinfer.attention.prims_ts.variants.decode import (
    PrimsTSBatchDecodePlan,
    prepare_batch_decode_plan,
)
from flashinfer.attention.prims_ts.variants.decode.launch import (
    DecodeLaunchSpec,
    apply_decode_softmax_rescale_threshold,
    decode_reducer_compile_spec,
)
from flashinfer.attention.prims_ts.variants.mla_decode import (
    sparse_plan as mla_sparse_plan,
)
from flashinfer.attention.prims_ts.variants.mla_decode.kernel import (
    sparse_selection as mla_sparse_selection,
)
from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.prims.config import (
    Nvfp4PrimsConfig,
)
from flashinfer.trace.templates.attention import (
    attention_ts_decode_trace_dispatch,
    prims_ts_block_sparse_trace_dispatch,
    prims_ts_decode_mla_one_shot_trace_dispatch,
    prims_ts_paged_block_sparse_trace_dispatch,
)


@pytest.mark.cpu_only
def test_attention_tuning_contract_and_canonicalization():
    assert MLAAttentionTuning is AttentionTuning
    assert DEFAULT_SOFTMAX_RESCALE_THRESHOLD_LOG2 == 0.0
    tuning = AttentionTuning()
    assert tuning.softmax_rescale_threshold_log2 is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        tuning.softmax_rescale_threshold_log2 = 2.0  # type: ignore[misc]

    for p_dtype, bound in (
        ("e4m3", 8.0),
        (torch.float8_e4m3fn, 8.0),
        ("fp16", 8.0),
        (torch.float16, 8.0),
        ("bf16", 32.0),
        (torch.bfloat16, 32.0),
    ):
        assert max_softmax_rescale_threshold_log2(p_dtype) == bound
        for zero in (None, 0, 0.0, -0.0):
            res = canonicalize_softmax_rescale_threshold_log2(zero, p_dtype=p_dtype)
            assert res == 0.0 and not math.copysign(1.0, res) < 0.0
        assert (
            canonicalize_softmax_rescale_threshold_log2(bound, p_dtype=p_dtype) == bound
        )
        for bad in (-0.1, bound + 0.1, math.nan, math.inf, 1e-46):
            with pytest.raises(ValueError, match="softmax_rescale_threshold_log2"):
                canonicalize_softmax_rescale_threshold_log2(bad, p_dtype=p_dtype)

    for bad_type in (True, False, "4.0", 1 + 0j):
        with pytest.raises(TypeError, match="real number"):
            canonicalize_softmax_rescale_threshold_log2(bad_type, p_dtype="bf16")

    assert resolve_attention_tuning(None, p_dtype="bf16") == 0.0
    assert (
        resolve_attention_tuning(
            AttentionTuning(softmax_rescale_threshold_log2=16.0), p_dtype="bf16"
        )
        == 16.0
    )
    assert (
        resolve_attention_tuning(
            None, p_dtype="e4m3", legacy_softmax_rescale_threshold_log2=4.0
        )
        == 4.0
    )
    with pytest.raises(ValueError, match="not both"):
        resolve_attention_tuning(
            AttentionTuning(softmax_rescale_threshold_log2=2.0),
            p_dtype="bf16",
            legacy_softmax_rescale_threshold_log2=2.0,
        )
    with pytest.raises(TypeError, match="AttentionTuning"):
        resolve_attention_tuning(2.0, p_dtype="bf16")  # type: ignore[arg-type]


@pytest.mark.cpu_only
def test_public_primts_entrypoints_accept_tuning():
    surfaces = (
        BatchDecodePagedTSWrapper.plan,
        batch_decode_with_paged_kv_cache,
        prepare_batch_decode_plan,
        BatchPrefillTSWrapper.plan,
        batch_prefill,
        BatchPrefillPagedTSWrapper.plan,
        batch_prefill_with_paged_kv_cache,
        BlockSparseTSWrapper.plan,
        block_sparse_attention,
        BlockSparsePagedTSWrapper.plan,
        block_sparse_attention_with_paged_kv_cache,
        QTokenKvBlockSparsePagedTSWrapper.plan,
        q_token_kv_block_sparse_attention_with_paged_kv_cache,
        BatchMLADecodePagedTSWrapper.plan,
        batch_mla_decode_with_paged_kv_cache,
        BatchSparseMLADecodePagedTSWrapper.plan,
        batch_sparse_mla_decode_with_paged_kv_cache,
    )
    for fn in surfaces:
        param = inspect.signature(fn).parameters["tuning"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is None
        assert "AttentionTuning" in str(param.annotation)


@pytest.mark.cpu_only
def test_decode_threshold_default_guards_and_reducer_key():
    try:
        from flashinfer.attention.prims_ts.variants.decode.kernel.config import (
            FmhaDecodeConfig,
        )
    except ImportError:
        pass
    else:
        assert FmhaDecodeConfig().softmax_rescale_threshold_log2 == 0.0
    plan_fields = {f.name: f for f in dataclasses.fields(PrimsTSBatchDecodePlan)}
    assert plan_fields["softmax_rescale_threshold_log2"].default == 0.0

    @dataclasses.dataclass(frozen=True)
    class _Cfg:
        pv_dtype: str
        use_keeps_mma_ab: bool
        use_split_kv: bool = False
        use_separate_reduction_kernel: bool = False
        o_dtype: str = "bf16"
        softmax_rescale_threshold_log2: float = 0.0

        @property
        def supports_deferred_softmax_anchor(self) -> bool:
            if not self.use_keeps_mma_ab:
                return False
            return not (
                self.use_split_kv
                and not self.use_separate_reduction_kernel
                and self.o_dtype != "bf16"
            )

    def _spec(cfg):
        return DecodeLaunchSpec(
            config=cfg,  # type: ignore[arg-type]
            max_active_clusters=148,
            policy=(),
            scratch_shapes=((), (), ()),
        )

    # Keeps keeps threshold; Swaps and FP16 fused split-KV normalize to 0.0;
    # FP16 separate-reduction keeps threshold.
    kept, eff = apply_decode_softmax_rescale_threshold(
        _spec(_Cfg("bf16", True)), AttentionTuning(softmax_rescale_threshold_log2=12.0)
    )
    assert eff == 12.0 and kept.config.softmax_rescale_threshold_log2 == 12.0

    swaps, eff_s = apply_decode_softmax_rescale_threshold(
        _spec(_Cfg("e4m3", False)), AttentionTuning(softmax_rescale_threshold_log2=4.0)
    )
    assert eff_s == 0.0 and swaps.config.softmax_rescale_threshold_log2 == 0.0

    fused, eff_f = apply_decode_softmax_rescale_threshold(
        _spec(_Cfg("e4m3", True, use_split_kv=True, o_dtype="fp16")),
        AttentionTuning(softmax_rescale_threshold_log2=8.0),
    )
    assert eff_f == 0.0 and fused.config.softmax_rescale_threshold_log2 == 0.0

    sep, eff_sep = apply_decode_softmax_rescale_threshold(
        _spec(
            _Cfg(
                "e4m3",
                True,
                use_split_kv=True,
                use_separate_reduction_kernel=True,
                o_dtype="fp16",
            )
        ),
        AttentionTuning(softmax_rescale_threshold_log2=4.0),
    )
    assert eff_sep == 4.0 and sep.config.softmax_rescale_threshold_log2 == 4.0

    with pytest.raises(ValueError, match="softmax_rescale_threshold_log2"):
        apply_decode_softmax_rescale_threshold(
            _spec(_Cfg("e4m3", False)),
            AttentionTuning(softmax_rescale_threshold_log2=9.0),
        )

    # Standalone FP8 reducer compile spec must preserve softmax_rescale_threshold_log2.
    @dataclasses.dataclass(frozen=True)
    class _Spec:
        config_items: tuple[tuple[str, object], ...]
        scale_types: tuple[bool, bool] = (True, False)

    reducer = decode_reducer_compile_spec(
        _Spec((("softmax_rescale_threshold_log2", 4.0), ("tile_size_q", 64)))  # type: ignore[arg-type]
    )
    assert dict(reducer.config_items)["softmax_rescale_threshold_log2"] == 4.0


@pytest.mark.cpu_only
def test_context_block_sparse_and_nvfp4_prims_defaults_and_bounds():
    assert {f.name: f for f in dataclasses.fields(BlockSparseCompileKey)}[
        "softmax_rescale_threshold_log2"
    ].default == 0.0
    nvfp4_cfg = Nvfp4PrimsConfig(
        tile_q=64,
        heads_q_per_kv=16,
        num_kv_heads=1,
        group_size=1,
        interleaved_kv=False,
        is_direct_q1=True,
        pos_is_i64=True,
        query_major_memberships=False,
        membership_planes=1,
        use_persistent=False,
        use_route_order=False,
        use_split_kv=False,
        use_pdl=False,
        flat_locator_heads=0,
    )
    assert nvfp4_cfg.softmax_rescale_threshold_log2 == 0.0
    try:
        from flashinfer.attention.prims_ts.variants.context.kernel.config import (
            FmhaTsConfig,
        )
    except ImportError:
        pass
    else:
        assert FmhaTsConfig().softmax_rescale_threshold_log2 == 0.0

    # Block-Sparse defaults to 0.0 for FP8/Sage, normalizes Swaps, enforces P bounds.
    assert (
        resolve_block_sparse_softmax_rescale_threshold_log2(
            tuning=None,
            softmax_rescale_threshold_log2=None,
            p_dtype="e4m3",
            q_tile_size=64,
        )
        == 0.0
    )
    assert (
        resolve_block_sparse_softmax_rescale_threshold_log2(
            tuning=AttentionTuning(softmax_rescale_threshold_log2=4.0),
            softmax_rescale_threshold_log2=None,
            p_dtype="e4m3",
            q_tile_size=32,
        )
        == 0.0
    )
    with pytest.raises(ValueError, match="softmax_rescale_threshold_log2"):
        resolve_block_sparse_softmax_rescale_threshold_log2(
            tuning=AttentionTuning(softmax_rescale_threshold_log2=9.0),
            softmax_rescale_threshold_log2=None,
            p_dtype="e4m3",
            q_tile_size=64,
        )

    # Context compile specs default to 0.0, validate pv_dtype bounds, reject VC > 0.
    base_spec = dict(
        device_index=0,
        max_q_len=None,
        max_seq_len_k=None,
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=128,
        qk_dtype=torch.bfloat16,
        k_dtype=torch.bfloat16,
        v_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        mask_type="causal",
        window_left=-1,
        packed_query=False,
        head_paired=False,
        uniform_packed_lengths=False,
        has_q_offset=False,
        causal_single_kv_tile=False,
        packed_dense_k_mask=False,
        scheduler=SimpleNamespace(),
    )
    assert (
        context_compile.ContextCompileSpec(**base_spec).softmax_rescale_threshold_log2
        == 0.0
    )
    assert (
        context_compile.ContextCompileSpec(
            **base_spec, softmax_rescale_threshold_log2=16.0
        ).softmax_rescale_threshold_log2
        == 16.0
    )
    with pytest.raises(ValueError, match="softmax_rescale_threshold_log2"):
        context_compile.ContextCompileSpec(
            **{
                **base_spec,
                "qk_dtype": torch.float8_e4m3fn,
                "k_dtype": torch.float8_e4m3fn,
                "v_dtype": torch.float8_e4m3fn,
            },
            softmax_rescale_threshold_log2=9.0,
        )
    with pytest.raises(ValueError, match="VC-Attention"):
        context_compile.ContextCompileSpec(
            **{**base_spec, "vc": SimpleNamespace(v_smoothing=True)},
            softmax_rescale_threshold_log2=2.0,
        )

    # Direct NVFP4 Prims config canonicalizes -0.0 and validates [0, 32].
    assert (
        dataclasses.replace(
            nvfp4_cfg, softmax_rescale_threshold_log2=-0.0
        ).softmax_rescale_threshold_log2
        == 0.0
    )
    with pytest.raises(ValueError, match="softmax_rescale_threshold_log2"):
        dataclasses.replace(nvfp4_cfg, softmax_rescale_threshold_log2=33.0)


@pytest.mark.cpu_only
def test_sparse_mla_defaults_to_zero_and_precompiles_row_persistent(monkeypatch):
    assert not hasattr(mla_sparse_selection.SparseMlaProfile, "defer_max_update")
    monkeypatch.setattr(
        mla_sparse_plan, "resolve_cuda_device", lambda d: (torch.device("cuda", 0), 0)
    )
    monkeypatch.setattr(mla_sparse_plan, "validate_runtime_device", lambda d: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (10, 0))

    for batch_size, num_qo_heads in ((1, 16), (16, 64), (128, 128)):
        _, _, default_spec, *_ = mla_sparse_plan.resolve_sparse_mla_plan(
            "cuda:0",
            batch_size=batch_size,
            num_qo_heads=num_qo_heads,
            max_topk=2048,
            q_dtype=torch.bfloat16,
            qk_rope_head_dim=64,
            tuning=None,
        )
        _, _, explicit_spec, *_ = mla_sparse_plan.resolve_sparse_mla_plan(
            "cuda:0",
            batch_size=batch_size,
            num_qo_heads=num_qo_heads,
            max_topk=2048,
            q_dtype=torch.bfloat16,
            qk_rope_head_dim=64,
            tuning=AttentionTuning(softmax_rescale_threshold_log2=6.0),
        )
        assert default_spec.kernel.softmax_rescale_threshold_log2 == 0.0
        assert explicit_spec.kernel.softmax_rescale_threshold_log2 == 6.0
        assert default_spec != explicit_spec


@pytest.mark.cpu_only
def test_prims_ts_trace_rescale_threshold():
    assert format_softmax_rescale_threshold_trace_parts(0.0) == ("", [], "")
    suffix, tags, _ = format_softmax_rescale_threshold_trace_parts(3.5)
    assert suffix == "_rescale_thr3p5"
    assert tags == ["softmax_rescale_threshold_log2:3.5"]

    # Block-Sparse: default keeps name unchanged; tuning and legacy kwarg match.
    q = torch.empty((1, 64, 2, 128), dtype=torch.bfloat16)
    k = torch.empty((1, 128, 1, 128), dtype=torch.bfloat16)
    v = torch.empty((1, 128, 1, 128), dtype=torch.bfloat16)
    exact_bs = prims_ts_block_sparse_trace_dispatch(
        q=q, k=k, v=v, use_block_sparse=False
    )
    tuned_bs = prims_ts_block_sparse_trace_dispatch(
        q=q,
        k=k,
        v=v,
        use_block_sparse=False,
        tuning=AttentionTuning(softmax_rescale_threshold_log2=3.5),
    )
    legacy_bs = prims_ts_block_sparse_trace_dispatch(
        q=q,
        k=k,
        v=v,
        use_block_sparse=False,
        softmax_rescale_threshold_log2=3.5,
    )
    assert "_rescale_thr" not in exact_bs.name_prefix
    assert "_rescale_thr3p5" in tuned_bs.name_prefix
    assert "softmax_rescale_threshold_log2:3.5" in tuned_bs.tags
    assert tuned_bs.name_prefix == legacy_bs.name_prefix

    # Block-Sparse one-shot dispatchers use the effective threshold: SwapsMmaAb
    # profiles (q_tile_size < 64) normalize to 0.0 after P-dtype validation,
    # while Q64/Q128 KeepsMmaAb profiles retain positive thresholds.
    q4 = torch.empty((1, 64, 4, 128), dtype=torch.bfloat16)
    k1 = torch.empty((1, 128, 1, 128), dtype=torch.bfloat16)
    v1 = torch.empty((1, 128, 1, 128), dtype=torch.bfloat16)
    for q_blk, kv_blk, dense in ((8, 64, False), (64, 32, False), (8, 64, True)):
        swaps_trace = prims_ts_block_sparse_trace_dispatch(
            q=q4,
            k=k1,
            v=v1,
            q_block_size=q_blk,
            kv_block_size=kv_blk,
            use_block_sparse=not dense,
            tuning=AttentionTuning(softmax_rescale_threshold_log2=4.0),
        )
        assert "_rescale_thr" not in swaps_trace.name_prefix
        assert not any(
            t.startswith("softmax_rescale_threshold_log2:") for t in swaps_trace.tags
        )
        assert "softmax_rescale_threshold_log2=" not in swaps_trace.description
    non_div_trace = prims_ts_block_sparse_trace_dispatch(
        q=torch.empty((1, 96, 1, 128), dtype=torch.bfloat16),
        k=k1,
        v=v1,
        q_block_size=96,
        kv_block_size=64,
        tuning=AttentionTuning(softmax_rescale_threshold_log2=4.0),
    )
    assert "_rescale_thr" not in non_div_trace.name_prefix
    for q_blk, kv_blk in ((16, 64), (32, 128)):
        keeps_trace = prims_ts_block_sparse_trace_dispatch(
            q=q4,
            k=k1,
            v=v1,
            q_block_size=q_blk,
            kv_block_size=kv_blk,
            tuning=AttentionTuning(softmax_rescale_threshold_log2=4.0),
        )
        assert "_rescale_thr4" in keeps_trace.name_prefix
        assert "softmax_rescale_threshold_log2:4" in keeps_trace.tags
    with pytest.raises(ValueError, match="softmax_rescale_threshold_log2"):
        prims_ts_block_sparse_trace_dispatch(
            q=q4,
            k=k1,
            v=torch.empty((1, 128, 1, 128), dtype=torch.float8_e4m3fn),
            q_block_size=8,
            kv_block_size=64,
            tuning=AttentionTuning(softmax_rescale_threshold_log2=9.0),
        )

    # Paged block-sparse one-shot dispatcher (tuple and combined KV cache).
    tuple_cache = (
        torch.empty((4, 1, 64, 128), dtype=torch.bfloat16),
        torch.empty((4, 1, 64, 128), dtype=torch.bfloat16),
    )
    combined_cache = torch.empty((4, 2, 1, 64, 128), dtype=torch.bfloat16)
    for paged_cache in (tuple_cache, combined_cache):
        paged_swaps = prims_ts_paged_block_sparse_trace_dispatch(
            q=q4,
            paged_kv_cache=paged_cache,
            q_block_size=8,
            kv_block_size=64,
            tuning=AttentionTuning(softmax_rescale_threshold_log2=4.0),
        )
        assert "_rescale_thr" not in paged_swaps.name_prefix
        assert not any(
            t.startswith("softmax_rescale_threshold_log2:") for t in paged_swaps.tags
        )
        assert "softmax_rescale_threshold_log2=" not in paged_swaps.description
        paged_keeps = prims_ts_paged_block_sparse_trace_dispatch(
            q=q4,
            paged_kv_cache=paged_cache,
            q_block_size=16,
            kv_block_size=64,
            tuning=AttentionTuning(softmax_rescale_threshold_log2=4.0),
        )
        assert "_rescale_thr4" in paged_keeps.name_prefix
        assert "softmax_rescale_threshold_log2:4" in paged_keeps.tags
    with pytest.raises(ValueError, match="softmax_rescale_threshold_log2"):
        prims_ts_paged_block_sparse_trace_dispatch(
            q=q4,
            paged_kv_cache=torch.empty((4, 2, 1, 64, 128), dtype=torch.float8_e4m3fn),
            q_block_size=8,
            kv_block_size=64,
            tuning=AttentionTuning(softmax_rescale_threshold_log2=9.0),
        )

    # Decode & MLA: default vs positive threshold + E4M3 bound enforcement.
    k_p = torch.empty((16, 1, 32, 128), dtype=torch.bfloat16)
    v_p = torch.empty((16, 1, 32, 128), dtype=torch.bfloat16)
    dec_exact = attention_ts_decode_trace_dispatch(
        q=torch.empty((2, 16, 128), dtype=torch.bfloat16),
        paged_kv_cache=(k_p, v_p),
        block_tables=torch.zeros((2, 8), dtype=torch.int32),
        seq_lens_kv=torch.tensor([128, 128], dtype=torch.int32),
    )
    dec_tuned = attention_ts_decode_trace_dispatch(
        q=torch.empty((2, 16, 128), dtype=torch.bfloat16),
        paged_kv_cache=(k_p, v_p),
        block_tables=torch.zeros((2, 8), dtype=torch.int32),
        seq_lens_kv=torch.tensor([128, 128], dtype=torch.int32),
        tuning=AttentionTuning(softmax_rescale_threshold_log2=4.0),
    )
    assert "_rescale_thr" not in dec_exact.name_prefix
    assert "_rescale_thr4" in dec_tuned.name_prefix

    with pytest.raises(ValueError, match="softmax_rescale_threshold_log2"):
        prims_ts_decode_mla_one_shot_trace_dispatch(
            query=torch.empty((2, 1, 8, 576), dtype=torch.float8_e4m3fn),
            kv_cache=torch.empty((9, 32, 576), dtype=torch.float8_e4m3fn),
            block_tables=torch.empty((2, 1), dtype=torch.int32),
            seq_lens_kv=torch.empty((2,), dtype=torch.int32),
            tuning=AttentionTuning(softmax_rescale_threshold_log2=9.0),
        )
