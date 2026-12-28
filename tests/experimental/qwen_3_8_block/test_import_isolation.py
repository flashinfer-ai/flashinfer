# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""``import flashinfer.qwen_3_8_block`` and the support probe on a CPU host load neither the DSL, the kernels nor the ``cudnn`` package
(blocked here); the support module imports no kernel module; with ``nvidia-cudnn-frontend`` >= 1.36.0 installed the decode and extend
forms declare on host tensors."""

import os
import pathlib
import subprocess
import sys

import pytest

_REPO_ROOT = pathlib.Path(__file__).parents[3]


def _run_isolated(code: str) -> str:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(_REPO_ROOT), env.get("PYTHONPATH")))
    )
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    if proc.returncode:
        pytest.fail(
            f"isolated interpreter failed (rc {proc.returncode}):\n{proc.stderr[-4000:]}"
        )
    return proc.stdout


_BLOCK_CUDNN = """
import sys, importlib.abc

class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "cudnn" or name.startswith("cudnn."):
            raise ImportError(f"the cuDNN Frontend package is blocked in this test: {name}")
        return None

sys.meta_path.insert(0, _Block())
sys.modules["cudnn"] = None
"""


def _require_cudnn_frontend():
    pytest.importorskip("cutlass")
    from flashinfer.experimental.qwen_3_5_block import support

    reason = support.cudnn_frontend_reason()
    if reason is not None:
        pytest.skip(reason)


def test_core_import_is_cheap_and_loads_no_backend():
    out = _run_isolated(
        _BLOCK_CUDNN
        + """
import flashinfer
before = set(sys.modules)
import flashinfer.qwen_3_8_block as q
added = set(sys.modules) - before
assert not any(k == "cutlass" or k.startswith("cutlass.") for k in added), "importing the core module must not load the DSL"
assert not any(k.startswith("flashinfer.experimental.qwen_3_8_block") for k in added), "importing the core module must not load the backend"
assert not any(k.startswith("flashinfer.experimental.qwen_3_5_block") for k in added), "nor the sibling's"
for name in ("qwen_3_8_block_bf16_decode", "prepare_qwen_3_8_block_bf16", "qwen_3_8_block_support", "qwen_3_8_block_pack_weights", "qwen_3_8_block_rope_position_tables", "qwen_3_8_block_rope_tables"):
    assert getattr(q, name).is_experimental is True, name
assert q.Qwen38BlockWrapper.is_experimental is True and q.Qwen38BlockWrapper.plan.is_experimental and q.Qwen38BlockWrapper.run.is_experimental
import torch
g = q.Qwen38BlockGeometry(d_model=2560, num_qo_heads=24, num_kv_heads=2)
sup = q.qwen_3_8_block_support(torch.device("cpu"), g)
assert sup.served is False and sup.source.cudnn_frontend_required == "1.36.0"
# the probe on a CPU host imports no kernel module (FlashInfer's own cute_dsl availability probe may load the DSL's Python frontend:
# the Qwen 3.5 package's rule, not this package's)
assert not any(".kernels." in k for k in sys.modules if k.startswith("flashinfer.experimental")), "the probe on CPU imports no kernel module"
assert "cudnn" not in sys.modules or sys.modules["cudnn"] is None
print("OK", sorted(k for k in sys.modules if k.startswith("flashinfer.experimental.qwen_3_8_block")))
"""
    )
    assert out.startswith("OK")


def test_support_module_stays_free_of_the_kernels():
    """``import flashinfer.experimental.qwen_3_8_block.support`` loads no kernel module and no ``cudnn`` (the Qwen 3.5 support module,
    FlashInfer's probes and torch only); the tripwire ``check_vendored_rules`` is what imports cuDNN Frontend, inside the kernel read."""
    out = _run_isolated(
        _BLOCK_CUDNN
        + """
import flashinfer
from flashinfer.experimental.qwen_3_8_block import support
mods = sorted(k for k in sys.modules if ".kernels." in k and k.startswith("flashinfer.experimental"))
assert not mods, mods
assert support.INDEX_HEAD_DIM == 128 and support.INDEX_QUERY_ROWS_MAX == 64 and support.INDEX_STATE_ROWS_EXTRA == 3
assert support.INDEX_TOP_K_RANGE == (4, 512, 4) and support.PAGE_SIZES == (16, 32, 64, 128) and support.DECODE_CAPTURE_ROWS_MAX == 128
assert support.FORMS == ("prefill", "extend", "decode") and support.INDEX_EXTEND_RING_ROWS_MIN == 3 and support.INDEX_COMPRESS_ROUNDINGS == ("single", "hf")
assert support.INDEX_SELECT_FORMS == ("auto", "decode", "extend") and support.INDEX_EXTEND_SELECT_BUDGET_BYTES == 512 << 20
assert not hasattr(support, "EXTEND_ROWS_MAX") and not hasattr(support, "EXTEND_ROWS_KEY")  # the old 128-row extend bound is retired
print("OK")
"""
    )
    assert out.startswith("OK")


def test_the_decode_and_extend_forms_declare_on_host_tensors():
    """The Qwen 3.8 decode declaration (the in-block indexer over the pools, the two paged side caches, the four input-contract arms)
    and the EXTEND declaration (``index_select_form="extend"`` at 128 rows and past it, the stack's ring slots, per-token tables) build
    on host tensors through the installed cuDNN Frontend; the envelope's decode record carries the indexer rows the support module
    mirrors, the extend step's rows included."""
    _require_cudnn_frontend()
    out = _run_isolated(
        """
import torch
from cudnn import gated_attention_block as blk
from flashinfer.experimental.qwen_3_8_block import support
G, Q, Fwd = blk.GatedAttentionBlockGeometry, blk.QsaSpec, blk.GatedAttentionBlockFwd
DT, D, ROPE, DM, HQ, HKV, P, DI = torch.bfloat16, 256, 64, 512, 24, 2, 16, 128
g = G(d_model=DM, h_q=HQ, h_kv=HKV, d_head=D, rope_dim=ROPE, causal_bottom_right=True, qsa=Q(top_k=512, index_source="indexer", index_band=True))
mk = lambda *s: torch.empty(*s, dtype=DT)
w = (mk(g.n_qkvg, DM), torch.ones(D, dtype=DT), torch.ones(D, dtype=DT), mk(DM, HQ * D))
kc, vc = torch.zeros(12, HKV, P, D, dtype=DT), torch.zeros(12, HKV, P, D, dtype=DT)
for fused, tables, slots in ((True, True, True), (True, True, False), (False, False, True), (False, False, False)):
    t = (None, None) if tables else (mk(4, 2, ROPE), mk(4, 2, ROPE))
    b = Fwd(mk(4, 2, DM), *w[:3], *t, w[3], mk(4, 2, DM), g, paged_kv_page_size=P, kv_source="paged", sample_k_cache=kc, sample_v_cache=vc,
            sample_block_table=torch.zeros(4, 4, dtype=torch.int32), fuse_norm_rope=False, fuse_gate=True, fuse_prepare=fused,
            sample_index_kv_cache=torch.zeros(12, P // 4, 1, DI, dtype=DT), sample_index_state_cache=torch.zeros(5, 8, 1, DI, dtype=DT),
            sample_index_state_block_table=torch.zeros(4, 1, dtype=torch.int32), index_state_slot_mapping_present=slots, rope_position_tables_only=tables)
    assert b.indexer_decode and b.fuse_prepare is fused and b.qsa_list_form == "per_row", (fused, tables, slots)
# the EXTEND step at 128 rows: the ring slots, the per-token tables, fuse_prepare None -> False, a ring of cap 4
e = Fwd(mk(1, 128, DM), *w[:3], mk(1, 128, ROPE), mk(1, 128, ROPE), w[3], mk(1, 128, DM), g, paged_kv_page_size=P, kv_source="paged",
        sample_k_cache=kc, sample_v_cache=vc, sample_block_table=torch.zeros(1, 12, dtype=torch.int32), fuse_norm_rope=False, fuse_gate=True,
        sample_index_kv_cache=torch.zeros(12, P // 4, 1, DI, dtype=DT), sample_index_state_cache=torch.zeros(2, 4, 1, DI, dtype=DT),
        sample_index_state_block_table=torch.zeros(1, 1, dtype=torch.int32), index_state_slot_mapping_present=True, rope_position_tables_only=False,
        index_select_form="extend")
assert e.indexer_extend and e.index_select_form_resolved == "extend" and e.fuse_prepare is False and e._indexer_extend.n_windows == 1
assert e._cache_write.index_ring and e._cache_write.index_ring_cap == 4 and e._indexer_extend.launches_per_execute() == 6
# the same form PAST 128 rows: the band slab resolves the GEMM engine's own baseline tile through the driver's large-M rule on the
# host (no device: the catalog's CPU fallback SM count), so the slab stage is flagged capture-safe at declaration -- the JIT-only route
kc40, vc40 = torch.zeros(40, HKV, P, D, dtype=DT), torch.zeros(40, HKV, P, D, dtype=DT)
e5 = Fwd(mk(1, 512, DM), *w[:3], mk(1, 512, ROPE), mk(1, 512, ROPE), w[3], mk(1, 512, DM), g, paged_kv_page_size=P, kv_source="paged",
         sample_k_cache=kc40, sample_v_cache=vc40, sample_block_table=torch.zeros(1, 40, dtype=torch.int32), fuse_norm_rope=False, fuse_gate=True,
         sample_index_kv_cache=torch.zeros(40, P // 4, 1, DI, dtype=DT), sample_index_state_cache=torch.zeros(2, 4, 1, DI, dtype=DT),
         sample_index_state_block_table=torch.zeros(1, 1, dtype=torch.int32), index_state_slot_mapping_present=True, rope_position_tables_only=False,
         index_select_form="extend")
assert e5.indexer_extend and e5._proj.m == 512 and e5._proj.resolves_a_jit_tile() is True and e5._proj.capture_safe is True and e5._out_proj.capture_safe is True
from cudnn.gated_attention_block.kernels.proj_gemm import large_m_tile_config, small_m_tile_config
assert small_m_tile_config(512, g.n_qkvg, DM, dtype=DT) is None and large_m_tile_config(512, g.n_qkvg, DM, dtype=DT) is not None
env = Fwd.serving_envelope(g, DT, torch.device("cpu"), device_cc=(10, 7))
d = env.decode
assert d.index_select_forms == support.INDEX_SELECT_FORMS and d.index_extend_ring_rows_min == support.INDEX_EXTEND_RING_ROWS_MIN
assert d.index_extend_select_budget_bytes == support.INDEX_EXTEND_SELECT_BUDGET_BYTES and d.index_compress_roundings == support.INDEX_COMPRESS_ROUNDINGS
assert tuple(d.index_cache_dtypes) == (DT, torch.float8_e4m3fn)
assert d.sparse_core and d.index_sources == ("caller", "indexer") and d.index_list_forms == ("per_row",), (d.index_sources, d.index_list_forms)
assert d.index_head_dims == (support.INDEX_HEAD_DIM,) and d.index_query_rows_max == support.INDEX_QUERY_ROWS_MAX
assert d.index_state_rows_extra == support.INDEX_STATE_ROWS_EXTRA and d.index_top_k_range == support.INDEX_TOP_K_RANGE
assert tuple(d.index_page_sizes) == support.INDEX_PAGE_SIZES and tuple(d.kv_cache_dtypes) == (DT,)
assert all(k in d.declines for k in support.DECLINE_KEYS), [k for k in support.DECLINE_KEYS if k not in d.declines]
from flashinfer.cute_dsl.availability import is_rubin_cute_dsl_available
if is_rubin_cute_dsl_available():
    assert env.cutedsl_ok and d.served and d.fuse_prepare_default is True, (env.cutedsl_reason, d.reason)
else:
    assert not env.cutedsl_ok and d.reason == env.cutedsl_reason
print("OK")
"""
    )
    assert out.startswith("OK")
