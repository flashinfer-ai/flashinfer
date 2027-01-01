"""jit-cache forms of the CuTe-DSL monolithic MLA decode (no GPU, no compile)."""

import pytest

pytest.importorskip("cutlass")

import torch  # noqa: E402

from flashinfer.cute_dsl.attention.monolithic import mla_decode as m  # noqa: E402
from flashinfer.cute_dsl.attention.monolithic import (  # noqa: E402
    mla_decode_aot as aot,
)


@pytest.fixture
def small_domain(monkeypatch):
    monkeypatch.setattr(
        aot, "_MODELS", {"m": ((16, 128), (1, 4), 64 * 128), "n": ((12,), (8,), 4096)}
    )
    monkeypatch.setattr(aot, "_MAX_BATCH", 48)
    aot._split_counts.cache_clear()
    aot._reducer_keys.cache_clear()
    yield
    aot._split_counts.cache_clear()
    aot._reducer_keys.cache_clear()


@pytest.mark.cpu_only
def test_forms_match_launch_path(small_domain):
    """The shipped reducer keys are exactly what the launch path computes per
    batch and max_seq_len."""
    split_fn = m._get_split_kv_and_workspace_size.__wrapped__
    expected = set()
    for heads_list, q_lens, context in aot._MODELS.values():
        for heads in heads_list:
            for q_len in q_lens:
                _, tiles, _ = m.compute_q_tile_layout(heads, q_len)
                for batch in range(1, aot._MAX_BATCH + 1):
                    for k_tiles in range(1, context // 128 + 1):
                        split, size = split_fn(
                            batch,
                            q_len,
                            heads,
                            512,
                            148,
                            k_tiles * 128,
                            occupancy_q_tiles=batch * tiles,
                        )
                        d_tiles = (
                            1
                            if size == 0
                            else m._get_reducer_d_tiles(batch, q_len, heads, 148, split)
                        )
                        expected.add(
                            (
                                heads,
                                q_len,
                                d_tiles,
                                m._get_reducer_max_splits(split),
                                size == 0,
                            )
                        )
    assert set(aot._reducer_keys(148)) == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["sm100a", "sm103a"])
def test_spec_matches_runtime(monkeypatch, arch):
    """The exported spec has the module, kernel name and source hash that
    _get_compiled_mla_kernel looks up at run time."""
    seen = {}

    def capture(module_name, kernel_name, compile_fn, extra_key_files=(), **kw):
        from flashinfer.jit._cute_dsl_source import _hash_source_files

        seen.update(
            module=module_name,
            name=kernel_name,
            sha=_hash_source_files(extra_key_files),
        )
        return object()

    monkeypatch.setenv("CUTE_DSL_ARCH", arch.replace("sm", "sm_", 1))
    monkeypatch.setattr(m, "get_max_active_clusters", lambda size: 74)
    monkeypatch.setattr(m, "build_and_load_cute_dsl_kernel", capture)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    key = (16, 1, 2, 32, False)
    m._get_compiled_mla_kernel.__wrapped__(
        arch=arch.replace("sm", "sm_", 1),
        torch_dtype=torch.bfloat16,
        torch_out_dtype=torch.bfloat16,
        page_size=64,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        num_heads=key[0],
        seq_len_q=key[1],
        is_persistent=False,
        is_var_seq=True,
        is_var_q=False,
        is_var_split_kv=False,
        reducer_d_tiles=key[2],
        reducer_max_splits=key[3],
        skip_correction_threshold=0.0,
        is_workspace_size_zero=key[4],
        enable_pdl=True,
    )
    spec = aot.make_mla_mono_spec((arch, key))
    assert spec.module_name == seen["module"]
    assert spec.kernel_name == seen["name"]
    assert spec.expected_meta["source_sha256"] == seen["sha"]
    assert spec.expected_meta["arch"] == arch


@pytest.mark.cpu_only
def test_shipped_forms_per_arch():
    configs = aot.MLA_MONO_AOT_OPERATIONS[0].configs("sm100a")
    assert len(configs) == len(aot._reducer_keys(148))
    assert all(name.endswith("_mac_74") for name in configs)
