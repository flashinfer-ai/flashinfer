"""Knob cache: offline-tuned winners resolved via pure lookup.

CPU tests cover the cache file semantics (round trip, bucket selection,
fallback, corruption tolerance, disable switch); the GPU test verifies
``get_symm_buffer_for_mega_moe(knobs=None)`` actually picks a cached entry up
into the compiled config. Automatic layer selection follows autotune_v2();
prepared forwards must not repeat cache lookup or collective selection.
"""

from __future__ import annotations

from unittest import mock

import pytest

pytest.importorskip("flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification")


_KEY = dict(
    dtype="nvfp4",
    world_size=4,
    hidden=7168,
    intermediate=4096,
    num_experts=256,
    topk=8,
    combine_dtype="bf16",
)
_KNOBS = {
    "mma_tiler_mnk": (256, 128, 256),
    "cluster_shape_mnk": (2, 1, 1),
    "flag_batch": 16,
    "token_back_mode": "reuse_dispatch_warps",
}


def _cache_env(monkeypatch, tmp_path):
    path = tmp_path / "knobs.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    return path


@pytest.mark.parametrize(
    "backend",
    [
        "sm90.cutedsl_megamoe",
        "sm100.cutedsl_megamoe.pre_unification",
        "sm107.cutedsl_megamoe",
    ],
)
@pytest.mark.parametrize("legacy_full_capacity", [False, True])
def test_live_tokens_distinguish_workloads(
    monkeypatch, tmp_path, backend, legacy_full_capacity
):
    import importlib.util
    import json
    import sys
    from importlib import resources

    # Load the cache without initializing a kernel backend.
    source = resources.files("flashinfer").joinpath(
        "moe_ep", "shims", *backend.split("."), "knob_cache.py"
    )
    with resources.as_file(source) as source_path:
        spec = importlib.util.spec_from_file_location(
            f"flashinfer.moe_ep.shims.{backend}._test_metadata_cache",
            source_path,
        )
        assert spec is not None and spec.loader is not None
        cache = importlib.util.module_from_spec(spec)
        with monkeypatch.context() as context:
            context.setitem(sys.modules, spec.name, cache)
            spec.loader.exec_module(cache)
    path = _cache_env(monkeypatch, tmp_path)
    key = dict(_KEY, max_tokens=512, device="testgpu")
    if backend.startswith("sm90."):
        key.pop("combine_dtype")
        key.update(dtype="fp8", fp8_scale_mode="scalar")
    cache.record_knobs(_KNOBS, live_tokens=128, **key)
    entry = json.loads(path.read_text())["entries"][0]
    assert entry["max_tokens"] == 512
    assert entry["live_tokens"] == 128
    assert "profile" not in entry
    assert cache.lookup_knobs(**key) == _KNOBS
    cache.record_knobs(_KNOBS, **key)
    entries = json.loads(path.read_text())["entries"]
    assert len(entries) == 2
    assert {e["live_tokens"] for e in entries} == {128, 512}
    if legacy_full_capacity:
        contents = json.loads(path.read_text())
        for entry in contents["entries"]:
            if entry["live_tokens"] == 512:
                del entry["live_tokens"]
        path.write_text(json.dumps(contents))
    small = {**_KNOBS, "flag_batch": 4}
    cache.record_knobs(small, live_tokens=128, **key)
    assert len(json.loads(path.read_text())["entries"]) == 2
    assert cache.lookup_knobs(**key) == _KNOBS
    assert cache.live_token_buckets(**key) == [128, 512]
    assert cache.lookup_knobs(live_tokens=64, **key) == small
    assert cache.lookup_knobs(live_tokens=129, **key) == _KNOBS
    assert cache.live_token_buckets(**{**key, "max_tokens": 1024}) == []
    assert cache.lookup_knobs(live_tokens=128, **{**key, "max_tokens": 1024}) == _KNOBS
    for invalid in (-1, 513, True):
        with pytest.raises(ValueError, match="live_tokens"):
            cache.record_knobs(_KNOBS, live_tokens=invalid, **key)


def test_record_lookup_roundtrip_restores_tuples(monkeypatch, tmp_path):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        lookup_knobs,
        record_knobs,
    )

    path = _cache_env(monkeypatch, tmp_path)
    written = record_knobs(
        _KNOBS, max_tokens=2048, device="testgpu", p50_us=585.0, **_KEY
    )
    assert written == str(path)
    got = lookup_knobs(max_tokens=2048, device="testgpu", **_KEY)
    assert got == _KNOBS
    assert isinstance(got["mma_tiler_mnk"], tuple)  # JSON lists -> tuples


def test_lookup_bucket_selection(monkeypatch, tmp_path):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        lookup_knobs,
        record_knobs,
    )

    _cache_env(monkeypatch, tmp_path)
    small = {**_KNOBS, "flag_batch": 4}
    large = {**_KNOBS, "flag_batch": 8}
    record_knobs(small, max_tokens=512, device="testgpu", **_KEY)
    record_knobs(large, max_tokens=2048, device="testgpu", **_KEY)

    # Below both buckets -> smallest bucket at or above the request.
    assert lookup_knobs(max_tokens=100, device="testgpu", **_KEY) == small
    # Between buckets -> next bucket up.
    assert lookup_knobs(max_tokens=1024, device="testgpu", **_KEY) == large
    # Above every bucket -> largest recorded.
    assert lookup_knobs(max_tokens=8192, device="testgpu", **_KEY) == large


def test_lookup_misses_on_any_key_mismatch(monkeypatch, tmp_path):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        lookup_knobs,
        record_knobs,
    )

    _cache_env(monkeypatch, tmp_path)
    record_knobs(_KNOBS, max_tokens=2048, device="testgpu", **_KEY)
    for field, wrong in (
        ("hidden", 4096),
        ("topk", 6),
        ("world_size", 8),
        ("dtype", "mxfp8_e4m3"),
        ("combine_dtype", "nvfp4"),
    ):
        key = {**_KEY, field: wrong}
        assert lookup_knobs(max_tokens=2048, device="testgpu", **key) is None
    assert lookup_knobs(max_tokens=2048, device="othergpu", **_KEY) is None


def test_record_upserts_same_key(monkeypatch, tmp_path):
    import json

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        lookup_knobs,
        record_knobs,
    )

    path = _cache_env(monkeypatch, tmp_path)
    record_knobs({**_KNOBS, "flag_batch": 1}, max_tokens=2048, device="testgpu", **_KEY)
    record_knobs({**_KNOBS, "flag_batch": 2}, max_tokens=2048, device="testgpu", **_KEY)
    got = lookup_knobs(max_tokens=2048, device="testgpu", **_KEY)
    assert got is not None and got["flag_batch"] == 2
    data = json.loads(path.read_text())
    assert len(data["entries"]) == 1


@pytest.mark.parametrize("apply_routing_weights_before_fc2", [False, True])
@pytest.mark.parametrize("dtype", ["nvfp4", "bf16_nvfp4"])
def test_deferred_output_winners_do_not_replace_reduced_winners(
    monkeypatch, tmp_path, dtype, apply_routing_weights_before_fc2
):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import knob_cache

    _cache_env(monkeypatch, tmp_path)
    monkeypatch.setattr(knob_cache, "_current_device_name", lambda: "testgpu")
    key = dict(
        max_tokens=128,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        **{**_KEY, "dtype": dtype},
    )
    deferred = {**_KNOBS, "flag_batch": 8}
    knob_cache.record_knobs(_KNOBS, **key)
    knob_cache.record_knobs(deferred, use_custom_finalize=True, **key)
    replacement = {**deferred, "flag_batch": 4}
    knob_cache.record_knobs(replacement, use_custom_finalize=True, **key)
    assert knob_cache.resolve_knobs(**key) == (_KNOBS, "cache")
    assert knob_cache.resolve_knobs(use_custom_finalize=True, **key) == (
        replacement,
        "cache",
    )
    assert (
        knob_cache.lookup_knobs(
            **{
                **key,
                "apply_routing_weights_before_fc2": not apply_routing_weights_before_fc2,
            },
            use_custom_finalize=True,
        )
        is None
    )


@pytest.mark.parametrize("dtype", ["nvfp4", "bf16_nvfp4"])
def test_legacy_reduced_entries_load_but_startup_profiles_are_ignored(
    monkeypatch, tmp_path, dtype
):
    import json

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        lookup_knobs,
        record_knobs,
    )

    path = _cache_env(monkeypatch, tmp_path)
    key = dict(max_tokens=128, device="testgpu", **{**_KEY, "dtype": dtype})
    record_knobs(_KNOBS, **key)
    data = json.loads(path.read_text())
    entry = data["entries"][0]
    del entry["use_custom_finalize"]
    path.write_text(json.dumps(data))
    assert lookup_knobs(**key) == _KNOBS
    assert lookup_knobs(use_custom_finalize=True, **key) is None
    entry["profile"] = {"use_custom_finalize": True, "live_tokens": [32] * 4}
    path.write_text(json.dumps(data))
    assert lookup_knobs(**key) is None
    record_knobs(_KNOBS, **key)
    assert lookup_knobs(**key) == _KNOBS


@pytest.mark.parametrize("apply_routing_weights_before_fc2", [False, True])
def test_offline_deferred_tuning_rebuilds_launches_and_records_output_mode(
    monkeypatch, tmp_path, apply_routing_weights_before_fc2
):
    from types import SimpleNamespace

    import torch

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        autotune,
        comm,
        knob_cache,
        nvfp4,
    )

    _cache_env(monkeypatch, tmp_path)
    monkeypatch.setattr(knob_cache, "_current_device_name", lambda: "testgpu")
    monkeypatch.setattr(comm, "ensure_not_capturing", lambda _: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    synchronize = mock.Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    tensor = torch.tensor
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda data, **kwargs: tensor(data, **{**kwargs, "device": "cpu"}),
    )
    monkeypatch.setattr(
        autotune.time, "perf_counter", mock.Mock(side_effect=[0.0, 2.0, 2.0, 3.0])
    )
    config = nvfp4.MegaMoENvfp4Config(
        rank=0,
        world_size=1,
        num_tokens_per_rank=64,
        num_topk=2,
        num_total_experts=8,
        hidden=128,
        intermediate=256,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        use_custom_finalize=True,
    )
    frontend = SimpleNamespace(config=config, generation=0)

    def apply_knobs(knobs):
        frontend.generation += 1

    frontend.apply_knobs = apply_knobs
    symm_buffer = SimpleNamespace(_frontend=frontend)
    launches = []

    def prepare(*args):
        generation = frontend.generation

        def launch():
            assert frontend.generation == generation, "reused an invalidated thunk"
            launches.append(generation)

        return launch

    prepare = mock.Mock(side_effect=prepare)
    reduced = mock.Mock(side_effect=AssertionError("must not reduce the output"))
    monkeypatch.setattr(nvfp4, "nvfp4_mega_launch_thunk", prepare)
    monkeypatch.setattr(nvfp4, "nvfp4_mega_moe", reduced)
    candidates = [_KNOBS, {**_KNOBS, "flag_batch": 8}]
    y = torch.full((8, 128), float("nan"))
    winner = autotune.autotune_nvfp4_mega_moe(
        y,
        object(),
        object(),
        symm_buffer,
        num_tokens=8,
        candidates=candidates,
        warmup_iters=1,
        timed_iters=1,
    )
    assert winner == candidates[1]
    assert prepare.call_count == 2
    assert launches == [1, 1, 2, 2]
    assert synchronize.call_count == 4
    assert torch.isnan(y).all()
    reduced.assert_not_called()
    key = dict(
        dtype="nvfp4",
        world_size=1,
        hidden=128,
        intermediate=256,
        num_experts=8,
        topk=2,
        max_tokens=64,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
    )
    assert knob_cache.resolve_knobs(use_custom_finalize=True, **key) == (
        winner,
        "cache",
    )
    assert knob_cache.lookup_knobs(**key) is None


def test_ikr_and_deterministic_winners_are_separate_entries(monkeypatch, tmp_path):
    """The two objectives are tuned separately, so neither may evict the other."""
    import json

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        lookup_knobs,
        record_knobs,
    )

    path = _cache_env(monkeypatch, tmp_path)
    ikr = {**_KNOBS, "flag_batch": 8, "in_kernel_fc2_reduce": True}
    record_knobs(_KNOBS, max_tokens=2048, device="testgpu", **_KEY)
    record_knobs(ikr, max_tokens=2048, device="testgpu", **_KEY)
    assert len(json.loads(path.read_text())["entries"]) == 2

    # A reproducible session must not be served the ikr winner: its other
    # knobs were only ever measured alongside ikr.
    assert lookup_knobs(max_tokens=2048, device="testgpu", **_KEY) == _KNOBS
    assert (
        lookup_knobs(
            max_tokens=2048,
            device="testgpu",
            enable_in_kernel_fc2_reduce=True,
            **_KEY,
        )
        == ikr
    )


def test_permitted_session_falls_back_to_a_deterministic_entry(monkeypatch, tmp_path):
    """The permission is a ceiling, so a non-ikr winner stays usable."""
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        lookup_knobs,
        record_knobs,
    )

    _cache_env(monkeypatch, tmp_path)
    record_knobs(_KNOBS, max_tokens=2048, device="testgpu", **_KEY)
    assert (
        lookup_knobs(
            max_tokens=2048,
            device="testgpu",
            enable_in_kernel_fc2_reduce=True,
            **_KEY,
        )
        == _KNOBS
    )


@pytest.mark.parametrize("dtype", ["nvfp4", "bf16_nvfp4"])
def test_resolve_ignores_an_ikr_entry_for_a_deterministic_session(
    monkeypatch, tmp_path, dtype
):
    """Falling back to the heuristic beats serving a knob set never measured."""
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        default_knobs,
        record_knobs,
        resolve_knobs,
    )

    key = {**_KEY, "dtype": dtype}
    _cache_env(monkeypatch, tmp_path)
    with mock.patch(
        "flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.knob_cache."
        "_current_device_name",
        return_value="testgpu",
    ):
        record_knobs({**_KNOBS, "in_kernel_fc2_reduce": True}, max_tokens=2048, **key)
        knobs, source = resolve_knobs(max_tokens=2048, **key)
        permitted, permitted_source = resolve_knobs(
            max_tokens=2048, enable_in_kernel_fc2_reduce=True, **key
        )
    assert (source, knobs) == ("heuristic", default_knobs(2048, dtype=dtype))
    assert permitted_source == "cache"
    assert permitted["in_kernel_fc2_reduce"] is True


def test_resolve_falls_back_to_heuristic(monkeypatch, tmp_path):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        resolve_knobs,
    )
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        default_knobs,
    )

    _cache_env(monkeypatch, tmp_path)  # empty cache
    knobs, source = resolve_knobs(max_tokens=2048, **_KEY)
    assert source == "heuristic"
    assert knobs == default_knobs(2048)
    # mxfp8 kinds route to the mxfp8 heuristic table.
    knobs, source = resolve_knobs(max_tokens=64, **{**_KEY, "dtype": "mxfp8_e4m3"})
    assert source == "heuristic"
    assert knobs == default_knobs(64, dtype="mxfp8")


def test_resolve_prefers_cache_hit(monkeypatch, tmp_path):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        record_knobs,
        resolve_knobs,
    )

    _cache_env(monkeypatch, tmp_path)
    with mock.patch(
        "flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.knob_cache."
        "_current_device_name",
        return_value="testgpu",
    ):
        record_knobs(_KNOBS, max_tokens=2048, **_KEY)
        knobs, source = resolve_knobs(max_tokens=2048, **_KEY)
    assert source == "cache"
    assert knobs == _KNOBS


def test_cache_disable_switch(monkeypatch, tmp_path):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        lookup_knobs,
        record_knobs,
    )

    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    assert record_knobs(_KNOBS, max_tokens=2048, device="testgpu", **_KEY) is None
    assert lookup_knobs(max_tokens=2048, device="testgpu", **_KEY) is None


def test_corrupt_cache_file_warns_and_misses(monkeypatch, tmp_path):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        lookup_knobs,
    )

    path = _cache_env(monkeypatch, tmp_path)
    path.write_text("{not json")
    with pytest.warns(RuntimeWarning, match="unreadable"):
        assert lookup_knobs(max_tokens=2048, device="testgpu", **_KEY) is None


def test_retained_auto_backend_defers_tuning_without_a_warning():
    from flashinfer.moe_ep import Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        backend = create_mega_kernel(
            Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=128,
                top_k=2,
                knobs="auto",
                kernel_name="sm100_nvfp4_nvfp4_bf16_cutedsl_legacy",
            )
        )
    assert backend.supports_auto_workspaces


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("use_custom_finalize", [False, True])
@pytest.mark.parametrize(
    "mode,mma_m,explicit",
    [("nvfp4", 256, False), ("bf16_nvfp4", 128, False), ("bf16_nvfp4", 128, True)],
)
def test_symm_buffer_resolves_cached_knobs(
    monkeypatch, tmp_path, mode, mma_m, explicit, use_custom_finalize
):
    """Cached and explicit partial tiles derive the same CTA instruction mode."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from flashinfer.utils import get_compute_capability

    cap = get_compute_capability(torch.device("cuda"))
    if cap[0] != 10:
        pytest.skip(f"needs sm_100/sm_103; got sm_{cap[0]}{cap[1]}")

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        get_symm_buffer_for_mega_moe,
        record_knobs,
    )

    if mode == "bf16_nvfp4":
        from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4 import (
            get_symm_buffer_for_bf16_nvfp4_mega_moe as get_symm_buffer_for_mega_moe,
        )

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    _cache_env(monkeypatch, tmp_path)
    hidden, intermediate2x, num_experts, topk, max_tokens = 2048, 2048, 4, 4, 64
    token_back_mode = {
        "nvfp4": "standalone_warps",
        "bf16_nvfp4": "reuse_dispatch_warps",
    }[mode]
    cached = {
        "mma_tiler_mnk": (mma_m, 128, 256),
        "cluster_shape_mnk": (2, 1, 1),
        "group_hint": 128,
        "flag_batch": 16,
        "epi_flag_batch": (1, 2),
        "token_back_mode": token_back_mode,
        "load_balance_mode": "atomic_counter",
    }
    record_knobs(
        {**cached, "flag_batch": 8} if explicit else cached,
        dtype=mode,
        world_size=1,
        hidden=hidden,
        intermediate=intermediate2x,
        num_experts=num_experts,
        topk=topk,
        max_tokens=max_tokens,
        apply_routing_weights_before_fc2=mode == "nvfp4",
        use_custom_finalize=use_custom_finalize,
    )
    knobs = cached if explicit else None
    buf = get_symm_buffer_for_mega_moe(
        num_experts,
        max_tokens,
        topk,
        hidden,
        intermediate2x,
        0,
        1,
        knobs=knobs,
        use_custom_finalize=use_custom_finalize,
    )
    try:
        cfg = buf._frontend.config
        assert cfg.use_custom_finalize == use_custom_finalize
        assert cfg.mma_tiler_mnk == cached["mma_tiler_mnk"]
        assert cfg.use_2cta_instrs == (mma_m == 256)
        assert cfg.flag_batch == 16
        assert cfg.group_hint == 128
        assert cfg.token_back_mode == token_back_mode
        assert cfg.epi_flag_batch == (1, 2)
    finally:
        buf.destroy()


def test_routing_weight_placement_partitions_cache(monkeypatch, tmp_path):
    import json

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import knob_cache

    path = _cache_env(monkeypatch, tmp_path)
    monkeypatch.setattr(knob_cache, "_current_device_name", lambda: "testgpu")
    key = dict(max_tokens=2048, **{**_KEY, "dtype": "bf16_nvfp4"})
    knob_cache.record_knobs(_KNOBS, **key)
    assert knob_cache.lookup_knobs(**key) == _KNOBS
    assert (
        knob_cache.lookup_knobs(apply_routing_weights_before_fc2=False, **key) == _KNOBS
    )
    assert knob_cache.lookup_knobs(apply_routing_weights_before_fc2=True, **key) is None

    fc1_knobs = {**_KNOBS, "flag_batch": 8}
    knob_cache.record_knobs(fc1_knobs, apply_routing_weights_before_fc2=True, **key)
    replacement = {**_KNOBS, "flag_batch": 2}
    knob_cache.record_knobs(replacement, apply_routing_weights_before_fc2=False, **key)
    assert knob_cache.resolve_knobs(**key) == (replacement, "cache")
    assert knob_cache.resolve_knobs(apply_routing_weights_before_fc2=True, **key) == (
        fc1_knobs,
        "cache",
    )
    entries = json.loads(path.read_text())["entries"]
    assert len(entries) == 2
    assert {entry["apply_routing_weights_before_fc2"] for entry in entries} == {
        False,
        True,
    }
