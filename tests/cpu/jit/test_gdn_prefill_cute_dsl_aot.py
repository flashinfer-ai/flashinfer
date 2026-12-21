"""jit-cache forms of the Blackwell chunked GDN prefill (no GPU, no compile)."""

import itertools
import types

import pytest

pytest.importorskip("cutlass")

import torch  # noqa: E402

from flashinfer.gdn_kernels import gdn_prefill_aot  # noqa: E402
from flashinfer.gdn_kernels.blackwell import gdn_prefill  # noqa: E402
from flashinfer.gdn_kernels.device_target import GdnDeviceTarget  # noqa: E402
from flashinfer.jit._cute_dsl_source import _hash_source_files  # noqa: E402
from flashinfer.jit.cute_dsl_aot import get_aot_operations  # noqa: E402

_OPERATION = gdn_prefill_aot.GDN_PREFILL_AOT_OPERATIONS[0]
_TARGETS = {
    "sm100a": ("sm_100a", 10, 0),
    "sm103a": ("sm_103a", 10, 3),
    "sm107a": ("sm_107a", 10, 7),
    "sm110a": ("sm_110a", 11, 0),
}


@pytest.fixture(autouse=True)
def _drop_captured_kernels():
    """``_run`` caches no-op kernels; later tests in this process must not get them."""
    yield
    gdn_prefill._get_compiled_cache.cache_clear()


@pytest.mark.cpu_only
def test_registered():
    assert _OPERATION in get_aot_operations()
    assert _OPERATION.architectures == frozenset(_TARGETS)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(_TARGETS))
def test_cuda12_ships_none(arch, monkeypatch):
    # The cu129 provider wheels still build sm100a/sm103a; the runtime rejects
    # Blackwell GDN prefill below CUDA 13, so there is nothing to ship.
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    assert _OPERATION.configs(arch) == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(_TARGETS))
def test_forms(arch):
    configs = _OPERATION.configs(arch)
    # 12 (HQ, HV) pairs x (1 packed + 2 state dtypes x 5 pool forms).
    assert len(configs) == 132
    assert all(
        key[0] == ("sm107" if arch == "sm107a" else "sm100") for key in configs.values()
    )


def _run(monkeypatch, seen, arch, num_sms, HQ, HV, state_dtype, form):
    """Run the prefill entry point as vLLM calls it, on CPU, compile captured."""
    dsl_arch, major, minor = _TARGETS[arch]
    target = GdnDeviceTarget(0, dsl_arch, major, minor, num_sms, True)
    monkeypatch.setattr(gdn_prefill, "gdn_device_target", lambda device: target)
    monkeypatch.setattr(gdn_prefill, "get_num_sm", lambda device: num_sms)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device=None: types.SimpleNamespace(cuda_stream=0),
    )

    def build_and_load(module_name, kernel_name, compile_fn, extra_key_files=(), **kw):
        seen.append(
            dict(
                module=module_name,
                name=kernel_name,
                sha=_hash_source_files(tuple(extra_key_files)),
            )
        )
        return lambda *args: None

    monkeypatch.setattr(gdn_prefill, "build_and_load_cute_dsl_kernel", build_and_load)
    gdn_prefill._get_compiled_cache.cache_clear()

    T, D, rows = 64, 128, 9
    bf16 = torch.bfloat16
    q = torch.zeros(T, HQ, D, dtype=bf16)
    k = torch.zeros(T, HQ, D, dtype=bf16)
    v = torch.zeros(T, HV, D, dtype=bf16)
    g = torch.ones(T, HV)
    beta = torch.ones(T, HV)
    out = torch.empty(T, HV, D, dtype=bf16)
    cu = torch.tensor([0, T], dtype=torch.int32)
    slots = torch.zeros(1, dtype=torch.int32)
    kwargs = {}
    if form == "packed":
        state = torch.zeros(1, HV, D, D)
        out_state = torch.empty_like(state)
    else:
        # A pool whose rows are padded, as in a paged KV-cache allocation.
        state = torch.zeros(rows, HV * D * D + 1024, dtype=state_dtype)[
            :, : HV * D * D
        ].view(rows, HV, D, D)
        out_state = state
        kwargs["state_indices"] = slots
        if form.startswith("write"):
            kwargs["output_state_indices"] = slots
    if "ckpt" in form:
        kwargs["checkpoint_every_n_tokens"] = T
        kwargs["cu_checkpoints"] = torch.tensor([0, 1])
        kwargs["output_checkpoints"] = torch.zeros(4, HV, D, D, dtype=state_dtype)[:1]
        if form.endswith("slots"):
            kwargs["output_checkpoints"] = torch.zeros(4, HV, D, D, dtype=state_dtype)
            kwargs["checkpoint_state_indices"] = torch.zeros(1, dtype=torch.int64)
    gdn_prefill.chunk_gated_delta_rule_sm100(
        q, k, v, g, beta, out, cu, state, out_state, 1.0, **kwargs
    )


_FORMS = ("read", "read_ckpt", "write", "write_ckpt", "write_ckpt_slots")


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(_TARGETS))
@pytest.mark.parametrize(
    ("HQ", "HV", "state_dtype", "form"),
    [(16, 32, torch.float32, "packed")]
    + [
        (hq, hv, dtype, form)
        for (hq, hv), dtype, form in itertools.product(
            [(16, 64), (4, 12), (2, 4)], [torch.float32, torch.bfloat16], _FORMS
        )
    ],
)
def test_spec_matches_runtime(monkeypatch, arch, HQ, HV, state_dtype, form):
    monkeypatch.setenv("CUTE_DSL_ARCH", _TARGETS[arch][0])
    seen = []
    # The SM count is a launch argument, not part of the kernel.
    for num_sms in (148, 20):
        _run(monkeypatch, seen, arch, num_sms, HQ, HV, state_dtype, form)
    assert len(seen) == 2 and seen[0] == seen[1]
    configs = _OPERATION.configs(arch)
    assert seen[0]["name"] in configs
    spec = _OPERATION.make_spec(configs[seen[0]["name"]])
    assert spec.module_name == seen[0]["module"]
    assert spec.kernel_name == seen[0]["name"]
    assert spec.expected_meta["source_sha256"] == seen[0]["sha"]
    assert spec.expected_meta["arch"] == arch
