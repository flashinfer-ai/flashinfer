"""jit-cache forms of the fp32-state GDN MTP verify kernel (no GPU, no compile)."""

import types

import pytest

pytest.importorskip("cutlass")

import torch  # noqa: E402

from flashinfer.gdn_kernels import gdn_decode_mtp, gdn_decode_mtp_aot  # noqa: E402
from flashinfer.gdn_kernels.device_target import GdnDeviceTarget  # noqa: E402
from flashinfer.jit._cute_dsl_source import _hash_source_files  # noqa: E402
from flashinfer.jit.cute_dsl_aot import get_aot_operations  # noqa: E402

_OPERATION = gdn_decode_mtp_aot.GDN_MTP_AOT_OPERATIONS[0]


@pytest.mark.cpu_only
def test_registered():
    assert _OPERATION in get_aot_operations()
    assert _OPERATION.architectures == frozenset({"sm90a"})


@pytest.mark.cpu_only
def test_forms():
    configs = _OPERATION.configs("sm90a")
    assert len(configs) == 101
    per_shape = {}
    for variant, _arch, T, H, HV, *_ in configs.values():
        per_shape.setdefault((H, HV, T), set()).add(variant)
    # 8 (H, HV) pairs x 3 draft lengths, each with both kernel variants.
    assert len(per_shape) == 24
    assert all(variants == {"inline", "warp"} for variants in per_shape.values())


def _run_verify(monkeypatch, seen, H, HV, T, B):
    """Run the public verify entry point on CPU tensors with compilation captured."""
    target = GdnDeviceTarget(0, "sm_90a", 9, 0, 132, False)
    monkeypatch.setattr(gdn_decode_mtp, "gdn_device_target", lambda device: target)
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

    monkeypatch.setattr(
        gdn_decode_mtp, "build_and_load_cute_dsl_kernel", build_and_load
    )
    gdn_decode_mtp._get_compiled_mtp_kernel.cache_clear()
    gdn_decode_mtp._get_compiled_mtp_kernel_inline.cache_clear()

    from flashinfer.gdn_decode import gated_delta_rule_mtp

    K = V = 128
    bf16 = torch.bfloat16
    # SGLang slices q/k/v out of one fused projection.
    qkv = torch.zeros(B * T, (2 * H + HV) * K, dtype=bf16)
    q, k, v = qkv.split([H * K, H * K, HV * V], dim=-1)
    gated_delta_rule_mtp(
        q=q.view(B, T, H, K),
        k=k.view(B, T, H, K),
        v=v.view(B, T, HV, V),
        initial_state=torch.zeros(B + 1, HV, V, K),
        initial_state_indices=torch.arange(1, B + 1, dtype=torch.int32),
        A_log=torch.zeros(HV),
        a=torch.zeros(B, T, HV, dtype=bf16),
        dt_bias=torch.zeros(HV, dtype=bf16),
        b=torch.zeros(B, T, HV, dtype=bf16),
        scale=None,
        output=None,
        intermediate_states_buffer=torch.zeros(B, T, HV, V, K),
        disable_state_update=True,
        use_qk_l2norm=True,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("H", "HV", "T", "B"),
    [(16, 32, 2, 1), (16, 32, 4, 3), (16, 64, 3, 40), (2, 4, 4, 200), (8, 32, 2, 256)],
)
def test_spec_matches_runtime(monkeypatch, H, HV, T, B):
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_90a")
    seen = []
    _run_verify(monkeypatch, seen, H, HV, T, B)
    assert len(seen) == 1
    configs = _OPERATION.configs("sm90a")
    assert seen[0]["name"] in configs
    spec = _OPERATION.make_spec(configs[seen[0]["name"]])
    assert spec.module_name == seen[0]["module"]
    assert spec.kernel_name == seen[0]["name"]
    assert spec.expected_meta["source_sha256"] == seen[0]["sha"]
    assert spec.expected_meta["arch"] == "sm90a"
