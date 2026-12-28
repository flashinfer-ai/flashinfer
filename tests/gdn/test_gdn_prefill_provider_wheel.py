"""GPU smoke test for an installed GDN prefill provider wheel.

Install matching FlashInfer, jit-cache shim and provider wheels, then run with
FLASHINFER_TEST_GDN_PROVIDER set to the provider ID (for example, sm120f).
"""

import os
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

import pytest


def test_gdn_prefill_loads_from_installed_provider(tmp_path):
    provider = os.environ.get("FLASHINFER_TEST_GDN_PROVIDER")
    if not provider:
        pytest.skip("requires an installed GDN provider wheel and a matching GPU")

    env = {
        **os.environ,
        "FLASHINFER_WORKSPACE_BASE": str(tmp_path),
        "FLASHINFER_DISABLE_JIT": "1",
        "FLASHINFER_CUTE_DSL_DISABLE_CACHE": "0",
        "FLASHINFER_CUTE_DSL_STRICT_CACHE_KEY": "0",
    }
    env.pop("CUTE_DSL_ARCH", None)
    env.pop("CUTE_EXPERIMENTAL_DSL_ARCH", None)
    subprocess.run(
        [sys.executable, "-I", str(Path(__file__).resolve()), provider],
        cwd=tmp_path,
        env=env,
        check=True,
    )


def _smoke(provider):
    import cutlass.cute as cute
    import torch

    from flashinfer.gdn_prefill import chunk_gated_delta_rule
    from flashinfer.jit import env as jit_env
    from flashinfer.jit._cuda_architecture import provider_cute_dsl_targets
    from flashinfer.jit.cute_dsl_core import JitSpecCuteDsl

    assert torch.cuda.is_available(), "GDN provider smoke requires a GPU"
    major, minor = torch.cuda.get_device_capability()
    target = f"sm{major}{minor}a"
    assert target in provider_cute_dsl_targets(provider), (provider, target)
    assert major in (9, 10, 11, 12), target

    wheel = distribution(f"flashinfer-jit-cache-{provider}")
    assert any(
        item.provider_id == provider for item in jit_env.FLASHINFER_AOT_PROVIDERS
    ), f"{provider} was not discovered by the installed jit-cache shim"
    assert wheel.files, f"{wheel.metadata['Name']} has no wheel file inventory"
    packaged_objects = {
        wheel.locate_file(entry).resolve()
        for entry in wheel.files
        if entry.suffix == ".o"
    }
    loaded_modules = set()
    try_load = JitSpecCuteDsl.try_load

    def record_load(spec):
        kernel = try_load(spec)
        if kernel is not None and spec.module_name.startswith("gdn_"):
            path = spec.get_library_path().resolve()
            assert path in packaged_objects, f"{spec.name} loaded from {path}"
            loaded_modules.add(spec.module_name)
            print(f"Loaded {spec.name} from {path}", flush=True)
        return kernel

    class NoCompile:
        def __getitem__(self, _):
            return self

        def __call__(self, *args, **kwargs):
            raise AssertionError("GDN provider smoke unexpectedly compiled a kernel")

    # Packed FP32 state and (16, 32) heads are packaged warmup forms.
    tokens, key_heads, value_heads, dim = 64, 16, 32, 128
    q = torch.full(
        (tokens, key_heads, dim), 0.0625, dtype=torch.bfloat16, device="cuda"
    )
    v = torch.ones((tokens, value_heads, dim), dtype=q.dtype, device=q.device)
    gates = torch.zeros((tokens, value_heads), dtype=torch.float32, device=q.device)
    beta = torch.full_like(gates, 0.25)
    state = torch.zeros(1, value_heads, dim, dim, dtype=torch.float32, device=q.device)
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device=q.device)
    expected = {
        False: "gdn_blackwell_prefill" if major in (10, 11) else "gdn_delta_rule_dsl"
    }
    if (major, minor) in ((10, 0), (10, 3), (11, 0)):
        expected[True] = "gdn_delta_rule_dsl_blackwell"

    with (
        patch.object(JitSpecCuteDsl, "try_load", record_load),
        patch.object(cute, "compile", NoCompile()),
    ):
        for use_cp, module in expected.items():
            loaded_modules.clear()
            output, final_state = chunk_gated_delta_rule(
                q,
                q,
                v,
                gates,
                beta,
                initial_state=state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=False,
                use_cp=use_cp,
                backend="flashinfer",
            )
            torch.cuda.synchronize()
            assert module in loaded_modules, (use_cp, module, loaded_modules)
            assert torch.isfinite(output).all() and torch.count_nonzero(output)
            assert torch.isfinite(final_state).all() and torch.count_nonzero(
                final_state
            )


if __name__ == "__main__":
    _smoke(sys.argv[1])
