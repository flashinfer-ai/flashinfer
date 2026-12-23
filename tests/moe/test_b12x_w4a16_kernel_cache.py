"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip("cutlass")

import torch  # noqa: E402

from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_compiler import (  # noqa: E402
    _CUTE_DSL_MODULE,
    KernelCompileSpec,
    disk_kernel_name,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_kernel import (  # noqa: E402
    _w4a16_topk_sum_launch_flat,
    clear_w4a16_kernel_cache,
    compile_w4a16_activation,
    compile_w4a16_topk_sum,
    is_gated_moe_activation,
)

_SYMBOL_RE = re.compile(r"^[A-Za-z0-9_]+$")

_BASE_KEY = (
    "w4a16_activation",
    ("bf16", 768, "silu", True, True, 1.702, 1.0, None, 2),
)


def _perturbations(key):
    inner = key[1]
    yield ("w4a16_gemm", inner)
    for idx, replacement in (
        (0, "fp16"),
        (1, 1536),
        (2, "relu2"),
        (3, False),
        (4, False),
        (5, -1.702),
        (6, 2.0),
        (7, 7.0),
        (8, 1),
    ):
        mutated = list(inner)
        mutated[idx] = replacement
        yield (key[0], tuple(mutated))


def test_disk_name_digest_sensitivity():
    opts = "--opt-level 2 --enable-tvm-ffi"
    base_spec = KernelCompileSpec.from_key("moe.w4a16.activation", 1, _BASE_KEY)
    base = disk_kernel_name(base_spec, opts)
    seen = {base}
    for perturbed_key in _perturbations(_BASE_KEY):
        spec = KernelCompileSpec.from_key("moe.w4a16.activation", 1, perturbed_key)
        name = disk_kernel_name(spec, opts)
        assert name != base, f"key perturbation did not change name: {perturbed_key}"
        assert name not in seen, f"distinct keys collided on {name}"
        seen.add(name)
    opt3_name = disk_kernel_name(base_spec, "--opt-level 3 --enable-tvm-ffi")
    assert opt3_name != base, "opt-level change must change artifact name"


def test_disk_name_determinism():
    opts = "--opt-level 3 --enable-tvm-ffi"
    a = disk_kernel_name(
        KernelCompileSpec.from_key("moe.w4a16.fused_moe", 1, _BASE_KEY), opts
    )
    b = disk_kernel_name(
        KernelCompileSpec.from_key(
            "moe.w4a16.fused_moe", 1, ("w4a16_activation", _BASE_KEY[1])
        ),
        opts,
    )
    assert a == b


def test_disk_name_prefix_separates_entries():
    opts = "--opt-level 2 --enable-tvm-ffi"
    a = disk_kernel_name(
        KernelCompileSpec.from_key("moe.w4a16.topk_sum", 1, _BASE_KEY), opts
    )
    b = disk_kernel_name(
        KernelCompileSpec.from_key("moe.w4a16.activation", 1, _BASE_KEY), opts
    )
    assert a != b


def test_disk_name_symbol_safety():
    opts = "--opt-level 2 --enable-tvm-ffi"
    for kernel_id in (
        "moe.w4a16.topk_sum",
        "moe.w4a16.activation",
        "moe.w4a16.fused_moe",
        "moe.w4a16.gemm",
    ):
        name = disk_kernel_name(
            KernelCompileSpec.from_key(kernel_id, 1, _BASE_KEY), opts
        )
        assert _SYMBOL_RE.match(name), f"unsafe artifact name: {name!r}"


def _w4a16_module_artifacts():
    from flashinfer.jit import env as jit_env

    artifacts = {}
    root = jit_env.FLASHINFER_JIT_DIR
    if not root.is_dir():
        return artifacts
    for module_dir in root.glob(f"{_CUTE_DSL_MODULE}*"):
        for entry in module_dir.glob("*.o"):
            artifacts[entry.name] = entry.stat().st_mtime_ns
    return artifacts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_topk_sum_disk_round_trip(tmp_path, monkeypatch):
    from flashinfer.jit import env as jit_env

    monkeypatch.setattr(jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    m, topk, hidden = 64, 8, 2048
    clear_w4a16_kernel_cache()
    compile_w4a16_topk_sum(m=m, topk=topk, hidden_size=hidden, element_dtype="bf16")
    after_cold = _w4a16_module_artifacts()
    assert any(name.startswith("moe_w4a16_topk_sum_") for name in after_cold), (
        "cold compile did not persist a topk_sum artifact"
    )

    clear_w4a16_kernel_cache()
    compile_w4a16_topk_sum(m=m, topk=topk, hidden_size=hidden, element_dtype="bf16")
    after_warm = _w4a16_module_artifacts()
    assert after_warm == after_cold, "warm load rewrote or dropped artifacts"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_topk_sum_warm_artifact_numerics_and_graph_capture(tmp_path, monkeypatch):
    from flashinfer.jit import env as jit_env

    monkeypatch.setattr(jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    m, topk, hidden = 64, 8, 2048
    tol = dict(rtol=1.6e-2, atol=1e-3)

    clear_w4a16_kernel_cache()
    compile_w4a16_topk_sum(m=m, topk=topk, hidden_size=hidden, element_dtype="bf16")
    clear_w4a16_kernel_cache()

    torch.manual_seed(0)
    fc2 = torch.randn(m * topk, hidden, device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.randint(0, 16, (m, topk), device="cuda", dtype=torch.int32)
    topk_ids[0, -1] = -1  # exercise unrouted-expert skip path
    out = torch.empty(m, hidden, device="cuda", dtype=torch.bfloat16)
    stream_int = int(torch.cuda.current_stream().cuda_stream)
    _w4a16_topk_sum_launch_flat(fc2, topk_ids, out, m, topk, hidden, "bf16", stream_int)
    torch.cuda.synchronize()
    mask = (topk_ids >= 0).unsqueeze(-1).float()
    ref = (fc2.view(m, topk, hidden).float() * mask).sum(dim=1).to(torch.bfloat16)
    assert torch.allclose(out.float(), ref.float(), **tol)

    fc2_g = fc2.clone()
    topk_ids_g = topk_ids.clone()
    out_g = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _w4a16_topk_sum_launch_flat(
            fc2_g,
            topk_ids_g,
            out_g,
            m,
            topk,
            hidden,
            "bf16",
            int(torch.cuda.current_stream().cuda_stream),
        )
    fc2_g.copy_(torch.randn(m * topk, hidden, device="cuda", dtype=torch.bfloat16))
    graph.replay()
    torch.cuda.synchronize()
    ref_g = (fc2_g.view(m, topk, hidden).float() * mask).sum(dim=1).to(torch.bfloat16)
    assert torch.allclose(out_g.float(), ref_g.float(), **tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_activation_row_buckets_share_one_artifact(tmp_path, monkeypatch):
    from flashinfer.jit import env as jit_env

    monkeypatch.setattr(jit_env, "FLASHINFER_JIT_DIR", tmp_path)

    inter = 768
    clear_w4a16_kernel_cache()
    compile_w4a16_activation(rows=1, intermediate_size=inter, activation="silu")
    after_bucket1 = _w4a16_module_artifacts()
    clear_w4a16_kernel_cache()
    compile_w4a16_activation(rows=64, intermediate_size=inter, activation="silu")
    after_bucket2 = _w4a16_module_artifacts()
    act_names = [n for n in after_bucket2 if n.startswith("moe_w4a16_activation_")]
    assert len(act_names) == 1, f"row buckets split into artifacts: {act_names}"
    assert after_bucket2 == after_bucket1, "second bucket rewrote the artifact"

    shards = 2 if is_gated_moe_activation("silu") else 1
    for rows in (1, 64):
        result = compile_w4a16_activation(
            rows=rows, intermediate_size=inter, activation="silu"
        )
        fc1 = torch.randn(rows * shards * inter, device="cuda", dtype=torch.bfloat16)
        activated = torch.zeros(rows * inter, device="cuda", dtype=torch.bfloat16)
        result.compiled(fc1[:1], activated[:1], rows)
        torch.cuda.synchronize()
        assert activated.abs().sum().item() > 0, f"no output written at rows={rows}"
