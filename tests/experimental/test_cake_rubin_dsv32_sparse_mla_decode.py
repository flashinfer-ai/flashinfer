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

Tests of the experimental Cake DeepSeek-V3.2 static sparse MLA decode package
for SM107: its host plan, workspace size, refusal reasons, the programs its
routes reach, and its output against a float32 reference.  The suite reaches
its package through ``tests.cake.test_helpers.cake_package`` and imports
nothing else from flashinfer;
``test_cake_rubin_dsv32_sparse_mla_decode_api.py`` tests the
``backend="cake"`` route of ``trtllm_batch_decode_with_kv_cache_mla``.  The
plan tests need no GPU.
"""

from pathlib import Path

import pytest
import torch

from tests.cake.test_helpers.cake_package import cake_package

cake_backend = cake_package("cake_rubin_dsv32_sparse_mla_decode", "cake_backend")
cake_jit = cake_package("cake_rubin_dsv32_sparse_mla_decode", "cake_jit")

WORKSPACE_BYTES = 128 * 1024 * 1024


def _device_or_skip() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    index = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(index))
    if cake_jit.arch_for_capability(capability) is None:
        pytest.skip("the Cake DSv3.2 sparse MLA decode runs on SM107 only")
    if not (Path(cake_jit.__file__).resolve().parent / "build.json").exists():
        pytest.skip("the package has no build.json (not exported)")
    return torch.device("cuda", index)


# --------------------------------------------------------------------- the plan (no GPU)


@pytest.mark.parametrize(
    "tokens, tiles, sm, expected",
    [
        (2, 16, 212, (0, 8)),  # 53 pairs per token, at most 9, evened to 8
        (16, 16, 212, (0, 6)),  # 6 pairs per token: 3 tiles each
        (32, 16, 212, (0, 3)),
        (64, 16, 212, (64, 1)),  # a pair each: whole
        (8, 1, 212, (8, 1)),  # one tile: nothing to split
        (128, 16, 212, (106, 4)),  # a wave whole, 22 tokens over the next
        (256, 16, 212, (256, 1)),  # 44 left over: 2 splits save 8 tiles < 9
    ],
)
def test_plan(tokens, tiles, sm, expected) -> None:
    saving = cake_backend.MIN_SPLIT_SAVING if tokens > sm // 2 else 0
    assert cake_backend.plan(tokens, tiles, sm, saving) == expected


def test_plan_fills_at_most_one_wave_when_every_token_splits() -> None:
    for sm in (148, 160, 212):
        for tokens in range(1, sm // 2 + 1):
            for tiles in (1, 2, 5, 16, 64):
                whole, splits = cake_backend.plan(tokens, tiles, sm)
                assert 1 <= splits <= cake_backend.MAX_SPLITS
                if splits > 1:
                    assert whole == 0 and tokens * splits <= sm // 2


def test_workspace_bytes() -> None:
    assert cake_backend.workspace_bytes(5, 1) == cake_backend.NO_SPLIT_BYTES
    assert cake_backend.workspace_bytes(2, 8) == 2 * 8 * 128 * (1024 + 4)


def test_unsupported_reason() -> None:
    ok = dict(
        num_heads=128,
        dtype=torch.float8_e4m3fn,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        sparse_mla_top_k=2048,
    )
    assert cake_backend.unsupported_reason(**ok) is None
    assert cake_backend.unsupported_reason(**{**ok, "dtype": torch.bfloat16}) is None
    for change in (
        {"num_heads": 64},
        {"dtype": torch.float16},
        {"kv_lora_rank": 256},
        {"sparse_mla_top_k": 130},
    ):
        assert cake_backend.unsupported_reason(**{**ok, **change}) is not None


# --------------------------------------------------------------------- SM107


# The FlashInfer sparse driver's tolerances.
TOLERANCE = {
    torch.float8_e4m3fn: dict(rtol=1e-1, atol=1e-1),
    torch.bfloat16: dict(rtol=2e-2, atol=8e-4),
}


def _reference(query, kv_cache, block_tables, scale):
    """Float32 attention of each token over its ``top_k`` cache rows."""
    rows = kv_cache.reshape(-1, 576).float()
    q = query.reshape(-1, 128, 576).float()
    idx = block_tables.reshape(q.shape[0], -1).long()
    out = torch.empty(q.shape[0], 128, 512, device=q.device)
    for t in range(q.shape[0]):
        k = rows[idx[t]]
        p = torch.softmax(q[t] @ k.T * scale, dim=-1)
        out[t] = p @ k[:, :512]
    return out


@pytest.mark.parametrize(
    "batch, q_len",
    [(1, 1), (2, 1), (4, 2), (8, 2), (16, 2), (64, 1), (128, 1), (128, 2)],
)
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_decode_matches_the_reference(batch, q_len, dtype) -> None:
    """Every request holds 4096 rows and each token reads 2048 of them, so the
    token, split and merge forms of the route all run."""
    device = _device_or_skip()
    seq_len, top_k, page = 4096, 2048, 64
    g = torch.Generator(device="cpu").manual_seed(batch * 10 + q_len)
    query = torch.randn(batch, q_len, 128, 576, generator=g).clamp(-1, 1)
    kv = torch.randn(batch * seq_len // page, 1, page, 576, generator=g).clamp(-1, 1)
    idx = torch.stack(
        [
            torch.stack(
                [
                    torch.randperm(seq_len, generator=g)[:top_k] + b * seq_len
                    for _ in range(q_len)
                ]
            )
            for b in range(batch)
        ]
    ).int()
    query, kv, idx = query.to(dtype).to(device), kv.to(dtype).to(device), idx.to(device)
    seq_lens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    out = torch.full(
        (batch, q_len, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    scale = 576**-0.5
    cake_backend.rubin_dsv32_sparse_mla_decode(
        query,
        kv,
        idx,
        seq_lens,
        out,
        workspace,
        max_seq_len=seq_len,
        sparse_mla_top_k=top_k,
        bmm1_scale=scale,
        enable_pdl=False,
    )
    expected = _reference(query, kv, idx, scale)
    torch.testing.assert_close(
        out.view(-1, 128, 512).float(), expected, **TOLERANCE[dtype]
    )


def test_every_program_is_reached() -> None:
    """The routes of this file's shapes reach every shipped program."""
    device = _device_or_skip()
    index = device.index
    sm = cake_jit.sm_count(index)
    taken = set()
    for dtype in ("e4m3", "bf16"):
        for tokens in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            for tiles in (1, 16):
                r = cake_backend.route(dtype, tokens, tiles, index, WORKSPACE_BYTES)
                taken.add(r.decode)
                if r.merge:
                    taken.add(cake_jit.record_for("merge", cake_jit.device_arch(index)))
    if sm // 2 < 64:
        pytest.skip(f"{sm} SMs: the shapes do not reach every program")
    assert taken == set(cake_jit.MODULES)
