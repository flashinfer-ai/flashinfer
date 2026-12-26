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

import pytest
import torch

from flashinfer.fused_moe import hash_topk
from flashinfer.utils import get_compute_capability


def _hash_topk_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = get_compute_capability(torch.device("cuda"))
    return hash_topk.is_compute_capability_supported(major * 10 + minor)


# hash_topk rejects unsupported architectures at call time (for example SM75),
# so gate the whole module on the op's own capability declaration instead of
# duplicating the supported list here.
pytestmark = pytest.mark.skipif(
    not _hash_topk_supported(),
    reason="hash_topk does not support this GPU's compute capability",
)


def _ref_hash_topk(
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    num_fused_shared_experts: int,
    routed_scaling_factor: float,
):
    """Torch reference matching SGLang hash_topk._forward_torch (sqrtsoftplus)."""
    num_tokens, num_routed_experts = router_logits.shape
    topk = tid2eid.shape[1]
    topk_fused = topk + num_fused_shared_experts

    scores = torch.sqrt(torch.nn.functional.softplus(router_logits))  # [N, E]
    expert_ids = tid2eid[input_ids].to(torch.int64)  # [N, topk]
    gathered = torch.gather(scores, 1, expert_ids)  # [N, topk]
    routed_sum = gathered.sum(dim=-1, keepdim=True)  # [N, 1]

    weights = torch.empty(
        (num_tokens, topk_fused), dtype=torch.float32, device=router_logits.device
    )
    ids = torch.empty(
        (num_tokens, topk_fused), dtype=torch.int32, device=router_logits.device
    )
    weights[:, :topk] = gathered / routed_sum
    ids[:, :topk] = expert_ids.to(torch.int32)
    for s in range(num_fused_shared_experts):
        ids[:, topk + s] = num_routed_experts + s
        weights[:, topk + s] = 1.0 / routed_scaling_factor
    return weights, ids


@pytest.mark.parametrize("num_tokens", [1, 7, 64, 512, 4096])
@pytest.mark.parametrize("num_experts", [256, 384])
@pytest.mark.parametrize("topk", [8])
@pytest.mark.parametrize("num_fused_shared_experts", [0, 1])
@pytest.mark.parametrize("launch_with_pdl", [False, True])
def test_hash_topk(
    num_tokens, num_experts, topk, num_fused_shared_experts, launch_with_pdl
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    torch.manual_seed(0)

    vocab = 1024
    router_logits = torch.randn(
        num_tokens, num_experts, dtype=torch.float32, device=device
    )
    input_ids = torch.randint(0, vocab, (num_tokens,), dtype=torch.int64, device=device)
    # Each token-row of the table holds `topk` distinct routed-expert ids.
    tid2eid = torch.empty((vocab, topk), dtype=torch.int32, device=device)
    for v in range(vocab):
        perm = torch.randperm(num_experts, device=device)[:topk]
        tid2eid[v] = perm.to(torch.int32)

    routed_scaling_factor = 2.5

    weights, ids = hash_topk(
        router_logits,
        input_ids,
        tid2eid,
        num_fused_shared_experts=num_fused_shared_experts,
        routed_scaling_factor=routed_scaling_factor,
        launch_with_pdl=launch_with_pdl,
    )

    ref_weights, ref_ids = _ref_hash_topk(
        router_logits,
        input_ids,
        tid2eid,
        num_fused_shared_experts,
        routed_scaling_factor,
    )

    topk_fused = topk + num_fused_shared_experts
    assert weights.shape == (num_tokens, topk_fused)
    assert ids.shape == (num_tokens, topk_fused)
    assert weights.dtype == torch.float32
    assert ids.dtype == torch.int32

    torch.testing.assert_close(weights, ref_weights, rtol=1e-3, atol=1e-3)
    assert torch.equal(ids, ref_ids)


def _make_inputs(num_tokens, num_experts, topk, device, vocab=256):
    router_logits = torch.randn(
        num_tokens, num_experts, dtype=torch.float32, device=device
    )
    input_ids = torch.randint(
        0, vocab, (max(num_tokens, 1),), dtype=torch.int64, device=device
    )[:num_tokens]
    tid2eid = torch.empty((vocab, topk), dtype=torch.int32, device=device)
    for v in range(vocab):
        tid2eid[v] = torch.randperm(num_experts, device=device)[:topk].to(torch.int32)
    return router_logits, input_ids, tid2eid


@pytest.mark.parametrize("topk", [1, 31])
def test_hash_topk_topk_fused_boundary(topk):
    """topk + shared == 32 (warp size) must be accepted."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    torch.manual_seed(2)
    num_experts = 384
    router_logits, input_ids, tid2eid = _make_inputs(64, num_experts, topk, device)
    weights, ids = hash_topk(
        router_logits, input_ids, tid2eid, num_fused_shared_experts=1
    )
    assert weights.shape == (64, topk + 1)
    assert ids.shape == (64, topk + 1)


def test_hash_topk_zero_tokens():
    """num_tokens == 0 must return empty outputs without launching a 0-grid."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    router_logits, input_ids, tid2eid = _make_inputs(0, 256, 8, device)
    weights, ids = hash_topk(
        router_logits, input_ids, tid2eid, num_fused_shared_experts=1
    )
    assert weights.shape == (0, 9)
    assert ids.shape == (0, 9)


def test_hash_topk_invalid_args():
    """Out-of-contract arguments must raise rather than silently misbehave."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    router_logits, input_ids, tid2eid = _make_inputs(16, 256, 8, device)

    # topk_fused (= topk + shared) > 32
    big_tid2eid = torch.zeros((256, 32), dtype=torch.int32, device=device)
    with pytest.raises(ValueError):
        hash_topk(router_logits, input_ids, big_tid2eid, num_fused_shared_experts=1)

    # num_fused_shared_experts not in {0, 1}
    with pytest.raises(ValueError):
        hash_topk(router_logits, input_ids, tid2eid, num_fused_shared_experts=2)

    # routed_scaling_factor <= 0 with a fused shared expert
    with pytest.raises(ValueError):
        hash_topk(
            router_logits,
            input_ids,
            tid2eid,
            num_fused_shared_experts=1,
            routed_scaling_factor=0.0,
        )

    # non-contiguous router_logits
    non_contig = torch.randn(16, 512, dtype=torch.float32, device=device)[:, ::2]
    with pytest.raises(ValueError):
        hash_topk(non_contig, input_ids, tid2eid)

    # wrong dtype
    with pytest.raises(ValueError):
        hash_topk(router_logits.to(torch.bfloat16), input_ids, tid2eid)


def test_hash_topk_deep_negative_logits():
    """Deeply negative selected logits must not underflow to NaN or lose subnormal precision."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    tid2eid = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    input_ids = torch.zeros(1, dtype=torch.int64, device=device)

    # Equal extreme negative logits (including exact #11346 repro) -> uniform weights.
    for val in (-90.0, -1000.0, -3.4e38):
        logits = torch.full((1, 8), val, dtype=torch.float32, device=device)
        weights, _ = hash_topk(logits, input_ids, tid2eid)
        assert torch.isfinite(weights).all()
        torch.testing.assert_close(
            weights, torch.full((1, 4), 0.25, device=device), rtol=1e-5, atol=1e-5
        )

    # Distinct deep negative logits (including mixed-magnitude and subnormal ranges) match FP64 shifted softmax.
    for row in (
        [-68.0, -88.0, -88.0, -88.0],
        [-90.0, -91.0, -92.0, -100.0],
        [-102.0, -103.0, -104.0, -105.0],
        [-170.0, -180.0, -180.0, -180.0],
    ):
        logits = torch.tensor([row], dtype=torch.float32, device=device)
        weights, _ = hash_topk(logits, input_ids, tid2eid)
        expected = torch.softmax(0.5 * logits.double(), dim=-1).float()
        assert torch.isfinite(weights).all()
        torch.testing.assert_close(weights, expected, rtol=1e-5, atol=1e-5)

    # Mixed -inf and finite deep negative logits.
    mixed_inf = torch.tensor(
        [[-90.0, float("-inf"), -91.0, float("-inf")]],
        dtype=torch.float32,
        device=device,
    )
    weights, _ = hash_topk(mixed_inf, input_ids, tid2eid)
    expected_inf = torch.softmax(0.5 * mixed_inf.double(), dim=-1).float()
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights, expected_inf, rtol=1e-5, atol=1e-5)

    # Mixed batch (normal + deep negative) with a fused shared expert.
    batch_logits = torch.tensor(
        [[0.5, -0.3, 1.2, -2.0], [-1000.0, -1002.0, -1004.0, -1006.0]],
        dtype=torch.float32,
        device=device,
    )
    batch_ids = torch.zeros(2, dtype=torch.int64, device=device)
    weights, ids = hash_topk(
        batch_logits,
        batch_ids,
        tid2eid,
        num_fused_shared_experts=1,
        routed_scaling_factor=2.5,
    )
    ref_normal, _ = _ref_hash_topk(
        batch_logits[:1], batch_ids[:1], tid2eid, 1, 2.5
    )
    expected_deep = torch.softmax(0.5 * batch_logits[1:].double(), dim=-1).float()
    torch.testing.assert_close(weights[:1], ref_normal, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(weights[1:, :4], expected_deep, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        weights[:, 4], torch.full((2,), 0.4, device=device), rtol=1e-5, atol=1e-5
    )
    assert (ids[:, 4] == 4).all()

    # All -inf routed logits keep NaN on routed slots while preserving shared-expert output.
    all_inf = torch.full((1, 4), float("-inf"), dtype=torch.float32, device=device)
    weights, ids = hash_topk(
        all_inf,
        input_ids,
        tid2eid,
        num_fused_shared_experts=1,
        routed_scaling_factor=2.5,
    )
    assert torch.isnan(weights[:, :4]).all()
    torch.testing.assert_close(
        weights[:, 4], torch.tensor([0.4], device=device), rtol=1e-5, atol=1e-5
    )
    assert ids[0, 4].item() == 4

    # topk=1 deep negative logit -> weight 1.0.
    w1, _ = hash_topk(
        torch.tensor([[-90.0]], dtype=torch.float32, device=device),
        input_ids,
        torch.tensor([[0]], dtype=torch.int32, device=device),
    )
    assert torch.isfinite(w1).all()
    torch.testing.assert_close(
        w1, torch.tensor([[1.0]], device=device), rtol=1e-5, atol=1e-5
    )

    # topk=32 (full warp) deep negative distinct logits match FP64 shifted softmax.
    logits32 = (-120.0 - 0.25 * torch.arange(32, dtype=torch.float32, device=device)).unsqueeze(0)
    tid2eid32 = torch.arange(32, dtype=torch.int32, device=device).unsqueeze(0)
    w32, _ = hash_topk(logits32, input_ids, tid2eid32)
    expected32 = torch.softmax(0.5 * logits32.double(), dim=-1).float()
    assert torch.isfinite(w32).all()
    torch.testing.assert_close(w32, expected32, rtol=1e-5, atol=1e-5)

    # Selected NaN propagates instead of entering the shifted fallback.
    nan_logits = torch.tensor(
        [[float("nan"), -90.0, -90.0, -90.0]], dtype=torch.float32, device=device
    )
    w_nan, _ = hash_topk(nan_logits, input_ids, tid2eid)
    assert torch.isnan(w_nan).all()
