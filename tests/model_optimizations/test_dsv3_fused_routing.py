"""
Test for fused_topk_deepseek (DSv3 Fused Routing) Kernel

This test validates the fused_topk_deepseek kernel against a reference implementation,
accounting for numerical precision and tie-breaking differences.

================================================================================
DSv3 ROUTING ALGORITHM
================================================================================

1. Compute: sigmoid(scores) + bias for each expert (biased scores)
2. Group experts and compute group scores (sum of top-2 experts per group)
3. Select top-k groups based on group scores
4. From selected groups, select top-k experts based on biased scores
5. Normalize selected experts: sigmoid_scores / sum(sigmoid_scores) * scale

================================================================================
VALIDATION LOGIC FLOW
================================================================================

The test performs TWO stages of validation for each token:

STAGE 1: EXPERT SELECTION VALIDATION
-------------------------------------
Checks if the kernel selected the correct (or acceptably tied) experts.

1. Are kernel_experts == ref_experts (same set)?
   YES → ✅ VALID (status: "exact")
         Continue to Stage 2 to validate output values
   NO  → Continue to step 2

2. Are kernel_groups == ref_groups (same groups selected)?
   YES → Continue to step 3 (same groups, different experts)
   NO  → Continue to step 4 (different groups)

3. SAME GROUPS, DIFFERENT EXPERTS
   Check if the differing experts have tied scores:
   - Compute score_diff = max(diff_expert_scores) - min(diff_expert_scores)
   - If score_diff < expert_tie_threshold:
     → ✅ VALID (status: "tied_experts")
   - Else:
     → ❌ INVALID (status: "score_mismatch")

4. DIFFERENT GROUPS
   a) Are the groups tied?
      - Compute all group scores (sum of top-2 experts per group)
      - Check if differing groups have similar scores
      - If group_score_diff < group_tie_threshold:
        → Groups are tied, continue to step 4b
      - Else:
        → ❌ INVALID (status: "different_groups")

   b) Are the experts correct within kernel's groups?
      - Compute expected_experts = top-k experts from kernel's selected groups
      - If kernel_experts == expected_experts:
        → ✅ VALID (status: "tied_groups")
      - Else, check if differing experts have tied scores:
        - Compute score_diff for differing experts
        - If score_diff < expert_tie_threshold:
          → ✅ VALID (status: "tied_groups")
        - Else:
          → ❌ INVALID (status: "tied_groups_but_wrong_experts")

STAGE 2: OUTPUT VALUE VALIDATION
---------------------------------
For tokens where the SAME experts were selected (status: "exact"):
- Compare kernel output values vs reference output values
- Both are normalized scores: sigmoid_scores / sum(sigmoid_scores) * scale
- Check: abs(kernel_values - ref_values) within tolerance
  - If within tolerance → ✅ VALID
  - Else → ❌ INVALID (value mismatch)

For tokens where DIFFERENT experts were selected (even if acceptably):
- SKIP value validation
- Reason: Different experts → different normalization sum → different values
- The expert selection validation already confirmed correctness

Tolerance (data-type dependent):
- bfloat16: rtol=0.1, atol=0.1
- float16:  rtol=0.05, atol=0.05
- float32:  rtol=0.01, atol=0.01

================================================================================
KEY CONCEPTS
================================================================================

1. **Group Ties**: When two groups have similar group scores (within threshold),
   selecting either group is valid. The kernel may pick a different group than
   the reference due to tie-breaking.

2. **Expert Ties**: When experts have similar biased scores (within threshold),
   selecting any of them is valid. The kernel may pick different experts due
   to tie-breaking.

3. **Tied Groups → Verify Experts**: When different groups are selected due to
   ties, we must still verify that the kernel selected the correct top-k experts
   WITHIN its chosen groups (not compare across different groups).

4. **Float32 Internal Computation**: The kernel computes internally in float32
   even when inputs are float16/bfloat16. The reference must match this to
   ensure consistent group/expert selection.

================================================================================
THRESHOLDS (Data-Type Dependent)
================================================================================

                    Expert Tie      Group Tie
                    Threshold       Threshold
    bfloat16:       1.0             0.05
    float16:        0.5             0.02
    float32:        0.2             0.01

Group thresholds are higher because group scores are sums of 2 values,
accumulating more numerical error.

================================================================================
"""

from itertools import product

import pytest
import torch

from flashinfer.dsv3_ops import fused_topk_deepseek
from tests.infra.test_helpers.parametrize import parametrize_product


def _supported_routing(num_experts, n_group, topk_group, topk):
    """The configurations the routing tests below run instead of skipping."""
    if topk_group * n_group < topk or topk_group > n_group or topk > 8:
        return False
    if n_group > 1:
        return num_experts / n_group <= 32 and num_experts / n_group * topk_group <= 128
    return num_experts <= 384


def _supported_replay_cases(axes):
    """Every case of the replay tests' product that runs: the regular lane drops only skips."""
    return [
        case
        for case in product(*axes)
        if _supported_routing(case[1], case[3], case[4], case[2])
    ]


# from flashinfer.utils import get_compute_capability


class DSv3RoutingGroundTruth:
    """
    Computes and stores all ground truth data for DSv3 routing.
    Performs all computations in float32 to match kernel behavior.
    """

    def __init__(
        self, scores, bias, n_group, topk_group, topk, routed_scaling_factor, data_type
    ):
        self.num_tokens = scores.shape[0]
        self.num_experts = scores.shape[1]
        self.n_group = n_group
        self.topk_group = topk_group
        self.topk = topk
        self.routed_scaling_factor = routed_scaling_factor
        self.experts_per_group = self.num_experts // n_group
        self.device = scores.device

        # Set thresholds based on data type
        if data_type == torch.bfloat16:
            self.expert_tie_threshold = 1.0
            self.group_tie_threshold = 0.05
        elif data_type == torch.float16:
            self.expert_tie_threshold = 0.5
            self.group_tie_threshold = 0.02
        else:  # float32
            self.expert_tie_threshold = 0.2
            self.group_tie_threshold = 0.01

        # Convert to float32 to match kernel's internal computation
        scores_f32 = scores.to(torch.float32)
        bias_f32 = bias.to(torch.float32)

        # Compute sigmoid and biased scores
        self.sigmoid_scores = torch.sigmoid(scores_f32)
        self.biased_scores = self.sigmoid_scores + bias_f32

        # Reshape for group-wise operations
        scores_reshaped = self.biased_scores.view(
            self.num_tokens, n_group, self.experts_per_group
        )

        # Compute group scores (sum of top-2 experts per group)
        top2_per_group = torch.topk(
            scores_reshaped, k=2, dim=-1, largest=True, sorted=True
        )[0]
        self.group_scores = torch.sum(top2_per_group, dim=-1)

        # Reference group selection
        _, self.ref_group_indices = torch.topk(
            self.group_scores, k=topk_group, dim=-1, largest=True, sorted=True
        )

        # Identify tied groups for each token
        self.tied_group_sets = []
        for token_idx in range(self.num_tokens):
            tied_groups = set()
            group_scores_token = self.group_scores[token_idx]

            for g1 in range(n_group):
                for g2 in range(g1 + 1, n_group):
                    score_diff = abs(group_scores_token[g1] - group_scores_token[g2])
                    if score_diff < self.group_tie_threshold:
                        tied_groups.add(g1)
                        tied_groups.add(g2)

            self.tied_group_sets.append(tied_groups)

        # Compute reference expert selection and normalization
        self.ref_expert_indices = torch.zeros(
            self.num_tokens, topk, dtype=torch.long, device=self.device
        )
        self.ref_expert_values = torch.zeros(
            self.num_tokens, topk, dtype=torch.float32, device=self.device
        )

        for token_idx in range(self.num_tokens):
            # Create mask for selected groups
            group_mask = torch.zeros(n_group, dtype=torch.bool, device=self.device)
            group_mask[self.ref_group_indices[token_idx]] = True
            expert_mask = group_mask.repeat_interleave(self.experts_per_group)

            # Mask and select top-k experts
            masked_biased_scores = self.biased_scores[token_idx].masked_fill(
                ~expert_mask, float("-inf")
            )
            _, topk_idx = torch.topk(
                masked_biased_scores, k=topk, dim=-1, largest=True, sorted=True
            )

            # Normalize selected experts
            selected_sigmoid_scores = self.sigmoid_scores[token_idx][topk_idx]
            score_sum = selected_sigmoid_scores.sum() + 1e-20
            normalized_scores = (
                selected_sigmoid_scores / score_sum * routed_scaling_factor
            )

            # Sort by normalized scores
            sorted_vals, sorted_idx = torch.sort(normalized_scores, descending=True)
            self.ref_expert_values[token_idx] = sorted_vals
            self.ref_expert_indices[token_idx] = topk_idx[sorted_idx]

    def get_expert_group(self, expert_id):
        """Return which group an expert belongs to."""
        return expert_id // self.experts_per_group

    def is_valid_group_selection(self, token_idx, selected_groups):
        """Check if a set of selected groups is valid (exact match or tied)."""
        ref_groups = set(self.ref_group_indices[token_idx].tolist())
        selected_groups_set = set(selected_groups)

        if selected_groups_set == ref_groups:
            return True, "exact"

        if self.n_group > 1:
            diff_groups = selected_groups_set.symmetric_difference(ref_groups)
            tied_groups = self.tied_group_sets[token_idx]

            if diff_groups and diff_groups.issubset(tied_groups):
                return True, "tied_groups"

        return False, "different_groups"

    def is_valid_expert_selection(self, token_idx, selected_experts):
        """Check if a set of selected experts is valid (exact match or tied)."""
        ref_experts = set(self.ref_expert_indices[token_idx].tolist())
        selected_experts_set = set(selected_experts)

        if selected_experts_set == ref_experts:
            return True, "exact"

        # Check group-level validity
        selected_groups = set(self.get_expert_group(e) for e in selected_experts)
        ref_groups = set(self.ref_group_indices[token_idx].tolist())

        # If different groups selected
        if selected_groups != ref_groups:
            is_valid_groups, group_reason = self.is_valid_group_selection(
                token_idx, list(selected_groups)
            )
            if not is_valid_groups:
                # Groups are different and not tied - invalid
                return False, group_reason

            # Groups are tied - now check if kernel selected correct top-k within its groups
            expected_experts_in_kernel_groups = self._get_topk_experts_from_groups(
                token_idx, list(selected_groups)
            )

            # Check if kernel's selection matches expected experts (exact or tied)
            if selected_experts_set != expected_experts_in_kernel_groups:
                # Different experts - check if they have tied scores
                diff_experts = selected_experts_set.symmetric_difference(
                    expected_experts_in_kernel_groups
                )
                biased_scores_token = self.biased_scores[token_idx]
                diff_expert_scores = torch.tensor(
                    [biased_scores_token[e].item() for e in diff_experts]
                )
                score_range = diff_expert_scores.max() - diff_expert_scores.min()

                if score_range >= self.expert_tie_threshold:
                    # Experts are wrong (not tied) - invalid even though groups are tied
                    return (
                        False,
                        f"tied_groups_but_wrong_experts_score_diff={score_range:.6f}",
                    )

            # Groups are tied and experts are correct (or acceptably tied)
            return True, "tied_groups"

        # Same groups but different experts - check expert-level ties
        diff_experts = selected_experts_set.symmetric_difference(ref_experts)
        if diff_experts:
            biased_scores_token = self.biased_scores[token_idx]
            diff_expert_scores = torch.tensor(
                [biased_scores_token[e].item() for e in diff_experts]
            )
            score_range = diff_expert_scores.max() - diff_expert_scores.min()

            if score_range < self.expert_tie_threshold:
                return True, "tied_experts"
            else:
                return (
                    False,
                    f"score_diff={score_range:.6f}_threshold={self.expert_tie_threshold:.6f}",
                )

        return True, "exact"

    def _get_topk_experts_from_groups(self, token_idx, groups):
        """
        Get the expected top-k experts from specified groups.
        This computes what experts SHOULD be selected if these groups were chosen.
        """
        # Create mask for specified groups
        group_mask = torch.zeros(self.n_group, dtype=torch.bool, device=self.device)
        for g in groups:
            group_mask[g] = True
        expert_mask = group_mask.repeat_interleave(self.experts_per_group)

        # Mask and select top-k experts
        masked_biased_scores = self.biased_scores[token_idx].masked_fill(
            ~expert_mask, float("-inf")
        )
        _, topk_idx = torch.topk(
            masked_biased_scores, k=self.topk, dim=-1, largest=True, sorted=True
        )

        return set(topk_idx.tolist())


def test_ground_truth_excludes_unselected_groups_with_negative_scores():
    scores = torch.zeros((1, 8), dtype=torch.float32)
    bias = torch.tensor(
        [[2.5, 1.5, 0.5, -1.5, 0.0, -0.1, -0.2, -0.3]],
        dtype=torch.float32,
    )

    ground_truth = DSv3RoutingGroundTruth(
        scores,
        bias,
        n_group=2,
        topk_group=1,
        topk=4,
        routed_scaling_factor=1.0,
        data_type=torch.float32,
    )

    expected = {0, 1, 2, 3}
    assert set(ground_truth.ref_expert_indices[0].tolist()) == expected
    assert ground_truth._get_topk_experts_from_groups(0, [0]) == expected


def validate_expert_selection(ground_truth, topk_indices_kernel, topk_values_kernel):
    """Validate kernel outputs and provide detailed debug info for failures."""
    num_tokens = topk_indices_kernel.shape[0]
    tokens_with_different_experts = set()

    for token_idx in range(num_tokens):
        kernel_experts = topk_indices_kernel[token_idx].tolist()
        ref_experts = ground_truth.ref_expert_indices[token_idx].tolist()

        # Same experts - valid
        if set(kernel_experts) == set(ref_experts):
            continue

        # Different experts - mark for value comparison skip
        tokens_with_different_experts.add(token_idx)

        # Validate the selection
        is_valid, reason = ground_truth.is_valid_expert_selection(
            token_idx, kernel_experts
        )

        if not is_valid:
            return False, tokens_with_different_experts

    return True, tokens_with_different_experts


def validate_values(ground_truth, topk_values_kernel, tokens_to_skip, data_type):
    """Validate that output values match reference within tolerance."""
    # Set tolerance based on data type
    if data_type == torch.bfloat16:
        rtol, atol = 0.1, 0.1
    elif data_type == torch.float16:
        rtol, atol = 0.05, 0.05
    else:  # float32
        rtol, atol = 0.01, 0.01

    num_tokens = topk_values_kernel.shape[0]

    # Create mask for tokens to check
    tokens_to_check = torch.ones(num_tokens, dtype=torch.bool)
    for token_idx in tokens_to_skip:
        tokens_to_check[token_idx] = False

    if not tokens_to_check.any():
        return

    # Compare values
    ref_values = ground_truth.ref_expert_values[tokens_to_check].float()
    kernel_values = topk_values_kernel[tokens_to_check].float()

    try:
        torch.testing.assert_close(
            ref_values,
            kernel_values,
            rtol=rtol,
            atol=atol,
        )
    except AssertionError:
        # Find and report first mismatch
        for token_idx in range(num_tokens):
            if not tokens_to_check[token_idx]:
                continue

            ref_vals = ground_truth.ref_expert_values[token_idx].float()
            kernel_vals = topk_values_kernel[token_idx].float()

            if not torch.allclose(ref_vals, kernel_vals, rtol=rtol, atol=atol):
                diff = (kernel_vals - ref_vals).abs()
                max_diff = diff.max().item()
                max_diff_idx = diff.argmax().item()

                print(f"\n{'=' * 80}")
                print(f"VALUE MISMATCH - Token {token_idx}")
                print(f"{'=' * 80}")
                print(f"Tolerance: rtol={rtol}, atol={atol}")
                print(f"Max difference: {max_diff:.6f} at position {max_diff_idx}")
                print(f"\nReference values: {ref_vals.tolist()}")
                print(f"Kernel values:    {kernel_vals.tolist()}")
                print(f"Absolute diff:    {diff.tolist()}")
                print(
                    f"Expert indices:   {ground_truth.ref_expert_indices[token_idx].tolist()}"
                )
                break

        raise


@pytest.mark.parametrize("backend", ["default", "cake"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_dsv3_fused_routing_normalizes_negative_logits(backend, dtype, use_cuda_graph):
    if backend == "cake" and torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("Cake fused routing requires SM100, SM103 or SM107")
    scores = torch.full((128, 256), -20.0, device="cuda", dtype=dtype)
    bias = -torch.arange(256, device="cuda", dtype=torch.float32) / 8
    weights = torch.empty((128, 8), device="cuda", dtype=dtype)
    ids = torch.empty((128, 8), device="cuda", dtype=torch.int32)

    def run():
        fused_topk_deepseek(scores, bias, 8, 4, 8, 2.5, weights, ids, backend=backend)

    run()
    if use_cuda_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graph.replay()
    expected_ids = torch.arange(8, device="cuda").expand(128, 8)
    torch.testing.assert_close(ids.long().sort(dim=1).values, expected_ids)
    # The Cake kernels normalise with an FP32 reciprocal: within one ulp of 0.3125.
    atol = 2.0**-25 if backend == "cake" else 0.0
    torch.testing.assert_close(
        weights, torch.full_like(weights, 0.3125), rtol=0, atol=atol
    )


@pytest.mark.parametrize("backend", ["default", "cake"])
@pytest.mark.parametrize(
    "num_experts,n_group,topk_group,topk",
    [
        pytest.param(256, 8, 4, 8, id="grouped-k8g4"),
        pytest.param(128, 4, 2, 4, id="grouped-general"),
        pytest.param(128, 1, 1, 1, id="single128"),
        pytest.param(384, 1, 1, 1, id="single384"),
    ],
)
@pytest.mark.parametrize("data_type", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_type", [torch.float32, torch.float16, torch.bfloat16])
def test_dsv3_fused_routing_backend_correctness(
    backend, num_experts, n_group, topk_group, topk, data_type, bias_type
):
    """Exercise every Cake schedule and dtype pair alongside the default backend."""

    if backend == "cake" and torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("Cake fused routing requires SM100, SM103 or SM107")

    num_tokens = 7
    torch.manual_seed(42)
    scores = torch.randn(num_tokens, num_experts, device="cuda", dtype=data_type)
    bias = torch.randn(num_experts, device="cuda", dtype=bias_type)
    routed_scaling_factor = 1.0
    ground_truth = DSv3RoutingGroundTruth(
        scores,
        bias,
        n_group,
        topk_group,
        topk,
        routed_scaling_factor,
        data_type,
    )

    topk_values = torch.empty(num_tokens, topk, device="cuda", dtype=data_type)
    topk_indices = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int32)
    routing_replay_out = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int16)
    fused_topk_deepseek(
        scores,
        bias,
        n_group,
        topk_group,
        topk,
        routed_scaling_factor,
        topk_values,
        topk_indices,
        routing_replay_out=routing_replay_out,
        backend=backend,
    )

    for token_idx in range(num_tokens):
        assert set(routing_replay_out[token_idx].tolist()) == set(
            topk_indices[token_idx].tolist()
        )

    sorted_values, sorted_order = torch.sort(topk_values, dim=-1, descending=True)
    sorted_indices = topk_indices.gather(1, sorted_order)
    all_valid, tokens_with_different_experts = validate_expert_selection(
        ground_truth, sorted_indices, sorted_values
    )
    assert all_valid
    validate_values(
        ground_truth, sorted_values, tokens_with_different_experts, data_type
    )


@pytest.mark.parametrize(
    "num_experts,n_group,topk_group,topk",
    [
        pytest.param(256, 8, 4, 8, id="grouped-k8g4"),
        pytest.param(128, 1, 1, 1, id="single128"),
    ],
)
@pytest.mark.parametrize("data_type", [torch.float32, torch.bfloat16])
def test_dsv3_fused_routing_cake_is_cuda_graph_safe(
    num_experts, n_group, topk_group, topk, data_type
):
    """Capture the Cake routing kernel once and replay it on fresh scores: bitwise vs eager."""

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Cake fused routing requires SM100, SM103 or SM107")
    num_tokens = 7
    torch.manual_seed(42)
    scores = torch.randn(num_tokens, num_experts, device="cuda", dtype=data_type)
    bias = torch.randn(num_experts, device="cuda", dtype=data_type)
    topk_values = torch.empty(num_tokens, topk, device="cuda", dtype=data_type)
    topk_indices = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int32)
    routing_replay_out = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int16)

    def run(backend):
        fused_topk_deepseek(
            scores,
            bias,
            n_group,
            topk_group,
            topk,
            1.0,
            topk_values,
            topk_indices,
            routing_replay_out=routing_replay_out,
            backend=backend,
        )

    run("cake")  # JIT load + warm-up outside the capture
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        run("cake")
    torch.cuda.current_stream().wait_stream(stream)
    for seed in (7, 11):
        torch.manual_seed(seed)
        scores.copy_(
            torch.randn(num_tokens, num_experts, device="cuda", dtype=data_type)
        )
        bias.copy_(torch.randn(num_experts, device="cuda", dtype=data_type))
        graph.replay()
        torch.cuda.synchronize()
        replay = (topk_values.clone(), topk_indices.clone(), routing_replay_out.clone())
        run("cake")
        torch.cuda.synchronize()
        for got, want in zip(
            replay, (topk_values, topk_indices, routing_replay_out), strict=True
        ):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


@pytest.mark.parametrize("backend", ["default", "cake"])
@pytest.mark.parametrize(
    "strided", ["scores", "bias", "topk_values", "topk_indices", "routing_replay_out"]
)
def test_dsv3_fused_routing_rejects_strided_views(backend, strided):
    """Every tensor argument must be contiguous; a strided view is rejected, not misread."""

    if backend == "cake" and torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("Cake fused routing requires SM100, SM103 or SM107")

    num_tokens, num_experts, topk = 4, 256, 8

    def dense_or_strided(name, *shape, dtype):
        if name != strided:
            return torch.zeros(*shape, device="cuda", dtype=dtype)
        wide = torch.zeros(*shape[:-1], 2 * shape[-1], device="cuda", dtype=dtype)
        return wide[..., ::2]

    scores = dense_or_strided("scores", num_tokens, num_experts, dtype=torch.bfloat16)
    bias = dense_or_strided("bias", num_experts, dtype=torch.bfloat16)
    topk_values = dense_or_strided(
        "topk_values", num_tokens, topk, dtype=torch.bfloat16
    )
    topk_indices = dense_or_strided("topk_indices", num_tokens, topk, dtype=torch.int32)
    routing_replay_out = dense_or_strided(
        "routing_replay_out", num_tokens, topk, dtype=torch.int16
    )

    with pytest.raises(ValueError, match="contiguous"):
        fused_topk_deepseek(
            scores,
            bias,
            8,
            4,
            topk,
            1.0,
            topk_values,
            topk_indices,
            routing_replay_out=routing_replay_out,
            backend=backend,
        )
    # The binding enforces the same contract when the Python checks are skipped.
    with pytest.raises(Exception, match="contiguous"):
        fused_topk_deepseek(
            scores,
            bias,
            8,
            4,
            topk,
            1.0,
            topk_values,
            topk_indices,
            routing_replay_out=routing_replay_out,
            backend=backend,
            skip_check=True,
        )


@pytest.mark.parametrize(
    "num_experts,n_group,topk_group,topk",
    [
        pytest.param(256, 8, 4, 8, id="grouped"),
        pytest.param(256, 1, 1, 1, id="single256"),
        pytest.param(128, 1, 1, 1, id="single128"),
    ],
)
@pytest.mark.parametrize("with_replay", [False, True])
def test_zero_tokens_launch_nothing(
    num_experts, n_group, topk_group, topk, with_replay
):
    """Zero tokens used to launch a zero-sized grid: the launch error was never checked and surfaced
    on the next unrelated CUDA call (TensorRT-LLM #19727, #19988)."""
    scores = torch.empty(0, num_experts, device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros(num_experts, device="cuda", dtype=torch.bfloat16)
    values = torch.empty(0, topk, device="cuda", dtype=torch.bfloat16)
    indices = torch.empty(0, topk, device="cuda", dtype=torch.int32)
    replay = (
        torch.empty(0, topk, device="cuda", dtype=torch.int16) if with_replay else None
    )
    fused_topk_deepseek(
        scores, bias, n_group, topk_group, topk, 1.0, values, indices, True, replay
    )
    torch.cuda.synchronize()
    assert values.shape == (0, topk) and indices.shape == (0, topk)
    # the next CUDA call must not inherit a launch error
    assert int(torch.ones(4, device="cuda").sum().item()) == 4


_ROUTING_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _routing_op_regular_cases(axes):
    # Each score x bias dtype pair is its own kernel instantiation: all nine run on
    # the DeepSeek-V3 config (256, 8 groups, 4, top-8) and the > 128-expert
    # single-group kernel (the <= 128 one runs in the backend-correctness test).
    # The other group/top-k values are runtime arguments of the grouped kernel:
    # fp32 (what SGLang passes) and bf16.
    tokens = axes[0]
    cases = []
    for num_experts, n_group, topk_group, topk in (
        (256, 8, 4, 8),
        (256, 1, 1, 1),
        (384, 1, 1, 1),
    ):
        for data_type, bias_type in product(_ROUTING_DTYPES, repeat=2):
            token = tokens[len(cases) % len(tokens)]
            cases.append(
                (token, num_experts, topk, n_group, topk_group, data_type, bias_type)
            )
    for topk_group, topk in product((1, 2, 4), (1, 2, 4, 8)):
        if (topk_group, topk) == (4, 8):
            continue
        for dtype in (torch.float32, torch.bfloat16):
            token = tokens[len(cases) % len(tokens)]
            cases.append((token, 256, topk, 8, topk_group, dtype, dtype))
    return cases


@parametrize_product(
    {
        "num_tokens": [1, 8, 16, 64],
        "num_experts": [256, 384],
        "topk": [1, 2, 4, 8],
        "n_group": [1, 2, 4, 8],
        "topk_group": [1, 2, 4, 8],
        "data_type": _ROUTING_DTYPES,
        "bias_type": _ROUTING_DTYPES,
    },
    regular=_routing_op_regular_cases,
)
def test_dsv3_fused_routing_op(
    num_tokens, num_experts, topk, n_group, topk_group, data_type, bias_type
):
    """
    Test fused_topk_deepseek kernel against reference implementation.

    Validates:
    1. Expert selection equivalence (allowing for ties)
    2. Value correctness within numerical precision tolerance
    """

    # Skip invalid configurations
    if topk_group * n_group < topk or topk_group > n_group:
        pytest.skip(
            "Invalid configuration: topk_group * n_group < topk or topk_group > n_group"
        )
    if n_group > 1:
        if (
            topk > 8
            or num_experts / n_group > 32
            or num_experts / n_group * topk_group > 128
        ):
            pytest.skip("Invalid configuration: exceeds kernel limits for n_group > 1")
    else:
        if num_experts > 384 or topk > 8:
            pytest.skip("Invalid configuration: exceeds kernel limits for n_group = 1")

    # Generate random inputs
    torch.manual_seed(42)
    scores = torch.randn(num_tokens, num_experts, device="cuda", dtype=data_type)
    bias = torch.randn(num_experts, device="cuda", dtype=bias_type)
    routed_scaling_factor = 1.0

    # Compute ground truth
    ground_truth = DSv3RoutingGroundTruth(
        scores.clone(),
        bias.clone(),
        n_group,
        topk_group,
        topk,
        routed_scaling_factor,
        data_type,
    )

    # Run kernel
    topk_values = torch.empty(num_tokens, topk, device="cuda", dtype=data_type)
    topk_indices = torch.zeros(num_tokens, topk, device="cuda", dtype=torch.int32)

    fused_topk_deepseek(
        scores,
        bias,
        n_group,
        topk_group,
        topk,
        routed_scaling_factor,
        topk_values,
        topk_indices,
        launch_with_pdl=True,
    )

    # Sort kernel outputs for stable comparison
    sorted_vals, sorted_idx = torch.sort(topk_values, dim=-1, descending=True)
    topk_indices = topk_indices.gather(1, sorted_idx)

    # Validate expert selection
    all_valid, tokens_with_different_experts = validate_expert_selection(
        ground_truth, topk_indices, sorted_vals
    )

    if not all_valid:
        pytest.fail("Expert selection mismatch not due to acceptable ties")

    # Validate values
    validate_values(ground_truth, sorted_vals, tokens_with_different_experts, data_type)


@pytest.mark.parametrize("num_experts", [256, 384])
@pytest.mark.parametrize("data_type", [torch.float32, torch.bfloat16])
def test_single_group_topk_ignores_stale_intermediate_slots(num_experts, data_type):
    """Single group with more than 128 experts: each expert warp writes `topk` of its 8 intermediate
    shared slots and warp 0 reduces all of them. The other slots must not come from whatever the
    previous kernel left in shared memory (TensorRT-LLM #9792).

    Stale content is not under the test's control (expert 0 and garbage ids were both observed
    before the fix); the token's true best score + bias is negative and never expert 0, so any
    stale slot that is read changes the answer."""
    num_tokens = 2048
    scores = torch.full(
        (num_tokens, num_experts), -10.0, device="cuda", dtype=data_type
    )
    best = torch.arange(num_tokens, device="cuda") % num_experts
    best = torch.where(
        best == 0, torch.full_like(best, 5), best
    )  # never expert 0, the stale id
    scores[torch.arange(num_tokens, device="cuda"), best] = 10.0
    bias = torch.full((num_experts,), -2.0, device="cuda", dtype=data_type)
    values = torch.empty(num_tokens, 1, device="cuda", dtype=data_type)
    indices = torch.zeros(num_tokens, 1, device="cuda", dtype=torch.int32)
    fused_topk_deepseek(
        scores, bias, 1, 1, 1, 1.0, values, indices, launch_with_pdl=False
    )
    torch.cuda.synchronize()

    assert torch.equal(indices[:, 0], best.to(torch.int32)), (
        f"{int((indices[:, 0] != best).sum())} of {num_tokens} tokens took a stale slot; "
        f"ids seen {sorted(set(indices[:, 0].tolist()))[:8]}"
    )
    # topk=1 normalises the weight to routed_scaling_factor regardless of the score
    assert torch.allclose(values.float(), torch.ones(num_tokens, 1, device="cuda"))


@parametrize_product(
    {
        "num_tokens": [1, 8, 64],
        "num_experts": [256],
        "topk": [1, 4, 8],
        "n_group": [1, 8],
        "topk_group": [1, 4],
        "data_type": [torch.bfloat16, torch.float16],
    },
    regular=_supported_replay_cases,
)
def test_routing_replay_out_extended(
    num_tokens, num_experts, topk, n_group, topk_group, data_type
):
    """
    Test that routing_replay_out records the same expert IDs as topk_indices.

    Extended parametrization covering larger token counts (8, 64).
    """
    if topk_group * n_group < topk or topk_group > n_group:
        pytest.skip("Invalid configuration")
    if n_group > 1:
        if (
            topk > 8
            or num_experts / n_group > 32
            or num_experts / n_group * topk_group > 128
        ):
            pytest.skip("Exceeds kernel limits for n_group > 1")
    else:
        if num_experts > 384 or topk > 8:
            pytest.skip("Exceeds kernel limits for n_group = 1")

    torch.manual_seed(42)
    device = "cuda"
    scores = torch.randn(num_tokens, num_experts, device=device, dtype=data_type)
    bias = torch.randn(num_experts, device=device, dtype=data_type)
    routed_scaling_factor = 1.0

    topk_values = torch.empty(num_tokens, topk, device=device, dtype=data_type)
    topk_indices = torch.zeros(num_tokens, topk, device=device, dtype=torch.int32)
    routing_replay_out = torch.full(
        (num_tokens, topk), -1, device=device, dtype=torch.int16
    )

    fused_topk_deepseek(
        scores,
        bias,
        n_group,
        topk_group,
        topk,
        routed_scaling_factor,
        topk_values,
        topk_indices,
        launch_with_pdl=True,
        routing_replay_out=routing_replay_out,
    )

    # routing_replay_out should contain the same expert IDs as topk_indices (per token)
    for t in range(num_tokens):
        replay_set = set(routing_replay_out[t].tolist())
        indices_set = set(topk_indices[t].tolist())
        assert replay_set == indices_set, (
            f"Token {t}: routing_replay_out experts {replay_set} "
            f"!= topk_indices experts {indices_set}"
        )

    # Verify None produces identical results (no side effects from replay)
    topk_values_no_replay = torch.empty(
        num_tokens, topk, device=device, dtype=data_type
    )
    topk_indices_no_replay = torch.zeros(
        num_tokens, topk, device=device, dtype=torch.int32
    )

    fused_topk_deepseek(
        scores,
        bias,
        n_group,
        topk_group,
        topk,
        routed_scaling_factor,
        topk_values_no_replay,
        topk_indices_no_replay,
        launch_with_pdl=True,
        routing_replay_out=None,
    )

    torch.testing.assert_close(topk_values, topk_values_no_replay)
    torch.testing.assert_close(topk_indices, topk_indices_no_replay)


@parametrize_product(
    {
        "num_tokens": [1, 7, 32],
        "num_experts": [256],
        "topk": [1, 4, 8],
        "n_group": [1, 8],
        "topk_group": [1, 4],
        "data_type": [torch.bfloat16, torch.float16],
    },
    regular=_supported_replay_cases,
)
def test_routing_replay_out(
    num_tokens, num_experts, topk, n_group, topk_group, data_type
):
    """
    Test that routing_replay_out records the same expert IDs as topk_indices.

    The routing replay feature writes selected expert IDs (int16) into an
    optional output tensor during the fused routing kernel. This test verifies
    that routing_replay_out matches topk_indices (as sets per token), and that
    passing None produces identical routing results (no side effects).
    """
    if topk_group * n_group < topk or topk_group > n_group:
        pytest.skip("Invalid configuration")
    if n_group > 1:
        if (
            topk > 8
            or num_experts / n_group > 32
            or num_experts / n_group * topk_group > 128
        ):
            pytest.skip("Exceeds kernel limits for n_group > 1")
    else:
        if num_experts > 384 or topk > 8:
            pytest.skip("Exceeds kernel limits for n_group = 1")

    torch.manual_seed(42)
    device = "cuda"
    scores = torch.randn(num_tokens, num_experts, device=device, dtype=data_type)
    bias = torch.randn(num_experts, device=device, dtype=data_type)
    routed_scaling_factor = 1.0

    topk_values = torch.empty(num_tokens, topk, device=device, dtype=data_type)
    topk_indices = torch.zeros(num_tokens, topk, device=device, dtype=torch.int32)
    routing_replay_out = torch.full(
        (num_tokens, topk), -1, device=device, dtype=torch.int16
    )

    fused_topk_deepseek(
        scores,
        bias,
        n_group,
        topk_group,
        topk,
        routed_scaling_factor,
        topk_values,
        topk_indices,
        launch_with_pdl=True,
        routing_replay_out=routing_replay_out,
    )

    # routing_replay_out should contain the same expert IDs as topk_indices (per token)
    for t in range(num_tokens):
        replay_set = set(routing_replay_out[t].tolist())
        indices_set = set(topk_indices[t].tolist())
        assert replay_set == indices_set, (
            f"Token {t}: routing_replay_out experts {replay_set} "
            f"!= topk_indices experts {indices_set}"
        )

    # Verify None produces identical results (no side effects from replay)
    topk_values_no_replay = torch.empty(
        num_tokens, topk, device=device, dtype=data_type
    )
    topk_indices_no_replay = torch.zeros(
        num_tokens, topk, device=device, dtype=torch.int32
    )

    fused_topk_deepseek(
        scores,
        bias,
        n_group,
        topk_group,
        topk,
        routed_scaling_factor,
        topk_values_no_replay,
        topk_indices_no_replay,
        launch_with_pdl=True,
        routing_replay_out=None,
    )

    torch.testing.assert_close(topk_values, topk_values_no_replay)
    torch.testing.assert_close(topk_indices, topk_indices_no_replay)


# ---------------------------------------------------------------------------
# backend="cake" vs backend="default" on correlated, tie-heavy and large-T inputs
# ---------------------------------------------------------------------------
#
# Both backends evaluate the same sigmoid, add the same bias and select groups
# and experts on identical FP32 values, so expert ids, their order and
# ``routing_replay_out`` must be identical.  Only the normalisation
# ``sigmoid * routed_scaling_factor / sum`` differs (FP32 reciprocal in the
# Cake kernels, FP64 division in the default kernel), so the weights are
# compared within one ulp of the output dtype (|dw| <= 1e-6 for float32).
# The e2e DeepSeek-V3 run that motivated this (sglang, TP4) found the existing
# cross-backend check clean only on i.i.d. normal rows at T <= 64; the profiles
# below add correlated ("real-logit-like") logits, coarse value grids with many
# exact ties, very negative logits where the +1e-20 term matters, and token
# counts up to 65536.


def _routing_inputs(profile, num_tokens, num_experts, score_dtype, bias_dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    if profile == "randn":
        scores = torch.randn(num_tokens, num_experts, device=dev, generator=gen)
        bias = torch.randn(num_experts, device=dev, generator=gen)
    elif profile == "reallike":
        # Token-correlated router logits: RMS-normalised hidden states times a gate
        # weight plus a per-expert popularity offset; fp32 correction bias of O(1).
        hidden_dim = 1024
        hidden = torch.randn(num_tokens, hidden_dim, device=dev, generator=gen)
        hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-6)
        gate = torch.randn(num_experts, hidden_dim, device=dev, generator=gen) * (
            1.7 / hidden_dim**0.5
        )
        offsets = torch.randn(num_experts, device=dev, generator=gen) * 0.5
        scores = hidden @ gate.t() + offsets
        bias = torch.randn(num_experts, device=dev, generator=gen) * 0.6 + 0.3
    elif profile == "tie":
        # Coarse value grids: many exactly equal sigmoid and biased scores.
        scores = (
            torch.randn(num_tokens, num_experts, device=dev, generator=gen) * 2
        ).round() * 0.5
        bias = (
            torch.randint(0, 5, (num_experts,), device=dev, generator=gen).float()
            * 0.25
        )
    elif profile == "extreme":
        # Every logit very negative: the selected sigmoid sum is ~1e-11..1e-15, so
        # the +1e-20 term is observable; some rows are exactly zero.
        scores = -25.0 - 10.0 * torch.rand(
            num_tokens, num_experts, device=dev, generator=gen
        )
        scores[: max(1, num_tokens // 8)] = -100.0
        bias = torch.randn(num_experts, device=dev, generator=gen) * 1e-3
    else:
        raise ValueError(profile)
    return scores.to(score_dtype).contiguous(), bias.to(bias_dtype).contiguous()


_ROUTING_CONFIGS = {
    (256, 8, 4, 8): "grouped-k8g4",
    (128, 4, 2, 4): "grouped-general",
    (96, 3, 2, 5): "grouped-odd",
    (128, 1, 1, 1): "single128",
    (256, 1, 1, 1): "single256",
    (384, 1, 1, 1): "single384",
}
_DTYPE_NAMES = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}
_ROUTING_DTYPE_PAIRS = [
    (torch.float32, torch.float32),
    (torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.float16, torch.float16),
    (torch.float16, torch.bfloat16),
    (torch.bfloat16, torch.float16),
    (torch.float32, torch.float16),
    (torch.float16, torch.float32),
]
_LARGE_T_DTYPE_PAIRS = [
    (torch.float32, torch.float32),
    (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float32),
]
_ROUTING_PROFILES = ["randn", "reallike", "tie", "extreme"]


def _cake_vs_default_regular_cases(axes):
    # Every (config, profile) at T=64 with the dtype pairs rotated (all nine run),
    # T=1 (the non-PDL launch) per config, and each config once at 4096 and 65536.
    configs, pairs, _, profiles = axes
    cases = [
        (config, pairs[i % len(pairs)], 64, profile)
        for i, (config, profile) in enumerate(product(configs, profiles))
    ]
    for i, config in enumerate(configs):
        cases.append((config, pairs[(i + 3) % len(pairs)], 1, profiles[i % 4]))
        large = _LARGE_T_DTYPE_PAIRS
        cases.append((config, large[i % 3], 65536, profiles[i % 4]))
        cases.append((config, large[(i + 1) % 3], 4096, profiles[(i + 2) % 4]))
    return cases


@parametrize_product(
    {
        "num_experts,n_group,topk_group,topk": list(_ROUTING_CONFIGS),
        "score_dtype,bias_dtype": _ROUTING_DTYPE_PAIRS,
        "num_tokens": [1, 64, 4096, 65536],
        "profile": _ROUTING_PROFILES,
    },
    regular=_cake_vs_default_regular_cases,
    ids=lambda case: "-".join(
        (
            _ROUTING_CONFIGS[case[0]],
            *(_DTYPE_NAMES[dtype] for dtype in case[1]),
            str(case[2]),
            case[3],
        )
    ),
)
def test_cake_backend_matches_default(
    num_experts, n_group, topk_group, topk, score_dtype, bias_dtype, num_tokens, profile
):
    """backend="cake" selects the same experts as backend="default"; weights within 1 ulp."""

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Cake fused routing requires SM100 or SM103")
    if num_tokens >= 4096 and (score_dtype, bias_dtype) not in (
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float32),
    ):
        pytest.skip("large-T rows cover one pair per score dtype")

    seed = (
        hash(
            (
                num_experts,
                n_group,
                topk,
                str(score_dtype),
                str(bias_dtype),
                num_tokens,
                profile,
            )
        )
        & 0x7FFFFFFF
    )
    scores, bias = _routing_inputs(
        profile, num_tokens, num_experts, score_dtype, bias_dtype, seed
    )
    routed_scaling_factor = 2.5 if topk > 1 else 1.0
    launch_with_pdl = num_tokens % 2 == 0
    replay_rows = num_tokens + (5 if num_tokens % 3 == 0 else 0)

    outputs = {}
    for backend in ("default", "cake"):
        values = torch.empty(num_tokens, topk, device="cuda", dtype=score_dtype)
        indices = torch.full((num_tokens, topk), -7, device="cuda", dtype=torch.int32)
        replay = torch.full((replay_rows, topk), -1, device="cuda", dtype=torch.int16)
        fused_topk_deepseek(
            scores,
            bias,
            n_group,
            topk_group,
            topk,
            routed_scaling_factor,
            values,
            indices,
            launch_with_pdl,
            replay,
            backend=backend,
        )
        torch.cuda.synchronize()
        outputs[backend] = (values, indices, replay)

    default_values, default_indices, default_replay = outputs["default"]
    cake_values, cake_indices, cake_replay = outputs["cake"]
    assert torch.equal(cake_indices, default_indices), (
        "expert ids (and their order) differ"
    )
    assert torch.equal(cake_replay, default_replay), "routing_replay_out differs"
    ulp_rtol = {torch.float32: 0.0, torch.float16: 2.0**-10, torch.bfloat16: 2.0**-7}[
        score_dtype
    ]
    default_f = default_values.float()
    cake_f = cake_values.float()
    delta = (cake_f - default_f).abs()
    bad = delta > 1e-6 + ulp_rtol * default_f.abs()
    if bool(bad.any()):
        rows = bad.any(dim=1).nonzero().flatten()[:4].tolist()
        detail = [(row, default_f[row].tolist(), cake_f[row].tolist()) for row in rows]
        raise AssertionError(
            f"{int(bad.sum())} of {bad.numel()} weights differ by more than one ulp "
            f"(max |dw| {float(delta.max()):.3e}); first rows {detail}"
        )


# Token counts across the multi-token CTA bands of the Cake backend on compute capability 10.7
# (one CTA routes 2..8 tokens above 848 tokens on the E=256 G=8 topk_group=4 topk=8 route: the
# shipped rule picks 2, 4 or 8, the per-band table may pick any rendered member);
# on other devices the same calls run the one-token kernel, so the test checks every device.
@pytest.mark.parametrize(
    "num_tokens", [848, 849, 1024, 1696, 1697, 3392, 3393, 4096, 4241]
)
@pytest.mark.parametrize("data_type", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias_type", [torch.float32, torch.bfloat16])
def test_dsv3_fused_routing_cake_many_tokens(num_tokens, data_type, bias_type):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Cake fused routing requires SM100, SM103 or SM107")

    num_experts, n_group, topk_group, topk = 256, 8, 4, 8
    torch.manual_seed(42 + num_tokens)
    scores = torch.randn(num_tokens, num_experts, device="cuda", dtype=data_type)
    bias = torch.randn(num_experts, device="cuda", dtype=bias_type)
    routed_scaling_factor = 2.5

    def run(backend):
        topk_values = torch.empty(num_tokens, topk, device="cuda", dtype=data_type)
        topk_indices = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int32)
        routing_replay_out = torch.empty(
            num_tokens, topk, device="cuda", dtype=torch.int16
        )
        fused_topk_deepseek(
            scores,
            bias,
            n_group,
            topk_group,
            topk,
            routed_scaling_factor,
            topk_values,
            topk_indices,
            routing_replay_out=routing_replay_out,
            backend=backend,
        )
        return topk_values, topk_indices, routing_replay_out

    cake_values, cake_indices, cake_replay = run("cake")
    assert torch.equal(cake_replay.to(torch.int32), cake_indices)
    # Every token selects eight distinct valid experts.
    sorted_indices, _ = torch.sort(cake_indices, dim=-1)
    assert bool((sorted_indices[:, 1:] > sorted_indices[:, :-1]).all())
    assert int(cake_indices.min()) >= 0 and int(cake_indices.max()) < num_experts

    default_values, _default_indices, _ = run("default")
    sorted_cake, _ = torch.sort(cake_values.float(), dim=-1, descending=True)
    sorted_default, _ = torch.sort(default_values.float(), dim=-1, descending=True)
    # Ties between candidate experts may be broken differently; the selected values must agree.
    torch.testing.assert_close(sorted_cake, sorted_default, atol=2e-3, rtol=2e-3)


# Every logit in (-25, -18]: the selected sigmoids are 1e-11 to 2e-8, so the weights are their
# ratios; a sigmoid that rounds to zero would make every weight zero. The bias alone orders the
# experts. The token counts cover the multi-token CTA bands on compute capability 10.7, each with
# a partial last window.
@pytest.mark.parametrize("num_tokens", [37, 849, 3393, 4241])
@pytest.mark.parametrize("data_type", [torch.float32, torch.bfloat16])
def test_dsv3_fused_routing_cake_many_tokens_negative_logits(num_tokens, data_type):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Cake fused routing requires SM100, SM103 or SM107")

    num_experts, n_group, topk_group, topk = 256, 8, 4, 8
    gen = torch.Generator(device="cuda").manual_seed(7928 + num_tokens)
    scores = (
        -18.0 - 7.0 * torch.rand(num_tokens, num_experts, device="cuda", generator=gen)
    ).to(data_type)
    bias = torch.randperm(num_experts, device="cuda", generator=gen).float() / 64
    routed_scaling_factor = 2.5

    def run(backend):
        topk_values = torch.empty(num_tokens, topk, device="cuda", dtype=data_type)
        topk_indices = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int32)
        fused_topk_deepseek(
            scores,
            bias,
            n_group,
            topk_group,
            topk,
            routed_scaling_factor,
            topk_values,
            topk_indices,
            backend=backend,
        )
        return topk_values, topk_indices

    cake_values, cake_indices = run("cake")
    default_values, default_indices = run("default")
    # Distinct biases: both backends select the same experts.
    torch.testing.assert_close(
        cake_indices.sort(dim=-1).values, default_indices.sort(dim=-1).values
    )
    torch.testing.assert_close(
        cake_values.float().sum(dim=-1),
        torch.full((num_tokens,), routed_scaling_factor, device="cuda"),
        atol=1e-2,
        rtol=1e-2,
    )
    selected = torch.gather(scores.float(), 1, cake_indices.long()).sigmoid().double()
    reference = selected / selected.sum(dim=-1, keepdim=True) * routed_scaling_factor
    torch.testing.assert_close(cake_values.double(), reference, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(default_values.double(), reference, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "num_experts,n_group,topk_group,topk",
    [(256, 8, 4, 8), (384, 1, 1, 1), (128, 1, 1, 1)],
)
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "routed_scaling_factor,negative_logits",
    [
        (2.5, False),
        (2.5000001192092896, False),
        (2.5, True),
    ],
)
def test_dsv3_fused_routing_fp32_weight_matches_fp64_exact(
    monkeypatch,
    num_experts,
    n_group,
    topk_group,
    topk,
    bias_dtype,
    routed_scaling_factor,
    negative_logits,
):
    """Float32 routing weights match the FP64 reference bit-for-bit across kill-switch states."""
    num_tokens = 257
    gen = torch.Generator(device="cuda").manual_seed(9001 + num_experts)
    if negative_logits:
        scores = -18.0 - 7.0 * torch.rand(
            num_tokens, num_experts, device="cuda", generator=gen, dtype=torch.float32
        )
    else:
        scores = torch.randn(
            num_tokens, num_experts, device="cuda", generator=gen, dtype=torch.float32
        )
    bias = (torch.randperm(num_experts, device="cuda", generator=gen).float() / 64).to(
        bias_dtype
    )

    def run(disable_fp32_weight: bool):
        monkeypatch.setenv(
            "FLASHINFER_DISABLE_NOAUX_TC_FP32_WEIGHT",
            "1" if disable_fp32_weight else "0",
        )
        vals = torch.empty(num_tokens, topk, device="cuda", dtype=torch.float32)
        idxs = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int32)
        replay = torch.empty(num_tokens, topk, device="cuda", dtype=torch.int16)
        fused_topk_deepseek(
            scores,
            bias,
            n_group,
            topk_group,
            topk,
            routed_scaling_factor,
            vals,
            idxs,
            routing_replay_out=replay,
            backend="default",
        )
        return vals, idxs, replay

    vals_fast, idxs_fast, replay_fast = run(False)
    vals_fp64, idxs_fp64, replay_fp64 = run(True)
    assert torch.equal(idxs_fast, idxs_fp64)
    assert torch.equal(vals_fast, vals_fp64)
    assert torch.equal(replay_fast, replay_fp64)
