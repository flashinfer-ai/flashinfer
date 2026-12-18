"""Option checks of the vendored MegaMoE kernels that need no GPU."""

from __future__ import annotations

import ast
import importlib.util
import types
from pathlib import Path

import pytest

pytest.importorskip("cutlass")


def _router(expert_count: int, world_size: int, **implementation):
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.api import (
        ImplDesc,
        ProblemDesc,
    )
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.communication.nvlink_domain.token_comm import (
        _MetadataPushRouter,
    )

    problem = ProblemDesc(
        dict(
            world_size=world_size,
            expert_count=expert_count,
            topk=1,
            max_tokens_per_rank=1,
            apply_topk_at_fc1=True,
        )
    )
    implementation = dict(
        token_padding_block=64, promised_launchable_sm_count=132, **implementation
    )
    return _MetadataPushRouter(problem, ImplDesc(implementation))


def test_default_interleave_applies_where_the_router_tables_fit():
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.communication.nvlink_domain.token_comm import (
        DEFAULT_POOL_SOURCE_INTERLEAVE,
    )

    assert _router(64, 4).pool_source_interleave == DEFAULT_POOL_SOURCE_INTERLEAVE
    assert (
        _router(64, 4, pool_source_interleave=None).pool_source_interleave
        == DEFAULT_POOL_SOURCE_INTERLEAVE
    )
    assert _router(64, 4, pool_source_interleave=0).pool_source_interleave == 0


def test_default_interleave_is_dropped_where_the_router_tables_do_not_fit():
    # The interleave keeps one count per rank and expert in the router's shared
    # memory. 32 ranks and 1,664 experts exceed its limit.
    assert _router(1664, 32).pool_source_interleave == 0
    assert _router(1664, 32, pool_source_interleave=None).pool_source_interleave == 0
    with pytest.raises(ValueError, match="SMEM plan needs"):
        _router(1664, 32, pool_source_interleave=128)


@pytest.mark.parametrize(
    "dispatch_warps, percent, expected",
    [(32, 1, 1), (32, 50, 16), (32, 100, 32), (3, 34, 2), (8, 99, 8)],
)
def test_gate_release_threshold_rounds_up(dispatch_warps, percent, expected):
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.communication.nvlink_domain.token_comm import (
        gate_release_threshold,
    )

    assert gate_release_threshold(dispatch_warps, percent) == expected


def test_gated_combine_warps_keep_one_warp_without_the_delay_with_a_ring_backed_fc2_output():
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.communication.nvlink_domain.token_comm import (
        check_gated_combine_warps,
    )

    check_gated_combine_warps(0, 4, True)
    check_gated_combine_warps(3, 4, True)
    check_gated_combine_warps(4, 4, False)
    with pytest.raises(ValueError, match="without the delay"):
        check_gated_combine_warps(4, 4, True)


def test_token_operand_width_refuses_a_column_stride():
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.helpers.expert_operands import (
        check_token_operand_width,
    )

    check_token_operand_width(types.SimpleNamespace(shape=(8, 64), stride=(64, 1)), 64)
    with pytest.raises(ValueError, match="column stride"):
        check_token_operand_width(
            types.SimpleNamespace(shape=(8, 64), stride=(64, 0)), 64
        )


def test_pre_unification_row_offsets_are_multiplied_in_64_bits():
    """A token row times the row's byte width must not be multiplied in Int32.

    A BF16 row of hidden 8192 takes 16,384 bytes, so the Int32 product is negative from row 131,072 and the
    address would be below the buffer.
    """
    spec = importlib.util.find_spec(
        "flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.comm.token_comm"
    )
    tree = ast.parse(Path(spec.origin).read_text())

    def is_int32_row_bytes(node):
        return (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "Int32"
            and [ast.unparse(argument) for argument in node.args]
            == ["self.hidden_bytes"]
        )

    narrow = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "Int64"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.BinOp)
        and isinstance(node.args[0].op, ast.Mult)
        and (
            is_int32_row_bytes(node.args[0].left)
            or is_int32_row_bytes(node.args[0].right)
        )
    ]
    assert narrow == []
