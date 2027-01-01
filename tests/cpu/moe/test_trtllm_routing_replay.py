# SPDX-License-Identifier: Apache-2.0
"""Check replay ownership in the TRT-LLM wrappers without building the CUDA module."""

import ast
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def wrappers():
    path = Path(__file__).resolve().parents[3] / "flashinfer/fused_moe/core.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    return {
        node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "operation",
    [
        "bf16",
        "fp8_per_tensor_scale",
        "fp8_per_tensor_scale_routed",
        "fp8_block_scale",
        "fp4_block_scale",
        "mxint4_block_scale",
    ],
)
def test_only_live_launch_receives_replay_buffer(wrappers, operation):
    wrapper = wrappers[f"trtllm_{operation}_moe_op"]
    # Both the ordinary tuner and DA profiling consume runner_kwargs.
    assignments = {
        stmt.targets[0].id: stmt.value
        for stmt in wrapper.body
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
    }
    assert "routing_replay_out" not in {
        key.value
        for key in assignments["runner_kwargs"].keys
        if isinstance(key, ast.Constant)
    }
    assert any(
        ast.unparse(term) == "routing_replay_out is None"
        for term in assignments["da_eligible"].values
    )
    launch = next(
        node
        for node in wrapper.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_selected_tactic"
    )
    assert any(
        isinstance(arg, ast.Name) and arg.id == "routing_replay_out"
        for call in ast.walk(launch)
        if isinstance(call, ast.Call)
        for arg in call.args
    )
