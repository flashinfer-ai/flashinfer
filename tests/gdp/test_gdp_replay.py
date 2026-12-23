# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GDP replay with automatic and explicit backend selection."""

from importlib.metadata import version

import pytest
import torch

from flashinfer import chunk_gated_delta_product, plan_gdp_prefill
from tests.gdn.test_helpers.cudnn_linear_attention import (
    requires_cudnn_linear_attention,
)
from tests.gdp import test_cake_gdp_prefill_bw as bw


@requires_cudnn_linear_attention
@pytest.mark.parametrize("interval", [0, 192])
@pytest.mark.parametrize(
    "backend,length,heads", [("cudnn", 16384, 40), ("auto", 256, 4)]
)
def test_cudnn_replay(backend, length, heads, interval, monkeypatch):
    from flashinfer.cudnn import linear_attention as la

    execute = la._execute_la_graph
    count = 0

    def counted(*args):
        nonlocal count
        count += 1
        return execute(*args)

    monkeypatch.setattr(la, "_execute_la_graph", counted)
    inputs = bw._inputs([length], heads, [1])
    if backend == "auto":
        inputs["cu_seqlens_cpu"] = None
    plan = plan_gdp_prefill(
        **inputs, backend=backend, checkpoint_every_n_tokens=interval
    )
    for seed in (1, 2):
        data = bw._inputs([length], heads, [1], seed=seed)
        args = [
            data[key]
            for key in ("q", "k", "v", "g", "beta", "initial_state", "cu_seqlens")
        ]
        ref = chunk_gated_delta_product(
            **data,
            backend="cudnn",
            output_final_state=True,
            checkpoint_every_n_tokens=interval,
            checkpoint_after_block=bool(interval),
            checkpoint_dtype=torch.float32 if interval else None,
        )
        args.append(None if seed == 1 else torch.empty_like(ref[0]))
        if interval:
            args.append(torch.empty_like(ref[2]))
        before = count
        result = plan(*args)
        # The 1.34 FROST implementation exposes both launch variants.
        # Assert actual replay separately from numerical equivalence.
        if version("nvidia-cudnn-frontend") == "1.34.0":
            assert count - before == (1 if seed == 1 else 0)
        if interval:
            result += (args[-1],)
        for got, expected in zip(result, ref, strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

        if seed == 1:
            static = args
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = plan(*static)
        else:
            for dst, src in zip(static[:7], args[:7], strict=True):
                dst.copy_(src)
            graph.replay()
            actual = (*captured, static[-1]) if interval else captured
            for got, expected in zip(actual, ref, strict=True):
                torch.testing.assert_close(got, expected, rtol=0, atol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        plan(*args)
        out, last = plan(*args)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(out, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(last, ref[1], rtol=0, atol=0)


@requires_cudnn_linear_attention
def test_unrecordable_plan_keeps_graph_execution(monkeypatch):
    from flashinfer.cudnn import linear_attention as la

    monkeypatch.setattr(la, "_record_gdp_launch", lambda *args: None)
    data = bw._inputs([256], 4, [1])
    plan = plan_gdp_prefill(**data, backend="cudnn")
    for seed in (1, 2):
        data = bw._inputs([256], 4, [1], seed=seed)
        ref = chunk_gated_delta_product(
            **data, backend="cudnn", output_final_state=True
        )
        got = plan(
            data["q"],
            data["k"],
            data["v"],
            data["g"],
            data["beta"],
            data["initial_state"],
            data["cu_seqlens"],
            None,
        )
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
