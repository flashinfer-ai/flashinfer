# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU compatibility contracts; GPU numerics live in the adjacent KDA suite."""

import contextlib
import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from flashinfer.cudnn import linear_attention


@pytest.fixture
def adapter(monkeypatch):
    if not linear_attention.CUDNN_AVAILABLE:
        pytest.skip("requires the cudnn-frontend python package")
    # A fresh module gives each compatibility scenario its own graph cache.
    name = "flashinfer.cudnn._test_linear_attention_contract"
    spec = importlib.util.spec_from_file_location(name, linear_attention.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_device_index", lambda device: 0)
    monkeypatch.setattr(module, "_get_cache_buf", lambda *args: torch.empty(0))
    monkeypatch.setattr(module, "_create_cudnn_handle", lambda stream: stream)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *args: SimpleNamespace(cuda_stream=101)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return module


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "ordered,decline",
    [
        (False, None),
        (True, None),
        (True, "NotImplementedError"),
        (True, "cudnnGraphNotSupportedError"),
    ],
)
@pytest.mark.parametrize("return_state", [False, True])
def test_kda_state_update_with_supported_or_declined_overwrite(
    monkeypatch, adapter, ordered, decline, return_state
):
    uid = adapter.UIDs
    rejected = []

    def create(family, q, k, v, g, beta, cu, out, **kwargs):
        overwrite = kwargs.get("overwrite_initial_state", False)
        if overwrite and decline is not None:
            rejected.append(True)
            error = (
                NotImplementedError
                if decline == "NotImplementedError"
                else adapter.cudnn.cudnnGraphNotSupportedError
            )
            raise error("the plan cannot overwrite its incoming state")

        def compute(pack):
            state = pack[uid.INITIAL_STATE_UID.value]
            final = pack[uid.FINAL_STATE_UID.value]
            if not overwrite:
                assert state.data_ptr() != final.data_ptr(), "fallback needs scratch"
            # A small CPU operation tests binding and copy-back, not KDA numerics.
            pack[uid.O_UID.value].copy_(pack[uid.Q_UID.value] + pack[uid.V_UID.value])
            final.copy_(state + 1)

        if ordered:

            def execute(buffers, workspace, handle, tensor_uids):
                compute(dict(zip(tensor_uids, buffers, strict=True)))
        else:

            def execute(pack, workspace, handle):
                compute(pack)

        return SimpleNamespace(
            execute=execute,
            get_workspace_size=lambda: 0,
            _fi_la_uids=tuple(
                value.value
                for value in (
                    uid.Q_UID,
                    uid.K_UID,
                    uid.V_UID,
                    uid.G_UID,
                    uid.BETA_UID,
                    uid.CU_SEQLENS_UID,
                    uid.O_UID,
                    uid.INITIAL_STATE_UID,
                    uid.FINAL_STATE_UID,
                )
            ),
        ), []

    monkeypatch.setattr(adapter, "_create_la_graph", create)
    retained = []
    for value in (0.25, -0.5):
        q = torch.full((7, 2, 8), value)
        k, v, g = q.clone(), q.clone(), q.clone()
        beta = torch.ones(7, 2)
        state = torch.full((1, 2, 8, 8), value)
        out = torch.empty_like(q)
        result, final = adapter.cudnn_recurrent_kda(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            output_final_state=return_state,
            output=out,
            cu_seqlens=torch.tensor([0, 7], dtype=torch.int32),
        )
        assert result.data_ptr() == out.data_ptr()
        assert (final is not None) == return_state
        if return_state:
            assert final.data_ptr() == state.data_ptr()
        torch.testing.assert_close(out, q + v)
        torch.testing.assert_close(state, torch.full_like(state, value + 1))
        retained.append((q, k, v, g, beta, state, out))
    if decline is not None:
        assert rejected, "the simulated unsupported overwrite path was not exercised"


@pytest.mark.cpu_only
@pytest.mark.parametrize("state", ["none", "fp32", "bf16", "fp32_pool"])
def test_kda_in_kernel_gate_requires_lower_bound(monkeypatch, adapter, state):
    def no_graph(*args, **kwargs):
        pytest.fail("an unbounded in-kernel gate reached the cuDNN graph")

    monkeypatch.setattr(adapter, "_create_la_graph", no_graph)
    q = torch.ones(7, 2, 8)
    kwargs = {}
    initial_state = None
    if state == "fp32_pool":
        initial_state = torch.full((3, 2, 8, 8), 0.5)
        kwargs["state_indices"] = torch.tensor([1], dtype=torch.int32)
    elif state != "none":
        dtype = torch.float32 if state == "fp32" else torch.bfloat16
        initial_state = torch.full((1, 2, 8, 8), 0.5, dtype=dtype)
    seed = None if initial_state is None else initial_state.clone()
    with pytest.raises(ValueError, match="lower_bound"):
        adapter.cudnn_recurrent_kda(
            q,
            q,
            q,
            q,
            torch.ones(7, 2),
            A_log=torch.zeros(2),
            dt_bias=torch.zeros(2, 8),
            initial_state=initial_state,
            use_gate_in_kernel=True,
            lower_bound=None,
            cu_seqlens=torch.tensor([0, 7], dtype=torch.int32),
            **kwargs,
        )
    if initial_state is not None:
        assert torch.equal(initial_state, seed)


@pytest.mark.cpu_only
def test_kda_does_not_hide_an_unexpected_graph_build_failure(monkeypatch, adapter):
    def invalid_graph(*args, **kwargs):
        raise ValueError("invalid graph descriptor")

    monkeypatch.setattr(adapter, "_create_la_graph", invalid_graph)
    q = torch.ones(7, 2, 8)
    with pytest.raises(ValueError, match="invalid graph descriptor"):
        adapter.cudnn_recurrent_kda(
            q,
            q,
            q,
            q,
            torch.ones(7, 2),
            initial_state=torch.zeros(1, 2, 8, 8),
            cu_seqlens=torch.tensor([0, 7], dtype=torch.int32),
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("inference_mode", [False, True])
def test_kda_preserves_inference_tensor_mutation_rules(
    monkeypatch, adapter, inference_mode
):
    def execute(*args, final_state, **kwargs):
        # Model a raw kernel write: it does not perform copy_'s caller-side
        # inference-mode check. The adapter must preserve that check itself.
        with torch.inference_mode():
            final_state.fill_(2)
        return final_state

    monkeypatch.setattr(adapter, "_run_la_graph", execute)
    q = torch.ones(7, 2, 8)
    with torch.inference_mode():
        state = torch.zeros(1, 2, 8, 8)
    kwargs = dict(
        initial_state=state,
        output_final_state=True,
        cu_seqlens=torch.tensor([0, 7], dtype=torch.int32),
    )
    with torch.inference_mode(inference_mode):
        if inference_mode:
            _, final = adapter.cudnn_recurrent_kda(
                q, q, q, q, torch.ones(7, 2), **kwargs
            )
            assert final.data_ptr() == state.data_ptr()
            torch.testing.assert_close(state, torch.full_like(state, 2))
        else:
            with pytest.raises(RuntimeError, match="[Ii]nference[Mm]ode"):
                adapter.cudnn_recurrent_kda(q, q, q, q, torch.ones(7, 2), **kwargs)


def _pool_inputs():
    q = torch.ones(1, 8, 2, 64, dtype=torch.bfloat16)
    return dict(
        q=q,
        k=q.clone(),
        v=q.clone(),
        g=q.clone(),
        beta=torch.ones(1, 8, 2, dtype=torch.bfloat16),
        initial_state=torch.zeros(6, 2, 64, 64),
        state_indices=torch.tensor([4, 1], dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 3, 8], dtype=torch.int32),
        use_qk_l2norm_in_kernel=False,
    )


@pytest.mark.cpu_only
def test_kda_pool_declining_plan_does_not_retry_with_compact_scratch(
    monkeypatch, adapter
):
    calls = []

    def decline(*args, **kwargs):
        calls.append(kwargs)
        raise NotImplementedError("pool plan is unavailable")

    monkeypatch.setattr(adapter, "_create_la_graph", decline)
    inputs = _pool_inputs()
    before = inputs["initial_state"].clone()
    with pytest.raises(NotImplementedError, match="pool plan is unavailable"):
        adapter.cudnn_recurrent_kda(**inputs)
    assert len(calls) == 1
    assert calls[0]["state_indices"] is inputs["state_indices"]
    assert calls[0]["overwrite_initial_state"]
    torch.testing.assert_close(inputs["initial_state"], before)


@pytest.mark.cpu_only
@pytest.mark.parametrize("family", ["gdn", "gdn2", "gdp", "kda"])
@pytest.mark.parametrize("num_outputs", [3, 4])
def test_graph_builder_accepts_appended_frontend_outputs(
    monkeypatch, adapter, family, num_outputs
):
    # FE 1.33 appends composed_initial_state (None unless requested) to the
    # three outputs of 1.32; the builder must bind O and final_state either way.
    class FakeTensor:
        def __init__(self, name):
            self.name, self.uid = name, None

        def set_uid(self, uid):
            self.uid = uid
            return self

        def get_uid(self):
            return self.uid

        def __getattr__(self, attr):
            if attr.startswith("set_"):
                return lambda *args: self
            raise AttributeError(attr)

    class FakeGraph:
        def tensor(self, name, **kwargs):
            return FakeTensor(name)

    def build(**kwargs):
        out = FakeTensor("O")
        final = FakeTensor("final_state") if kwargs["output_final_state"] else None
        return [out, final, None, None][:num_outputs]

    graph = FakeGraph()
    setattr(graph, family, build)

    @contextlib.contextmanager
    def fake_graph(handle):
        yield graph, []

    monkeypatch.setattr(adapter.cudnn, "graph", fake_graph)
    q = torch.ones(7, 2, 8)
    state = torch.zeros(1, 2, 8, 8)
    built, tensors = adapter._create_la_graph.__wrapped__(
        family,
        q,
        q,
        q,
        q,
        torch.ones(7, 2),
        torch.tensor([0, 7], dtype=torch.int32),
        torch.empty_like(q),
        w=q if family == "gdn2" else None,
        initial_state=state,
        final_state=state,
        num_householder=1 if family == "gdp" else None,
        scale=1.0,
        use_qk_l2norm=False,
        use_beta_sigmoid=False,
        safe_gate=False,
        gate_lower_bound=None,
        batch_invariant=False,
    )
    assert built is graph
    assert [t.name for t in tensors] == ["q", "k", "v", "O", "final_state"]
    assert tensors[-1].uid == adapter.UIDs.FINAL_STATE_UID.value
