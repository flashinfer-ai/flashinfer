"""Failure recovery before Blackwell variant kernel launches."""

from types import SimpleNamespace
from functools import partial
from unittest.mock import Mock

import pytest

from flashinfer.moe_ep import BootstrapConfig
from flashinfer.moe_ep.backends.mega.kernel import variant_selection as shared
from flashinfer.moe_ep.backends.mega.kernel.sm100 import variant_selection as selection
from flashinfer.moe_ep.core.tuning_state import AutoTuningState
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import knob_cache


@pytest.fixture
def protocol(monkeypatch):
    owner = SimpleNamespace(
        fleet=object(),
        tensors=SimpleNamespace(num_tokens=4),
        quantize_input=True,
        kernel=SimpleNamespace(destroy=Mock()),
        workspace=object(),
        _tuning_state=AutoTuningState(),
    )
    workspace = SimpleNamespace(config=object(), destroy=Mock())
    kernel = SimpleNamespace(
        _allocate_workspace=Mock(return_value=workspace),
        ep_prepare_fixed=Mock(),
        stage_inputs=Mock(),
    )
    backend = SimpleNamespace(
        _ep_bootstrap=BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False),
        _backend=Mock(return_value=kernel),
    )
    result = selection._VariantProtocol(backend, owner, (None, None), None)
    monkeypatch.setattr(knob_cache, "_decode", lambda *args: {})
    return result, kernel, workspace


@pytest.mark.parametrize("phase", ["install", "measure", "candidate"])
@pytest.mark.parametrize("agreed_failure", [False, True])
def test_workspace_cleanup_only_after_agreed_preparation_failure(
    protocol, phase, agreed_failure, monkeypatch
):
    selection_protocol, kernel, workspace = protocol
    previous = selection_protocol.owner.workspace
    if phase == "install":
        kernel.ep_prepare_fixed.side_effect = MemoryError("preparation")
        invoke = partial(
            selection_protocol._install, {"variant": "genphase"}, {"genphase": None}
        )
    else:
        execution = SimpleNamespace(
            prepare_trial_output=Mock(
                side_effect=MemoryError("preparation") if phase == "measure" else None
            ),
            output=None,
            make_trial=Mock(),
            contract=lambda: {},
        )
        monkeypatch.setattr(selection_protocol, "_execution", lambda _: execution)
        selection_protocol.backend._config = SimpleNamespace(
            enable_in_kernel_fc2_reduce=False
        )
        monkeypatch.setattr(selection, "_candidates", lambda *args, **kwargs: [{}])
        candidate_protocol = Mock()
        candidate_protocol.run.side_effect = selection.PreparationFailed("preparation")
        monkeypatch.setattr(
            selection, "BlackwellTuningProtocol", lambda *a, **kw: candidate_protocol
        )
        invoke = partial(
            selection_protocol._measure_variant,
            "genphase",
            SimpleNamespace(skipped=False),
            4,
            {},
        )
    if not agreed_failure:
        monkeypatch.setattr(
            selection,
            "_prepare_collectively",
            Mock(side_effect=RuntimeError("collective failed")),
        )
    with pytest.raises(RuntimeError, match="preparation|collective failed"):
        invoke()
    assert workspace.destroy.call_count == int(agreed_failure)
    assert selection_protocol.owner.workspace is previous
    selection_protocol.owner.kernel.destroy.assert_not_called()


@pytest.mark.parametrize("failure", ["publish", "compatibility"])
def test_installed_selection_survives_publication_failure(
    protocol, monkeypatch, failure
):
    selection_protocol, kernel, workspace = protocol
    backend, owner = selection_protocol.backend, selection_protocol.owner
    context = SimpleNamespace(
        force_tune=False,
        tuning_enabled=False,
        skipped=False,
        disk_cache_enabled=True,
        measurement_policy=None,
        cuda_graph_profile_replays=None,
        scope=object(),
        execution_generation=0,
    )
    context.tuner = SimpleNamespace(protocol_context=lambda *args, **kwargs: context)
    monkeypatch.setattr(selection, "validate_context", lambda _: None)
    monkeypatch.setattr(knob_cache, "_key", lambda _: {})
    backend._config = SimpleNamespace(enable_in_kernel_fc2_reduce=False)
    backend._eligible = lambda _: {"genphase": None}
    backend._cache_identity = lambda _: ("cache",)
    backend._identity = lambda _: ("tuned",)
    selection_protocol._execution = lambda _: SimpleNamespace(contract=lambda: {})
    record = {"variant": "genphase", "knob_record": {}}
    collective = selection_protocol.collective
    monkeypatch.setattr(collective, "agree", Mock())
    monkeypatch.setattr(collective, "lookup", Mock(return_value=record))
    monkeypatch.setattr(
        collective,
        "publish",
        Mock(
            side_effect=RuntimeError("cache write failed")
            if failure == "publish"
            else None
        ),
    )
    monkeypatch.setattr(
        knob_cache,
        "write_record",
        Mock(
            side_effect=RuntimeError("cache write failed")
            if failure == "compatibility"
            else None
        ),
    )
    monkeypatch.setattr(shared.torch.cuda, "is_current_stream_capturing", lambda: False)
    backend._context = lambda: context
    backend._gather = lambda value: [value]
    backend._pending = lambda state, _: state.winner is None
    backend._protocol = lambda *args: selection_protocol
    backend.variant_namespace = "test-variant"
    choose = Mock(side_effect=lambda _, protocol: protocol.run(context))
    monkeypatch.setattr(
        shared.AutoTuner, "get", lambda: SimpleNamespace(choose_with_protocol=choose)
    )
    kernel.compute = Mock(return_value="output")
    tensors = owner.tensors
    with pytest.raises(RuntimeError, match="cache write failed"):
        shared.VariantBackend.compute(backend, owner, (None, None), output=None)
    assert owner.workspace is workspace
    assert owner.kernel is kernel
    assert owner._tuning_state.winner["variant"] == "genphase"
    kernel.stage_inputs.assert_called_once_with(tensors, workspace, quantize_input=True)
    kernel.compute.assert_not_called()
    assert (
        shared.VariantBackend.compute(backend, owner, (None, None), output=None)
        == "output"
    )
    choose.assert_called_once()
    kernel.stage_inputs.assert_called_once()
    kernel.compute.assert_called_once()

    fallback = SimpleNamespace(kernel=object(), workspace=object())
    backend._allocate_workspace = Mock(return_value=fallback)
    kernel.destroy = Mock()
    context.skipped = True
    context.scope = object()
    selection_protocol.run(context)
    assert owner.kernel is fallback.kernel
    assert owner.workspace is fallback.workspace
    assert owner._tuning_state.winner is None
