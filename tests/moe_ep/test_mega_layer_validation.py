"""MoEEpMegaLayer validation error paths (no deep_gemm kernel launch)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest

_KERNEL_READY = ((None, None), (None, None))


def _fake_deep_gemm_transformed(
    *,
    num_experts: int = 1,
    intermediate: int = 128,
    hidden: int = 128,
):
    import torch

    fc1_out = 2 * intermediate
    w1 = torch.zeros(num_experts, fc1_out, hidden // 2, dtype=torch.int8)
    sf1 = torch.zeros(num_experts, fc1_out, hidden // 32)
    w2 = torch.zeros(num_experts, hidden, intermediate // 2, dtype=torch.int8)
    sf2 = torch.zeros(num_experts, hidden, intermediate // 32)
    return ((w1, sf1), (w2, sf2))


def _mega_layer(
    *,
    quantize_input: bool = True,
    preprocess_weights: bool = False,
    transformed_weights=None,
):
    import torch

    from flashinfer.moe_ep import (
        BootstrapConfig,
        Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
        FleetParams,
        MegaConfig,
        MoEEpMegaLayer,
        MoEWeightPack,
    )

    with mock.patch(
        "flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.backend.validate_mega_arch"
    ):
        if transformed_weights is None:
            transformed_weights = _fake_deep_gemm_transformed()
        return MoEEpMegaLayer(
            bootstrap=BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False),
            fleet_params=FleetParams(
                num_experts=1,
                max_tokens_per_rank=64,
                token_hidden_size=128,
            ),
            weights=MoEWeightPack(
                w13=torch.zeros(1, 256, 128),
                w2=torch.zeros(1, 128, 128),
            ),
            backend=MegaConfig(
                megakernel=Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig(
                    intermediate_size=128, top_k=2
                ),
                quantize_input=quantize_input,
                preprocess_weights=preprocess_weights,
                transformed_weights=transformed_weights,
            ),
        )


def _fake_symm_buffer(*, max_tokens: int = 64, hidden: int = 128, top_k: int = 2):
    import torch

    return SimpleNamespace(
        x=torch.zeros(max_tokens, hidden),
        x_sf=torch.zeros(max_tokens, hidden // 32),
        topk_idx=torch.zeros(max_tokens, top_k, dtype=torch.int64),
        topk_weights=torch.zeros(max_tokens, top_k),
    )


def test_mega_layer_requires_weights():
    from flashinfer.moe_ep import (
        BootstrapConfig,
        Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
        FleetParams,
        MegaConfig,
        MoEEpMegaLayer,
    )

    with pytest.raises(TypeError):
        MoEEpMegaLayer(
            bootstrap=BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False),
            fleet_params=FleetParams(
                num_experts=8,
                max_tokens_per_rank=64,
                token_hidden_size=128,
            ),
            backend=MegaConfig(
                megakernel=Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig(
                    intermediate_size=128, top_k=2
                ),
                transformed_weights=_fake_deep_gemm_transformed(),
            ),
        )


def test_mega_layer_forward_rejects_token_overflow():
    import torch

    from flashinfer.moe_ep import MoEEpConfigError, MoEEpTensors

    layer = _mega_layer()
    t = MoEEpTensors(
        hidden_states=torch.zeros(65, 128, dtype=torch.bfloat16),
        topk_ids=torch.zeros(65, 2, dtype=torch.int64),
        topk_weights=torch.zeros(65, 2),
    )
    with (
        mock.patch.object(layer, "_ensure_workspace") as ensure_workspace,
        mock.patch.object(layer._kernel, "stage_inputs") as stage_inputs,
        mock.patch.object(layer._kernel, "compute") as compute,
        pytest.raises(MoEEpConfigError, match="max_tokens_per_rank"),
    ):
        layer.forward(t)

    ensure_workspace.assert_not_called()
    stage_inputs.assert_not_called()
    compute.assert_not_called()
    assert layer._workspace is None  # type: ignore[attr-defined]


def test_mega_layer_forward_accepts_partial_batch():
    import torch

    from flashinfer.moe_ep import MoEEpTensors

    layer = _mega_layer()
    layer._workspace = _fake_symm_buffer(max_tokens=64)  # type: ignore[attr-defined]

    t = MoEEpTensors(
        hidden_states=torch.zeros(16, 128, dtype=torch.bfloat16),
        topk_ids=torch.zeros(16, 2, dtype=torch.int64),
        topk_weights=torch.zeros(16, 2),
    )
    with (
        mock.patch.object(layer._kernel, "compute", return_value=t.hidden_states),
        mock.patch.object(layer._kernel, "stage_inputs"),
    ):
        out = layer.forward(t)
    assert out.shape == (16, 128)


def test_mega_layer_allocates_output_before_staging_round():
    import torch

    from flashinfer.moe_ep import MoEEpTensors

    layer = _mega_layer()
    layer._workspace = _fake_symm_buffer(max_tokens=64)  # type: ignore[attr-defined]
    t = MoEEpTensors(
        hidden_states=torch.zeros(8, 128, dtype=torch.bfloat16),
        topk_ids=torch.zeros(8, 2, dtype=torch.int64),
        topk_weights=torch.zeros(8, 2),
    )
    events: list[str] = []
    real_empty = torch.empty

    def allocate_output(*args, **kwargs):
        events.append("allocate")
        return real_empty(*args, **kwargs)

    def stage_inputs(*args, **kwargs):
        events.append("stage")

    def compute(*args, output, **kwargs):
        events.append("compute")
        return output

    with (
        mock.patch(
            "flashinfer.moe_ep.modes.mega_layer.torch.empty",
            side_effect=allocate_output,
        ),
        mock.patch.object(layer._kernel, "stage_inputs", side_effect=stage_inputs),
        mock.patch.object(layer._kernel, "compute", side_effect=compute),
    ):
        out = layer.forward(t)

    assert events == ["allocate", "stage", "compute"]
    assert out.shape == (8, 128)


def test_mega_layer_forward_rejects_topk_mismatch():
    import torch

    from flashinfer.moe_ep import MoEEpConfigError, MoEEpTensors

    layer = _mega_layer()
    t = MoEEpTensors(
        hidden_states=torch.zeros(4, 128, dtype=torch.bfloat16),
        topk_ids=torch.zeros(4, 3, dtype=torch.int64),
        topk_weights=torch.zeros(4, 3),
    )
    with pytest.raises(MoEEpConfigError, match="topk_ids.shape"):
        layer.forward(t)


def test_mega_layer_forward_rejects_topk_weights_shape_mismatch():
    import torch

    from flashinfer.moe_ep import MoEEpConfigError, MoEEpTensors

    layer = _mega_layer()
    t = MoEEpTensors(
        hidden_states=torch.zeros(4, 128, dtype=torch.bfloat16),
        topk_ids=torch.zeros(4, 2, dtype=torch.int64),
        topk_weights=torch.zeros(4, 3),
    )
    with pytest.raises(MoEEpConfigError, match="same shape"):
        layer.forward(t)


@pytest.mark.parametrize(
    "id_rows, weight_rows, match",
    [(1, 1, "topk_ids"), (1, 4, "topk_ids"), (4, 1, "topk_weights")],
)
def test_mega_layer_rechecks_routing_rows_after_warmup(id_rows, weight_rows, match):
    import dataclasses
    import torch

    from flashinfer.moe_ep import MoEEpConfigError, MoEEpTensors

    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("needs torch.float8_e4m3fn")
    layer = _mega_layer(quantize_input=False)
    layer._workspace = _fake_symm_buffer()
    t = MoEEpTensors(
        hidden_states=torch.zeros(4, 128, dtype=torch.float8_e4m3fn),
        topk_ids=torch.zeros(4, 2, dtype=torch.int64),
        topk_weights=torch.zeros(4, 2),
        scales=torch.zeros(4, 4),
    )
    # One row is valid for a one-token step, but would broadcast on a later copy.
    one = dataclasses.replace(
        t,
        hidden_states=t.hidden_states[:1],
        topk_ids=t.topk_ids[:1],
        topk_weights=t.topk_weights[:1],
        scales=t.scales[:1],
    )
    layer.stage_inputs(one)
    layer.stage_inputs(t)
    mismatched = dataclasses.replace(
        t, topk_ids=t.topk_ids[:id_rows], topk_weights=t.topk_weights[:weight_rows]
    )
    with pytest.raises(MoEEpConfigError, match=match):
        layer.stage_inputs(mismatched)


def test_mega_layer_forward_requires_scales_when_copy_mode():
    import torch

    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("needs torch.float8_e4m3fn")

    from flashinfer.moe_ep import MoEEpConfigError, MoEEpTensors

    layer = _mega_layer(quantize_input=False)
    layer._workspace = _fake_symm_buffer()  # type: ignore[attr-defined]

    t = MoEEpTensors(
        hidden_states=torch.zeros(4, 128, dtype=torch.float8_e4m3fn),
        topk_ids=torch.zeros(4, 2, dtype=torch.int64),
        topk_weights=torch.zeros(4, 2),
        scales=None,
    )
    with pytest.raises(MoEEpConfigError, match="scales is required"):
        layer.forward(t)


def test_mega_layer_forward_rejects_hidden_mismatch():
    import torch

    from flashinfer.moe_ep import MoEEpConfigError, MoEEpTensors

    layer = _mega_layer()
    t = MoEEpTensors(
        hidden_states=torch.zeros(4, 64, dtype=torch.bfloat16),
        topk_ids=torch.zeros(4, 2, dtype=torch.int64),
        topk_weights=torch.zeros(4, 2),
    )
    with pytest.raises(MoEEpConfigError, match="token_hidden_size"):
        layer.forward(t)


@mock.patch("torch.distributed.is_initialized", return_value=False)
def test_mega_layer_prepare_workspace_requires_dist(mock_dist_init):
    import sys

    layer = _mega_layer()
    with (
        mock.patch.dict(sys.modules, {"deep_gemm": mock.MagicMock()}),
        mock.patch("torch.cuda.current_device", return_value=0),
        pytest.raises(RuntimeError, match="torch.distributed"),
    ):
        layer._ensure_workspace()


def test_mega_layer_init_rejects_bootstrap_world_size_mismatch():
    from flashinfer.moe_ep import MoEEpConfigError

    mock_pg = mock.MagicMock()
    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch(
            "flashinfer.moe_ep.core.bootstrap_utils.bootstrap_comm_group",
            return_value=mock_pg,
        ),
        mock.patch("torch.distributed.get_world_size", return_value=8),
        mock.patch("torch.distributed.get_rank", return_value=0),
        mock.patch(
            "flashinfer.moe_ep.core.bootstrap_utils.bootstrap_ep_rank_world",
            return_value=(0, 8),
        ),
        pytest.raises(MoEEpConfigError, match="BootstrapConfig.world_size"),
    ):
        _mega_layer()


def test_mega_layer_forward_passes_staging_context_to_kernel():
    import torch

    from flashinfer.moe_ep import MoEEpTensors

    layer = _mega_layer(quantize_input=True)
    layer._workspace = _fake_symm_buffer(max_tokens=64)  # type: ignore[attr-defined]

    t = MoEEpTensors(
        hidden_states=torch.zeros(8, 128, dtype=torch.bfloat16),
        topk_ids=torch.zeros(8, 2, dtype=torch.int64),
        topk_weights=torch.zeros(8, 2),
    )

    def compute(*args, output, **kwargs):
        return output

    with (
        mock.patch.object(layer._kernel, "compute", side_effect=compute),
        mock.patch.object(layer._kernel, "stage_inputs") as stage_mock,
    ):
        out = layer.forward(t)
        stage_mock.assert_called_once()
        assert stage_mock.call_args.kwargs["quantize_input"] is True
        assert "transformed_weights" not in stage_mock.call_args.kwargs
        assert "output" not in stage_mock.call_args.kwargs
        assert out.shape == (8, 128)


def test_mega_layer_forward_skips_quantize_when_config_disabled():
    import torch

    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("needs torch.float8_e4m3fn")

    from flashinfer.moe_ep import MoEEpTensors

    layer = _mega_layer(quantize_input=False)
    layer._workspace = _fake_symm_buffer(max_tokens=64)  # type: ignore[attr-defined]

    t = MoEEpTensors(
        hidden_states=torch.zeros(8, 128, dtype=torch.float8_e4m3fn),
        topk_ids=torch.zeros(8, 2, dtype=torch.int64),
        topk_weights=torch.zeros(8, 2),
        scales=torch.zeros(8, 4),
    )
    with (
        mock.patch.object(layer._kernel, "compute", return_value=t.hidden_states),
        mock.patch.object(layer._kernel, "stage_inputs") as stage_mock,
    ):
        layer.forward(t)
        stage_mock.assert_called_once()
        assert stage_mock.call_args.kwargs["quantize_input"] is False


def test_mega_layer_forward_rejects_non_bf16_with_quantize_input():
    import torch

    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("needs torch.float8_e4m3fn")

    from flashinfer.moe_ep import MoEEpConfigError, MoEEpTensors

    layer = _mega_layer(quantize_input=True)
    t = MoEEpTensors(
        hidden_states=torch.zeros(8, 128, dtype=torch.float8_e4m3fn),
        topk_ids=torch.zeros(8, 2, dtype=torch.int64),
        topk_weights=torch.zeros(8, 2),
        scales=torch.zeros(8, 4),
    )
    with pytest.raises(MoEEpConfigError, match="quantize_input=True expects bf16"):
        layer.forward(t)


def test_mega_layer_init_rejects_bad_fleet_weights(dist_not_initialized):
    import torch

    from flashinfer.moe_ep import (
        BootstrapConfig,
        Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
        FleetParams,
        MegaConfig,
        MoEEpConfigError,
        MoEEpMegaLayer,
        MoEWeightPack,
    )

    with (
        mock.patch(
            "flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.backend.validate_mega_arch"
        ),
        pytest.raises(MoEEpConfigError, match="num_experts // world_size"),
    ):
        MoEEpMegaLayer(
            bootstrap=BootstrapConfig(world_size=4, rank=0, auto_bootstrap=False),
            fleet_params=FleetParams(
                num_experts=8,
                max_tokens_per_rank=64,
                token_hidden_size=128,
            ),
            weights=MoEWeightPack(
                w13=torch.zeros(4, 256, 128),
                w2=torch.zeros(4, 128, 128),
            ),
            backend=MegaConfig(
                megakernel=Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig(
                    intermediate_size=128, top_k=2
                ),
                preprocess_weights=True,
            ),
        )


def test_mega_layer_init_skips_fleet_weights_when_transformed_supplied(
    dist_not_initialized,
):
    import torch

    from flashinfer.moe_ep import (
        BootstrapConfig,
        Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
        FleetParams,
        MegaConfig,
        MoEEpMegaLayer,
        MoEWeightPack,
    )

    with mock.patch(
        "flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.backend.validate_mega_arch"
    ):
        layer = MoEEpMegaLayer(
            bootstrap=BootstrapConfig(world_size=4, rank=0, auto_bootstrap=False),
            fleet_params=FleetParams(
                num_experts=8,
                max_tokens_per_rank=64,
                token_hidden_size=128,
            ),
            weights=MoEWeightPack(
                w13=torch.zeros(4, 256, 128),
                w2=torch.zeros(4, 128, 128),
            ),
            backend=MegaConfig(
                megakernel=Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig(
                    intermediate_size=128, top_k=2
                ),
                preprocess_weights=False,
                transformed_weights=_fake_deep_gemm_transformed(num_experts=2),
            ),
        )
    assert layer._transformed is not None


def test_mega_layer_init_requires_weights_it_can_use(dist_not_initialized):
    """preprocess_weights=False without transformed_weights leaves the layer no
    weights to run: refused at construction, where the ranks agree on their
    weights, not at the first forward."""
    import torch

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpConfigError,
        MoEEpMegaLayer,
        MoEWeightPack,
        Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
    )

    with (
        mock.patch(
            "flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.backend.validate_mega_arch"
        ),
        pytest.raises(
            MoEEpConfigError, match="requires MegaConfig.transformed_weights"
        ),
    ):
        MoEEpMegaLayer(
            bootstrap=BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False),
            fleet_params=FleetParams(
                num_experts=1, max_tokens_per_rank=64, token_hidden_size=128
            ),
            weights=MoEWeightPack(
                w13=torch.zeros(1, 256, 128), w2=torch.zeros(1, 128, 128)
            ),
            backend=MegaConfig(
                megakernel=Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig(
                    intermediate_size=128, top_k=2
                ),
                preprocess_weights=False,
            ),
        )


def test_mega_layer_forward_deferred_bootstrap_validation():
    import torch

    from flashinfer.moe_ep import MoEEpConfigError, MoEEpTensors

    layer = _mega_layer()
    layer._workspace = _fake_symm_buffer(max_tokens=64)  # type: ignore[attr-defined]

    t = MoEEpTensors(
        hidden_states=torch.zeros(4, 128, dtype=torch.bfloat16),
        topk_ids=torch.zeros(4, 2, dtype=torch.int64),
        topk_weights=torch.zeros(4, 2),
    )
    mock_pg = mock.MagicMock()
    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch(
            "flashinfer.moe_ep.core.bootstrap_utils.bootstrap_comm_group",
            return_value=mock_pg,
        ),
        mock.patch("torch.distributed.get_world_size", return_value=8),
        mock.patch("torch.distributed.get_rank", return_value=0),
        mock.patch(
            "flashinfer.moe_ep.core.bootstrap_utils.bootstrap_ep_rank_world",
            return_value=(0, 8),
        ),
        pytest.raises(MoEEpConfigError, match="BootstrapConfig.world_size"),
    ):
        layer.forward(t)


def test_deep_gemm_stage_inputs_copy_path_stages_prequantized():
    import torch

    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("needs torch.float8_e4m3fn")

    from flashinfer.moe_ep import MoEEpTensors
    from flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.backend import (
        DeepGemmMegaKernelBackend,
    )
    from flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.config import (
        Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
    )

    backend = DeepGemmMegaKernelBackend(
        Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig(intermediate_size=128, top_k=2)
    )
    num_tokens = 4
    hidden = 128
    top_k = 2
    workspace = _fake_symm_buffer(max_tokens=64, hidden=hidden, top_k=top_k)

    hidden_fp8 = torch.randn(num_tokens, hidden).to(torch.float8_e4m3fn)
    scales = torch.randn(num_tokens, hidden // 32)
    topk_ids = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=torch.int64)
    topk_weights = torch.randn(num_tokens, top_k)

    t = MoEEpTensors(
        hidden_states=hidden_fp8,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        scales=scales,
    )
    backend.stage_inputs(t, workspace, quantize_input=False)

    assert torch.equal(workspace.x[:num_tokens], hidden_fp8.to(torch.float32))
    assert torch.equal(workspace.x_sf[:num_tokens], scales)
    assert torch.equal(workspace.topk_idx[:num_tokens], topk_ids)
    assert torch.equal(workspace.topk_weights[:num_tokens], topk_weights)


def test_mega_layer_init_accepts_valid_transformed_weights():
    layer = _mega_layer()
    assert layer._transformed is not None


def test_mega_layer_transformed_weight_aliases_include_scales():
    transformed = _fake_deep_gemm_transformed()
    layer = _mega_layer(transformed_weights=transformed)
    try:
        prepared = layer.get_transformed_weights()
        assert prepared is transformed
        for stage in prepared:
            for tensor in stage:
                tensor.fill_(3)
        for stage in transformed:
            for tensor in stage:
                assert (tensor == 3).all()
    finally:
        layer.destroy()


def test_mega_layer_transformed_weights_reject_destroyed_layer():
    from flashinfer.moe_ep import MoEEpConfigError

    layer = _mega_layer()
    layer.destroy()
    with pytest.raises(MoEEpConfigError, match="destroyed"):
        layer.get_transformed_weights()


def test_mega_layer_init_rejects_invalid_transformed_weight_dtype():
    import torch

    from flashinfer.moe_ep import MoEEpConfigError

    bad = _fake_deep_gemm_transformed()
    bad = ((bad[0][0].to(torch.float32), bad[0][1]), bad[1])
    with pytest.raises(MoEEpConfigError, match="torch.int8"):
        _mega_layer(transformed_weights=bad)


def test_mega_layer_init_rejects_invalid_transformed_structure():
    from flashinfer.moe_ep import MoEEpConfigError

    with pytest.raises(MoEEpConfigError, match="2-tuple"):
        _mega_layer(
            transformed_weights=(_fake_deep_gemm_transformed()[0],),
        )


def test_deep_gemm_validate_transformed_weights_accepts_preprocess_output():
    pytest.importorskip("deep_gemm")
    import torch

    cap = torch.cuda.get_device_capability()
    if cap[0] != 10:
        pytest.skip(
            f"deep_gemm transform requires sm_100a or sm_103a; got sm_{cap[0]}{cap[1]}"
        )

    from flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.weights import (
        preprocess_mega_weights,
        validate_transformed_mega_weights,
    )
    from flashinfer.moe_ep.weights import MoEWeightPack

    num_experts = 1
    intermediate = 128
    hidden = 128
    weights = MoEWeightPack(
        w13=torch.randn(num_experts, 2 * intermediate, hidden),
        w2=torch.randn(num_experts, hidden, intermediate),
    )
    transformed = preprocess_mega_weights(
        weights,
        intermediate_size=intermediate,
        hidden_size=hidden,
    )
    validate_transformed_mega_weights(
        transformed,
        intermediate_size=intermediate,
        hidden_size=hidden,
        world_size=1,
        num_experts=num_experts,
    )


def test_mega_layer_does_not_retain_pack_when_transformed_supplied():
    """Source pack must not be stored when transformed weights are provided."""
    import gc
    import weakref

    import torch

    from flashinfer.moe_ep import (
        BootstrapConfig,
        Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
        FleetParams,
        MegaConfig,
        MoEEpMegaLayer,
        MoEWeightPack,
    )

    pack = MoEWeightPack(
        w13=torch.zeros(1, 256, 128),
        w2=torch.zeros(1, 128, 128),
    )
    ref = weakref.ref(pack)
    with mock.patch(
        "flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.backend.validate_mega_arch"
    ):
        layer = MoEEpMegaLayer(
            bootstrap=BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False),
            fleet_params=FleetParams(
                num_experts=1,
                max_tokens_per_rank=64,
                token_hidden_size=128,
            ),
            weights=pack,
            backend=MegaConfig(
                megakernel=Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig(
                    intermediate_size=128, top_k=2
                ),
                preprocess_weights=False,
                transformed_weights=_fake_deep_gemm_transformed(),
            ),
        )
    assert layer._weights is None
    del pack
    gc.collect()
    assert ref() is None, "layer retained the source weight pack"
    assert layer._transformed is not None


def test_mega_layer_releases_pack_after_preprocess(dist_not_initialized):
    """Source pack must be released once preprocess_weights() has run."""
    import gc
    import weakref

    import torch

    from flashinfer.moe_ep import (
        BootstrapConfig,
        Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
        FleetParams,
        MegaConfig,
        MoEEpMegaLayer,
        MoEWeightPack,
    )

    pack = MoEWeightPack(
        w13=torch.zeros(1, 256, 128),
        w2=torch.zeros(1, 128, 128),
    )
    ref = weakref.ref(pack)
    sentinel = _fake_deep_gemm_transformed()
    with (
        mock.patch(
            "flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.backend.validate_mega_arch"
        ),
        mock.patch(
            "flashinfer.moe_ep.backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm.backend."
            "DeepGemmMegaKernelBackend.preprocess_weights",
            return_value=sentinel,
        ),
    ):
        layer = MoEEpMegaLayer(
            bootstrap=BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False),
            fleet_params=FleetParams(
                num_experts=1,
                max_tokens_per_rank=64,
                token_hidden_size=128,
            ),
            weights=pack,
            backend=MegaConfig(
                megakernel=Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig(
                    intermediate_size=128, top_k=2
                ),
                preprocess_weights=True,
            ),
        )
    assert layer._weights is None
    assert layer._transformed is sentinel
    del pack
    gc.collect()
    assert ref() is None, "layer retained the source weight pack after preprocess"


def test_mega_layer_workspace_alloc_raises_during_capture():
    """Lazy workspace alloc must fail loudly inside CUDA graph capture."""
    import torch

    from flashinfer.moe_ep import MoEEpConfigError, MoEEpTensors

    layer = _mega_layer()  # transformed supplied; workspace still lazy
    t = MoEEpTensors(
        hidden_states=torch.zeros(4, 128, dtype=torch.bfloat16),
        topk_ids=torch.zeros(4, 2, dtype=torch.int64),
        topk_weights=torch.zeros(4, 2),
    )
    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
        pytest.raises(MoEEpConfigError, match="warmup"),
    ):
        layer.forward(t)


def test_shim_capture_guard_raises_when_capturing():
    """ensure_not_capturing raises with a warmup hint during capture."""
    pytest.importorskip("flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification")

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        ensure_not_capturing,
    )

    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
        pytest.raises(RuntimeError, match="warmup"),
    ):
        ensure_not_capturing("unit-test path")
    # Not capturing: a plain no-op.
    with mock.patch("torch.cuda.is_current_stream_capturing", return_value=False):
        ensure_not_capturing("unit-test path")


def test_mega_layer_warmup_requires_tensors_when_prestaged():
    """warmup() cannot fabricate a pre-quantized batch (quantize_input=False)."""
    from flashinfer.moe_ep import MoEEpConfigError

    layer = _mega_layer(quantize_input=False)
    with (
        mock.patch.object(layer, "_resolve_workspace") as resolve_workspace,
        pytest.raises(MoEEpConfigError, match="quantize_input=False"),
    ):
        layer.warmup()

    resolve_workspace.assert_not_called()
    assert layer._workspace is None  # type: ignore[attr-defined]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("layout", ["fp32", "bf16", "broadcast", "strided", "mixed"])
@pytest.mark.parametrize("mask", range(8))
def test_nvfp4_stage_epilogues_preserve_copy_semantics(
    monkeypatch, device, layout, mask
):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from flashinfer.moe_ep import MoEEpTensors
    from flashinfer.moe_ep.backends.mega.kernel.sm100.nvfp4_nvfp4_bf16_cutedsl import (
        backend as nvfp4_backend,
    )

    backend = nvfp4_backend.Nvfp4CutedslMegaKernelBackend(
        nvfp4_backend.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=128, top_k=2
        )
    )
    monkeypatch.setattr(nvfp4_backend, "stage_mega_moe_inputs", lambda *a, **kw: None)
    names = ("fc1_alpha", "fc2_alpha", "fc1_norm_const")
    workspace = SimpleNamespace(
        x=None,
        x_sf=None,
        topk_idx=None,
        topk_weights=None,
        _epilogue_default_ones=torch.ones(16, device=device),
        **{name: torch.full((16,), -1.0, device=device) for name in names},
    )
    expected = {name: torch.ones_like(getattr(workspace, name)) for name in names}
    sources = []
    for i in range(3):
        source = torch.arange(32, dtype=torch.float32, device=device) + i
        if layout == "bf16" or (layout == "mixed" and i == 1):
            source = source.to(torch.bfloat16)
        if layout == "broadcast":
            source = source[:1]
        elif layout == "strided":
            source = source[::2]
        else:
            source = source[:16]
        sources.append(source)
    t = MoEEpTensors(
        hidden_states=torch.empty(0, 128, device=device),
        topk_ids=None,
        topk_weights=None,
        **{
            name: sources[i] if mask & (1 << i) else None
            for i, name in enumerate(names)
        },
    )
    for name in names:
        source = getattr(t, name)
        if source is not None:
            expected[name].copy_(source)
    backend.stage_inputs(t, workspace, quantize_input=True)
    for source in sources:
        source.add_(100)
    for name in names:
        torch.testing.assert_close(
            getattr(workspace, name), expected[name], rtol=0, atol=0
        )
        setattr(t, name, None)
    # Omitted overrides restore the configuration defaults (ones here).
    backend.stage_inputs(t, workspace, quantize_input=True)
    for name in names:
        torch.testing.assert_close(
            getattr(workspace, name), torch.ones_like(expected[name]), rtol=0, atol=0
        )


@pytest.mark.parametrize("layout", ["fp32", "bf16", "broadcast", "strided", "mixed"])
def test_nvfp4_stage_epilogues_graph_shared_workspace(monkeypatch, layout):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from flashinfer.moe_ep import MoEEpTensors
    from flashinfer.moe_ep.backends.mega.kernel.sm100.nvfp4_nvfp4_bf16_cutedsl import (
        backend as nvfp4_backend,
    )

    monkeypatch.setattr(nvfp4_backend, "stage_mega_moe_inputs", lambda *a, **kw: None)
    names = ("fc1_alpha", "fc2_alpha", "fc1_norm_const")
    workspace = SimpleNamespace(
        x=None,
        x_sf=None,
        topk_idx=None,
        topk_weights=None,
        _epilogue_default_ones=torch.ones(16, device="cuda"),
        **{name: torch.zeros(16, device="cuda") for name in names},
    )
    layers = []
    for layer in range(2):
        backend = nvfp4_backend.Nvfp4CutedslMegaKernelBackend(
            nvfp4_backend.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=128, top_k=2
            )
        )
        sources = {}
        for i, name in enumerate(names):
            source = (
                torch.arange(32, device="cuda", dtype=torch.float32) + 10 * layer + i
            )
            if layout == "bf16" or (layout == "mixed" and i == 1):
                source = source.to(torch.bfloat16)
            sources[name] = (
                source[:1]
                if layout == "broadcast"
                else source[::2]
                if layout == "strided"
                else source[:16]
            )
        if layer == 1:
            sources["fc2_alpha"] = None
        t = MoEEpTensors(
            hidden_states=torch.empty(0, 128, device="cuda"),
            topk_ids=None,
            topk_weights=None,
            **sources,
        )
        backend.stage_inputs(t, workspace, quantize_input=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            backend.stage_inputs(t, workspace, quantize_input=True)
        layers.append((graph, sources))
    expected = {name: getattr(workspace, name).clone() for name in names}
    for layer in (0, 1, 0, 1):
        graph, sources = layers[layer]
        for source in sources.values():
            if source is not None:
                source.add_(10)
        graph.replay()
        for name, source in sources.items():
            if source is not None:
                expected[name].copy_(source)
            else:
                expected[name].fill_(1)
            torch.testing.assert_close(
                getattr(workspace, name), expected[name], rtol=0, atol=0
            )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nvfp4_stage_epilogues_preserve_workspace_alias_order(monkeypatch, device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from flashinfer.moe_ep import MoEEpTensors
    from flashinfer.moe_ep.backends.mega.kernel.sm100.nvfp4_nvfp4_bf16_cutedsl import (
        backend as nvfp4_backend,
    )

    backend = nvfp4_backend.Nvfp4CutedslMegaKernelBackend(
        nvfp4_backend.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=128, top_k=2
        )
    )
    monkeypatch.setattr(nvfp4_backend, "stage_mega_moe_inputs", lambda *a, **kw: None)
    workspace = SimpleNamespace(
        x=None,
        x_sf=None,
        topk_idx=None,
        topk_weights=None,
        fc1_alpha=torch.ones(16, device=device),
        fc2_alpha=torch.full((16,), 2.0, device=device),
        fc1_norm_const=torch.ones(16, device=device),
        _epilogue_default_ones=torch.ones(16, device=device),
    )
    t = MoEEpTensors(
        hidden_states=torch.empty(0, 128, device=device),
        topk_ids=None,
        topk_weights=None,
        fc1_alpha=workspace.fc2_alpha,
        fc2_alpha=workspace.fc1_alpha,
    )
    backend.stage_inputs(t, workspace, quantize_input=True)
    expected = torch.full((16,), 2.0, device=device)
    torch.testing.assert_close(workspace.fc1_alpha, expected, rtol=0, atol=0)
    torch.testing.assert_close(workspace.fc2_alpha, expected, rtol=0, atol=0)
