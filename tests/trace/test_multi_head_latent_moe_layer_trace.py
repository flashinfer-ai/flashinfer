# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Distributed MultiHeadLatentMoELayer tracing must not fabricate a single-rank replay."""

from types import SimpleNamespace

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import MultiHeadLatentMoELayer


@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("return_routing", [False, True])
def test_distributed_layer_replay_is_explicitly_unsupported(
    tmp_path, world_size, return_routing
):
    # No communicator or GPU tensor is needed to report unsupported local replay.
    # Opaque sentinels ensure tracing never inspects collective inputs or touches CUDA.
    was_initialized = torch.cuda.is_initialized()
    assert hasattr(MultiHeadLatentMoELayer.forward, "fi_trace")

    definition = MultiHeadLatentMoELayer.forward.fi_trace(
        save_dir=tmp_path,
        self=SimpleNamespace(world_size=world_size),
        x=object(),
        modality_ids=object(),
        modality_runs=((0, 4, 0),),
        return_routing=return_routing,
    )
    assert definition == {}
    assert list(tmp_path.iterdir()) == []
    assert torch.cuda.is_initialized() == was_initialized


def test_bound_layer_forward_exposes_fi_trace(tmp_path):
    was_initialized = torch.cuda.is_initialized()
    layer = MultiHeadLatentMoELayer.__new__(MultiHeadLatentMoELayer)
    layer.world_size = 4

    assert hasattr(layer.forward, "fi_trace")
    definition = layer.forward.fi_trace(
        save_dir=tmp_path,
        self=layer,
        x=object(),
        modality_ids=object(),
        modality_runs=((0, 4, 0),),
    )
    assert definition == {}
    assert list(tmp_path.iterdir()) == []
    assert torch.cuda.is_initialized() == was_initialized


def test_api_logging_prefixes_layer_class_name():
    import inspect

    from flashinfer import api_logging

    src = inspect.getsource(api_logging.flashinfer_api)
    assert '"MultiHeadLatentMoELayer"' in src
