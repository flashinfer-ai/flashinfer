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

import flashinfer.rope as fi_rope


def test_rope_with_cos_sin_cache_empty_batch_avoids_ambiguous_view(monkeypatch):
    captured = {}

    def fake_op(*, q, k, q_rope, k_rope, cos_sin_cache, pos_ids, interleave):
        captured["q_shape"] = tuple(q.shape)
        captured["k_shape"] = tuple(k.shape)
        captured["q_rope_shape"] = tuple(q_rope.shape)
        captured["k_rope_shape"] = tuple(k_rope.shape)
        captured["interleave"] = interleave

    monkeypatch.setattr(fi_rope, "_apply_rope_pos_ids_cos_sin_cache", fake_op)

    positions = torch.empty(0, dtype=torch.int32)
    query = torch.empty(0, 256, dtype=torch.bfloat16)
    key = torch.empty(0, 128, dtype=torch.bfloat16)
    cache = torch.ones(16, 64, dtype=torch.float32)

    q_out, k_out = fi_rope.apply_rope_with_cos_sin_cache(
        positions, query, key, 64, cache, is_neox=True
    )
    assert q_out.shape == (0, 256)
    assert k_out.shape == (0, 128)
    assert captured["q_shape"] == (0, 4, 64)
    assert captured["k_shape"] == (0, 2, 64)
    assert captured["interleave"] is False

    fi_rope.apply_rope_with_cos_sin_cache_inplace(
        positions, query, key, 64, cache, is_neox=False
    )
    assert captured["q_shape"] == (0, 4, 64)
    assert captured["k_shape"] == (0, 2, 64)
    assert captured["interleave"] is True


def test_rope_with_cos_sin_cache_empty_batch_validates_head_size(monkeypatch):
    monkeypatch.setattr(
        fi_rope, "_apply_rope_pos_ids_cos_sin_cache", lambda **kwargs: None
    )
    positions = torch.empty(0, dtype=torch.int32)
    query = torch.empty(0, 128, dtype=torch.bfloat16)
    key = torch.empty(0, 128, dtype=torch.bfloat16)
    cache = torch.ones(16, 64, dtype=torch.float32)

    with pytest.raises(ValueError, match="head_size"):
        fi_rope.apply_rope_with_cos_sin_cache_inplace(positions, query, key, 48, cache)
    with pytest.raises(ValueError, match="head_size"):
        fi_rope.apply_rope_with_cos_sin_cache(positions, query, key, 0, cache)
