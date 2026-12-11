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

# The experimental prepared runner launches through the stable TRTLLM-GEN MLA
# backend's private _initialize_execution/_execute, and stable CI does not run
# tests/experimental. Drive it with a recording native launcher so a change to
# that contract fails here.

from types import SimpleNamespace

import pytest
import torch

import flashinfer.experimental.trtllm_gen_mla_decode as prepared


@pytest.mark.cpu_only
def test_prepared_runner_launches_through_stable_backend(monkeypatch):
    launches = []
    module = SimpleNamespace(
        trtllm_paged_attention_decode=lambda *args: launches.append(args)
    )
    monkeypatch.setattr(prepared, "get_compute_capability", lambda _: (10, 0))
    monkeypatch.setattr(prepared, "get_device_sm_count", lambda _: 148)
    monkeypatch.setattr(prepared, "get_trtllm_gen_fmha_module", lambda: module)
    counter = torch.empty(0)
    monkeypatch.setattr(
        prepared,
        "_resolve_trtllm_gen_multi_ctas_kv_counter_buffer",
        lambda *_: counter,
    )
    workspace = SimpleNamespace(
        device=torch.device("cuda", 0), numel=lambda: 1024, element_size=lambda: 1
    )
    runner = prepared.TrtllmGenMLADecodeRunner(
        workspace,
        num_heads=16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        page_size=64,
        max_batch_size=4,
        dtype=torch.bfloat16,
        bmm1_scale=0.5,
        bmm2_scale=1.0,
        enable_pdl=True,
        multi_ctas_kv_counter_buffer=None,
    )
    runner._device = torch.device("cpu")

    query = torch.zeros(2, 3, 16, 576, dtype=torch.bfloat16)
    kv_cache = torch.zeros(4, 64, 576, dtype=torch.bfloat16)
    block_tables = torch.zeros(2, 2, dtype=torch.int32)
    seq_lens = torch.ones(2, dtype=torch.int32)
    out = runner(query, kv_cache, block_tables, seq_lens, 100)

    assert out.shape == (2, 3, 16, 512)
    (args,) = launches
    assert args[0] is out
    assert args[2].shape == (6, 16, 576)
    assert args[2].data_ptr() == query.data_ptr()
    assert args[5] is workspace
    assert args[6] is counter
    assert args[7] is block_tables
    assert args[8] is seq_lens
    assert args[9:13] == (3, 100, 0.5, 1.0)  # q_len, max_seq_len, bmm scales
