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

# The experimental prepared MLA decode runner also launches through
# _initialize_execution and _execute. Call them with the arguments it uses.

import pytest
import torch

from flashinfer.mla._batch_mla._backends.trtllm_gen_backend import (
    _BatchMLAPagedAttentionTrtllmGenBackend,
)


@pytest.mark.cpu_only
def test_execute_launch_arguments():
    launches = []
    workspace = torch.empty(1024, dtype=torch.int8)
    backend = _BatchMLAPagedAttentionTrtllmGenBackend(workspace)
    backend._initialize_execution(
        native_run=lambda *args: launches.append(args),
        sm_count=148,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        page_size=64,
        max_seq_len=0,
        bmm1_scale=0.5,
        bmm2_scale=1.0,
        enable_pdl=True,
    )
    query = torch.empty(6, 16, 576, dtype=torch.bfloat16)
    kv_cache = torch.empty(4, 1, 64, 576, dtype=torch.bfloat16)
    out = torch.empty(2, 3, 16, 512, dtype=torch.bfloat16)
    block_tables = torch.empty(2, 2, dtype=torch.int32)
    seq_lens = torch.empty(2, dtype=torch.int32)
    counter = torch.empty(0)
    backend._execute(
        query=query,
        kv_cache=kv_cache,
        out=out,
        block_tables=block_tables,
        seq_lens=seq_lens,
        batch_size=2,
        max_q_len=3,
        max_seq_len=100,
        counter_buffer=counter,
        bmm1_scale=backend._bmm1_scale,
        bmm2_scale=backend._bmm2_scale,
        sinks=None,
        cum_seq_lens_q=None,
        skip_softmax_threshold_scale_factor=None,
        lse=None,
        lse_base_e=False,
    )

    (args,) = launches
    tensors = (query, kv_cache, kv_cache, workspace, counter, block_tables, seq_lens)
    assert args[0] is out
    assert all(a is b for a, b in zip(args[2:9], tensors, strict=True))
    # The per-launch max_seq_len is used, not the one bound at initialization.
    assert args[9:13] == (3, 100, 0.5, 1.0)
