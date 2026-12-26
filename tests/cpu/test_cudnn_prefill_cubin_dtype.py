# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The cubin cuDNN prefill path is bfloat16-only.

``cudnn_sdpa_kernel_launcher.cu`` initialises every TMA descriptor of that path
with ``BF16_RN`` and dispatches ``cudnn_sm100_fprop_sdpa_prefill_bf16_*``, so a
float16 call is reinterpreted as bfloat16 instead of converted. The entry point
must reject those inputs rather than return silently wrong values.

These tests run on CPU: the dtype guard fires before any workspace or kernel is
touched, and they do not need a GPU or the cuDNN frontend package.
"""

import pytest
import torch

from flashinfer.cudnn.prefill import cudnn_batch_prefill_with_kv_cache

BATCH = 2
SEQ = 64
HEADS = 8
HEAD_DIM = 128
PAGE = 16


def _call_cubin_prefill(q_dtype, k_dtype, v_dtype):
    pages_per_seq = SEQ // PAGE
    q = torch.zeros(BATCH * SEQ, HEADS, HEAD_DIM, dtype=q_dtype)
    k_cache = torch.zeros(
        BATCH * pages_per_seq, HEADS, PAGE, HEAD_DIM, dtype=k_dtype
    )
    v_cache = torch.zeros(
        BATCH * pages_per_seq, HEADS, PAGE, HEAD_DIM, dtype=v_dtype
    )
    actual_seq_lens = torch.full((BATCH, 1, 1, 1), SEQ, dtype=torch.int32)
    block_tables = torch.arange(
        BATCH * pages_per_seq, dtype=torch.int32
    ).view(BATCH, pages_per_seq)

    return cudnn_batch_prefill_with_kv_cache(
        q,
        k_cache,
        v_cache,
        HEAD_DIM**-0.5,
        # The guard runs before the workspace is used, so its size is irrelevant.
        torch.empty(1, dtype=torch.int8),
        max_token_per_sequence=SEQ,
        max_sequence_kv=SEQ,
        actual_seq_lens_q=actual_seq_lens,
        actual_seq_lens_kv=actual_seq_lens,
        block_tables=block_tables,
        causal=True,
        return_lse=True,
        backend="cubin",
        is_cuda_graph_compatible=True,
    )


def test_cubin_prefill_rejects_float16():
    """float16 used to be read as bfloat16 by the bf16 cubin."""
    with pytest.raises(NotImplementedError, match="only supports bfloat16"):
        _call_cubin_prefill(torch.float16, torch.float16, torch.float16)


def test_cubin_prefill_rejects_mixed_dtype_kv():
    """Every operand feeds its own BF16_RN descriptor, not just q."""
    with pytest.raises(NotImplementedError, match="only supports bfloat16"):
        _call_cubin_prefill(torch.bfloat16, torch.float16, torch.bfloat16)


def test_cubin_prefill_error_names_the_offending_dtypes():
    with pytest.raises(NotImplementedError) as excinfo:
        _call_cubin_prefill(torch.float16, torch.float16, torch.float16)
    message = str(excinfo.value)
    assert "q=torch.float16" in message
    assert "k_cache=torch.float16" in message
    assert "v_cache=torch.float16" in message
