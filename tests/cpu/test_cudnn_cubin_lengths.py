"""Check the cubin launcher's length buffers without requiring a cuDNN binary."""

from unittest.mock import Mock

import pytest
import torch

from flashinfer.cudnn import prefill


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cubin_sequence_lengths(monkeypatch, dtype):
    module = Mock()
    monkeypatch.setattr(prefill, "get_cudnn_fmha_gen_module", lambda: module)
    q = torch.empty(128, 1, 192, dtype=torch.float16)
    q_lens = torch.tensor([64, 48, 16], dtype=dtype).view(3, 1, 1, 1)
    kv_lens = torch.tensor([64, 56, 24], dtype=dtype).view(3, 1, 1, 1)
    prefill.cudnn_batch_prefill_with_kv_cache(
        q,
        q.new_empty(144, 1, 192),
        q.new_empty(144, 1, 128),
        192**-0.5,
        torch.empty(1, dtype=torch.uint8),
        max_token_per_sequence=64,
        max_sequence_kv=64,
        actual_seq_lens_q=q_lens,
        actual_seq_lens_kv=kv_lens,
        causal=True,
        return_lse=True,
        backend="cubin",
    )

    args = module.prefill.call_args.args
    for lengths, expected in zip(
        args[8:12], (q_lens, kv_lens, q_lens, kv_lens), strict=True
    ):
        torch.testing.assert_close(lengths, expected.int())
        assert lengths.is_contiguous()


@pytest.mark.parametrize("bad_key", ["actual_seq_lens_q", "actual_seq_lens_kv"])
def test_cubin_rejects_invalid_lengths(bad_key):
    q = torch.empty(4, 1, 192, dtype=torch.float16)
    lengths = torch.ones(2, 1, 1, 1, dtype=torch.int32)
    kwargs = dict(actual_seq_lens_q=lengths, actual_seq_lens_kv=lengths)
    kwargs[bad_key] = lengths.float()
    with pytest.raises(ValueError, match=bad_key):
        prefill.cudnn_batch_prefill_with_kv_cache(
            q,
            q,
            q.new_empty(4, 1, 128),
            192**-0.5,
            torch.empty(1, dtype=torch.uint8),
            max_token_per_sequence=2,
            max_sequence_kv=2,
            causal=True,
            return_lse=True,
            backend="cubin",
            **kwargs,
        )
