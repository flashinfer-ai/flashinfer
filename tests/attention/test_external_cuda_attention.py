"""Validate CUDA attention with either PyTorch or an external CUDA allocator."""

import os
from pathlib import Path

import pytest
import torch

import flashinfer
from flashinfer.external_cuda import register_external_cuda_device


@pytest.fixture(scope="module")
def attention_device():
    if os.environ.get("FLASHINFER_TEST_EXTERNAL_CUDA") == "1":
        import torch_fl  # noqa: F401

        assert torch.version.cuda is None
        assert not torch.ops.flagos.cpu_fallback_allowed()
        register_external_cuda_device(
            "flagos",
            get_device_properties=torch.flagos.get_device_properties,
            get_raw_stream=torch.flagos.get_raw_stream,
            to_dlpack=torch.flagos.to_cuda_dlpack,
        )
        yield torch.device("flagos", 0)
        mappings = Path("/proc/self/maps").read_text()
        assert "libtorch_cuda" not in mappings and "libc10_cuda" not in mappings
    else:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("requires an SM80 or newer CUDA device")
        yield torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize(
    "kind", ["ragged", "paged_prefill", "paged_decode", "paged_tc"]
)
def test_external_cuda_attention(attention_device, kind):
    device = attention_device
    decode = kind in ("paged_decode", "paged_tc")
    queries, tokens, heads, kv_heads, width, page_size = (
        (1 if decode else 4),
        32,
        4,
        2,
        64,
        16,
    )
    rng = torch.Generator().manual_seed(19)
    q_cpu = torch.randn(queries, heads, width, generator=rng, dtype=torch.bfloat16)
    k_cpu = torch.randn(tokens, kv_heads, width, generator=rng, dtype=torch.bfloat16)
    v_cpu = torch.randn(tokens, kv_heads, width, generator=rng, dtype=torch.bfloat16)
    q_indptr = torch.tensor([0, queries], dtype=torch.int32)
    paged_indptr = torch.tensor([0, tokens // page_size], dtype=torch.int32)
    page_indices = torch.arange(tokens // page_size, dtype=torch.int32)
    last_page_len = torch.tensor([page_size], dtype=torch.int32)

    stream = torch.Stream(device=device)
    with stream:
        workspace = torch.zeros(8 * 1024 * 1024, dtype=torch.uint8, device=device)
        q, k, v = (x.to(device) for x in (q_cpu, k_cpu, v_cpu))
        out = torch.empty_like(q)
        if kind == "ragged":
            wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                workspace, backend="fa2"
            )
            wrapper.plan(
                q_indptr,
                torch.tensor([0, tokens], dtype=torch.int32),
                heads,
                kv_heads,
                width,
                q_data_type=q.dtype,
                kv_data_type=k.dtype,
            )
            result = wrapper.run(q, k, v, out=out)
        else:
            paged_kv = tuple(x.view(-1, page_size, kv_heads, width) for x in (k, v))
            if decode:
                wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    workspace, backend="fa2", use_tensor_cores=kind == "paged_tc"
                )
                wrapper.plan(
                    paged_indptr,
                    page_indices,
                    last_page_len,
                    heads,
                    kv_heads,
                    width,
                    page_size,
                    q_data_type=q.dtype,
                    kv_data_type=k.dtype,
                )
            else:
                wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                    workspace, backend="fa2"
                )
                wrapper.plan(
                    q_indptr,
                    paged_indptr,
                    page_indices,
                    last_page_len,
                    heads,
                    kv_heads,
                    width,
                    page_size,
                    q_data_type=q.dtype,
                    kv_data_type=k.dtype,
                )
            result = wrapper.run(q, paged_kv, out=out)
        stream.synchronize()

    assert result is out and result.device == device
    k_ref = k_cpu.float().repeat_interleave(heads // kv_heads, dim=1)
    v_ref = v_cpu.float().repeat_interleave(heads // kv_heads, dim=1)
    scores = torch.einsum("qhd,khd->qhk", q_cpu.float(), k_ref) / (width**0.5)
    expected = torch.einsum("qhk,khd->qhd", scores.softmax(-1), v_ref)
    torch.testing.assert_close(result.cpu().float(), expected, atol=0.015, rtol=0.015)


def test_external_cuda_custom_ragged_prefill_graph(attention_device):
    device = attention_device
    queries, tokens, heads, width = 5, 19, 2, 64
    dtype = torch.bfloat16
    rng = torch.Generator().manual_seed(29)
    q_cpu = torch.randn(queries, heads, width, generator=rng, dtype=dtype)
    k_cpu = torch.randn(tokens, heads, width, generator=rng, dtype=dtype)
    v_cpu = torch.randn(tokens, heads, width, generator=rng, dtype=dtype)
    q_indptr = torch.tensor([0, queries], dtype=torch.int32)
    kv_indptr = torch.tensor([0, tokens], dtype=torch.int32)
    limits = torch.tensor([2, 2, 8, 8, 19], dtype=torch.int32)
    replay_limits = torch.tensor([4, 4, 11, 11, 16], dtype=torch.int32)
    variant = r"""
struct KeyLimit : AttentionVariantBase {
  static constexpr bool use_softmax = true;
  uint32_t qo_len, window_left;
  float sm_scale_log2;

  template <typename Params>
  __device__ __host__ KeyLimit(const Params& params, uint32_t batch_idx, uint8_t*)
      : qo_len(params.get_qo_len(batch_idx)),
        window_left(params.get_kv_len(batch_idx)),
        sm_scale_log2(params.sm_scale * math::log2e) {}

  REGISTER_LOGITS_MASK(params, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
    return qo_idx < qo_len && kv_idx < static_cast<uint32_t>(params.key_limit[qo_idx]);
  })
};
"""
    jit_args = [
        "external_cuda_test_key_limit",
        dtype,
        dtype,
        dtype,
        torch.int32,
        width,
        width,
        ["key_limit"],
        ["int32_t"],
        ["sm_scale"],
        ["double"],
        "KeyLimit",
        variant,
    ]
    scale = width**-0.5
    scores = torch.einsum("qhd,khd->qhk", q_cpu.float(), k_cpu.float()) * scale

    def reference(key_limit):
        mask = torch.arange(tokens) < key_limit[:, None]
        probs = scores.masked_fill(~mask[:, None, :], -torch.inf).softmax(-1)
        return torch.einsum("qhk,khd->qhd", probs, v_cpu.float())

    stream = torch.Stream(device=device)
    with stream:
        workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=device)
        q, k, v = (tensor.to(device) for tensor in (q_cpu, k_cpu, v_cpu))
        device_limits = limits.to(device)
        out = torch.empty_like(q)
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            workspace,
            backend="fa2",
            jit_args=jit_args,
            variant_owns_mask=True,
            use_cuda_graph=True,
            qo_indptr_buf=torch.empty_like(q_indptr, device=device),
            kv_indptr_buf=torch.empty_like(kv_indptr, device=device),
        )
        wrapper.plan(
            q_indptr,
            kv_indptr,
            heads,
            heads,
            width,
            q_data_type=dtype,
            kv_data_type=dtype,
        )
        assert wrapper.run(q, k, v, device_limits, scale, out=out) is out
        stream.synchronize()
        torch.testing.assert_close(
            out.cpu().float(), reference(limits), atol=0.015, rtol=0.015
        )

        def forward():
            return wrapper.run(q, k, v, device_limits, scale, out=out)

        if device.type == "cuda":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                forward()
        else:
            graph = torch.get_device_module(device).CUDAGraph()
            assert graph.capture(forward) is out
        device_limits.copy_(replay_limits)
        graph.replay()
        stream.synchronize()
        torch.testing.assert_close(
            out.cpu().float(), reference(replay_limits), atol=0.015, rtol=0.015
        )
        graph.reset()
