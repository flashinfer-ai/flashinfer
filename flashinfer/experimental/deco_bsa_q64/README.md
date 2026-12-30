# Experimental SM120 DeCo block-sparse attention

Import flashinfer.cute_dsl.sparse.bsa_deco_sm120.bsa_attn_sm120_blk64_deco_fwd
to opt in. The API takes BF16 BSHD Q/K/V with head dimension 128. It uses
NVFP4 QK, FP8 PV and BF16 output. Each sparse index addresses a 64-key block.

| Input | MHA | GQA |
| --- | --- | --- |
| Head counts | Hq equals Hkv | Hq exceeds Hkv and is divisible by Hkv |
| Sequence lengths | Equal and padded to a multiple of 128 | Separate Q/KV lengths, padded internally |
| Valid lengths | Common valid_tokens prefix | Common prefix or per-block Q/KV lengths |
| Attention sinks | Supported | Unsupported |
| T800 and uncentered V | Supported, both default off | Supported, both default off |
| CUDA Graph | Supported after warm-up | Supported after warm-up with fixed tensor shapes |

For either head layout, pv_mass_skip enables T800 thresholding of 32-key FP8 PV fragments.
skip_v_mean_compensation quantizes the original V to FP8 and omits the V
mean correction. These options are independent and default to False.
T800 leaves softmax normalization and any enabled V mean correction intact.

Both routes consume caller-supplied int32 block indices and counts. Counts
must be between zero and the index-row capacity. Every active index must
address a nonempty block. These values are trusted by the kernels. Provide
finite Q/K/V. GQA block lengths must fit within the corresponding physical
block. Invalid query rows inside an explicitly masked GQA block have
unspecified contents.

This example runs GQA with four Q heads per KV head. Set both head counts to
one to run MHA with the same call.

    import torch

    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import (
        bsa_attn_sm120_blk64_deco_fwd,
    )

    q = torch.randn((1, 128, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 128, 1, 128), device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    indices = torch.tensor([0, 1], device=q.device, dtype=torch.int32)
    indices = indices.view(1, 1, 2, 1).expand(1, q.shape[2], 2, 1).contiguous()
    counts = torch.ones(indices.shape[:-1], device=q.device, dtype=torch.int32)
    out = bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts)
    assert out.shape == q.shape

MHA and GQA retain separate CuTe DSL launchers and packing implementations.
Their sparse scheduling and KV layouts are different. The DeCo base helpers
come from the CuTe DSL implementation under
flashinfer/cute_dsl/attention/deco_attention. GQA uses a native rank-32 basis,
a 16-bit shared-memory index cache for eligible rows, and direct index
reads for larger rows.


## GQA CUDA Graph replay

Warm the same call eagerly on the destination device and order that work
before capture. Keep Q/K/V and sparse metadata tensor addresses fixed
during replay. Update Q/K/V with copy_ before replaying. The graph recomputes
the low-rank basis, quantization, and attention from the updated data.

Full lengths and a fixed valid_tokens prefix can use the public attention
call as-is. For explicit per-block lengths, create a block plan eagerly.
It snapshots the lengths and computes the sampling rows outside capture.

    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import (
        prepare_deco_gqa_block_plan,
    )

    plan = prepare_deco_gqa_block_plan(q, k, kv_block_sizes=torch.tensor(
        [64, 48], device=q.device, dtype=torch.int32
    ))
    kwargs = dict(gqa_block_plan=plan)
    bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts, **kwargs)
    torch.cuda.synchronize(q.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts, **kwargs)
    v.copy_(torch.randn_like(v))
    graph.replay()

Keep the plan and the graph input tensors alive for replay. Build a new
plan and graph when changing the block lengths or input shapes.

## Cake CUDA backend

The experimental Q64 API defaults to backend="auto". It selects the Cake
CUDA kernels for supported inputs and uses the CuTe DSL kernels for other
inputs. Set backend="cake" to require Cake, or backend="cute_dsl" to select
CuTe DSL. Both backends use the same DeCo quantization and independent
pv_mass_skip and skip_v_mean_compensation flags, which default to False.

Cake MHA requires a single packed document, a contiguous BF16 sink for
each head, sorted unique active indices, at most 908 entries per row,
and fewer than 128 tokens of padding. Cake GQA uses a shared-memory cache
for up to 400 entries per row and addresses up to 32768 physical K64
tiles. The standard GQA block plan and CUDA Graph warmup procedure are
the same for either backend.

The Cake attention sources contain the SM120a kernel device instructions
in inline PTX and build with NVCC and TVM-FFI through FlashInfer JIT.
The two paths use separate NVCC flags to retain the tuned register
allocation. The source-export files and both launchers are under cake/.

Set return_lse=True to return (out, lse) with FP32 natural-log normalization
statistics in contiguous [B, Hq, Sq] layout. LSE is derived from the
kernel's approximate FP8 softmax denominator and includes the MHA sink.
Masked queries and empty rows without a sink have LSE -inf. Empty valid
MHA rows with a sink return the sink logit as their LSE. The default
return_lse=False returns only out and uses the original no-LSE path.
