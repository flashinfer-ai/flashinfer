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
| CUDA Graph | Supported after warm-up | Full preparation requires eager mode |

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
