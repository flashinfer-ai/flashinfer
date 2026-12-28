"""
Copyright (c) 2024 by FlashInfer team.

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

import importlib.util
import sys

import numpy as np
import pytest
import torch

try:
    import scipy as sp

    HAVE_SCIPY = True
except ImportError:
    sp = None
    HAVE_SCIPY = False

from tests.infra.test_helpers.parametrize import (
    parametrize_product,
    valid_pairwise_product_cases,
)
from tests.jit.test_helpers.jit_utils import (
    gen_decode_attention_modules,
    gen_prefill_attention_modules,
)

import flashinfer
from flashinfer.cutile.cutile_common import is_cuda_tile_available
from flashinfer.utils import (
    get_compute_capability,
    has_flashinfer_jit_cache,
    is_sm100a_supported,
)

_HAS_QUACK = importlib.util.find_spec("quack") is not None
_QUACK_SKIP_REASON = (
    "quack-kernels is unsupported on native Windows pending "
    "https://github.com/Dao-AILab/quack/pull/216"
    if sys.platform == "win32"
    else "vsa_blackwell requires the quack package "
    "(pip install --no-deps quack-kernels==0.6.4)"
)


@pytest.fixture(
    autouse=not has_flashinfer_jit_cache(),
    scope="module",
)
def warmup_jit():
    if torch.cuda.is_available() and get_compute_capability(torch.device(0)) == (10, 7):
        # SM107 does not run the vsa_blackwell backend. Let any supported
        # backend compile lazily instead of building unrelated modules here.
        yield
        return
    flashinfer.jit.build_jit_specs(
        gen_decode_attention_modules(
            [torch.float16],  # q_dtypes
            [torch.float16],  # kv_dtypes
            [128, 256],  # head_dims
            [0],  # pos_encoding_modes
            [False],  # use_sliding_windows
            [False],  # use_logits_soft_caps
        )
        + gen_prefill_attention_modules(
            [torch.float16],  # q_dtypes
            [torch.float16],  # kv_dtypes
            [128, 256],  # head_dims
            [0],  # pos_encoding_modes
            [False],  # use_sliding_windows
            [False],  # use_logits_soft_caps
            [False],  # use_fp16_qk_reductions
        ),
        verbose=False,
    )
    yield


def bsr_attention_ref(
    q,
    k,
    v,
    indptr,
    indices,
    mask_data,
):
    """Dense reference for block-sparse attention, built from the BSR mask."""
    M = q.shape[0]
    N = k.shape[0]
    if HAVE_SCIPY:
        bsr = sp.sparse.bsr_matrix(
            (mask_data.cpu().numpy(), indices.cpu().numpy(), indptr.cpu().numpy()),
            shape=(M, N),
        )
        dense_mask = torch.tensor(bsr.toarray(), dtype=bool, device=q.device)
    else:
        dense_mask = _bsr_to_dense_torch(indptr, indices, mask_data, M, N).to(q.device)
    o = flashinfer.prefill.single_prefill_with_kv_cache(q, k, v, custom_mask=dense_mask)
    return o


def set_seed(seed: int = 42):
    torch.cuda.manual_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def _bsr_to_dense_torch(
    indptr: "torch.Tensor",
    indices: "torch.Tensor",
    mask_data: "torch.Tensor",
    M: int,
    N: int,
) -> "torch.Tensor":
    """Convert BSR format to dense boolean mask without scipy."""
    R = mask_data.shape[1]
    C = mask_data.shape[2]
    device = mask_data.device
    dense = torch.zeros(M, N, dtype=torch.bool, device=device)
    n_block_rows = indptr.numel() - 1
    for br in range(n_block_rows):
        for ki in range(indptr[br].item(), indptr[br + 1].item()):
            bc = indices[ki].item()
            dense[br * R : (br + 1) * R, bc * C : (bc + 1) * C] = mask_data[ki]
    return dense


# Shared with test_block_sparse_cutile.py so both matrices use the same oracle.
def _run_block_sparse_attention_case(
    backend, R, C, M, N, num_qo_heads, num_kv_heads, head_dim, mask_inside_block
):
    """Run one block-sparse backend case against the dense reference."""
    if num_qo_heads % num_kv_heads != 0:
        pytest.skip("num_qo_heads must be divisible by num_kv_heads")
    if M % R != 0 or N % C != 0:
        pytest.skip("BSR test dimensions require M % R == 0 and N % C == 0")

    if backend == "vsa_blackwell":
        if get_compute_capability(torch.device(0)) == (10, 7):
            pytest.skip("vsa_blackwell supports SM100 and SM103, not SM107")
        if not is_sm100a_supported(torch.device(0)):
            pytest.skip("vsa_blackwell requires sm100a (Blackwell GPU)")
        if torch.cuda.get_device_capability(0) == (10, 7):
            pytest.skip("vsa_blackwell supports SM100/SM103, not SM107")
        if R != 128 or C != 128:
            pytest.skip("vsa_blackwell requires R == C == 128")
        if M % 128 != 0 or N % 128 != 0:
            pytest.skip("vsa_blackwell requires M and N divisible by 128")
        if head_dim not in (64, 96, 128):
            pytest.skip("vsa_blackwell requires head_dim in {64, 96, 128}")
        if mask_inside_block:
            pytest.skip(
                "vsa_blackwell does not support per-element block masks (mask_inside_block=True)"
            )
        if sys.platform == "win32" or not _HAS_QUACK:
            pytest.skip(_QUACK_SKIP_REASON)

    if backend == "cutile":
        if not is_cuda_tile_available():
            pytest.skip("cuda-tile / tileiras compiler not available")
        # cuTile block-sparse maps each block-row onto a paged prefill batch with
        # page_size == C; it expresses sparsity at block granularity only.
        if mask_inside_block:
            pytest.skip(
                "cuTile block-sparse does not support per-element intra-block masks."
            )
        if C < 16:
            # The BSR column-block size C maps to the paged-KV page_size; the
            # prefill autotune (_get_prefill_autotune_configs) only yields configs
            # with BLOCK_N <= page_size, and the smallest BLOCK_N is 16, so C < 16
            # leaves an empty search space.
            pytest.skip("cuTile block-sparse requires C >= 16 (min prefill BLOCK_N).")

    set_seed(33)
    rng = np.random.default_rng(33)

    MB = M // R
    NB = N // C
    if HAVE_SCIPY:
        S = sp.sparse.random(MB, NB, density=0.25, random_state=rng).tocsr()
        indptr = torch.from_numpy(S.indptr).to(0)
        indices = torch.from_numpy(S.indices).to(0)
        nnz = S.nnz
    else:
        # Generate random sparse CSR pattern without scipy
        sp_mask = torch.rand(MB, NB) < 0.25
        indptr_list = [0]
        indices_list = []
        for br in range(MB):
            cols = sp_mask[br].nonzero(as_tuple=True)[0].tolist()
            indices_list.extend(cols)
            indptr_list.append(len(indices_list))
        indptr = torch.tensor(indptr_list, dtype=torch.int32, device=0)
        indices = torch.tensor(indices_list, dtype=torch.int32, device=0)
        nnz = len(indices_list)
    if mask_inside_block:
        data_mask = (torch.rand((nnz, R, C)) > 0.5).to(0)
    else:
        data_mask = torch.full((nnz, R, C), True, dtype=bool, device=0)
    q = torch.randn((M, num_qo_heads, head_dim), dtype=torch.float16, device=0)
    k = torch.randn((N, num_kv_heads, head_dim), dtype=torch.float16, device=0)
    v = torch.randn((N, num_kv_heads, head_dim), dtype=torch.float16, device=0)

    o_ref = bsr_attention_ref(q, k, v, indptr, indices, data_mask)
    workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=0)
    sparse_attention_wrapper = flashinfer.sparse.BlockSparseAttentionWrapper(
        workspace_buffer, backend=backend
    )

    sparse_attention_wrapper.plan(
        indptr,
        indices,
        M,
        N,
        R,
        C,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        mask=data_mask if mask_inside_block else None,
    )

    o = sparse_attention_wrapper.run(q, k, v)
    torch.testing.assert_close(o_ref, o, atol=1e-2, rtol=1e-3)

    # test with pre-allocated output
    o_buffer = torch.empty_like(o)
    sparse_attention_wrapper.run(q, k, v, out=o_buffer)
    torch.testing.assert_close(o_ref, o_buffer, atol=1e-2, rtol=1e-3)


@pytest.mark.parametrize(
    "backend",
    [
        "auto",
        pytest.param(
            "vsa_blackwell",
            # Skip before the module-autouse JIT warmup fixture can run.
            marks=pytest.mark.skipif(
                sys.platform == "win32" or not _HAS_QUACK,
                reason=_QUACK_SKIP_REASON,
            ),
        ),
    ],
)
@parametrize_product(
    {
        "R": [1, 4, 16, 128],
        "C": [1, 4, 16, 128],
        "M": [64, 128, 256],
        "N": [64, 128, 256],
        "num_qo_heads": [1, 4, 16],
        "num_kv_heads": [1, 4, 16],
        "head_dim": [128, 256],
        "mask_inside_block": [True, False],
    },
    regular=valid_pairwise_product_cases(
        lambda row: row[2] % row[0] == 0
        and row[3] % row[1] == 0
        and row[4] % row[5] == 0,
        required=[
            # R * group_size < 4 without a mask plans the CUDA-core decode kernel.
            (1, 1, 64, 64, 1, 1, 128, False),
            (1, 16, 128, 256, 4, 4, 256, False),
            # vsa_blackwell runs only for R == C == 128, head_dim 128, no mask;
            # group size > 1 takes its pack_gqa path.
            (128, 128, 256, 256, 4, 4, 128, False),
            (128, 128, 128, 256, 16, 4, 128, False),
            (128, 128, 256, 128, 16, 1, 128, False),
            (128, 128, 128, 128, 16, 16, 128, False),
            (128, 128, 128, 128, 1, 1, 128, False),
        ],
    ),
)
def test_block_sparse_attention(
    backend, R, C, M, N, num_qo_heads, num_kv_heads, head_dim, mask_inside_block
):
    """Block-sparse attention must match the dense reference for each backend."""
    _run_block_sparse_attention_case(
        backend,
        R,
        C,
        M,
        N,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        mask_inside_block,
    )


def _ref_attention(
    q: torch.Tensor,  # [gqa_group_size, qo_len, head_dim]
    k: torch.Tensor,  # [1, kv_len, head_dim]
    v: torch.Tensor,  # [1, kv_len, head_dim]
    block_mask_map: torch.Tensor,  # [MB, NB]
    block_row_sz: torch.Tensor,  # [MB]
    block_col_sz: torch.Tensor,  # [NB]
) -> torch.Tensor:
    # convert block mask map to element mask
    def _block_mask_to_element_mask(
        block_mask_map: torch.Tensor,  # [MB, NB] – bool
        block_row_sz: torch.Tensor,  # [MB]     – int (rows per block-row)
        block_col_sz: torch.Tensor,  # [NB]     – int (cols per block-col)
    ) -> torch.Tensor:
        block_row_sz = block_row_sz.to(block_mask_map.device, dtype=torch.long)
        block_col_sz = block_col_sz.to(block_mask_map.device, dtype=torch.long)
        expanded_rows = torch.repeat_interleave(block_mask_map, block_row_sz, dim=0)
        element_mask = torch.repeat_interleave(expanded_rows, block_col_sz, dim=1)

        return element_mask

    dense_mask = _block_mask_to_element_mask(
        block_mask_map, block_row_sz, block_col_sz
    ).to(dtype=torch.bool, device=q.device)

    q = q.transpose(0, 1).contiguous()
    k = k.transpose(0, 1).contiguous()
    v = v.transpose(0, 1).contiguous()
    o = flashinfer.prefill.single_prefill_with_kv_cache(
        q, k, v, custom_mask=dense_mask
    )  # [qo_len, gqa_group_size, head_dim]
    o = o.transpose(0, 1).contiguous()

    return o


@pytest.mark.parametrize("nb", [0, 1, 17, 65, 130])
@pytest.mark.parametrize("density", [0.0, 0.3, 1.0])
def test_variable_block_sparse_indices(nb, density):
    pytest.importorskip("triton")
    gen = torch.Generator().manual_seed(330)
    mask = torch.rand(2, 3, nb * 2, generator=gen) < density
    sizes = torch.tensor([1, 7, 255, 256, 257, 600], dtype=torch.int32)
    cols = sizes.repeat((nb + 5) // 6)[:nb]
    cols = torch.stack((cols, cols.flip(0))).repeat_interleave(2, dim=1)
    rows = torch.full((2, 3), 8, dtype=torch.int32)
    wrapper = flashinfer.sparse.VariableBlockSparseAttentionWrapper(
        torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
    )

    def plan(device, dtype):
        wrapper.plan(
            mask.to(device=device, dtype=dtype)[:, :, ::2],
            rows.to(device),
            cols.to(device)[:, ::2],
            2,
            2,
            128,
        )
        return wrapper._paged_kv_indptr_buf, wrapper._paged_kv_indices_buf

    expected = plan("cpu", torch.bool)
    for dtype in (torch.bool, torch.int32):
        actual = plan("cuda", dtype)
        for ref, out in zip(expected, actual, strict=True):
            assert out.dtype == torch.int32
            assert torch.equal(ref, out)


@parametrize_product(
    {
        "num_qo_heads": [1, 4, 16],
        "num_kv_heads": [1, 4, 16],
        "head_dim": [64, 128],
        "seq_len": [256, 4096, 8192],
        "num_blocks_row": [10, 20],
        "num_blocks_col": [50, 100],
        "block_density": [0.2, 0.7, 0.9],
    },
    regular=valid_pairwise_product_cases(lambda row: row[0] % row[1] == 0),
)
def test_variable_block_sparse_attention_wrapper(
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    num_blocks_row: int,
    num_blocks_col: int,
    block_density: float,
):
    if num_qo_heads % num_kv_heads != 0:
        pytest.skip("num_qo_heads must be divisible by num_kv_heads")
    if seq_len // num_blocks_row < 1:
        pytest.skip("seq_len must be greater than num_blocks_row")
    if seq_len // num_blocks_col < 1:
        pytest.skip("seq_len must be greater than num_blocks_col")

    set_seed(330)

    def random_partition_batch(
        seq_len: int,
        num_blocks: int,
        bsz: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.int32,
    ) -> torch.Tensor:
        assert seq_len >= num_blocks
        sizes = torch.empty((bsz, num_blocks), dtype=dtype, device=device)
        for i in range(bsz):
            cut_pts = torch.randperm(seq_len - 1, device=device)[: num_blocks - 1] + 1
            cut_pts, _ = torch.sort(cut_pts)
            row_sizes = torch.diff(
                torch.cat(
                    (
                        torch.tensor([0], device=device),
                        cut_pts,
                        torch.tensor([seq_len], device=device),
                    )
                )
            )
            sizes[i] = row_sizes

        assert sizes.min() >= 1
        assert sizes.max() <= seq_len
        assert torch.all(sizes.sum(dim=-1) == seq_len)

        return sizes.to(device=device)

    def _test_variable_block_sparse_attention(
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        block_mask_map: torch.Tensor,
        block_row_sz: torch.Tensor,
        block_col_sz: torch.Tensor,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.float16,
    ):
        # qkv: HND
        qo_len = block_row_sz.sum(dim=1)[0].item()
        kv_len = block_col_sz.sum(dim=1)[0].item()
        assert torch.all(block_col_sz.sum(dim=1) == block_col_sz.sum(dim=1)[0])
        assert torch.all(block_row_sz.sum(dim=1) == block_row_sz.sum(dim=1)[0])

        q = torch.randn(num_qo_heads, qo_len, head_dim, device=device, dtype=dtype)
        k = torch.randn(num_kv_heads, kv_len, head_dim, device=device, dtype=dtype)
        v = torch.randn(num_kv_heads, kv_len, head_dim, device=device, dtype=dtype)

        float_workspace_buffer = torch.empty(128 * 1024 * 1024, device=device)
        wrapper = flashinfer.sparse.VariableBlockSparseAttentionWrapper(
            float_workspace_buffer, backend="auto"
        )

        wrapper.plan(
            block_mask_map=block_mask_map,
            block_row_sz=block_row_sz,
            block_col_sz=block_col_sz,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_data_type=dtype,
        )

        o: torch.Tensor = wrapper.run(q, k, v)  # [num_qo_heads, qo_len, head_dim]
        o = o.reshape(num_kv_heads, -1, *o.shape[-2:])
        q = q.reshape(num_kv_heads, -1, *q.shape[-2:])
        for kv_head_idx in range(num_kv_heads):
            o_ref = _ref_attention(
                q[kv_head_idx],
                k[kv_head_idx : kv_head_idx + 1, :, :],
                v[kv_head_idx : kv_head_idx + 1, :, :],
                block_mask_map[kv_head_idx],
                block_row_sz[kv_head_idx],
                block_col_sz[kv_head_idx],
            )
            torch.testing.assert_close(o[kv_head_idx], o_ref, atol=1e-2, rtol=1e-2)

    block_row_sz = random_partition_batch(
        seq_len, num_blocks_row, num_kv_heads, device="cuda:0"
    )
    block_col_sz = random_partition_batch(
        seq_len, num_blocks_col, num_kv_heads, device="cuda:0"
    )
    block_mask_map = (
        torch.rand(num_kv_heads, num_blocks_row, num_blocks_col) > block_density
    ).to(device="cuda:0")

    _test_variable_block_sparse_attention(
        num_qo_heads,
        num_kv_heads,
        head_dim,
        block_mask_map,
        block_row_sz,
        block_col_sz,
    )


if __name__ == "__main__":
    # This test verifies the INT32_T overflow issue.
    for seq_len in [16 * 1024, 32 * 1024, 40 * 1024, 48 * 1024, 64 * 1024]:
        test_block_sparse_attention(128, 128, seq_len, seq_len, 1, 1, 128, False)
