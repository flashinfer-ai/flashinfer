import dataclasses
import math
import random
from typing import Literal
from unittest.mock import Mock

import pytest
import torch

import flashinfer.mla._core as mla_core
from flashinfer.mla import trtllm_batch_decode_sparse_mla_dsv4
from flashinfer.mla._core import get_trtllm_gen_fmha_module
from flashinfer.utils import (
    get_compute_capability,
    _get_trtllm_gen_multi_ctas_kv_counter_buffer,
)
from tests.attention.test_helpers.test_helpers import tensor_at_unmapped_boundary

WORKSPACE_SIZE = 128 * 1024 * 1024
DSV4_HEAD_DIM = 512
DSV4_SWA_TOPK = 128
TEST_SEED_BASE = 2026

DECODE_BATCH_SIZE = 3
DECODE_Q_LEN = 5
DECODE_SEQ_LEN_CASES = (
    (512, 1024, 128),
    (1024, 2048, 256),
)

PREFILL_BATCH_SIZE = 2
PREFILL_Q_LEN = 257
PREFILL_SEQ_LENS = (4096, 16 * 1024)

SWA_PAGE_SIZE = 256
C4_PAGE_SIZE = 64
C128_PAGE_SIZE = 2

QUERY_RANDOM_SCALE = 0.05
KV_RANDOM_SCALE = 0.05
SINK_RANDOM_SCALE = 0.05
SWA_KV_OFFSET = -0.20
COMPRESSED_KV_OFFSET = 0.25
TOPK_BATCH_VARIATION_DIVISOR = 16
TOPK_PER_QUERY_DECAY = 1

KVLayout = Literal["HND", "NHD"]
SparseCase = Literal["swa128", "swa128+topk4x", "swa128+topk128x"]
TopkLengthMode = Literal["none", "profile", "seqlen"]


@dataclasses.dataclass
class ExtraTestParamForDecode:
    b: int
    is_varlen: bool
    have_zero_seqlen_k: bool
    extra_s_k: int | None = None
    extra_topk: int | None = None
    block_size: int = SWA_PAGE_SIZE
    extra_block_size: int | None = None
    have_extra_topk_length: bool = False


@dataclasses.dataclass
class TestParam:
    __test__ = False

    s_q: int
    s_kv: int
    topk: int
    h_q: int = 128
    h_kv: int = 1
    d_qk: int = DSV4_HEAD_DIM
    d_v: int = DSV4_HEAD_DIM
    seed: int = -1
    check_correctness: bool = True
    is_all_indices_invalid: bool = False
    num_runs: int = 0
    have_attn_sink: bool = True
    have_topk_length: bool = False
    decode: ExtraTestParamForDecode | None = None
    dtype: torch.dtype = torch.bfloat16
    kv_layout: KVLayout = "HND"
    sparse_case: SparseCase = "swa128"

    @property
    def id(self) -> str:
        assert self.decode is not None
        dtype_name = "bf16" if self.dtype == torch.bfloat16 else "fp8"
        q_mode = "varq" if self.decode.is_varlen else "denseq"
        return (
            f"{self.sparse_case}-{q_mode}-b{self.decode.b}-h{self.h_q}-q{self.s_q}-"
            f"kv{self.s_kv}-{dtype_name}-{self.kv_layout}"
        )


@dataclasses.dataclass
class RawTestParamForDecode:
    """FlashMLA-style flattened decode testcase parameters.

    The dtype and kv_layout fields are FlashInfer-only extensions. DSv4
    FlashInfer sparse MLA supports BF16 and per-tensor FP8 E4M3, so these tests
    intentionally do not use FlashMLA's block-wise FP8 cache recipe.
    """

    b: int
    h_q: int
    s_q: int
    h_kv: int
    s_kv: int
    is_varlen: bool
    topk: int
    is_all_indices_invalid: bool = False
    have_zero_seqlen_k: bool = False
    have_topk_length: bool = False
    enable_attn_sink: bool = True
    extra_s_k: int | None = None
    extra_topk: int | None = None
    block_size: int = SWA_PAGE_SIZE
    extra_block_size: int | None = None
    have_extra_topk_length: bool = False
    d_qk: int = DSV4_HEAD_DIM
    d_v: int = DSV4_HEAD_DIM
    check_correctness: bool = True
    num_runs: int = 0
    seed: int = -1
    dtype: torch.dtype = torch.bfloat16
    kv_layout: KVLayout = "HND"
    sparse_case: SparseCase = "swa128"

    def to_test_param(self) -> TestParam:
        return TestParam(
            self.s_q,
            self.s_kv,
            self.topk,
            self.h_q,
            self.h_kv,
            self.d_qk,
            self.d_v,
            self.seed,
            self.check_correctness,
            self.is_all_indices_invalid,
            self.num_runs,
            self.enable_attn_sink,
            self.have_topk_length,
            decode=ExtraTestParamForDecode(
                self.b,
                self.is_varlen,
                self.have_zero_seqlen_k,
                self.extra_s_k,
                self.extra_topk,
                self.block_size,
                self.extra_block_size,
                self.have_extra_topk_length,
            ),
            dtype=self.dtype,
            kv_layout=self.kv_layout,
            sparse_case=self.sparse_case,
        )


@dataclasses.dataclass
class KVScope:
    t: TestParam
    cache_seqlens: torch.Tensor
    block_table: torch.Tensor
    blocked_k: torch.Tensor
    abs_indices: torch.Tensor
    indices_in_kvcache: torch.Tensor
    topk_length: torch.Tensor | None

    def get_kvcache_for_flashinfer(
        self, kv_layout: KVLayout, page_stride_padding_elements: int = 0
    ) -> torch.Tensor:
        if kv_layout == "HND":
            kv_cache = self.blocked_k.transpose(1, 2).contiguous()
        else:
            kv_cache = self.blocked_k.contiguous()
        if page_stride_padding_elements == 0:
            return kv_cache

        strides = list(kv_cache.stride())
        strides[0] += page_stride_padding_elements
        storage_size = 1 + sum(
            (size - 1) * stride
            for size, stride in zip(kv_cache.shape, strides, strict=True)
        )
        backing = torch.full(
            (storage_size,),
            7.0,
            dtype=kv_cache.dtype,
            device=kv_cache.device,
        )
        return torch.as_strided(backing, kv_cache.shape, strides).copy_(kv_cache)


@dataclasses.dataclass
class TestcaseForDecode:
    __test__ = False

    p: TestParam
    q: torch.Tensor
    attn_sink: torch.Tensor | None
    sm_scale: float
    kv_scope: KVScope
    extra_kv_scope: KVScope | None
    q_lens: torch.Tensor
    valid_q: torch.Tensor
    workspace_buffer: torch.Tensor


def _round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def _c4_topk(h_q: int) -> int:
    return 512 if h_q == 64 else 1024


def gen_testcase() -> tuple[RawTestParamForDecode, ...]:
    cases: list[RawTestParamForDecode] = []
    seed = TEST_SEED_BASE

    def add_case(**kwargs) -> None:
        nonlocal seed
        cases.append(RawTestParamForDecode(seed=seed, **kwargs))
        seed += 1

    for h_q in (64, 128):
        c4_topk = _c4_topk(h_q)
        for swa_seq_len, c4_seq_len, c128_seq_len in DECODE_SEQ_LEN_CASES:
            c128_topk = _round_up(
                c128_seq_len + (DECODE_BATCH_SIZE - 1) * C128_PAGE_SIZE, 4
            )
            for dtype in (torch.bfloat16, torch.float8_e4m3fn):
                for kv_layout in ("HND", "NHD"):
                    add_case(
                        b=DECODE_BATCH_SIZE,
                        h_q=h_q,
                        s_q=DECODE_Q_LEN,
                        h_kv=1,
                        s_kv=swa_seq_len,
                        is_varlen=True,
                        topk=DSV4_SWA_TOPK,
                        block_size=SWA_PAGE_SIZE,
                        dtype=dtype,
                        kv_layout=kv_layout,
                        sparse_case="swa128",
                    )
                    add_case(
                        b=DECODE_BATCH_SIZE,
                        h_q=h_q,
                        s_q=DECODE_Q_LEN,
                        h_kv=1,
                        s_kv=swa_seq_len,
                        is_varlen=True,
                        topk=DSV4_SWA_TOPK,
                        extra_s_k=c4_seq_len,
                        extra_topk=c4_topk,
                        block_size=SWA_PAGE_SIZE,
                        extra_block_size=C4_PAGE_SIZE,
                        have_extra_topk_length=True,
                        dtype=dtype,
                        kv_layout=kv_layout,
                        sparse_case="swa128+topk4x",
                    )
                    add_case(
                        b=DECODE_BATCH_SIZE,
                        h_q=h_q,
                        s_q=DECODE_Q_LEN,
                        h_kv=1,
                        s_kv=swa_seq_len,
                        is_varlen=True,
                        topk=DSV4_SWA_TOPK,
                        extra_s_k=c128_seq_len,
                        extra_topk=c128_topk,
                        block_size=SWA_PAGE_SIZE,
                        extra_block_size=C128_PAGE_SIZE,
                        have_extra_topk_length=True,
                        dtype=dtype,
                        kv_layout=kv_layout,
                        sparse_case="swa128+topk128x",
                    )

    # Smaller head counts use the sparse MLA small-head kernel selection path.
    swa_seq_len, c4_seq_len, c128_seq_len = DECODE_SEQ_LEN_CASES[0]
    c128_topk = _round_up(c128_seq_len + (DECODE_BATCH_SIZE - 1) * C128_PAGE_SIZE, 4)
    for h_q in (8, 16, 32):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            for kv_layout in ("HND", "NHD"):
                add_case(
                    b=DECODE_BATCH_SIZE,
                    h_q=h_q,
                    s_q=DECODE_Q_LEN,
                    h_kv=1,
                    s_kv=swa_seq_len,
                    is_varlen=True,
                    topk=DSV4_SWA_TOPK,
                    block_size=SWA_PAGE_SIZE,
                    dtype=dtype,
                    kv_layout=kv_layout,
                    sparse_case="swa128",
                )
                add_case(
                    b=DECODE_BATCH_SIZE,
                    h_q=h_q,
                    s_q=DECODE_Q_LEN,
                    h_kv=1,
                    s_kv=swa_seq_len,
                    is_varlen=True,
                    topk=DSV4_SWA_TOPK,
                    extra_s_k=c4_seq_len,
                    extra_topk=h_q * 8,
                    block_size=SWA_PAGE_SIZE,
                    extra_block_size=C4_PAGE_SIZE,
                    have_extra_topk_length=True,
                    dtype=dtype,
                    kv_layout=kv_layout,
                    sparse_case="swa128+topk4x",
                )
                add_case(
                    b=DECODE_BATCH_SIZE,
                    h_q=h_q,
                    s_q=DECODE_Q_LEN,
                    h_kv=1,
                    s_kv=swa_seq_len,
                    is_varlen=True,
                    topk=DSV4_SWA_TOPK,
                    extra_s_k=c128_seq_len,
                    extra_topk=c128_topk,
                    block_size=SWA_PAGE_SIZE,
                    extra_block_size=C128_PAGE_SIZE,
                    have_extra_topk_length=True,
                    dtype=dtype,
                    kv_layout=kv_layout,
                    sparse_case="swa128+topk128x",
                )

    # Guard seq_lens-driven SWA masking. With q_len == kv_len == 128, early
    # query tokens have fewer than 128 valid SWA entries, so the kernel must use
    # real seq_lens instead of treating every SWA tile as full.
    add_case(
        b=1,
        h_q=64,
        s_q=DSV4_SWA_TOPK,
        h_kv=1,
        s_kv=DSV4_SWA_TOPK,
        is_varlen=True,
        topk=DSV4_SWA_TOPK,
        block_size=SWA_PAGE_SIZE,
        dtype=torch.bfloat16,
        kv_layout="HND",
        sparse_case="swa128",
    )
    add_case(
        b=2,
        h_q=64,
        s_q=DECODE_Q_LEN,
        h_kv=1,
        s_kv=DECODE_SEQ_LEN_CASES[0][0],
        is_varlen=False,
        topk=DSV4_SWA_TOPK,
        extra_s_k=DECODE_SEQ_LEN_CASES[0][1],
        extra_topk=_c4_topk(64),
        block_size=SWA_PAGE_SIZE,
        extra_block_size=C4_PAGE_SIZE,
        have_extra_topk_length=True,
        dtype=torch.bfloat16,
        kv_layout="HND",
        sparse_case="swa128+topk4x",
    )

    # The DSv4 decode kernels are also used for prefill-style varlen Q. These
    # mirror the FlashMLA MODEL1 production rows, with larger Q and 16K KV.
    for prefill_seq_len in PREFILL_SEQ_LENS:
        for h_q in (64, 128):
            for dtype in (torch.bfloat16, torch.float8_e4m3fn):
                add_case(
                    b=PREFILL_BATCH_SIZE,
                    h_q=h_q,
                    s_q=PREFILL_Q_LEN,
                    h_kv=1,
                    s_kv=prefill_seq_len,
                    is_varlen=True,
                    topk=DSV4_SWA_TOPK,
                    extra_s_k=prefill_seq_len,
                    extra_topk=_c4_topk(h_q),
                    block_size=SWA_PAGE_SIZE,
                    extra_block_size=C4_PAGE_SIZE,
                    have_extra_topk_length=True,
                    dtype=dtype,
                    kv_layout="HND",
                    sparse_case="swa128+topk4x",
                )

    return tuple(cases)


TESTCASES = tuple(t.to_test_param() for t in gen_testcase())


def _make_cum_seq_lens(lengths: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        (
            torch.zeros(1, dtype=torch.int32, device=lengths.device),
            lengths.cumsum(0, dtype=torch.int32),
        )
    )


def _make_q_lens(t: TestParam) -> torch.Tensor:
    assert t.decode is not None
    if not t.decode.is_varlen:
        return torch.full((t.decode.b,), t.s_q, dtype=torch.int32, device="cuda:0")
    min_len = max(1, (t.s_q + 1) // 2)
    return (
        torch.linspace(min_len, t.s_q, t.decode.b, dtype=torch.float32, device="cuda:0")
        .round()
        .to(torch.int32)
    )


def _num_pages(seq_lens: torch.Tensor, page_size: int) -> torch.Tensor:
    return torch.div(seq_lens + page_size - 1, page_size, rounding_mode="floor")


def _make_block_table(cache_seqlens: torch.Tensor, block_size: int) -> torch.Tensor:
    batch_size = cache_seqlens.numel()
    max_pages = int(_num_pages(cache_seqlens, block_size).max().item())
    block_table = torch.arange(
        batch_size * max_pages, dtype=torch.int32, device="cuda:0"
    ).view(batch_size, max_pages)
    return block_table.view(-1)[
        torch.randperm(block_table.numel(), device="cuda:0")
    ].view(batch_size, max_pages)


def _abs_indices2indices_in_kvcache(
    abs_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    indices = abs_indices.clone()
    valid = indices >= 0
    safe = indices.clamp_min(0)
    block_idx = torch.div(safe, block_size, rounding_mode="floor")
    block_offset = safe % block_size
    batch_ids = torch.arange(indices.shape[0], device=indices.device).view(-1, 1, 1)
    physical_blocks = block_table[batch_ids, block_idx]
    indices = physical_blocks * block_size + block_offset
    indices[~valid] = -1
    return indices.to(torch.int32)


def _make_kv_cache(
    num_blocks: int,
    block_size: int,
    h_kv: int,
    dtype: torch.dtype,
    value_offset: float,
) -> torch.Tensor:
    cache = torch.randn(
        (num_blocks, block_size, h_kv, DSV4_HEAD_DIM),
        dtype=torch.float32,
        device="cuda:0",
    )
    return cache.mul_(KV_RANDOM_SCALE).add_(value_offset).clamp_(-1.0, 1.0).to(dtype)


def _make_causal_abs_indices(
    cache_seqlens: torch.Tensor,
    q_lens: torch.Tensor,
    topk: int,
    max_q_len: int,
) -> torch.Tensor:
    indices = torch.empty(
        (cache_seqlens.numel(), max_q_len, topk),
        dtype=torch.int32,
        device="cuda:0",
    )
    for batch_idx in range(cache_seqlens.numel()):
        seq_len = int(cache_seqlens[batch_idx].item())
        q_len = int(q_lens[batch_idx].item())
        for q_idx in range(max_q_len):
            token_idx = seq_len - q_len + min(q_idx, q_len - 1)
            num_valid = min(topk, token_idx + 1)
            start = token_idx - num_valid + 1
            logical = torch.arange(
                start, start + num_valid, dtype=torch.int32, device="cuda:0"
            )
            indices[batch_idx, q_idx].fill_(-1)
            indices[batch_idx, q_idx, :num_valid] = logical
    return indices


def _randperm_batch(
    perm_range: torch.Tensor,
    perm_size: int,
    padding: int,
) -> torch.Tensor:
    batch_size = perm_range.numel()
    perm_range_max = max(int(perm_range.max().item()), perm_size)
    rand = torch.rand(
        batch_size,
        perm_range_max,
        dtype=torch.float32,
        device=perm_range.device,
    )
    rand[
        torch.arange(perm_range_max, device=perm_range.device).view(1, -1)
        >= perm_range.view(batch_size, 1)
    ] = float("-inf")
    res = rand.topk(perm_size, dim=-1, sorted=True).indices.to(torch.int32)
    res[res >= perm_range.view(batch_size, 1)] = padding
    return res


def _make_random_abs_indices(
    cache_seqlens: torch.Tensor,
    topk: int,
    max_q_len: int,
) -> torch.Tensor:
    perm_range = cache_seqlens.repeat_interleave(max_q_len)
    return _randperm_batch(perm_range, topk, -1).view(
        cache_seqlens.numel(), max_q_len, topk
    )


def _make_cache_seqlens(
    t: TestParam,
    s_k: int,
    block_size: int,
    q_lens: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    assert t.decode is not None
    base_len = max(s_k, topk, int(q_lens.max().item()))
    cache_seqlens = base_len + block_size * torch.arange(
        t.decode.b, dtype=torch.int32, device="cuda:0"
    )
    if t.decode.have_zero_seqlen_k:
        cache_seqlens[::2] = 0
    return cache_seqlens.contiguous()


def _make_topk_length(
    cache_seqlens: torch.Tensor,
    topk: int,
    max_q_len: int,
    mode: TopkLengthMode,
) -> torch.Tensor | None:
    if mode == "none":
        return None
    if mode == "seqlen":
        return cache_seqlens.view(-1, 1).expand(-1, max_q_len).clamp(max=topk)

    batch_delta = max(1, topk // TOPK_BATCH_VARIATION_DIVISOR)
    base_topk = topk - batch_delta * torch.arange(
        cache_seqlens.numel(), dtype=torch.int32, device="cuda:0"
    )
    q_positions = torch.arange(max_q_len, dtype=torch.int32, device="cuda:0")
    lens = base_topk.view(-1, 1) - TOPK_PER_QUERY_DECAY * q_positions.view(1, -1)
    return lens.clamp(min=1, max=topk).contiguous()


def _topk_length_for_flashinfer(
    topk_length: torch.Tensor,
    valid_q: torch.Tensor,
) -> torch.Tensor:
    if topk_length.ndim == 1:
        topk_length = topk_length.view(-1, 1).expand_as(valid_q)
    return topk_length[valid_q].contiguous()


def _topk_length_for_ref(
    topk_length: torch.Tensor,
    batch_size: int,
    max_q_len: int,
) -> torch.Tensor:
    if topk_length.ndim == 1:
        return topk_length.view(batch_size, 1, 1)
    return topk_length.view(batch_size, max_q_len, 1)


def generate_one_k_scope(
    t: TestParam,
    q_lens: torch.Tensor,
    s_k: int,
    block_size: int,
    topk: int,
    value_offset: float,
    topk_length_mode: TopkLengthMode,
    random_indices: bool,
) -> KVScope:
    assert t.decode is not None
    cache_seqlens = _make_cache_seqlens(t, s_k, block_size, q_lens, topk)
    block_table = _make_block_table(cache_seqlens, block_size)
    blocked_k = _make_kv_cache(
        block_table.numel(), block_size, t.h_kv, t.dtype, value_offset
    )
    if random_indices:
        abs_indices = _make_random_abs_indices(cache_seqlens, topk, t.s_q)
    else:
        abs_indices = _make_causal_abs_indices(cache_seqlens, q_lens, topk, t.s_q)
    if t.is_all_indices_invalid:
        abs_indices.fill_(-1)
    indices_in_kvcache = _abs_indices2indices_in_kvcache(
        abs_indices, block_table, block_size
    )
    topk_length = _make_topk_length(cache_seqlens, topk, t.s_q, topk_length_mode)
    return KVScope(
        t,
        cache_seqlens,
        block_table,
        blocked_k,
        abs_indices,
        indices_in_kvcache,
        topk_length,
    )


def generate_testcase_for_decode(t: TestParam) -> TestcaseForDecode:
    random.seed(t.seed)
    torch.manual_seed(t.seed)
    torch.cuda.manual_seed_all(t.seed)

    assert t.h_q % t.h_kv == 0
    assert t.h_kv == 1
    assert t.decode is not None
    assert t.d_qk == DSV4_HEAD_DIM and t.d_v == DSV4_HEAD_DIM
    assert t.topk == DSV4_SWA_TOPK
    assert t.dtype in (torch.bfloat16, torch.float8_e4m3fn)

    q = torch.randn(
        (t.decode.b, t.s_q, t.h_q, t.d_qk),
        dtype=torch.float32,
        device="cuda:0",
    )
    q = q.mul_(QUERY_RANDOM_SCALE).clamp_(min=-1.0, max=1.0).to(t.dtype)

    q_lens = _make_q_lens(t)
    valid_q = torch.arange(t.s_q, device="cuda:0").view(1, t.s_q) < q_lens.view(
        t.decode.b, 1
    )

    attn_sink = None
    if t.have_attn_sink:
        attn_sink = (
            torch.randn((t.h_q,), dtype=torch.float32, device="cuda:0")
            * SINK_RANDOM_SCALE
        )

    kv_scope0 = generate_one_k_scope(
        t,
        q_lens,
        t.s_kv,
        t.decode.block_size,
        t.topk,
        SWA_KV_OFFSET,
        "none",
        False,
    )

    kv_scope1 = None
    if t.decode.extra_topk is not None:
        assert t.decode.extra_s_k is not None
        assert t.decode.extra_block_size is not None
        topk_length_mode: TopkLengthMode = (
            "seqlen" if t.decode.extra_block_size == C128_PAGE_SIZE else "profile"
        )
        kv_scope1 = generate_one_k_scope(
            t,
            q_lens,
            t.decode.extra_s_k,
            t.decode.extra_block_size,
            t.decode.extra_topk,
            COMPRESSED_KV_OFFSET,
            topk_length_mode,
            True,
        )

    return TestcaseForDecode(
        t,
        q,
        attn_sink,
        t.d_qk**-0.55,
        kv_scope0,
        kv_scope1,
        q_lens,
        valid_q,
        torch.zeros(WORKSPACE_SIZE, dtype=torch.int8, device="cuda:0"),
    )


def _scale_for_flashinfer(t: TestParam, value: float) -> float | torch.Tensor:
    if t.dtype == torch.float8_e4m3fn:
        return torch.tensor([value], dtype=torch.float32, device="cuda:0")
    return value


def _remap_indices_to_storage_offsets(
    indices: torch.Tensor, page_size: int, padding: int
) -> torch.Tensor:
    remapped = indices.clone()
    valid = remapped >= 0
    page_span = page_size + padding // DSV4_HEAD_DIM
    remapped[valid] = (
        torch.div(remapped[valid], page_size, rounding_mode="floor") * page_span
        + remapped[valid] % page_size
    )
    return remapped


def run_flashinfer_decode(
    t: TestParam,
    testcase: TestcaseForDecode,
    *,
    swa_page_stride_padding_elements: int = 0,
    compressed_page_stride_padding_elements: int = 0,
    sparse_indices_are_storage_offsets: bool | None = None,
    remapped_sparse_indices_buffer: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    assert t.decode is not None
    swa_indices = testcase.kv_scope.indices_in_kvcache[testcase.valid_q].contiguous()
    swa_kv_cache = testcase.kv_scope.get_kvcache_for_flashinfer(
        t.kv_layout, swa_page_stride_padding_elements
    )
    if testcase.extra_kv_scope is not None:
        assert testcase.extra_kv_scope.topk_length is not None
        compressed_kv_cache = testcase.extra_kv_scope.get_kvcache_for_flashinfer(
            t.kv_layout, compressed_page_stride_padding_elements
        )
        compressed_indices = testcase.extra_kv_scope.indices_in_kvcache[
            testcase.valid_q
        ].contiguous()
        sparse_topk_lens = (
            _topk_length_for_flashinfer(
                testcase.extra_kv_scope.topk_length, testcase.valid_q
            )
            + DSV4_SWA_TOPK
        ).contiguous()
    else:
        compressed_kv_cache = swa_kv_cache
        compressed_indices = swa_indices.new_empty((swa_indices.size(0), 0))
        sparse_topk_lens = swa_indices.new_full((swa_indices.size(0),), DSV4_SWA_TOPK)
    sparse_indices = torch.cat((swa_indices, compressed_indices), dim=-1).contiguous()
    if sparse_indices_are_storage_offsets:
        sparse_indices = sparse_indices.clone()
        segments = [
            (
                sparse_indices[:, :DSV4_SWA_TOPK],
                t.decode.block_size,
                swa_page_stride_padding_elements,
            )
        ]
        if compressed_indices.numel() > 0:
            assert t.decode.extra_block_size is not None
            segments.append(
                (
                    sparse_indices[:, DSV4_SWA_TOPK:],
                    t.decode.extra_block_size,
                    compressed_page_stride_padding_elements,
                )
            )
        for indices, page_size, padding in segments:
            indices.copy_(
                _remap_indices_to_storage_offsets(indices, page_size, padding)
            )
    if t.decode.is_varlen:
        query = testcase.q[testcase.valid_q].contiguous()
        cum_seq_lens_q = _make_cum_seq_lens(testcase.q_lens)
        max_q_len = t.s_q
    else:
        query = testcase.q.contiguous()
        cum_seq_lens_q = None
        max_q_len = None

    try:
        return trtllm_batch_decode_sparse_mla_dsv4(
            query=query,
            swa_kv_cache=swa_kv_cache,
            workspace_buffer=testcase.workspace_buffer,
            sparse_indices=sparse_indices,
            compressed_kv_cache=compressed_kv_cache,
            sparse_topk_lens=sparse_topk_lens,
            seq_lens=testcase.kv_scope.cache_seqlens,
            bmm1_scale=_scale_for_flashinfer(t, testcase.sm_scale),
            bmm2_scale=_scale_for_flashinfer(t, 1.0),
            sinks=testcase.attn_sink,
            kv_layout=t.kv_layout,
            cum_seq_lens_q=cum_seq_lens_q,
            max_q_len=max_q_len,
            enable_pdl=False,
            backend="trtllm-gen",
            out=out,
            remapped_sparse_indices_buffer=remapped_sparse_indices_buffer,
            sparse_indices_are_storage_offsets=sparse_indices_are_storage_offsets,
        )
    except RuntimeError as err:
        err_msg = str(err)
        if (
            "trtllm_paged_attention_decode_sparse_mla_dsv4 is not available" in err_msg
            or "Missing TRTLLM-GEN kernel (decode)" in err_msg
        ):
            pytest.skip("DeepSeek V4 sparse MLA TRTLLM-GEN cubins are not available")
        if (
            "Ninja build failed" in err_msg
            and "trtllm_fmha_kernel_launcher.cu" in err_msg
            and "missing and no known rule" in err_msg
        ):
            pytest.skip("TRTLLM-GEN JIT launcher sources are not available")
        raise


def ref_sparse_attn_decode(
    p: TestParam,
    t: TestcaseForDecode,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert p.h_kv == 1
    assert p.decode is not None
    batch_size = p.decode.b

    def process_kv_scope(kv_scope: KVScope) -> tuple[torch.Tensor, torch.Tensor]:
        topk = kv_scope.indices_in_kvcache.size(-1)
        indices_fixed = kv_scope.indices_in_kvcache.clamp_min(0)
        flat_kv = kv_scope.blocked_k.view(-1, p.d_qk).float()
        gathered_kv = flat_kv.index_select(0, indices_fixed.view(-1).long()).view(
            batch_size, p.s_q, topk, p.d_qk
        )
        invalid_mask = kv_scope.indices_in_kvcache == -1
        if kv_scope.topk_length is not None:
            lens = _topk_length_for_ref(kv_scope.topk_length, batch_size, p.s_q)
            invalid_mask |= (
                torch.arange(0, topk, device=t.q.device).view(1, 1, topk) >= lens
            )
        return gathered_kv, invalid_mask

    gathered_kv, invalid_mask = process_kv_scope(t.kv_scope)
    if t.extra_kv_scope is not None:
        gathered_kv1, invalid_mask1 = process_kv_scope(t.extra_kv_scope)
        gathered_kv = torch.cat([gathered_kv, gathered_kv1], dim=2)
        invalid_mask = torch.cat([invalid_mask, invalid_mask1], dim=2)

    gathered_kv = gathered_kv.view(batch_size * p.s_q, -1, p.d_qk).float()
    q = t.q.float().view(batch_size * p.s_q, p.h_q, p.d_qk)
    attn_weight = q @ gathered_kv.transpose(-1, -2)
    attn_weight *= t.sm_scale
    attn_weight[
        invalid_mask.view(batch_size * p.s_q, 1, -1).broadcast_to(
            batch_size * p.s_q, p.h_q, invalid_mask.size(-1)
        )
    ] = float("-inf")
    lse = attn_weight.logsumexp(dim=-1)
    attn_weight = torch.exp(attn_weight - lse.unsqueeze(-1))
    output = attn_weight @ gathered_kv[..., : p.d_v]
    output = output.view(batch_size, p.s_q, p.h_q, p.d_v)
    lse = lse.view(batch_size, p.s_q, p.h_q)

    if t.attn_sink is not None:
        sink_scale = 1.0 / (1.0 + torch.exp(t.attn_sink.view(1, 1, p.h_q) - lse))
        sink_scale = torch.where(
            torch.isfinite(sink_scale), sink_scale, torch.zeros_like(sink_scale)
        )
        output *= sink_scale.unsqueeze(-1)

    lonely_q_mask = lse == float("-inf")
    output[lonely_q_mask.unsqueeze(-1).broadcast_to(output.shape)] = 0.0
    lse[lonely_q_mask] = float("+inf")
    return output.to(torch.bfloat16), lse.transpose(1, 2)


def _assert_close(out: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> None:
    assert out.shape == ref.shape
    assert out.dtype == torch.bfloat16
    assert not torch.isnan(out).any()
    if dtype == torch.float8_e4m3fn:
        torch.testing.assert_close(out.float(), ref.float(), rtol=1e-1, atol=1e-1)
    else:
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=8e-4)


def _skip_unless_sm100_or_sm103_or_sm107() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for TRTLLM-GEN sparse MLA tests")
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip(
            "TRTLLM-GEN DeepSeek V4 sparse MLA requires SM100/SM103/SM107, "
            f"got SM{compute_capability[0]}{compute_capability[1]}"
        )


def _strided_validation_pool(page_size: int, padding: int) -> torch.Tensor:
    num_pages = 2
    page_stride = page_size * DSV4_HEAD_DIM + padding
    backing = torch.empty(
        (num_pages - 1) * page_stride + page_size * DSV4_HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
    )
    return torch.as_strided(
        backing,
        (num_pages, 1, page_size, DSV4_HEAD_DIM),
        (page_stride, page_size * DSV4_HEAD_DIM, DSV4_HEAD_DIM, 1),
    )


@torch.inference_mode()
def test_trtllm_gen_sparse_mla_rejects_remap_buffer_on_other_device() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for TRTLLM-GEN FFI validation")

    query = torch.empty((1, 8, DSV4_HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    sparse_indices = torch.zeros((1, DSV4_SWA_TOPK), dtype=torch.int32, device="cuda")
    op = get_trtllm_gen_fmha_module()
    with pytest.raises(RuntimeError, match="same device as query"):
        op.trtllm_paged_attention_decode_sparse_mla_dsv4(
            torch.empty_like(query),
            query,
            _strided_validation_pool(C4_PAGE_SIZE, 1024),
            _strided_validation_pool(SWA_PAGE_SIZE, 512),
            torch.empty(1, dtype=torch.uint8, device="cuda"),
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            sparse_indices,
            torch.empty(sparse_indices.shape, dtype=torch.int32, device="cpu"),
            False,
            torch.tensor([SWA_PAGE_SIZE], dtype=torch.int32, device="cuda"),
            torch.tensor([DSV4_SWA_TOPK], dtype=torch.int32, device="cuda"),
            1.0,
            1.0,
            1,
            1,
            1,
            False,
            1,
            None,
            None,
            None,
            None,
        )


@pytest.mark.parametrize(
    "remap_storage_offset", (0, 1), ids=("exact-alias", "shifted-overlap")
)
@torch.inference_mode()
def test_trtllm_gen_sparse_mla_rejects_aliasing_remap_buffer(
    monkeypatch, remap_storage_offset: int
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for TRTLLM-GEN input validation")
    monkeypatch.setattr(
        "flashinfer.mla._core.get_compute_capability", lambda _device: (10, 0)
    )

    index_storage = torch.zeros(
        DSV4_SWA_TOPK + remap_storage_offset, dtype=torch.int32, device="cuda"
    )
    sparse_indices = index_storage[:DSV4_SWA_TOPK].view(1, DSV4_SWA_TOPK)
    remapped_sparse_indices = index_storage[
        remap_storage_offset : remap_storage_offset + DSV4_SWA_TOPK
    ].view(1, DSV4_SWA_TOPK)
    with pytest.raises(ValueError, match="must not share storage"):
        trtllm_batch_decode_sparse_mla_dsv4(
            query=torch.empty(
                (1, 1, 8, DSV4_HEAD_DIM), dtype=torch.bfloat16, device="cuda"
            ),
            swa_kv_cache=_strided_validation_pool(SWA_PAGE_SIZE, 512),
            workspace_buffer=torch.empty(1, dtype=torch.uint8, device="cuda"),
            sparse_indices=sparse_indices,
            compressed_kv_cache=_strided_validation_pool(C4_PAGE_SIZE, 1024),
            sparse_topk_lens=torch.tensor(
                [DSV4_SWA_TOPK], dtype=torch.int32, device="cuda"
            ),
            seq_lens=torch.tensor([SWA_PAGE_SIZE], dtype=torch.int32, device="cuda"),
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            backend="trtllm-gen",
            remapped_sparse_indices_buffer=remapped_sparse_indices,
            sparse_indices_are_storage_offsets=False,
        )


@pytest.mark.parametrize("p", TESTCASES, ids=lambda p: p.id)
@torch.inference_mode()
def test_trtllm_gen_sparse_mla_dsv4(p: TestParam) -> None:
    _skip_unless_sm100_or_sm103_or_sm107()
    testcase = generate_testcase_for_decode(p)
    out_ans = run_flashinfer_decode(p, testcase)
    out_ref, _ = ref_sparse_attn_decode(p, testcase)
    if p.decode is not None and p.decode.is_varlen:
        out_ref = out_ref[testcase.valid_q]
    _assert_close(out_ans, out_ref, p.dtype)


@pytest.mark.parametrize("enable_pdl", (False, True))
@pytest.mark.parametrize(
    "dtype", (torch.bfloat16, torch.float8_e4m3fn), ids=("bf16", "fp8")
)
# Token counts at which the decode kernel splits the KV and runs the separate reduction kernel.
# max_q_len > 1 groups the tokens into requests of max_q_len, max_q_len - 1, ..., 1 tokens.
@pytest.mark.parametrize(
    ("num_heads", "num_tokens", "max_q_len"),
    (
        (64, 8, 1),
        (64, 48, 1),
        (64, 72, 1),
        (128, 4, 1),
        (128, 16, 1),
        (64, 24, 4),
        (128, 10, 4),
    ),
)
@torch.inference_mode()
def test_trtllm_gen_sparse_mla_dsv4_split_kv_attention_sinks(
    num_heads: int,
    num_tokens: int,
    max_q_len: int,
    dtype: torch.dtype,
    enable_pdl: bool,
) -> None:
    """Split-KV decode where the attention sinks hold a large share of the softmax mass.

    In the tests above the sinks are near 0, so their softmax weight (~0.3%) is far below the
    tolerances. Here the sink weights span ~1% to ~95% and differ a lot between neighboring
    heads, and the scores vary enough that the per-split maxima differ. A sink term computed for
    the wrong row or head, with the wrong max, or dropped by the split-KV reduction fails the
    check. Each token reads a different number of entries, so rows reduce different split counts.
    """
    _skip_unless_sm100_or_sm103_or_sm107()
    torch.manual_seed(TEST_SEED_BASE + 7 * num_tokens + num_heads + 1000 * max_q_len)
    device = torch.device("cuda")
    compressed_topk = _c4_topk(num_heads)
    num_swa_tokens, num_compressed_tokens = 4096, 16384

    def make_cache(num_cache_tokens: int, page_size: int) -> torch.Tensor:
        return torch.randn(
            (num_cache_tokens // page_size, 1, page_size, DSV4_HEAD_DIM), device=device
        ).to(dtype)

    swa_kv_cache = make_cache(num_swa_tokens, SWA_PAGE_SIZE)
    compressed_kv_cache = make_cache(num_compressed_tokens, C4_PAGE_SIZE)
    query = torch.randn((num_tokens, 1, num_heads, DSV4_HEAD_DIM), device=device).to(
        dtype
    )
    swa_indices = torch.randint(
        0, num_swa_tokens, (num_tokens, DSV4_SWA_TOPK), device=device
    )
    compressed_indices = torch.randint(
        0, num_compressed_tokens, (num_tokens, compressed_topk), device=device
    )
    num_compressed = torch.randint(1, compressed_topk + 1, (num_tokens,), device=device)
    is_padding = torch.arange(compressed_topk, device=device) >= num_compressed[:, None]
    compressed_indices[is_padding] = -1
    sparse_indices = torch.cat((swa_indices, compressed_indices), dim=1).int()
    sparse_topk_lens = (DSV4_SWA_TOPK + num_compressed).int()
    varlen_kwargs = {}
    if max_q_len == 1:
        seq_lens = torch.full(
            (num_tokens,), num_swa_tokens, dtype=torch.int32, device=device
        )
    else:
        q_lens: list[int] = []
        while sum(q_lens) < num_tokens:
            q_len = max_q_len - len(q_lens) % max_q_len
            q_lens.append(min(q_len, num_tokens - sum(q_lens)))
        seq_lens = torch.full(
            (len(q_lens),), num_swa_tokens, dtype=torch.int32, device=device
        )
        varlen_kwargs = dict(
            cum_seq_lens_q=_make_cum_seq_lens(
                torch.tensor(q_lens, dtype=torch.int32, device=device)
            ),
            max_q_len=max_q_len,
        )
        query = query.view(num_tokens, num_heads, DSV4_HEAD_DIM)
    # The scores have a standard deviation of ~1.5, so a row's log-sum-exp is ~6-8.
    sm_scale = 1.5 / math.sqrt(DSV4_HEAD_DIM)
    sinks = (6.8 + torch.linspace(-4.0, 3.0, num_heads, device=device))[
        torch.randperm(num_heads, device=device)
    ]

    out = trtllm_batch_decode_sparse_mla_dsv4(
        query=query,
        swa_kv_cache=swa_kv_cache,
        workspace_buffer=torch.zeros(WORKSPACE_SIZE, dtype=torch.uint8, device=device),
        sparse_indices=sparse_indices,
        compressed_kv_cache=compressed_kv_cache,
        sparse_topk_lens=sparse_topk_lens,
        seq_lens=seq_lens,
        bmm1_scale=(
            torch.tensor([sm_scale], device=device)
            if dtype == torch.float8_e4m3fn
            else sm_scale
        ),
        sinks=sinks,
        enable_pdl=enable_pdl,
        backend="trtllm-gen",
        **varlen_kwargs,
    )

    kv = torch.cat(
        (
            swa_kv_cache.view(-1, DSV4_HEAD_DIM)[swa_indices],
            compressed_kv_cache.view(-1, DSV4_HEAD_DIM)[
                compressed_indices.clamp_min(0)
            ],
        ),
        dim=1,
    ).double()
    logits = torch.einsum(
        "thd,tkd->thk", query.view(num_tokens, num_heads, -1).double(), kv
    )
    logits *= sm_scale
    is_invalid = torch.arange(kv.size(1), device=device) >= sparse_topk_lens[:, None]
    logits.masked_fill_(is_invalid[:, None, :], float("-inf"))
    logits = torch.cat(
        (logits, sinks.double().view(1, num_heads, 1).expand(num_tokens, -1, 1)),
        dim=-1,
    )
    probs = torch.softmax(logits, dim=-1)[..., :-1]
    ref = torch.einsum("thk,tkd->thd", probs, kv)

    out = out.view(num_tokens, num_heads, DSV4_HEAD_DIM).double()
    assert torch.isfinite(out).all()
    # The FP8 kernels also quantize the softmax probabilities to E4M3.
    tolerance = 0.06 if dtype == torch.float8_e4m3fn else 0.02
    rel_l2 = ((out - ref).norm() / ref.norm()).item()
    assert rel_l2 <= tolerance, f"relative L2 error {rel_l2:.4f} > {tolerance}"


@pytest.mark.parametrize("kv_layout", ("HND", "NHD"))
@pytest.mark.parametrize(
    "dtype", (torch.bfloat16, torch.float8_e4m3fn), ids=("bf16", "fp8")
)
@pytest.mark.parametrize("sparse_indices_are_storage_offsets", (False, True))
@torch.inference_mode()
def test_trtllm_gen_sparse_mla_dsv4_strided_pages(
    kv_layout: KVLayout,
    dtype: torch.dtype,
    sparse_indices_are_storage_offsets: bool,
) -> None:
    _skip_unless_sm100_or_sm103_or_sm107()
    p = RawTestParamForDecode(
        b=2,
        h_q=64,
        s_q=1,
        h_kv=1,
        s_kv=512,
        is_varlen=False,
        topk=DSV4_SWA_TOPK,
        extra_s_k=1024,
        extra_topk=_c4_topk(64),
        block_size=SWA_PAGE_SIZE,
        extra_block_size=C4_PAGE_SIZE,
        seed=TEST_SEED_BASE + len(TESTCASES),
        dtype=dtype,
        kv_layout=kv_layout,
        sparse_case="swa128+topk4x",
    ).to_test_param()
    testcase = generate_testcase_for_decode(p)
    testcase.kv_scope.indices_in_kvcache[0, 0, 0] = -1
    assert testcase.extra_kv_scope is not None
    testcase.extra_kv_scope.indices_in_kvcache[0, 0, 0] = -1
    assert testcase.extra_kv_scope.topk_length is not None
    for batch_idx, topk_len in enumerate(
        testcase.extra_kv_scope.topk_length[:, 0].tolist()
    ):
        testcase.extra_kv_scope.indices_in_kvcache[batch_idx, 0, topk_len:] = -1
    assert torch.any(testcase.kv_scope.indices_in_kvcache >= p.decode.block_size)
    assert torch.any(
        testcase.extra_kv_scope.indices_in_kvcache >= p.decode.extra_block_size
    )
    out_ans = run_flashinfer_decode(
        p,
        testcase,
        swa_page_stride_padding_elements=512,
        compressed_page_stride_padding_elements=1024,
        sparse_indices_are_storage_offsets=sparse_indices_are_storage_offsets,
    )
    out_ref, _ = ref_sparse_attn_decode(p, testcase)
    _assert_close(out_ans, out_ref, p.dtype)


@torch.inference_mode()
def test_trtllm_gen_sparse_mla_dsv4_strided_pages_cuda_graph(monkeypatch) -> None:
    _skip_unless_sm100_or_sm103_or_sm107()
    monkeypatch.setenv("FLASHINFER_VALIDATE_INPUTS", "1")
    p = RawTestParamForDecode(
        b=2,
        h_q=64,
        s_q=3,
        h_kv=1,
        s_kv=512,
        is_varlen=True,
        topk=DSV4_SWA_TOPK,
        extra_s_k=1024,
        extra_topk=_c4_topk(64),
        block_size=SWA_PAGE_SIZE,
        extra_block_size=C4_PAGE_SIZE,
        seed=TEST_SEED_BASE + len(TESTCASES) + 1,
        dtype=torch.bfloat16,
        kv_layout="HND",
        sparse_case="swa128+topk4x",
    ).to_test_param()
    testcase = generate_testcase_for_decode(p)
    assert p.decode is not None
    assert p.decode.extra_topk is not None
    assert p.decode.extra_block_size is not None
    assert testcase.extra_kv_scope is not None
    assert testcase.extra_kv_scope.topk_length is not None
    num_queries = int(testcase.valid_q.sum().item())
    remapped_sparse_indices_buffer = torch.empty(
        (num_queries, DSV4_SWA_TOPK + p.decode.extra_topk),
        dtype=torch.int32,
        device="cuda:0",
    )
    out = torch.empty(
        (num_queries, p.h_q, p.d_v),
        dtype=torch.bfloat16,
        device="cuda:0",
    )

    with pytest.raises(
        ValueError,
        match="sparse_indices_are_storage_offsets must be set for strided KV pools",
    ):
        run_flashinfer_decode(
            p,
            testcase,
            swa_page_stride_padding_elements=512,
            compressed_page_stride_padding_elements=1024,
        )

    swa_indices = testcase.kv_scope.indices_in_kvcache[testcase.valid_q].contiguous()
    compressed_indices = testcase.extra_kv_scope.indices_in_kvcache[
        testcase.valid_q
    ].contiguous()
    sparse_indices = torch.cat((swa_indices, compressed_indices), dim=-1).contiguous()
    swa_kv_cache = testcase.kv_scope.get_kvcache_for_flashinfer(p.kv_layout, 512)
    compressed_kv_cache = testcase.extra_kv_scope.get_kvcache_for_flashinfer(
        p.kv_layout, 1024
    )
    sparse_topk_lens = (
        _topk_length_for_flashinfer(
            testcase.extra_kv_scope.topk_length, testcase.valid_q
        )
        + DSV4_SWA_TOPK
    ).contiguous()
    query = testcase.q[testcase.valid_q].contiguous()
    cum_seq_lens_q = _make_cum_seq_lens(testcase.q_lens)
    bmm1_scale = _scale_for_flashinfer(p, testcase.sm_scale)
    bmm2_scale = _scale_for_flashinfer(p, 1.0)

    out_ans = trtllm_batch_decode_sparse_mla_dsv4(
        query=query,
        swa_kv_cache=swa_kv_cache,
        workspace_buffer=testcase.workspace_buffer,
        sparse_indices=sparse_indices,
        compressed_kv_cache=compressed_kv_cache,
        sparse_topk_lens=sparse_topk_lens,
        seq_lens=testcase.kv_scope.cache_seqlens,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        sinks=testcase.attn_sink,
        kv_layout=p.kv_layout,
        cum_seq_lens_q=cum_seq_lens_q,
        max_q_len=p.s_q,
        enable_pdl=False,
        backend="trtllm-gen",
        out=out,
        remapped_sparse_indices_buffer=remapped_sparse_indices_buffer,
        sparse_indices_are_storage_offsets=False,
    )
    expected_indices = torch.cat(
        (
            _remap_indices_to_storage_offsets(swa_indices, SWA_PAGE_SIZE, 512),
            _remap_indices_to_storage_offsets(compressed_indices, C4_PAGE_SIZE, 1024),
        ),
        dim=-1,
    )
    torch.testing.assert_close(remapped_sparse_indices_buffer, expected_indices)
    out_ref, _ = ref_sparse_attn_decode(p, testcase)
    out_ref = out_ref[testcase.valid_q]
    _assert_close(out_ans, out_ref, p.dtype)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_ans = trtllm_batch_decode_sparse_mla_dsv4(
            query=query,
            swa_kv_cache=swa_kv_cache,
            workspace_buffer=testcase.workspace_buffer,
            sparse_indices=sparse_indices,
            compressed_kv_cache=compressed_kv_cache,
            sparse_topk_lens=sparse_topk_lens,
            seq_lens=testcase.kv_scope.cache_seqlens,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            sinks=testcase.attn_sink,
            kv_layout=p.kv_layout,
            cum_seq_lens_q=cum_seq_lens_q,
            max_q_len=p.s_q,
            enable_pdl=False,
            backend="trtllm-gen",
            out=out,
            sparse_indices_are_storage_offsets=False,
            remapped_sparse_indices_buffer=remapped_sparse_indices_buffer,
        )

    mutated_sparse_indices = sparse_indices.clone()
    mutated_sparse_indices[mutated_sparse_indices >= 0] = 0
    assert not torch.equal(sparse_indices, mutated_sparse_indices)
    sparse_indices.copy_(mutated_sparse_indices)
    testcase.kv_scope.indices_in_kvcache[testcase.valid_q] = sparse_indices[
        :, :DSV4_SWA_TOPK
    ]
    testcase.extra_kv_scope.indices_in_kvcache[testcase.valid_q] = sparse_indices[
        :, DSV4_SWA_TOPK:
    ]
    out.zero_()
    remapped_sparse_indices_buffer.fill_(-2)
    graph.replay()
    torch.cuda.synchronize()

    assert out_ans.data_ptr() == out.data_ptr()
    expected_indices = torch.cat(
        (
            _remap_indices_to_storage_offsets(
                sparse_indices[:, :DSV4_SWA_TOPK], SWA_PAGE_SIZE, 512
            ),
            _remap_indices_to_storage_offsets(
                sparse_indices[:, DSV4_SWA_TOPK:], C4_PAGE_SIZE, 1024
            ),
        ),
        dim=-1,
    )
    torch.testing.assert_close(remapped_sparse_indices_buffer, expected_indices)
    out_ref, _ = ref_sparse_attn_decode(p, testcase)
    out_ref = out_ref[testcase.valid_q]
    _assert_close(out_ans, out_ref, p.dtype)


@pytest.mark.parametrize("num_tokens", (1, 3, 4, 5))
def test_dsv4_rope_quant_output_layout(num_tokens):
    out, out_scale = mla_core._allocate_dsv4_rope_quant_outputs(
        num_tokens, 128, torch.device("cpu")
    )
    scale_buf_m = _round_up(num_tokens, 4)

    assert out.shape == (num_tokens, 16, 4096)
    assert out.dtype == torch.float8_e4m3fn
    assert out.stride() == (4096, num_tokens * 4096, 1)
    assert out_scale.shape == (num_tokens, 16, 8)
    assert out_scale.dtype == torch.int32
    assert out_scale.stride() == (1, 8 * scale_buf_m, scale_buf_m)
    scale_storage = out_scale.as_strided(
        (16, 8, scale_buf_m), (8 * scale_buf_m, scale_buf_m, 1)
    )
    assert torch.all(scale_storage[..., num_tokens:] == 0)


def test_dsv4_output_scale_does_not_enable_rope_quant(monkeypatch):
    monkeypatch.setattr(mla_core, "get_compute_capability", lambda _device: (10, 0))
    with pytest.raises(ValueError, match="requires dsv4_inv_rope_cos_sin_cache"):
        trtllm_batch_decode_sparse_mla_dsv4(
            query=torch.empty((1, 1, 128, 512), dtype=torch.float8_e4m3fn),
            swa_kv_cache=torch.empty((1, 1, 1, 512), dtype=torch.float8_e4m3fn),
            workspace_buffer=torch.empty(1, dtype=torch.uint8),
            backend="trtllm-gen",
            dsv4_output_scale=torch.empty((1, 16, 8), dtype=torch.int32),
        )


def test_dsv4_rope_quant_rejects_undersized_cos_sin_cache(monkeypatch):
    num_tokens = 3
    out, out_scale = mla_core._allocate_dsv4_rope_quant_outputs(
        num_tokens, 128, torch.device("cpu")
    )
    monkeypatch.setattr(mla_core, "get_compute_capability", lambda _device: (10, 0))
    monkeypatch.setenv("FLASHINFER_VALIDATE_INPUTS", "1")

    with pytest.raises(ValueError, match="does not cover all derived query positions"):
        trtllm_batch_decode_sparse_mla_dsv4(
            query=torch.empty((1, num_tokens, 128, 512), dtype=torch.float8_e4m3fn),
            swa_kv_cache=torch.empty((1, 1, 128, 512), dtype=torch.float8_e4m3fn),
            workspace_buffer=torch.empty(1, dtype=torch.uint8),
            sparse_indices=torch.zeros((num_tokens, 128), dtype=torch.int32),
            compressed_kv_cache=torch.empty((1, 1, 1, 512), dtype=torch.float8_e4m3fn),
            sparse_topk_lens=torch.full((num_tokens,), 128, dtype=torch.int32),
            seq_lens=torch.tensor([num_tokens + 1], dtype=torch.int32),
            out=out,
            backend="trtllm-gen",
            enable_pdl=False,
            dsv4_inv_rope_cos_sin_cache=torch.empty(
                (num_tokens, 64), dtype=torch.float32
            ),
            dsv4_output_scale=out_scale,
        )


def _unpack_ue8m0_scales(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(4, dtype=torch.int32, device=packed.device) * 8
    exponent_bytes = (packed.unsqueeze(-1) >> shifts) & 0xFF
    return torch.exp2(exponent_bytes.float() - 127.0)


def _inverse_rope_reference(
    output: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    reference = output.float().reshape(output.shape[0], 16, 8, 512).clone()
    rope = reference[..., 448:].reshape(*reference.shape[:-1], 32, 2)
    first = rope[..., 0].clone()
    second = rope[..., 1].clone()
    cos_sin = cos_sin_cache.index_select(0, positions)
    cos = cos_sin[:, :32].reshape(output.shape[0], 1, 1, 32)
    sin = cos_sin[:, 32:].reshape(output.shape[0], 1, 1, 32)
    rope[..., 0] = first * cos + second * sin
    rope[..., 1] = second * cos - first * sin
    return reference


# Cover the fixed 128-head fused schedule across decode shapes, top-k values, and varlen input.
@pytest.mark.arch_blackwell
@pytest.mark.parametrize(
    ("batch_size", "q_len", "topk", "is_varlen"),
    (
        (1, 1, 2048, False),
        (4, 1, 2048, False),
        (8, 1, 2048, False),
        (16, 1, 2048, False),
        (4, 1, 256, False),
        (2, 3, 128, False),
        (16, 4, 2048, True),
    ),
)
def test_trtllm_gen_dsv4_rope_quant_correctness(batch_size, q_len, topk, is_varlen):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("TRTLLM-GEN DSv4 RopeQuant requires SM100/SM103/SM107")

    torch.manual_seed(7)
    device = torch.device("cuda")
    num_heads, head_dim = 128, 512
    page_size = 32
    q_lens = (
        [max(1, q_len - batch_idx % q_len) for batch_idx in range(batch_size)]
        if is_varlen
        else [q_len] * batch_size
    )
    num_tokens = sum(q_lens)
    query_shape = (
        (num_tokens, num_heads, head_dim)
        if is_varlen
        else (batch_size, q_len, num_heads, head_dim)
    )
    query = torch.randn(query_shape, device=device).clamp_(-1.0, 1.0)
    query = query.to(torch.float8_e4m3fn)
    swa_cache = torch.randn(
        (128 // page_size, 1, page_size, head_dim), device=device
    ).clamp_(-1.0, 1.0)
    swa_cache = swa_cache.to(torch.float8_e4m3fn)
    compressed_tokens = max(topk - 128, 1)
    compressed_pages = (compressed_tokens + page_size - 1) // page_size
    compressed_cache = torch.randn(
        (compressed_pages, 1, page_size, head_dim), device=device
    ).clamp_(-1.0, 1.0)
    compressed_cache = compressed_cache.to(torch.float8_e4m3fn)
    sparse_row = torch.cat(
        (
            torch.arange(128, dtype=torch.int32, device=device),
            torch.arange(topk - 128, dtype=torch.int32, device=device),
        )
    )
    sparse_indices = sparse_row.repeat(num_tokens, 1)
    sparse_topk_lens = torch.full((num_tokens,), topk, dtype=torch.int32, device=device)
    seq_lens = torch.tensor(
        [topk - (batch_idx % 4) * 8 for batch_idx in range(batch_size)],
        dtype=torch.int32,
        device=device,
    )
    cum_seq_lens_q = None
    if is_varlen:
        cum_seq_lens_q = torch.tensor(
            [0, *torch.tensor(q_lens).cumsum(0).tolist()],
            dtype=torch.int32,
            device=device,
        )
    workspace = torch.empty(WORKSPACE_SIZE, dtype=torch.uint8, device=device)
    softmax_scale = 1.0 / math.sqrt(head_dim)
    sinks = torch.linspace(2.0, 3.0, num_heads, dtype=torch.float32, device=device)

    baseline = trtllm_batch_decode_sparse_mla_dsv4(
        query=query,
        swa_kv_cache=swa_cache,
        workspace_buffer=workspace,
        sparse_indices=sparse_indices,
        compressed_kv_cache=compressed_cache,
        sparse_topk_lens=sparse_topk_lens,
        seq_lens=seq_lens,
        bmm1_scale=softmax_scale,
        sinks=sinks,
        backend="trtllm-gen",
        enable_pdl=False,
        cum_seq_lens_q=cum_seq_lens_q,
        max_q_len=q_len if is_varlen else None,
    )

    cache_positions = torch.arange(topk, dtype=torch.float32, device=device)[:, None]
    rope_dims = torch.arange(32, dtype=torch.float32, device=device)[None, :]
    angles = cache_positions * 0.07 + rope_dims * 0.03
    cos_sin_cache = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
    out, out_scale = mla_core._allocate_dsv4_rope_quant_outputs(
        num_tokens, num_heads, device
    )
    scale_buf_m = out_scale.stride(2)
    scale_storage = out_scale.as_strided(
        (16, 8, scale_buf_m), (8 * scale_buf_m, scale_buf_m, 1)
    )
    scale_storage.zero_()
    out_scale.fill_(0x5A5A5A5A)

    result = trtllm_batch_decode_sparse_mla_dsv4(
        query=query,
        swa_kv_cache=swa_cache,
        workspace_buffer=workspace,
        sparse_indices=sparse_indices,
        compressed_kv_cache=compressed_cache,
        sparse_topk_lens=sparse_topk_lens,
        seq_lens=seq_lens,
        out=out,
        bmm1_scale=softmax_scale,
        sinks=sinks,
        backend="trtllm-gen",
        enable_pdl=False,
        cum_seq_lens_q=cum_seq_lens_q,
        max_q_len=q_len if is_varlen else None,
        dsv4_inv_rope_cos_sin_cache=cos_sin_cache,
        dsv4_output_scale=out_scale,
    )
    result_out, result_scale = result
    torch.cuda.synchronize()

    assert result_out is out
    assert result_scale is out_scale
    assert torch.all(scale_storage[..., num_tokens:] == 0)

    scales = _unpack_ue8m0_scales(out_scale)
    dequant = out.reshape(num_tokens, 16, 8, 4, 128).float()
    dequant = dequant * scales.unsqueeze(-1)
    positions = torch.cat(
        tuple(
            torch.arange(
                seq_len - request_q_len, seq_len, dtype=torch.int64, device=device
            )
            for seq_len, request_q_len in zip(seq_lens.tolist(), q_lens, strict=True)
        )
    )
    reference = _inverse_rope_reference(
        baseline.reshape(num_tokens, 128, 512), cos_sin_cache, positions
    )
    reference_blocks = reference.reshape(num_tokens, 16, 8, 4, 128)

    reference_amax = reference_blocks.abs().amax(dim=-1).clamp_min(1.0e-10)
    reference_scales = torch.exp2(torch.ceil(torch.log2(reference_amax / 448.0)))
    # The fused path quantizes the FP32 attention accumulator, whereas the
    # comparison path first stores BF16. A block exactly at a power-of-two
    # boundary may therefore select either neighboring exponent.
    assert torch.all((torch.log2(scales) - torch.log2(reference_scales)).abs() <= 1)

    torch.testing.assert_close(dequant, reference_blocks, rtol=0.1, atol=0.1)

    if (batch_size, q_len, topk, is_varlen) != (2, 3, 128, False):
        return

    expected_out = out.clone()
    expected_scale = out_scale.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_result = trtllm_batch_decode_sparse_mla_dsv4(
            query=query,
            swa_kv_cache=swa_cache,
            workspace_buffer=workspace,
            sparse_indices=sparse_indices,
            compressed_kv_cache=compressed_cache,
            sparse_topk_lens=sparse_topk_lens,
            seq_lens=seq_lens,
            out=out,
            bmm1_scale=softmax_scale,
            sinks=sinks,
            backend="trtllm-gen",
            enable_pdl=False,
            cum_seq_lens_q=cum_seq_lens_q,
            max_q_len=q_len if is_varlen else None,
            dsv4_inv_rope_cos_sin_cache=cos_sin_cache,
            dsv4_output_scale=out_scale,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert graph_result[0] is out
    assert graph_result[1] is out_scale
    torch.testing.assert_close(out, expected_out, atol=0, rtol=0)
    torch.testing.assert_close(out_scale, expected_scale, atol=0, rtol=0)
    assert torch.all(scale_storage[..., num_tokens:] == 0)


@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("padded_pages", [False, True])
def test_trtllm_gen_sparse_mla_dsv4_small_swa_pool(
    dtype: torch.dtype, padded_pages: bool
) -> None:
    """DSv4 sliding-window pool < 128 KiB with -1 SWA slots must not fault at an unmapped boundary."""
    _skip_unless_sm100_or_sm103_or_sm107()
    torch.manual_seed(42)
    batch, heads, d, swa_topk = 3, 64, DSV4_HEAD_DIM, DSV4_SWA_TOPK
    # Logical index 47 remaps to storage row 51 (the last of 52 padded rows),
    # so an under-declared num_pages * page_size = 48 extent would zero it out.
    seq_lens = torch.tensor([5, 17, 48], dtype=torch.int32, device="cuda")
    swa = torch.full((batch, swa_topk), -1, dtype=torch.int32, device="cuda")
    for b, n in enumerate(seq_lens.tolist()):
        swa[b, :n] = torch.arange(n, dtype=torch.int32, device="cuda")
    swa[0, 0] = -1
    query = (torch.randn(batch, 1, heads, d, device="cuda") * 0.25).to(dtype)
    compressed = (torch.randn(4, 1, 64, d, device="cuda") * 0.25).to(dtype)
    workspace = torch.zeros(WORKSPACE_SIZE, dtype=torch.uint8, device="cuda")
    topk_lens = torch.full((batch,), swa_topk, dtype=torch.int32, device="cuda")

    def run(swa_pool: torch.Tensor) -> torch.Tensor:
        return trtllm_batch_decode_sparse_mla_dsv4(
            query=query,
            swa_kv_cache=swa_pool,
            workspace_buffer=workspace,
            sparse_indices=swa,
            compressed_kv_cache=compressed,
            sparse_topk_lens=topk_lens,
            seq_lens=seq_lens,
            bmm1_scale=1.0 / math.sqrt(d),
            kv_layout="HND",
            sparse_indices_are_storage_offsets=False if padded_pages else None,
            backend="trtllm-gen",
        )

    if not padded_pages:
        # 1 page of 64 rows: 64 KiB (BF16) / 32 KiB (FP8), both < 128 KiB.
        with tensor_at_unmapped_boundary((1, 1, 64, d), dtype) as swa_pool:
            swa_pool.copy_(
                (torch.randn(swa_pool.shape, device="cuda") * 0.25).to(dtype)
            )
            out = run(swa_pool)
            expected = run(swa_pool.clone())
    else:
        # 2 pages of 24 rows with 4-row padding between pages: 52 rows total
        # (52 KiB BF16 / 26 KiB FP8, both < 128 KiB).
        num_pages, page_size, page_stride_rows = 2, 24, 28
        total_rows = (num_pages - 1) * page_stride_rows + page_size
        with tensor_at_unmapped_boundary((total_rows, d), dtype) as backing:
            backing.copy_((torch.randn(backing.shape, device="cuda") * 0.25).to(dtype))
            swa_pool = torch.as_strided(
                backing,
                (num_pages, 1, page_size, d),
                (page_stride_rows * d, page_size * d, d, 1),
            )
            out = run(swa_pool)
            expected = run(swa_pool.contiguous().clone())
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_trtllm_gen_sparse_mla_dsv4_aliased_larger_swa_pool() -> None:
    """When swa_kv_cache and compressed_kv_cache share a base pointer with different
    page counts, tmaKSlidingWindowKvPool_ must use swa_kv_cache's own row count."""
    _skip_unless_sm100_or_sm103_or_sm107()
    torch.manual_seed(43)
    dtype = torch.bfloat16
    batch, heads, d, swa_topk, page_size = 2, 64, DSV4_HEAD_DIM, DSV4_SWA_TOPK, 32
    shared_pool = (torch.randn(4, 1, page_size, d, device="cuda") * 0.25).to(dtype)
    compressed_slice = shared_pool[:1]  # 32 rows, same data_ptr() as shared_pool
    # Index tokens in page 3 (rows 96..127), strictly beyond compressed_slice's 32 rows.
    seq_lens = torch.tensor([128, 128], dtype=torch.int32, device="cuda")
    swa = (
        torch.arange(96, 128, dtype=torch.int32, device="cuda")
        .repeat(4)
        .view(1, swa_topk)
        .expand(batch, swa_topk)
        .contiguous()
    )
    query = (torch.randn(batch, 1, heads, d, device="cuda") * 0.25).to(dtype)
    workspace = torch.zeros(WORKSPACE_SIZE, dtype=torch.uint8, device="cuda")
    topk_lens = torch.full((batch,), swa_topk, dtype=torch.int32, device="cuda")

    def run(swa_pool: torch.Tensor, comp_pool: torch.Tensor) -> torch.Tensor:
        return trtllm_batch_decode_sparse_mla_dsv4(
            query=query,
            swa_kv_cache=swa_pool,
            workspace_buffer=workspace,
            sparse_indices=swa,
            compressed_kv_cache=comp_pool,
            sparse_topk_lens=topk_lens,
            seq_lens=seq_lens,
            bmm1_scale=1.0 / math.sqrt(d),
            kv_layout="HND",
            backend="trtllm-gen",
        )

    out_aliased = run(shared_pool, compressed_slice)
    out_full = run(shared_pool.clone(), shared_pool.clone())
    torch.testing.assert_close(out_aliased, out_full, rtol=0, atol=0)
    # Cross-check against an independent reference so silent zero-fill in both runs
    # cannot pass.
    kv_page3 = shared_pool[3, 0].float()
    logits = (query[:, 0].float() @ kv_page3.T) / math.sqrt(d)
    ref = (logits.softmax(dim=-1) @ kv_page3).unsqueeze(1)
    torch.testing.assert_close(out_aliased.float(), ref, rtol=2e-2, atol=2e-2)


def _row_swa_inputs(query, rows):
    device, dtype = query.device, query.dtype
    workspace_bytes = WORKSPACE_SIZE if query.is_cuda else 1
    indices = torch.zeros((rows, 132), dtype=torch.int32, device=device)
    indices[:, 129] = 1
    compressed = torch.full((1, 1, 64, 512), 4.0, device=device)
    compressed[:, :, 0] = 2.0
    return dict(
        query=query,
        swa_kv_cache=torch.full((1, 1, 256, 512), 10.0, device=device).to(dtype),
        compressed_kv_cache=compressed.to(dtype),
        sparse_indices=indices,
        sparse_topk_lens=indices.new_full((rows,), 130),
        workspace_buffer=query.new_empty((workspace_bytes,), dtype=torch.uint8),
        multi_ctas_kv_counter_buffer=_get_trtllm_gen_multi_ctas_kv_counter_buffer(
            rows, query.size(-2), mla_core.get_device_sm_count(device), device
        ),
        enable_pdl=False,
        backend="trtllm-gen",
    )


@pytest.mark.parametrize("backend", ("auto", "trtllm-gen"))
@pytest.mark.parametrize("padded", (False, True))
@pytest.mark.parametrize("explicit_swa", (False, True))
def test_trtllm_gen_sparse_mla_swa_topk_lens_dispatch(
    monkeypatch, backend, padded, explicit_swa
):
    op = Mock()
    monkeypatch.setattr(mla_core, "get_compute_capability", lambda _: (10, 3))
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda _: 1)
    monkeypatch.setattr(mla_core, "get_trtllm_gen_fmha_module", lambda: op)
    monkeypatch.setenv("FLASHINFER_VALIDATE_INPUTS", "1")
    query = torch.empty((6 if padded else 4, 8, 512), dtype=torch.bfloat16)
    kwargs = _row_swa_inputs(query, 4)
    seq = torch.tensor([2, 5, 7], dtype=torch.int32)
    swa = seq.new_tensor([1, 2, 128, 3])
    kwargs.update(
        backend=backend,
        cum_seq_lens_q=seq.new_tensor([0, 1, 4, len(query)]),
        max_q_len=3,
        seq_lens=None if explicit_swa else seq,
        swa_topk_lens=swa if explicit_swa else None,
    )

    def run(**changes):
        return trtllm_batch_decode_sparse_mla_dsv4(**(kwargs | changes))

    ffi = op.trtllm_paged_attention_decode_sparse_mla_dsv4
    if explicit_swa:
        monkeypatch.setattr(torch.Tensor, "tolist", Mock(side_effect=AssertionError))
    assert run().shape == (4, 8, 512)
    args = ffi.call_args.args
    assert args[13:15] == ((4, 1) if explicit_swa else (2 if padded else 3, 3))
    assert (args[19] is None) == explicit_swa
    assert args[9].data_ptr() == (swa if explicit_swa else seq).data_ptr()
    with pytest.raises(ValueError, match="Expected 1 <="):
        run(query=query[:0], sparse_indices=kwargs["sparse_indices"][:0])
    if not explicit_swa:
        with pytest.raises(ValueError, match="seq_lens"):
            run(seq_lens=None)
        return
    for invalid_seq in (seq[:1], torch.zeros_like(seq)):
        with pytest.raises(ValueError, match="seq_lens"):
            run(seq_lens=invalid_seq)
    with pytest.raises(ValueError, match="must be contiguous"):
        run(swa_topk_lens=swa.repeat(2)[::2])
    with pytest.raises(ValueError, match="counter_buffer is too small"):
        run(multi_ctas_kv_counter_buffer=torch.zeros(3 * 8 * 4, dtype=torch.uint8))
    with pytest.raises(ValueError, match="absolute query positions"):
        run(dsv4_inv_rope_cos_sin_cache=torch.empty(1))
    with pytest.raises(ValueError, match="does not accept swa_topk_lens"):
        run(backend="cake")
    for value in (0, -1, 129):
        with pytest.raises(ValueError, match=r"swa_topk_lens.*\[1, 128\]"):
            run(swa_topk_lens=torch.full_like(swa, value))
    if not padded and backend == "trtllm-gen":
        # The mock never reads Q or writes output. Broadcast Q and keep the
        # preallocated output uninitialized and contiguous.
        counters = _get_trtllm_gen_multi_ctas_kv_counter_buffer(
            65536, 8, 1, query.device
        )
        boundary_out = query.new_empty((65536, *query.shape[-2:]))

        def run_rows(rows):
            run(
                query=query[:1].expand(rows, -1, -1),
                out=boundary_out[:rows],
                cum_seq_lens_q=seq.new_tensor([0, rows]),
                max_q_len=rows,
                sparse_indices=seq.new_empty((rows, 128)),
                sparse_topk_lens=seq.new_full((rows,), 128),
                swa_topk_lens=seq.new_ones((rows,)),
                multi_ctas_kv_counter_buffer=counters,
            )

        ffi.reset_mock()
        run_rows(65535)
        assert ffi.call_args.args[13:15] == (65535, 1)
        with pytest.raises(ValueError, match=r"65535.*gridDim\.z"):
            run_rows(65536)
        ffi.assert_called_once()
    monkeypatch.setenv("FLASHINFER_VALIDATE_INPUTS", "0")
    unchecked = torch.zeros_like(swa)
    run(swa_topk_lens=unchecked)
    assert ffi.call_args.args[9].data_ptr() == unchecked.data_ptr()


def test_trtllm_gen_sparse_mla_swa_topk_lens_partial_dense_out(monkeypatch):
    op = Mock()
    monkeypatch.setattr(mla_core, "get_compute_capability", lambda _: (10, 3))
    monkeypatch.setattr(mla_core, "get_device_sm_count", lambda _: 1)
    monkeypatch.setattr(mla_core, "get_trtllm_gen_fmha_module", lambda: op)
    monkeypatch.setenv("FLASHINFER_VALIDATE_INPUTS", "0")
    query = torch.empty((2, 2, 8, 512), dtype=torch.bfloat16)
    kwargs = _row_swa_inputs(query, 3)
    kwargs["swa_topk_lens"] = torch.tensor([1, 2, 128], dtype=torch.int32)

    def write_output(out, *_):
        out.fill_(7)

    ffi = op.trtllm_paged_attention_decode_sparse_mla_dsv4
    ffi.side_effect = write_output
    out = torch.full_like(query, -99)
    result = trtllm_batch_decode_sparse_mla_dsv4(**kwargs, out=out)
    assert result.shape == (3, 8, 512)
    assert result.data_ptr() == out.data_ptr()
    assert (out.flatten(0, 1)[:3] == 7).all()
    assert (out[1, 1] == -99).all()
    ffi.assert_called_once()

    ffi.reset_mock()
    for strided_out in (
        torch.empty((2, 3, 8, 512), dtype=query.dtype)[:, :2],
        torch.empty((2, 2, 8, 1024), dtype=query.dtype)[..., ::2],
    ):
        with pytest.raises(ValueError, match="out must be contiguous"):
            trtllm_batch_decode_sparse_mla_dsv4(**kwargs, out=strided_out)
    ffi.assert_not_called()


@pytest.mark.parametrize("num_heads", (8, 64, 128))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float8_e4m3fn))
@pytest.mark.parametrize("layout", ("dense", "ragged", "ragged-padded"))
@torch.inference_mode()
def test_trtllm_gen_sparse_mla_swa_topk_lens_cuda_graph(
    monkeypatch, num_heads, dtype, layout
):
    _skip_unless_sm100_or_sm103_or_sm107()
    monkeypatch.setenv("FLASHINFER_VALIDATE_INPUTS", "1")
    prefix = (2, 2) if layout == "dense" else (6 if layout == "ragged-padded" else 4,)
    query = torch.zeros((*prefix, num_heads, 512), device="cuda", dtype=dtype)
    kwargs = _row_swa_inputs(query, 4)
    a = torch.tensor([1, 2, 128, 3], dtype=torch.int32, device="cuda")
    b = a.new_tensor([7, 128, 2, 1])
    lengths = a.clone()
    out = torch.full_like(query, -99, dtype=torch.bfloat16)
    kwargs.update(swa_topk_lens=lengths, seq_lens=None, out=out)
    if layout != "dense":
        kwargs.update(cum_seq_lens_q=a.new_tensor([0, 1, 3, len(query)]), max_q_len=3)

    def check(result, lens):
        expected = ((10 * lens.float() + 6) / (lens + 2)).view(4, 1, 1)
        actual = result.reshape(4, num_heads, 512).float()
        ref = expected.expand_as(actual)
        torch.testing.assert_close(actual, ref, rtol=0.005, atol=0.04)
        if layout == "ragged-padded":
            assert (out[4:] == -99).all().item()

    check(trtllm_batch_decode_sparse_mla_dsv4(**kwargs), a)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = trtllm_batch_decode_sparse_mla_dsv4(**kwargs)
    for current in (a, b, a):
        lengths.copy_(current)
        graph.replay()
        check(result, current)


@pytest.mark.parametrize("cp_size", (2, 4, 8))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float8_e4m3fn))
@torch.inference_mode()
def test_trtllm_gen_sparse_mla_interleaved_cp_prefill(cp_size, dtype):
    _skip_unless_sm100_or_sm103_or_sm107()
    torch.manual_seed(4447)
    chunks = [1, 17, 11]
    q_lens = torch.tensor(chunks, dtype=torch.int32, device="cuda")
    seq_lens = q_lens + q_lens.new_tensor([0, 3, 124])
    offsets = _make_cum_seq_lens(q_lens)
    rows = torch.arange(sum(chunks), device="cuda")
    req = torch.repeat_interleave(torch.arange(len(chunks), device="cuda"), q_lens)
    visible = seq_lens[req] - q_lens[req] + (rows - offsets[req]).int() + 1
    swa_lens = visible.clamp(max=128)
    c4_lens = (visible // 4).clamp(max=4)
    query = torch.randn(len(rows), 64, 512, device="cuda").mul_(0.05).to(dtype)

    def pool_and_indices(page_size, logical, offset):
        # Each request fits on one page in each pool. Shuffle the pages independently.
        pages = _make_block_table(q_lens, page_size)
        pool = _make_kv_cache(len(chunks), page_size, 1, dtype, offset)
        return pool.transpose(1, 2), (pages[req] * page_size + logical).int()

    swa_slots = torch.arange(128, device=query.device)
    c4_slots = swa_slots[:4]
    # Padding points at a real row with a distinctive value to expose over-reading.
    logical = (visible - swa_lens)[:, None] + swa_slots
    swa, si = pool_and_indices(256, logical, SWA_KV_OFFSET)
    swa.flatten(0, 2)[255].fill_(3)
    valid_swa = swa_slots < swa_lens[:, None]
    si.masked_fill_(~valid_swa, 255)
    c4_logical = (visible // 4 - c4_lens)[:, None] + c4_slots
    compressed, ci = pool_and_indices(64, c4_logical, COMPRESSED_KV_OFFSET)
    indices = torch.cat((si, ci), dim=1)
    kv = torch.cat(
        (swa.float().view(-1, 512)[si], compressed.float().view(-1, 512)[ci]), dim=1
    )
    mask = torch.cat((valid_swa, c4_slots < c4_lens[:, None]), dim=1)
    scores = (query.float() @ kv.transpose(1, 2)) / math.sqrt(512)
    ref = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1) @ kv
    workspace = torch.empty(WORKSPACE_SIZE, dtype=torch.uint8, device="cuda")

    def run(ids, local_q, explicit):
        return trtllm_batch_decode_sparse_mla_dsv4(
            query=query.index_select(0, ids),
            sparse_indices=indices[ids],
            sparse_topk_lens=128 + c4_lens[ids],
            swa_topk_lens=swa_lens[ids] if explicit else None,
            swa_kv_cache=swa,
            compressed_kv_cache=compressed,
            workspace_buffer=workspace,
            seq_lens=None if explicit else seq_lens,
            cum_seq_lens_q=_make_cum_seq_lens(local_q),
            max_q_len=int(local_q.max()),
            bmm1_scale=1 / math.sqrt(512),
            backend="trtllm-gen",
        )

    baseline = run(rows, q_lens, False)
    _assert_close(baseline, ref, dtype)
    gathered = torch.empty_like(baseline)
    for rank in range(cp_size):
        ids = rows[(rows % cp_size) == rank]
        local_q = torch.bincount(req[ids], minlength=len(chunks)).to(torch.int32)
        gathered[ids] = run(ids, local_q, True)
        if rank == 0:
            wrong = run(ids, local_q, False)
            assert (wrong.float() - ref[ids]).abs().max().item() > 0.3
    _assert_close(gathered, ref, dtype)
    torch.testing.assert_close(gathered, baseline, atol=0.002, rtol=0.01)
