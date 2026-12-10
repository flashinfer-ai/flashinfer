"""PRQ seed decoding and SIMT contraction for small-row weight-only GEMM."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics import (
    warp_reduce,
    prq1_seed_words,
    prq3_fp4_word,
    nvfp4_pair_to_bf16x2_sm120,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.quant.block_codec import (
    PRQ_DENSE_CODECS,
    prq_family,
    prq_group_size,
    prq_p1_codebook,
    prq_scale_unit,
)
from b12x._lib.utils import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    make_ptr,
)
from b12x.gemm.bf16_gemv._kernel import _dot_bf16x8, _fadd, _flat


class PRQGemv:
    def __init__(self, n, k, tile_m, codec, p1_codebook):
        if codec not in PRQ_DENSE_CODECS:
            raise ValueError(f"the PRQ GEMV needs a PRQ dense codec, got {codec!r}")
        self.codec = codec
        self.prq2 = prq_family(codec) == "prq2"
        self.prq1 = prq_family(codec) == "prq1"
        self.prq3 = prq_family(codec) == "prq3"
        self.prq_group = prq_group_size(codec)
        self.p1_codebook = p1_codebook
        self.n, self.k, self.tile_m = n, k, tile_m
        self.descriptor_tile_n = 128 if n % 128 == 0 else 8

    @cute.jit
    def __call__(
        self,
        source: cute.Pointer,
        descriptors: cute.Pointer,
        metadata: cute.Pointer,
        output: cute.Pointer,
        alpha: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(source),
            _flat(descriptors),
            _flat(metadata),
            _flat(output),
            _flat(alpha),
            rows,
        ).launch(
            grid=((self.n + 3) // 4, (rows + self.tile_m - 1) // self.tile_m, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _prq_scale(self, metadata, group, column):
        """Signed E4M3 scale byte of K8 group ``group`` in output ``column``."""
        scale = Uint32(0)
        if cutlass.const_expr(self.k % 256):
            # K tail: whole metadata units, then one partial unit [N, tail
            # scales] (b12x._lib.quant.block_codec.prq_metadata_shape).
            unit_k, unit_bytes = prq_scale_unit(self.codec)
            full = self.k // unit_k
            inner = Int64(group * 8 % unit_k // self.prq_group)
            meta = (Int64(group * 8 // unit_k) * self.n + column) * unit_bytes
            if group * 8 // unit_k >= full:
                partial = (self.k % unit_k + self.prq_group - 1) // self.prq_group
                meta = Int64(full * unit_bytes) * self.n + column * partial
            scale = Uint32(metadata[meta + inner])
        elif cutlass.const_expr(self.prq_group == 128):
            # G128: [K/256, N, 2], two scales per row and K256 block.
            meta = (Int64(group // 32) * self.n + column) * 2
            scale = Uint32(metadata[meta + Int64(group % 32 // 16)])
        else:
            # G32/G16: [K/128, N, 128 / G], one byte per G weights.
            unit_bytes = 128 // self.prq_group
            meta = (Int64(group // 16) * self.n + column) * unit_bytes
            scale = Uint32(metadata[meta + Int64(group % 16 * 8 // self.prq_group)])
        return scale

    @cute.jit
    def _prq_seed_offset(self, group, column, words):
        """uint16 offset of the K256 block of K8 group ``group`` (``words`` per K256).

        The caller adds the in-block offset of ``group % 32``. Each block of B
        rows stores its K256 blocks [B, words], then the K tail as K64 units
        [B, words / 4] (b12x.gemm.blockscaled._prq.pack_prq2_weight). A tail
        row is words / 4 long, so the in-block offset of unit u (u * words / 4
        for every codec) is part of the unit start.
        """
        tile = self.descriptor_tile_n
        offset = (column // tile * (self.k // 256) + Int64(group // 32)) * (
            tile * words
        ) + column % tile * words
        if cutlass.const_expr(self.k % 256):
            if group // 32 >= self.k // 256:
                unit = Int64(group % 32 // 8)
                offset = (
                    column // tile * (tile * self.k * words // 256)
                    + Int64(self.k // 256 * tile * words)
                    + unit * ((tile - 1) * (words // 4))
                    + column % tile * (words // 4)
                )
            else:
                offset = (
                    column // tile * (tile * self.k * words // 256)
                    + Int64(group // 32) * (tile * words)
                    + column % tile * words
                )
        return offset

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        descriptors: cute.Tensor,
        metadata: cute.Tensor,
        output: cute.Tensor,
        alpha: cute.Tensor,
        rows: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        tile_n, tile_m, _ = cute.arch.block_idx()
        lane = Int32(thread) % 32
        column = Int64(tile_n) * 4 + Int64(Int32(thread) // 32)
        first_row = Int64(tile_m) * self.tile_m
        accum = cute.make_rmem_tensor((self.tile_m,), Float32)
        for r in cutlass.range_constexpr(self.tile_m):
            accum[r] = Float32(0)
        if column < self.n:
            group = lane
            while group < self.k // 8:
                if cutlass.const_expr(self.prq1):
                    # P1: 16 seeds per row and K256 block; the seed of K16
                    # unit group // 2 gives K8 group as its low or high word.
                    offset = self._prq_seed_offset(group, column, 16) + Int64(
                        group % 32 // 2
                    )
                    scale = self._prq_scale(metadata, group, column)
                    lo, hi = prq1_seed_words(
                        Uint32(descriptors[offset]), self.p1_codebook
                    )
                    odd = Uint32(0) - (Uint32(group) & Uint32(1))
                    word = lo ^ ((lo ^ hi) & odd)
                    w0 = nvfp4_pair_to_bf16x2_sm120(word, scale)
                    w1 = nvfp4_pair_to_bf16x2_sm120(word >> 8, scale)
                    w2 = nvfp4_pair_to_bf16x2_sm120(word >> 16, scale)
                    w3 = nvfp4_pair_to_bf16x2_sm120(word >> 24, scale)
                elif cutlass.const_expr(self.prq3):
                    # P3: 48 uint16 (96 B) per row and K256 block; the 24-bit
                    # container of K8 group g starts at byte 3 * (g % 32).
                    offset = self._prq_seed_offset(group, column, 48) + Int64(
                        group % 32 * 3 // 2
                    )
                    scale = self._prq_scale(metadata, group, column)
                    pair = Uint32(descriptors[offset]) | (
                        Uint32(descriptors[offset + 1]) << 16
                    )
                    word = prq3_fp4_word(
                        pair >> ((Uint32(group) & Uint32(1)) * Uint32(8)), Uint32(0)
                    )
                    w0 = nvfp4_pair_to_bf16x2_sm120(word, scale)
                    w1 = nvfp4_pair_to_bf16x2_sm120(word >> 8, scale)
                    w2 = nvfp4_pair_to_bf16x2_sm120(word >> 16, scale)
                    w3 = nvfp4_pair_to_bf16x2_sm120(word >> 24, scale)
                elif cutlass.const_expr(self.prq2):
                    offset = self._prq_seed_offset(group, column, 32) + Int64(
                        group % 32
                    )
                    # Each K256 block has two signed E4M3 scales for G128.
                    scale = self._prq_scale(metadata, group, column)
                    word = Uint32(descriptors[offset]) * Uint32(1664525) + Uint32(
                        1013904223
                    )
                    w0 = nvfp4_pair_to_bf16x2_sm120(word, scale)
                    w1 = nvfp4_pair_to_bf16x2_sm120(word >> 8, scale)
                    w2 = nvfp4_pair_to_bf16x2_sm120(word >> 16, scale)
                    w3 = nvfp4_pair_to_bf16x2_sm120(word >> 24, scale)
                for r in cutlass.range_constexpr(self.tile_m):
                    row = first_row + r
                    if row < Int64(rows):
                        accum[r] = _dot_bf16x8(
                            source,
                            row * self.k + Int64(group) * 8,
                            w0,
                            w1,
                            w2,
                            w3,
                            accum[r],
                        )
                group += 32
            for r in cutlass.range_constexpr(self.tile_m):
                row = first_row + r
                if row < Int64(rows):
                    total = warp_reduce(accum[r], _fadd)
                    if lane == 0:
                        output[row * self.n + column] = (total * alpha[0]).to(BFloat16)


def compile_gemv(ordinal, n, k, tile_m, codec):
    """The SIMT GEMV of a PRQ dense codec. A P1 name without a codebook suffix
    follows B12X_PRQ1_PRNG, so the program cache key names the codebook."""
    if codec not in PRQ_DENSE_CODECS:
        raise ValueError(f"the PRQ GEMV needs a PRQ dense codec, got {codec!r}")
    p1 = prq_p1_codebook(codec) if prq_family(codec) == "prq1" else None
    return _compile_gemv(ordinal, n, k, tile_m, codec, p1)


@program_cache
def _compile_gemv(ordinal, n, k, tile_m, codec, p1_codebook):
    types = (BFloat16, Uint16, Uint8, BFloat16, Float32)
    fake = tuple(
        make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16) for dtype in types
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            PRQGemv(n, k, tile_m, codec, p1_codebook or "dual32"),
            *fake,
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.prq.simt",
                2,
                (ordinal, n, k, tile_m, codec)
                + ((("prq1_prng", p1_codebook),) if p1_codebook else ()),
            ),
        )

    def run(source, values, lut, metadata, output, alpha, stream):
        del lut  # the shared GEMV call signature; PRQ seeds need no table
        tensors = (source, values, metadata, output, alpha)
        pointers = tuple(
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for dtype, tensor in zip(types, tensors)
        )
        run_compiled(
            raw,
            (
                *pointers,
                Int32(source.shape[0]),
                cuda_stream_from_int_or_current(stream),
            ),
        )

    return attach_programs(run, raw)
