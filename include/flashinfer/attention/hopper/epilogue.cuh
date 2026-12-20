/*
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri
 * Dao. Licensed under the BSD 3-Clause.
 *
 * Modified by the FlashInfer team.
 */
#ifndef FLASHINFER_ATTENTION_HOPPER_EPILOGUE_CUH_
#define FLASHINFER_ATTENTION_HOPPER_EPILOGUE_CUH_

#include <cutlass/cutlass.h>

#include "../../math.cuh"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "named_barrier.cuh"
#include "utils.cuh"

namespace flashinfer {

using namespace cute;

template <int NUM_COPY_THREADS, typename DTypeO, typename TiledCopyO, typename LayoutO,
          typename TileShapeO, typename SMemO>
__forceinline__ __device__ void write_tiled(DTypeO* O, const TiledCopyO& tiled_copy_O,
                                            const LayoutO& layout_O, const TileShapeO& tile_shape_O,
                                            const SMemO& sO, int thread_idx, int qo_tile_idx,
                                            int qo_head_idx, int qo_indptr, int64_t qo_len) {
  Tensor mO = make_tensor(make_gmem_ptr(O + qo_indptr * stride<0>(layout_O)), layout_O);
  Tensor gO =
      get_local_tile_tensor(mO, tile_shape_O, qo_head_idx, 0, qo_len)(_, _, qo_tile_idx);  // (O, D)
  Tensor cO = cute::make_identity_tensor(gO.shape());  // (O, D) -> (o_idx, d_idx)

  ThrCopy thr_copy_O = tiled_copy_O.get_slice(thread_idx);
  Tensor tOgO = thr_copy_O.partition_D(gO);  // (CPY, CPY_O, CPY_D)
  Tensor tOsO = thr_copy_O.partition_S(sO);  // (CPY, CPY_O, CPY_D)
  Tensor tOcO = thr_copy_O.partition_D(cO);  // (CPY, CPY_O, CPY_D)
  Tensor tOsOGroup = flatten_1(tOsO);        // (CPY, (CPY_O, CPY_D))
  Tensor tOgOGroup = flatten_1(tOgO);        // (CPY, (CPY_O, CPY_D))
  Tensor tOcOGroup = flatten_1(tOcO);        // (CPY, (CPY_O, CPY_D))

  const int qo_tile_size = get<0>(tile_shape_O);
  int valid_qo_tile_size = std::min<int>(qo_len - qo_tile_idx * qo_tile_size, qo_tile_size);
  if (valid_qo_tile_size == qo_tile_size) {
    copy(tiled_copy_O, tOsOGroup, tOgOGroup);
  } else {
    // copy if not out of bound
    auto predicate_fn = [&](auto coords) {
      auto s_coords = tOcOGroup(_0{}, coords);
      return elem_less(get<0>(s_coords), valid_qo_tile_size);
    };
    copy_if(tiled_copy_O, predicate_fn, tOsOGroup, tOgOGroup);
  }
}

template <int NUM_COPY_THREADS, typename ElemO, typename TiledCopyO, typename LayoutO,
          typename TileShapeO, typename SMemO>
__forceinline__ __device__ void write_O(ElemO* O, const TiledCopyO& tiled_copy_O,
                                        const LayoutO& layout_O, const TileShapeO& tile_shape_O,
                                        const SMemO& sO, int thread_idx, int qo_tile_idx,
                                        int qo_head_idx, int qo_indptr, int qo_len,
                                        int write_warp_idx) {
  write_tiled<NUM_COPY_THREADS>(O, tiled_copy_O, layout_O, tile_shape_O, sO, thread_idx,
                                qo_tile_idx, qo_head_idx, qo_indptr, qo_len);
}

template <typename Ktraits>
struct CollectiveEpilogue {
  static constexpr bool PACK_GQA = Ktraits::PACK_GQA;

  using DTypeO = typename Ktraits::DTypeO;
  static constexpr int CTA_Q = Ktraits::CTA_Q;
  static constexpr int CTA_KV = Ktraits::CTA_KV;
  static constexpr int HEAD_DIM_VO = Ktraits::HEAD_DIM_VO;
  using TileShape_PDV = Shape<Int<CTA_Q>, Int<HEAD_DIM_VO>, Int<CTA_KV>>;

  static constexpr int NUM_WARPS = Ktraits::NUM_WARPS;
  static constexpr int NUM_THREADS = NUM_WARPS * cutlass::NumThreadsPerWarp;

  static constexpr int NUM_COPY_THREADS = cutlass::NumThreadsPerWarpGroup;
  static constexpr int NUM_MMA_THREADS = NUM_THREADS - NUM_COPY_THREADS;

  using SmemLayoutAtomO = decltype(cutlass::gemm::collective::detail::ss_smem_selector<
                                   GMMA::Major::K, DTypeO, decltype(cute::get<0>(TileShape_PDV{})),
                                   decltype(cute::get<1>(TileShape_PDV{}))>());
  using SmemLayoutO = decltype(tile_to_shape(SmemLayoutAtomO{}, select<0, 1>(TileShape_PDV{})));

  using SmemCopyAtomO = Copy_Atom<cute::SM90_U32x4_STSM_N, DTypeO>;
  using SharedStorage = cute::array_aligned<DTypeO, cute::cosize_v<SmemLayoutO>>;

  using ShapeT = cute::Shape<int32_t, int32_t, int32_t>;
  using StrideT = cute::Shape<int64_t, _1, int64_t>;
  using LayoutT = cute::Layout<ShapeT, StrideT>;

  using ShapeLseT = cute::Shape<int32_t, int32_t>;
  using StrideLseT = cute::Shape<_1, int64_t>;
  using LayoutLseT = cute::Layout<ShapeLseT, StrideLseT>;

  using GmemTiledCopyOTMA = cute::SM90_TMA_STORE;
  using TMA_O = decltype(make_tma_copy(
      GmemTiledCopyOTMA{},
      make_tensor(make_gmem_ptr(static_cast<DTypeO*>(nullptr)), ShapeT{}, StrideT{}), SmemLayoutO{},
      select<0, 1>(TileShape_PDV{}), _1{}));  // no mcast for O

  static constexpr int VEC_SIZE = cute::ceil_div(128, sizeof_bits_v<DTypeO>);
  static_assert(HEAD_DIM_VO % VEC_SIZE == 0);
  static constexpr int NUM_THREADS_PER_ROW = HEAD_DIM_VO / VEC_SIZE;
  static_assert(NUM_MMA_THREADS % NUM_THREADS_PER_ROW == 0);
  static constexpr int NUM_ROWS = NUM_MMA_THREADS / NUM_THREADS_PER_ROW;
  using TiledCopyOAtom = cute::Copy_Atom<cute::UniversalCopy<cutlass::uint128_t>, DTypeO>;
  using TiledCopyOThrLayout = decltype(cute::make_layout(
      cute::make_shape(Int<NUM_ROWS>{}, Int<NUM_THREADS_PER_ROW>{}), LayoutRight{}));
  using TiledCopyOValLayout =
      decltype(cute::make_layout(cute::make_shape(_1{}, Int<VEC_SIZE>{}), LayoutRight{}));
  using TiledCopyO =
      decltype(make_tiled_copy(TiledCopyOAtom{}, TiledCopyOThrLayout{},  // Thr layout
                               TiledCopyOValLayout{}                     // Val layout
                               ));

  // used for rmem -> smem O copy in fp8 kernel to undo column permutation
  using ThreadLayoutrO = Layout<Shape<_8, Int<CTA_Q / 16>, _4, _1>, Stride<_4, _32, _1, _0>>;
  using ValueLayoutrO = Layout<Shape<_1, _2, Shape<_2, _2>, Int<HEAD_DIM_VO / 16>>,
                               Stride<_0, _2, Stride<_4, _1>, _8>>;
  using TiledCopyrO = decltype(make_tiled_copy(Copy_Atom<UniversalCopy<uint16_t>, DTypeO>{},
                                               ThreadLayoutrO{}, ValueLayoutrO{}));
  using TiledCopyShaperO = Shape<_8, Int<CTA_Q / 8>, _16, Int<HEAD_DIM_VO / 16>>;
  using SmemLayoutrO = decltype(composition(SmemLayoutO{}, Layout<TiledCopyShaperO>{}));

  // Host side kernel arguments
  struct Arguments {
    DTypeO* O_ptr;
    LayoutT const layout_O;
    float* lse_ptr;
    LayoutLseT const layout_LSE;
    int group_size = 1;
    float* o_accum_ptr = nullptr;
    float* lse_accum_ptr = nullptr;
  };

  // Device side kernel params
  struct Params {
    DTypeO* O_ptr;
    LayoutT const layout_O;
    float* lse_ptr;
    LayoutLseT const layout_LSE;
    int group_size = 1;
    cutlass::FastDivmod group_size_fastdiv = cutlass::FastDivmod(1);
    float* o_accum_ptr = nullptr;
    float* lse_accum_ptr = nullptr;
  };

  static Params to_underlying_arguments(Arguments const& args) {
    return {args.O_ptr,       args.layout_O,     args.lse_ptr,
            args.layout_LSE,  args.group_size,   cutlass::FastDivmod(args.group_size),
            args.o_accum_ptr, args.lse_accum_ptr};
  }

  // qo_head_idx is the base query head of this KV head in the packed schedule.
  static CUTLASS_DEVICE void store_lse(Params const& params, int m, int qo_head_idx, int qo_indptr,
                                       int qo_len, float value) {
    if (m >= (PACK_GQA ? qo_len * params.group_size : qo_len)) return;
    int q_pos = m, g = 0;
    if constexpr (PACK_GQA) {
      params.group_size_fastdiv(q_pos, g, m);
    }
    Tensor mLSE = make_tensor(make_gmem_ptr(params.lse_ptr), params.layout_LSE);
    mLSE(qo_head_idx + g, qo_indptr + q_pos) = value;
  }

  template <bool ZERO>
  static CUTLASS_DEVICE void store_packed_o(Params const& params, DTypeO* smem_o_ptr,
                                            int thread_idx, int qo_tile_idx, int qo_head_idx,
                                            int qo_indptr, int qo_len) {
    using VecO = uint4;
    static_assert(sizeof(VecO) == VEC_SIZE * sizeof(DTypeO));
    auto thr_copy = TiledCopyO{}.get_slice(thread_idx);
    Tensor tOcO = thr_copy.partition_D(make_identity_tensor(select<0, 1>(TileShape_PDV{})));
    auto coords = flatten(tOcO);
    static_assert(decltype(size(coords))::value % VEC_SIZE == 0);
    constexpr int num_vecs = decltype(size(coords))::value / VEC_SIZE;
    const auto stride_n = stride<0>(params.layout_O);
    const auto stride_h = stride<2>(params.layout_O);
    DTypeO* base = params.O_ptr + qo_indptr * stride_n + qo_head_idx * stride_h;
    auto write_rows = [&](auto&& load_vec) {
#pragma unroll
      for (int i = 0; i < num_vecs; ++i) {
        auto coord = coords(i * VEC_SIZE);
        const int m = qo_tile_idx * CTA_Q + get<0>(coord);
        if (m < qo_len * params.group_size) {
          int q_pos, g;
          params.group_size_fastdiv(q_pos, g, m);
          auto dst =
              reinterpret_cast<VecO*>(base + q_pos * stride_n + g * stride_h + get<1>(coord));
          *dst = load_vec(i);
        }
      }
    };
    if constexpr (ZERO) {
      (void)smem_o_ptr;
      write_rows([](int) { return VecO{}; });
    } else {
      Tensor sO = make_tensor(make_smem_ptr(smem_o_ptr), SmemLayoutO{});
      auto src = recast<VecO>(flatten(thr_copy.partition_S(sO)));
      static_assert(decltype(size(src))::value == num_vecs);
      write_rows([&](int i) { return src(i); });
    }
  }

  /// Issue Tma Descriptor Prefetch -- ideally from a single thread for best performance
  CUTLASS_DEVICE
  static void prefetch_tma_descriptors(Params const& epilogue_params) {}

  template <typename BlockCoord, typename SharedStorage, typename FrgTensorO, typename FrgTensorLSE,
            typename TiledMma>
  CUTLASS_DEVICE void store(Params const& epilogue_params, FrgTensorO const& tOrO,
                            FrgTensorLSE const& lse, SharedStorage& shared_storage,
                            TiledMma tiled_mma, int thread_idx, BlockCoord const& block_coord) {
    auto [qo_tile_idx, qo_head_idx, kv_head_idx, qo_indptr, kv_indptr, qo_len, kv_len, batch_idx] =
        block_coord;
    Tensor sO = make_tensor(make_smem_ptr(shared_storage.smem_o.data()), SmemLayoutO{});
    auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
    auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(thread_idx);

    Tensor tOrO_out = convert_type<DTypeO>(tOrO);
    Tensor tOrO_retile = smem_thr_copy_O.retile_S(tOrO_out);  // ((Atom,AtomNum), MMA_M, MMA_N)
    Tensor tOsO = smem_thr_copy_O.partition_D(sO);            // ((Atom,AtomNum),PIPE_M,PIPE_N)

    // Make sure all WGs have finished reading V
    cutlass::arch::NamedBarrier::sync(NUM_MMA_THREADS,
                                      /*id=*/static_cast<int>(NamedBarriers::kValueEmpty));
    cute::copy(smem_tiled_copy_O, tOrO_retile, tOsO);
    if constexpr (!PACK_GQA) {
      cutlass::arch::fence_view_async_shared();  // ensure smem writes are visible to TMA
    }

    Tensor cO = cute::make_identity_tensor(select<0, 1>(TileShape_PDV{}));
    auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tOcO = thread_mma.partition_C(cO);  // (MMA,MMA_M,MMA_K)
    static_assert(decltype(size<0, 0>(tOcO))::value == 2);
    static_assert(decltype(size<0, 1>(tOcO))::value == 2);
    // tOcO has shape ((2, 2, V), MMA_M, MMA_K), we only take only the row indices.
    Tensor tOcO_row = tOcO(make_coord(_0{}, _, _0{}), _, _0{});
    CUTE_STATIC_ASSERT_V(size(lse) == size(tOcO_row));  // MMA_M
    if (epilogue_params.lse_ptr) {                      // don't write to LSE if it's nullptr
      if (get<1>(tOcO_row(_0{})) == 0) {
#pragma unroll
        for (int mi = 0; mi < size(lse); ++mi) {
          const int row = get<0>(tOcO_row(mi));
          store_lse(epilogue_params, qo_tile_idx * CTA_Q + row, qo_head_idx, qo_indptr, qo_len,
                    lse(mi));
        }
      }
    }

    // Wait for all MMA warpgroups to finish STSM O before reading sO.
    cutlass::arch::NamedBarrier::sync(NUM_MMA_THREADS,
                                      cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
    if constexpr (PACK_GQA) {
      store_packed_o<false>(epilogue_params, shared_storage.smem_o.data(), thread_idx, qo_tile_idx,
                            qo_head_idx, qo_indptr, qo_len);
      // Order generic sO reads before TMA refills the aliased smem_v buffer, and
      // have every MMA thread arrive (even warps with no valid rows).
      cutlass::arch::fence_view_async_shared();
      shared_storage.barrier_O.arrive();
    } else {
      TiledCopyO gmem_tiled_copy_O;
      write_O<NUM_COPY_THREADS>(epilogue_params.O_ptr, gmem_tiled_copy_O, epilogue_params.layout_O,
                                select<0, 1>(TileShape_PDV{}), sO, thread_idx, qo_tile_idx,
                                qo_head_idx, qo_indptr, qo_len, NUM_WARPS - 1);
    }
  }

  template <typename BlockCoord, typename SharedStorage, typename FrgTensorO, typename FrgTensorLSE,
            typename TiledMma>
  CUTLASS_DEVICE void store_partial(Params const& epilogue_params, FrgTensorO const& tOrO,
                                    FrgTensorLSE const& lse, SharedStorage& shared_storage,
                                    TiledMma tiled_mma, int thread_idx,
                                    BlockCoord const& block_coord, int split_idx, int num_splits,
                                    int partial_slot_base) {
    auto [qo_tile_idx, qo_head_idx, kv_head_idx, qo_indptr, kv_indptr, qo_len, kv_len, batch_idx] =
        block_coord;
    if constexpr (PACK_GQA) {
      // Producers wait on barrier_O before refilling smem_v for the next work item.
      // mma_f16 has already released pipeline_v and we never touch smem_o here.
      shared_storage.barrier_O.arrive();
    } else {
      (void)shared_storage;
    }

    const int valid_rows =
        min(CTA_Q, (PACK_GQA ? qo_len * epilogue_params.group_size : qo_len) - qo_tile_idx * CTA_Q);
    if (valid_rows <= 0) return;

    Tensor cO = cute::make_identity_tensor(select<0, 1>(TileShape_PDV{}));
    auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tOcO = thread_mma.partition_C(cO);
    static_assert(decltype(size<0, 0>(tOcO))::value == 2);
    static_assert(decltype(size<0, 1>(tOcO))::value == 2);

    float* o_base =
        epilogue_params.o_accum_ptr + int64_t(partial_slot_base + split_idx) * HEAD_DIM_VO;
    float* lse_base = epilogue_params.lse_accum_ptr + int64_t(partial_slot_base + split_idx);

    CUTLASS_PRAGMA_UNROLL
    for (int m_atom = 0; m_atom < size<1>(tOrO); ++m_atom) {
      CUTLASS_PRAGMA_UNROLL
      for (int m_in = 0; m_in < size<0, 1>(tOrO); ++m_in) {
        const int local_row = get<0>(tOcO(make_coord(_0{}, m_in, _0{}), m_atom, _0{}));
        if (local_row < valid_rows) {
          float* row_o = o_base + int64_t(local_row) * num_splits * HEAD_DIM_VO;
          CUTLASS_PRAGMA_UNROLL
          for (int n_atom = 0; n_atom < size<2>(tOrO); ++n_atom) {
            CUTLASS_PRAGMA_UNROLL
            for (int v = 0; v < size<0, 2>(tOrO); ++v) {
              const int col0 = get<1>(tOcO(make_coord(_0{}, m_in, v), m_atom, n_atom));
              const float v0 = static_cast<float>(tOrO(make_coord(_0{}, m_in, v), m_atom, n_atom));
              const float v1 = static_cast<float>(tOrO(make_coord(_1{}, m_in, v), m_atom, n_atom));
              *reinterpret_cast<float2*>(row_o + col0) = make_float2(v0, v1);
            }
          }
        }
      }
    }

    Tensor tOcO_row = tOcO(make_coord(_0{}, _, _0{}), _, _0{});
    CUTE_STATIC_ASSERT_V(size(lse) == size(tOcO_row));
    if (get<1>(tOcO_row(_0{})) == 0) {
#pragma unroll
      for (int mi = 0; mi < size(lse); ++mi) {
        const int local_row = get<0>(tOcO_row(mi));
        if (local_row < valid_rows) {
          lse_base[int64_t(local_row) * num_splits] = lse(mi);
        }
      }
    }
  }

  template <typename BlockCoord>
  CUTLASS_DEVICE void store_zero_partial(Params const& epilogue_params, int thread_idx,
                                         BlockCoord const& block_coord, int split_idx,
                                         int num_splits, int partial_slot_base) {
    auto [qo_tile_idx, qo_head_idx, kv_head_idx, qo_indptr, kv_indptr, qo_len, kv_len, batch_idx] =
        block_coord;
    static_assert(CTA_Q <= NUM_MMA_THREADS);
    const int valid_rows =
        min(CTA_Q, (PACK_GQA ? qo_len * epilogue_params.group_size : qo_len) - qo_tile_idx * CTA_Q);
    if (thread_idx < valid_rows) {
      epilogue_params
          .lse_accum_ptr[partial_slot_base + int64_t(thread_idx) * num_splits + split_idx] =
          -math::inf;
    }
  }

  CUTLASS_DEVICE void store_tail() {
    // tma_store_wait<0>();
  }

  // Write 0 to output and -inf to LSE
  template <typename BlockCoord, typename SharedStorage>
  CUTLASS_DEVICE void store_zero(Params const& epilogue_params, SharedStorage& shared_storage,
                                 int thread_idx, BlockCoord const& block_coord) {
    auto [qo_tile_idx, qo_head_idx, kv_head_idx, qo_indptr, kv_indptr, qo_len, kv_len, batch_idx] =
        block_coord;
    if constexpr (PACK_GQA) {
      (void)shared_storage;
      store_packed_o<true>(epilogue_params, nullptr, thread_idx, qo_tile_idx, qo_head_idx,
                           qo_indptr, qo_len);
    } else {
      Tensor mO = make_tensor(make_gmem_ptr(epilogue_params.O_ptr), epilogue_params.layout_O);
      Tensor gO = get_local_tile_tensor(mO, select<0, 1>(TileShape_PDV{}), qo_head_idx, qo_indptr,
                                        qo_len)(_, _, qo_tile_idx);  // (O, D)
      Tensor cO = cute::make_identity_tensor(gO.shape());            // (O, D) -> (o_idx, d_idx)

      TiledCopyO tiled_copy_O;
      auto thr_copy_O = tiled_copy_O.get_thread_slice(thread_idx);
      Tensor tOgO = thr_copy_O.partition_D(gO);  // (CPY, CPY_O, CPY_D)
      Tensor tOrO = make_fragment_like(tOgO);    // (CPY, CPY_O, CPY_D)
      clear(tOrO);
      Tensor tOcO = thr_copy_O.partition_D(cO);  // (CPY, CPY_O, CPY_D)
      Tensor tOgOGroup = flatten_1(tOgO);        // (CPY, (CPY_O, CPY_D))
      Tensor tOrOGroup = flatten_1(tOrO);        // (CPY, (CPY_O, CPY_D))
      Tensor tOcOGroup = flatten_1(tOcO);        // (CPY, (CPY_O, CPY_D))

      const int qo_tile_size = get<0>(TileShape_PDV{});
      int valid_qo_tile_size = std::min<int>(qo_len - qo_tile_idx * qo_tile_size, qo_tile_size);
      if (valid_qo_tile_size == qo_tile_size) {
        copy(tiled_copy_O, tOrOGroup, tOgOGroup);
      } else {
        auto predicate_fn = [&](auto coords) {
          auto s_coords = tOcOGroup(_0{}, coords);
          return elem_less(get<0>(s_coords), valid_qo_tile_size);
        };
        copy_if(tiled_copy_O, predicate_fn, tOrOGroup, tOgOGroup);
      }
    }
    static_assert(CTA_Q <= NUM_MMA_THREADS);
    if (epilogue_params.lse_ptr && thread_idx < CTA_Q) {
      store_lse(epilogue_params, qo_tile_idx * CTA_Q + thread_idx, qo_head_idx, qo_indptr, qo_len,
                -math::inf);
    }
  }
};

}  // namespace flashinfer

#endif  // FLASHINFER_ATTENTION_HOPPER_EPILOGUE_CUH_
