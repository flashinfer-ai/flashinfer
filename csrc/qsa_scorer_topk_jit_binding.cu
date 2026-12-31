// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;

void QsaScorerTopk(TensorView q, TensorView k_cache, TensorView page_indices, TensorView indptr,
                   TensorView seq_lens, Optional<TensorView> token_to_req,
                   Optional<TensorView> blk_base, int64_t reduction, TensorView indices,
                   Optional<TensorView> bitmap, Optional<TensorView> error);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, QsaScorerTopk);
