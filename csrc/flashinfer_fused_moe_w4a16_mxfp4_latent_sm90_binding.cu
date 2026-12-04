/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "tvm_ffi_utils.h"

int64_t w4a16_mxfp4_latent_routed_moe_workspace_size_run(int64_t num_tokens);

void w4a16_mxfp4_latent_routed_moe_run(TensorView x, TensorView w13p, TensorView w13s,
                                       TensorView w2p, TensorView w2s, TensorView ids,
                                       TensorView tw, TensorView workspace, TensorView out);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(w4a16_mxfp4_latent_routed_moe_workspace_size,
                              w4a16_mxfp4_latent_routed_moe_workspace_size_run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(w4a16_mxfp4_latent_routed_moe, w4a16_mxfp4_latent_routed_moe_run);
