# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Centralized constants for the prims_ts VC-Attention variant."""

from __future__ import annotations

import math

import torch

from ...common.tensors import (
    SUPPORTED_COMPUTE_CAPABILITIES as _TCGEN05_COMPUTE_CAPABILITIES,
)
from ..sage.config import (
    INT8_QK_COMPUTE_CAPABILITIES as _TCGEN05_INT8_QK_CAPABILITIES,
)

# ---------------------------------------------------------------------------
# Architecture capabilities
# ---------------------------------------------------------------------------
# Non-tcgen05 architectures served by the SM90 WGMMA and SM120 warp-MMA kernels.
VC_NON_TCGEN05_COMPUTE_CAPABILITIES = ((9, 0), (12, 0))
# All architectures supporting VC-Attention plans (SM107 is excluded).
VC_COMPUTE_CAPABILITIES = tuple(
    sorted(
        (
            *VC_NON_TCGEN05_COMPUTE_CAPABILITIES,
            *(c for c in _TCGEN05_COMPUTE_CAPABILITIES if c != (10, 7)),
        )
    )
)
# Architectures with INT8 tensor cores used by VC-Attention-QK8.
VC_INT8_QK_COMPUTE_CAPABILITIES = tuple(
    sorted((*VC_NON_TCGEN05_COMPUTE_CAPABILITIES, *_TCGEN05_INT8_QK_CAPABILITIES))
)

# ---------------------------------------------------------------------------
# Geometry, tile sizes, and quantization limits
# ---------------------------------------------------------------------------
VC_HEAD_DIM = 128
VC_Q_BLOCK_SIZE = 128
VC_K_BLOCK_SIZE = 128
# K of the bf16 UMMA mean step (one kind::f16 K step).
VC_MEAN_MMA_K = 16
# Mean UMMA steps issued back to back per group of tiles; each tile takes two
# of a step's 16 K slots (bf16 hi/lo row sum).
VC_MEAN_OPERANDS = 2
VC_MEAN_GROUP_TILES = VC_MEAN_OPERANDS * VC_MEAN_MMA_K // 2

E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max
INT8_QK_MAX = float(torch.iinfo(torch.int8).max)
VC_QK8_DTYPES = (torch.float8_e4m3fn, torch.int8)
VC_PARAM_DTYPES = {
    "q_scale": torch.float32,
    "k_scale": torch.float32,
    "v_scale": torch.float32,
    "tile_means": torch.bfloat16,
}

LOG2E = math.log2(math.e)
VC_HADAMARD_NORM = 1.0 / math.sqrt(VC_HEAD_DIM)

# ---------------------------------------------------------------------------
# V-Smooth schedule and online k-means defaults
# ---------------------------------------------------------------------------
VC_SMOOTH_STEP_FRACTION = 0.25
VC_PERM_REFRESH_EVERY = 4
VC_KMEANS_CLUSTERS = 64
VC_KMEANS_ITERS = 3
VC_KMEANS_SEED = 0

# ---------------------------------------------------------------------------
# CuTe DSL compilation and kernel constants
# ---------------------------------------------------------------------------
VC_COMPILE_OPTIONS = "--enable-tvm-ffi --opt-level 3"

# SM90 / SM120 attention kernels
QT = VC_Q_BLOCK_SIZE
KT = VC_K_BLOCK_SIZE
HEAD_DIM = VC_HEAD_DIM
WARP_MMA_THREADS = 256
WGMMA_THREADS = 384  # 1 producer WG (128) + 2 compute WGs (256)
V_STAGE_BYTES = KT * HEAD_DIM
MU_OPERAND_BYTES = 4096
EP_ROW_STRIDE_BYTES = 272
WGMMA_O_ACC_BYTES = 256 * 64 * 4  # 64 KiB periodic FP32 promotion buffer for long KV
WGMMA_O_FLUSH_PERIOD = 8
# Above this |m|, -8*m + VC_EXPCAST_CODE_BIAS loses sub-code FP32 precision.
VC_EXPCAST_LARGE_M_THRESHOLD = 65536.0

# Operand preparation kernels (kernel/prepare.py)
PREPARE_THREADS = 256
PREPARE_COLS_PER_THREAD = 8
PREPARE_COL_GROUPS = VC_HEAD_DIM // PREPARE_COLS_PER_THREAD
PREPARE_ROW_GROUPS = PREPARE_THREADS // PREPARE_COL_GROUPS
PREPARE_ROWS_PER_THREAD = VC_K_BLOCK_SIZE // PREPARE_ROW_GROUPS
PREPARE_WORDS = PREPARE_COLS_PER_THREAD // 2
PREPARE_MU_ELEMS = (VC_HEAD_DIM * VC_MEAN_MMA_K // 256) * 256
PREPARE_SELECT_BINS = 256

__all__ = [
    "E4M3_MAX",
    "EP_ROW_STRIDE_BYTES",
    "HEAD_DIM",
    "INT8_QK_MAX",
    "KT",
    "LOG2E",
    "MU_OPERAND_BYTES",
    "PREPARE_COLS_PER_THREAD",
    "PREPARE_COL_GROUPS",
    "PREPARE_MU_ELEMS",
    "PREPARE_ROWS_PER_THREAD",
    "PREPARE_ROW_GROUPS",
    "PREPARE_SELECT_BINS",
    "PREPARE_THREADS",
    "PREPARE_WORDS",
    "QT",
    "VC_COMPILE_OPTIONS",
    "VC_COMPUTE_CAPABILITIES",
    "VC_EXPCAST_LARGE_M_THRESHOLD",
    "VC_HADAMARD_NORM",
    "VC_HEAD_DIM",
    "VC_INT8_QK_COMPUTE_CAPABILITIES",
    "VC_KMEANS_CLUSTERS",
    "VC_KMEANS_ITERS",
    "VC_KMEANS_SEED",
    "VC_K_BLOCK_SIZE",
    "VC_MEAN_GROUP_TILES",
    "VC_MEAN_MMA_K",
    "VC_MEAN_OPERANDS",
    "VC_NON_TCGEN05_COMPUTE_CAPABILITIES",
    "VC_PARAM_DTYPES",
    "VC_PERM_REFRESH_EVERY",
    "VC_QK8_DTYPES",
    "VC_Q_BLOCK_SIZE",
    "VC_SMOOTH_STEP_FRACTION",
    "V_STAGE_BYTES",
    "WARP_MMA_THREADS",
    "WGMMA_O_ACC_BYTES",
    "WGMMA_O_FLUSH_PERIOD",
    "WGMMA_THREADS",
]
