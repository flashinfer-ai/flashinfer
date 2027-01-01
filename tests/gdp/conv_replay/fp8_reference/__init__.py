# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP64 reference of the FP8 path for test_fp8.py (CPU, numpy / torch).

e4m3          bit-exact models of the E4M3 conversions the kernels use (cvt.rn / cvt.rs .satfinite)
quant         the FP8 row quantizers (E4M3 codes + one FP32 scale per row) of the checkpoint, K / Q and U stores
reference     reference_step: tests/reference.py's FP64 step with the FP8 storage contract (`Contract`)
standard      the per-step judge (`judge`, `verdict`): term-magnitude limits computed from the reference's own
              operands and the kernels' declared arithmetic
bits_fixture  an exact-fold flush whose stored checkpoint codes are a pure function of the seed word
"""
