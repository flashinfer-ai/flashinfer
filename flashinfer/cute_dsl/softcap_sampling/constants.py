"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Every constant shared by the softcap-sampling modules. Pure Python: importing it needs
neither CUDA nor CuTe DSL.
"""

# --- RNG contract ----------------------------------------------------------------------------
MAX_SEED = 2**32  # an int seed is the 32-bit Philox key word k0
# Philox4x32-10 (Random123; Triton's tl.philox): round multipliers and key increments.
PHILOX_ROUND_A = 0xD2511F53
PHILOX_ROUND_B = 0xCD9E8D57
PHILOX_KEY_A = 0x9E3779B9
PHILOX_KEY_B = 0xBB67AE85

LOG2E = 1.4426950408889634

# --- Supported inputs and launch geometry (CuTe-DSL kernels) ---------------------------------
VOCAB_SIZE = 262144  # the one vocabulary the kernels serve (Gemma)
# Rows per call: the kernels' Philox counter (r * V + c) >> 2 is one 32-bit word, and
# row // rows_per_temperature is a 16-bit magic division.
MAX_ROWS = 65535
MIN_SOFTCAP = 2.0**-16
MAX_SOFTCAP = 64.0

CTAS_PER_ROW = 8  # CTAs of a cooperative row group, each owning VOCAB_SIZE / 8 columns
HELPER_CTAS = 4  # helper CTAs on the SMs the cooperative grid leaves idle
# Ratio of a helper row's time to one cooperative row period on H200; only balances the
# helper suffix length against the cooperative grid.
HELPER_ROW_COST = 10.0
# Rows one cold-entropy CTA covers at most: one temperature per thread of its prefetch.
COLD_CTA_ROWS = 1024
