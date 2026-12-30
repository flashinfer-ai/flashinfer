# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM-specialized dispatch of the Rubin dgrad megakernel without a combine (``dispatch_mode`` "sm_specialized" with
``token_back_mode`` None): ``K`` dFC2-role clusters prefer dFC2 (never pull) and fill their tail with dFC1 once dFC2
drains; the other (dFC1-role) clusters pull the rank's dispatch over NVLink into the receive pool while running dFC1
with B reuse; the combine runs in the combine-with-wgrad kernel.

* ``plan``  -- host/device role split and placement (``SmDispatchRolePlan``: tunable ``dfc2_role_clusters`` knob,
  ``N // 2`` fallback when omitted;
  locality-domain parity map or stride map);
* ``ring``  -- the operand unit ring shared with the GEMM producers (``OperandUnitRing``, ``RingState``: lent units,
  grant and grow);
* ``role``  -- the dispatch as the token comm of the kernel's transfer warps (``TokenCommDeterministicSmSpecialized``:
  locate, pull, store, ready publish);
* ``sync``  -- the early kernel tail and the router's sizes copy it needs (``EarlyTail``, ``EarlySizesRouter``).

The kernel side (scheduler roles, unit-ring producers / MMA, eight-warp epilogue) is in
``sources/kernel_src/rubin/training/mega/bwd_dglu`` and ``sources/kernel_src/schedulers``. Import the submodules
directly: the scheduler imports ``plan`` without the token comm.
"""
