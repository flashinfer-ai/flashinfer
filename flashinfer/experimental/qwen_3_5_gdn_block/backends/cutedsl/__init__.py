# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The cutedsl backend of the Qwen 3.5 GDN block: one persistent warp-specialized CuTe DSL kernel for SM100
(cc 10.0), decode form, 16 K heads with 32 or 48 V heads.

``admission`` answers the support question without importing the kernel; ``runner`` builds a plan's runner and
imports the kernel (``gdn.CuteDslGdn``) on first use.
"""
