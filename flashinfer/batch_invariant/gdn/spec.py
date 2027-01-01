# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The GDN class identity and its FlashInfer input contract."""

CLASS = "gdn.bf16.c64"
#: The kernel's chunk: boundaries are absolute multiples of it.
CHUNK = 64
HEAD_DIM = 128
#: The compute capabilities the class is stated and tested for: SM100 (B200), SM103 (B300) and SM107 (Rubin).
GDN_ARCHS = ((10, 0), (10, 3), (10, 7))


def spec_fingerprint() -> str:
    """Digest the kernels that actually execute the batch-invariant term."""
    from cudnn.linear_attention.batch_invariant.gdn.spec import (
        spec_fingerprint as provider_fingerprint,
    )

    return provider_fingerprint()
