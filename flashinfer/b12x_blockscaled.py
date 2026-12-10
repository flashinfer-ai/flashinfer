# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.

"""Experimental B12X blockscaled GEMM entry points (SM12x)."""

from .api_logging import flashinfer_experimental_api


@flashinfer_experimental_api(feature="B12X mm_nvfp4_input")
def mm_nvfp4_input(values, scales, rhs, *, plan, out=None, workspace=None, stream=None):
    """BF16 ``[M, N]`` = pre-quantized NVFP4 activation x packed NRV weight.

    ``values`` is the packed E2M1 activation ``[M, K/2]``; ``scales`` holds its
    E4M3 per-16 block scales in the F8_128x4 swizzled layout, padded to 128 rows,
    made with activation global scale 1. ``rhs`` is a packed NRV weight
    (``b12x.gemm.blockscaled.pack_weight``) and ``plan`` its prepared A4 plan.
    ``out`` (contiguous, 16-byte-aligned BF16 ``[M, N]``) receives the result in
    place; the plan must then be prepared with ``out``. See
    ``flashinfer/experimental/b12x/NRV2.md`` for formats and limitations.
    """
    from .experimental.b12x.gemm.blockscaled.api import mm_nvfp4_input as run

    return run(
        values, scales, rhs, plan=plan, out=out, workspace=workspace, stream=stream
    )
