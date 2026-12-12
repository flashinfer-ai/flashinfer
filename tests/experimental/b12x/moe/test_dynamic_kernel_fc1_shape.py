"""Compiled FC1 weight extent of the dynamic MoE kernel.

The dynamic kernel addresses each expert's FC1 weights with the compiled
expert stride, so the compiled row extent must match the prepared layout.
w4a8_nvfp4 prepares FC1 with each gated half padded to the 128-row level
tile; compiling the unpadded 2n reads every expert after the first at the
wrong offset when n % 128 != 0 (n=320: 640 compiled rows vs 768 prepared).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_ptr

from b12x.moe.fused_moe import _impl
from b12x.moe._shared.kernels.dynamic import MoEDynamicKernelBackend
from b12x._lib.compiler import compile as b12x_compile


class _Compiled(Exception):
    pass


def _compiled_fc1_shape(
    monkeypatch, quant_mode: str, n: int, k: int = 2048, E: int = 8
):
    """Return (rows, k_extent, experts) of the FC1 weight operand compiled for n."""
    shapes = []
    make_fake = _impl.cute.runtime.make_fake_compact_tensor

    def record(dtype, shape, *args, **kwargs):
        shapes.append((tuple(shape), kwargs.get("stride_order")))
        return make_fake(dtype, shape, *args, **kwargs)

    def stop(*args, **kwargs):
        raise _Compiled

    monkeypatch.setattr(_impl.cute.runtime, "make_fake_compact_tensor", record)
    monkeypatch.setattr(_impl, "b12x_compile", stop)
    monkeypatch.setattr(_impl, "_DYNAMIC_KERNEL_CACHE", {})
    with pytest.raises(_Compiled):
        _impl._get_dynamic_kernel(
            E,
            64,
            k,
            n,
            2,
            128,
            topk_ids_dtype=torch.int32,
            fast_math=True,
            mac_override=148,
            activation="silu",
            quant_mode=quant_mode,
        )
    # FC1 is the first expert-major weight operand: (rows, K extent, E).
    return next(
        shape
        for shape, order in shapes
        if order == (1, 0, 2) and len(shape) == 3 and shape[2] == E
    )


class _DenseScalePartitionProbe:
    def __init__(self, backend):
        self.backend = backend

    @cute.jit
    def __call__(self, sfa_ptr: cute.Pointer, sfb_ptr: cute.Pointer):
        import cutlass.utils.blockscaled_layout as blockscaled_utils

        backend = self.backend
        backend._setup_attributes()
        sfa = cute.make_tensor(
            sfa_ptr,
            blockscaled_utils.tile_atom_to_shape_SF(
                (*backend.sfa_tile_shape_mk, 1), backend.sf_vec_size
            ),
        )
        sfb = cute.make_tensor(
            sfb_ptr,
            blockscaled_utils.tile_atom_to_shape_SF(
                (*backend.sfb_tile_shape_nk, 1), backend.sf_vec_size
            ),
        )
        thr_mma = backend.tiled_mma.get_slice(0)
        sfa_fragment = backend._dense_cls._partition_fragment_SFA(
            backend, sfa[None, None, 0], thr_mma, 0
        )
        sfb_fragment = backend._dense_cls._partition_fragment_SFB(
            backend, sfb[None, None, 0], thr_mma, 0
        )
        assert cute.rank(sfa_fragment) == 3
        assert cute.rank(sfb_fragment) == 3


def test_dynamic_backend_partitions_sf_without_receiver_helper() -> None:
    """The dynamic backend borrows dense partitioning through ``_dense_cls``."""
    backend = MoEDynamicKernelBackend(
        16,
        (128, 128),
        activation="silu",
        quant_recipe="nvfp4",
    )
    backend.a_dtype = backend.b_dtype = cutlass.Float4E2M1FN
    backend.sf_dtype = cutlass.Float8E4M3FN
    backend.a_layout = backend.b_layout = backend.c_layout = (
        cutlass.utils.LayoutEnum.ROW_MAJOR
    )
    scale = make_ptr(backend.sf_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    b12x_compile(_DenseScalePartitionProbe(backend), scale, scale)


@pytest.mark.parametrize("n,rows", [(320, 768), (384, 768), (1024, 2048)])
def test_w4a8_nvfp4_fc1_covers_padded_gate_and_up_halves(monkeypatch, n, rows):
    assert _compiled_fc1_shape(monkeypatch, "w4a8_nvfp4", n)[0] == rows
