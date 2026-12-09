"""Two-GPU test of the ``auto`` route of the sm_107a MXFP8 decode programs of
``mm_mxfp8(out_dtype=torch.float16)``: a call whose operands live on a device
that captures a CUDA graph builds nothing.

It needs two 212-SM sm_107a devices visible to one process, so the whole file
runs alone across the allocation.
"""

import pytest
import torch

import flashinfer.gemm.cake_mxfp8_decode_gemm as host
from flashinfer import mm_mxfp8
from flashinfer.gemm import _cake_sm107a_decode as gate
from tests.gemm.test_cake_mxfp8_decode_gemm import F16, KILL, _nan_out, _problem

pytestmark = [
    pytest.mark.node_exclusive,
    pytest.mark.gpu_resources(count=2, architecture=107),
]


def _two_serving_gpus():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    return all(
        gate.device_serves(torch.device("cuda", i))
        and gate.cake_locality.memory_at_full_clock(i)
        for i in (0, 1)
    )


@pytest.mark.skipif(
    not _two_serving_gpus(),
    reason="needs two 212-SM sm_107a devices with the memory at its full clock",
)
def test_auto_builds_nothing_while_the_operands_device_captures(monkeypatch):
    """GPU 1's operands while GPU 1's stream captures and the current device is
    GPU 0: auto builds nothing; the next eager call builds the program and runs
    it with the explicit call's bits."""
    monkeypatch.delenv(KILL, raising=False)
    fresh = gate.Programs(host._PROGRAMS._loader, host._PROGRAMS._args)
    loads = []
    real = fresh._load
    monkeypatch.setattr(fresh, "_load", lambda i: (loads.append(i), real(i))[1])
    monkeypatch.setattr(host, "_PROGRAMS", fresh)
    with torch.cuda.device(1):
        a, w, a_sf, w_sf, _ = _problem(8, 7168, 7168, seed=3)
        out = _nan_out(8, 7168)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.cuda.device(0):
            assert not torch.cuda.is_current_stream_capturing()
            routed = host.dispatch(
                a, w.t(), a_sf, w_sf, out, F16, False, explicit=False
            )
        assert routed is False and loads == []
        assert host.dispatch(a, w.t(), a_sf, w_sf, out, F16, False, explicit=False)
        assert loads == ["T16_K3_S17"]
        explicit = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
        torch.cuda.synchronize()
        assert torch.equal(out, explicit)
