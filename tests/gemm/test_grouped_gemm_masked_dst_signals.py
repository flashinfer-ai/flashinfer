"""An expert's ``dst_signals`` entry must not be complete before its output is written."""

import pytest
import torch

from flashinfer.cute_dsl.utils import get_num_sm, is_cute_dsl_available
from flashinfer.gemm import grouped_gemm_nt_masked
from flashinfer.utils import get_compute_capability


# With hidden size 7168 a tile is 128 x 128 and takes four stores, so a CTA passes its
# 256th store once the experts have more than about 64 * num_sm / 56 * 128 rows in all.
@pytest.mark.parametrize("rows", [(2000,) * 4, (8000,) * 4], ids=["short", "long"])
def test_dst_signals_follow_output(rows):
    if not is_cute_dsl_available():
        pytest.skip("Please `pip install nvidia-cutlass-dsl`")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    if get_compute_capability(device) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Masked grouped GEMM with dst_signals requires SM100/SM103/SM107")

    l, n, k = len(rows), 7168, 4096
    m = (max(rows) + 127) // 128 * 128
    num_sm = get_num_sm(device)

    # NVFP4 operands with every element 0.5 and every scale 1: the output is finite.
    def operand(height):
        data = torch.full((l, height, k // 2), 0x11, dtype=torch.uint8, device=device)
        scale = torch.full(
            (l, height // 128, k // 64, 32, 4, 4), 127, dtype=torch.uint8, device=device
        )
        return data.permute(1, 2, 0), scale.permute(3, 4, 1, 5, 2, 0)

    a, b = operand(m), operand(n)
    masked_m = torch.tensor(rows, dtype=torch.int32, device=device)
    out = torch.empty((l, m, n), dtype=torch.bfloat16, device=device)
    signals = torch.zeros(l, dtype=torch.uint32, device=device)

    def gemm():
        grouped_gemm_nt_masked(
            a,
            b,
            out.permute(1, 2, 0),
            masked_m,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e8m0fnu",
            c_dtype="bfloat16",
            sf_vec_size=16,
            sm_count=num_sm,
            dst_signals=signals,
        )

    gemm()  # compile
    num_probes = 500
    seen_signals = torch.zeros((num_probes, l), dtype=torch.uint32, device=device)
    seen_rows = torch.zeros((num_probes, l, 256), dtype=out.dtype, device=device)
    probe_stream = torch.cuda.Stream(device)
    probed_during_gemm = 0
    for _ in range(10):
        out.fill_(float("nan"))
        signals.zero_()
        torch.cuda.synchronize()
        start = torch.cuda.Event()
        start.record()
        gemm()
        done = torch.cuda.Event()
        done.record()
        # On another stream, copy the signals first and the end of each expert second.
        num_seen = 0
        with torch.cuda.stream(probe_stream):
            probe_stream.wait_event(start)
            while num_seen < num_probes:
                seen_signals[num_seen].copy_(signals)
                for e, r in enumerate(rows):
                    seen_rows[num_seen, e].copy_(out[e, r - 1, -256:])
                num_seen += 1
                if num_seen % 16 == 0 and done.query():
                    break
        torch.cuda.synchronize()

        assert torch.all(signals == num_sm)
        complete = seen_signals[:num_seen].to(torch.int64) == num_sm
        unwritten = torch.isnan(seen_rows[:num_seen]).any(-1)
        early = (complete & unwritten).sum(0).tolist()
        assert early == [0] * l, f"signalled before written, per expert: {early}"
        probed_during_gemm += int((~complete).any(1).sum())
    if rows[0] == 8000:  # a short GEMM may end before the first probe
        assert probed_during_gemm > 0, "no probe ran during the GEMM"
