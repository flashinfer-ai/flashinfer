# SM120 Fused-TP Low-Latency MoE (`flashinfer.megamoe.sm120_fused_tp`)

`Sm120FusedTpMoELayer` provides low-latency tensor-parallel MoE kernels for
SM120 (`sm_120a`, compute capability 12.0) targeted at small-batch decode
(`B <= 32` per rank) where tensor parallelism eliminates expert-load imbalance
and minimizes synchronization latency.

## Key Capabilities

- **Three topology-specialized kernels behind one API**:
  - `tp_moe_lsa.cuh`: 4-GPU PCIe LSA and 8-GPU single-domain direct BAR1 P2P
    (`W4A4` / `W4A8` / fused `BF16` input quantization, 32-column `I_real`/`I_pad`
    slicing).
  - `tp_moe_w4a8_lsa.cuh`: W4A8 LSA fast-path with fused `BF16 -> MXFP8` input
    quantization, route-first scheduling, and shared-memory self-staging.
  - `tp_moe_hier_8g.cuh`: 8-GPU hierarchical 4+4 socket LSA + NCCL GDAKI GIN
    (plus `8g_gin_direct` for 1:1 NIC hosts), featuring a `kMaxSmallP2P=16`
    cross-socket BAR1 P2P fast path for low-concurrency decode (`T <= 16`).
- **Peer-context-free BAR1 topology probe**: probes direct BAR1 P2P write
  bandwidth through a temporary NCCL symmetric window without opening extra
  CUDA peer contexts.
- **Default BF16/INT8 `ReturnCodec`**: supports `kLosslessBf16` (default) and
  `kLosslessInt8` (where `kLosslessBf16` is exact BF16 and `kLosslessInt8` is
  high-precision block-scaled INT8, near-lossless); FP6 and other lossy return
  codecs are disabled by default and rejected at both Python and C++ boundaries.

## Source Layout

| Component | Path |
| --- | --- |
| Device CUDA headers (pure CUDA, zero Torch headers) | `include/flashinfer/megamoe/sm120_fused_tp/` |
| TVM-FFI host bindings | `csrc/megamoe/sm120_fused_tp/` |
| FlashInfer JIT module generators | `flashinfer/jit/megamoe_sm120_fused_tp.py` |
| Python runtime & topology probe | `flashinfer/megamoe/sm120_fused_tp.py` |
| CPU & Multi-rank GPU tests | `tests/cpu/moe/test_sm120_fused_tp_cpu.py`, `tests/moe/test_sm120_fused_tp_multirank.py` |
