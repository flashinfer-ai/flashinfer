# SM120 Unified Fused-EP MegaMoE (`sm120_mxfp4_fused_ep`)

`sm120_mxfp4_fused_ep` is a single-pipeline persistent cooperative MegaMoE
kernel backend for SM120 (`sm_120a`, compute capability 12.0) supporting both
**W4A4** (`MXFP4 x MXFP4`) and **software-unpacked W4A8** (`MXFP4 x MXFP8` with
software FP8 unpacking, `fp8_unpack_mode=0`) with BF16 output.

## Key Capabilities

- **Unified multi-tile schedule**: `small128`, `mid64`, `mid128`, `fast160`, `tma128`,
  `tma160`, `tma256`, and `large256` tile pipelines with zero-exit-barrier
  (`zb1`), local expert folding (`local_fold`), and `pg9` 7-peer BAR1 cliff
  mitigation.
- **Heterogeneous SM120 topology auto-adaptation**:
  - 4-GPU PCIe LSA (`all_lsa_bar1`)
  - 8-GPU single-domain PEX direct BAR1 P2P (`all_lsa_bar1`, `fast_8g_bar1`)
  - 8-GPU dual-socket 4+4 LSA + GDAKI GIN (`hybrid_lsa_gin` / `all_gin`)
  - 8-GPU 1:1 NIC GDAKI GIN (`all_gin` / `hybrid_lsa_gin`)
  - Per-chunk `prefill_adaptive` routing (`hybrid_lsa_gin` on uniform
    `>=1024`-token chunks when GIN is healthy, auto-falling back to
    `all_lsa_bar1` on skewed/small chunks or non-GIN hosts).
- **Default BF16/INT8 `ReturnCodec`**: defaults to `LOSSLESS_AUTO` (selects
  between `LOSSLESS_BF16` and `LOSSLESS_INT8`; lossy FP6 is never activated by
  default).
- **CUDA Graph & Online EPLB**: supports static `compile_tokens_per_rank` token
  buckets (zero host synchronization during replay) and native in-kernel
  `int32[logical_E]` `expert_remap` for pointer-invariant physical weight
  rebalancing.

## Source Layout

| Component | Path |
| --- | --- |
| Device CUDA headers (pure CUDA, zero Torch headers) | `include/flashinfer/megamoe/sm120_fused_ep/` |
| TVM-FFI launcher & split template instantiations | `csrc/megamoe/sm120_fused_ep/` |
| FlashInfer JIT module generator | `flashinfer/jit/megamoe_sm120_fused_ep.py` |
| `flashinfer.moe_ep` backend (`@register_mega_kernel`) | `flashinfer/moe_ep/backends/mega/kernel/sm120/mxfp4_fused_ep/` |
| CPU & Multi-rank GPU tests | `tests/cpu/moe_ep/test_sm120_fused_ep_cpu.py`, `tests/moe_ep/test_moe_ep_sm120_fused_ep_multirank.py` |
