# NVFP4 QToken-KvBlock-Sparse Prims Kernels

`prims/` holds the direct `cutlass.cute` + `cutlass.experimental.primitives`
NVFP4 attention kernels for QToken-KvBlock-Sparse attention on NVIDIA Blackwell
(`SM100a`, `SM103a`, `SM107a`). They execute without `TaskManager` and are
dispatched from [`variants/decode/launch.py`](../../decode/launch.py) whenever
`supports_nvfp4_prims(compile_spec, cfg)` holds.

## Eligibility

- **Dtypes and geometry:** BF16 Q, NVFP4 (`float4_e2m1fn`) K/V (interleaved
  `rows` or separate `sep`), BF16 O, `head_dim = 256`, `kv_block_size = 4`,
  any `storage_page_size` that is a positive multiple of 4 (`16`, `32`, `64`,
  `128`, or non-power-of-two hybrid page sizes such as `1088` / `3744`).
- **Layouts:** compact `HND` (2D TMA `gather4`) or compact `NHD` (3D TMA
  payload with warp-wide `LDG.128` -> `STS.128` scale staging for `sep`).
- **Queries:** packed variable-length `qo_indptr` for any `group_size` (`G >= 1`,
  `B >= 1`), or fixed-shape `G = 1` (`fixed_query_len = 1`).
- **Unsupported options fall back to the `TaskManager` decode kernel:** FP8 Q,
  BF16/FP8 K/V, non-256 head dims, `kv_block_size != 4`, non-compact exotic
  K/V strides, attention sinks, sliding-window causal masks, LSE output, and
  device-tensor scales.

## Architecture

### Main 16-warp `tcgen05` kernel (`kernel.py`)

Each 512-thread CTA packs 100% of the 65,536-register SM register file across
four warp groups with zero local spills:

| Warp group | Warps | Regs / thread | Role |
| --- | --- | ---: | --- |
| WG0 | 0–3 | 240 | Softmax, sparse membership masking, in-place TMEM `P`, inline lazy `scale_o`, direct `STG.256` epilogue |
| WG1–2 | 4–11 | 96 | NVFP4 -> BF16 SW128 transform into unified 32-KiB D128 half-stages (`rows` 0-way `LDS.128` scales; `sep` hoisted loads) |
| WG3 | 12 | 80 | `tcgen05` QK / PV MMA issuer (S0/S1 double-buffered TMEM with in-place BF16 P0/P1, 2x64 P streaming on Q128) |
| WG3 | 13–14 | 80 | Raw K/V TMA loader warps (3-stage raw ring; 2D `gather4` for HND, 3D `tile` + `LDG.128` scales for NHD) |
| WG3 | 15 | 80 | Throttled CLC scheduler (`t = n_tiles - 3` lookahead) on persistent launches; 3rd scale loader on non-persistent HND `sep` |

### Execution modes

- **Zero-TMEM direct `G = 1` (`g1_direct.py`):** bypasses TMEM/TMA prologue for
  short contexts (`kv_len <= 8` SIMT `fma.rn.bf16x2` fast kernel; `kv_len <= 64`
  single-pass overlapped `mma.sync.m16n8k16` HMMA kernel).
- **Cooperative Cluster-DSMEM split-KV (`reduce.py`):** post-mainloop, all 16
  warps cooperatively reduce partials in dead `sXF` SMEM across `cluster=[S, 1, 1]`
  (`S = 2..16`), eliminating standalone `reduction.py` launches.
- **Persistent CLC + Tail-64 2-Split (`kernel.py`, `launch.py`):** wave-aware
  tail splitting splits the final 64 longest-first routes into two halves with
  a lock-free WG0 L2 blend when `W >= 400` and `0 < W % 152 <= 88`.
- **1-wave minimax water-filling (`WF-152`):** on `rows` split-KV launches with
  `num_routes * H_kv == 64` and `max_kv_len > 2048`, an on-GPU 1-warp binary
  search packs variable per-route splits into one full SM wave.

## Source map

| File | Owns |
| --- | --- |
| [`__init__.py`](__init__.py) | Package exports (`Nvfp4PrimsConfig`, `supports_nvfp4_prims`, `make_nvfp4_prims_config`, `launch_nvfp4_prims`) |
| [`config.py`](config.py) | `Nvfp4PrimsConfig`, TMEM/SMEM/mbarrier layout constants, eligibility checks |
| [`ptx.py`](ptx.py) | SM100/SM103 inline-PTX intrinsics (TMA, TMEM, NVFP4 dequant, softmax, `STG.256`, DSMEM) |
| [`load.py`](load.py) | Route/work decoding, fragment locator resolution, HND/NHD K/V and scale loaders |
| [`transform.py`](transform.py) | NVFP4 -> BF16 SW128 transform helpers (`rows` and `sep`) |
| [`reduce.py`](reduce.py) | 16-warp Cooperative Cluster-DSMEM and fused L2 split-KV reducers |
| [`kernel.py`](kernel.py) | Main 16-warp `tcgen05` `@cute.kernel` (`qsa_nvfp4_prims_kernel`) |
| [`g1_direct.py`](g1_direct.py) | Zero-TMEM direct `G = 1` SIMT and `mma.sync` HMMA kernels |
| [`launch.py`](launch.py) | TMA descriptor construction and runtime dispatch |
