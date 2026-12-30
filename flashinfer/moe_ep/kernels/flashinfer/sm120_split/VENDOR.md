# SM120 W4A8 Split Kernel Drop

This directory contains the SM120 MXFP4/MXFP8 split implementation at commit
`6aa25a07fe14afcf0c05323139551cd0533c07b0`.

This update includes N64 compact SFB loads, cached-scale GPU-acquire visibility,
and shape-bounded local-combine prefill tuning (`KERNEL_CACHE_ABI=35`).
FlashInfer-specific child-graph capture and vendored import adaptations are
preserved when applying upstream kernel changes.

The vendored scalar-scale MMA helper also includes the upstream compatibility
fix for CuTeDSL releases that removed the intermediate SM120 MMA operation.
FlashInfer fixes both scalar byte selectors at zero because each E8M0 scale
occupies the low byte of its register. Both the scalar and packed-scale paths mark the
warp-collective MMA as side-effecting.

Release preparation adjusts source comments and runner help text without
changing kernel calculations or launch settings.

The local frontend experiment adds 384/512/1024/2048/4096 row buckets between
the existing decode buckets and caller-provided workspace capacity. Buckets
are prepared lazily and remain part of the kernel and frontend graph cache
keys; they are not additional workspace capacities.

The raw package is named `moe_sm120_mxfp4mxfp8_split`; its weight/activation
contract is MXFP4 E2M1 x MXFP8 E4M3 with E8M0 K32 scales.
The FI adapter is `flashinfer/moe_ep/shims/sm120/split_cutedsl/`.
Backends use its package exports rather than raw modules.

The first integration supports the production same-NUMA `p2p_direct` path.
The standalone cross-NUMA IBGDA transport remains outside this drop until its
transport state is exposed through the framework API.

The same-NUMA drop includes the production dispatch rank cache and owner-local
combine policies. Their caller-stream reset, graph launch events, and finalizer
form one replay ownership protocol and must be updated together with the raw
kernel source.

Green Context execution requires CUDA toolkit 13+ and compatible `cuda-bindings`
exposing `CUdevSmResource.minSmPartitionSize` and `smCoscheduledAlignment`.
The W4A8 GPU integration tests skip unsupported toolkit/bindings combinations,
including CUDA 12.9; host-only bucket and cache-key tests remain enabled. This
test gate does not add CUDA 12.9 runtime support.

Multi-rank execution requires NVSHMEM 3.7.0 and the matching
`nvshmem4py-cu13` 0.3.1 Python bindings. Single-rank execution can set
`MEGA_NO_DIST=1` and does not import NVSHMEM. The backend must be warmed up
collectively before an outer CUDA Graph capture begins.

Layers with identical geometry share activation, routing, K1/K2 scratch, and
combine buffers through FlashInfer's process-level workspace pool. Each layer
keeps a separate native Green Context graph because the graph captures that
layer's weight pointers. Layer execution is sequential, so the graphs safely
reuse the same physical buffers without multiplying the symmetric heap by the
model's MoE layer count.

`runtime/green_context.py` also injects the native Green Context graph as a
child node when an outer CUDA stream capture is active. CUDA does not permit a
plain `cuGraphLaunch` during capture; child-node injection keeps vLLM/FlashInfer
CUDA Graph capture compatible while preserving the K1/K2 SM partitions.

## W4A8 Green Context reuse

The direct-P2P adapter follows the SM120 NVFP4 backend's workspace ownership
model. Within one workspace, sequential layer graphs on the same device share
one K1/K2 Green Context pair per SM split. Layers and compile buckets keep
their own graph executables, streams and events. Different SM splits get
separate pairs. The last workspace user releases all graphs before closing
the pairs. A failed post-capture barrier closes the unpublished graph without
invalidating other layers.

### Device memory on RTX 6000D

A single-GPU test compared per-graph allocation with workspace reuse in
separate processes. Each process kept 26 layers with independent weights
alive. Both used FlashInfer 0.7.8, PyTorch 2.13.0+cu130 and the synthetic
W4A8 test shape (hidden 1024, intermediate 1024, 8 experts, top-4).

| Workload | Live graphs | Context pairs before → after | Free MiB before | Free MiB after | MiB saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| One 64-row bucket | 26 | 26 → 1 | 80,094.12 | 80,344.12 | 250 |
| 12 buckets through 2048 rows | 312 | 312 → 2 | 77,104.12 | 80,204.12 | 3,100 |

The 12-bucket run staged seven live rows per layer with an explicit compile
bucket of 7, 16, 32, 64, 128, 168, 256, 320, 384, 512, 1024 or 2048.
The selected K1/K2 splits were 104/52 and 112/44. Output byte hashes matched
across revisions for both workloads.

The probe synchronized the device and sampled `torch.cuda.mem_get_info()`
with all graphs live, once per configuration. The observed saving was 10 MiB
per avoided pair on this setup. Driver and device differences can change this
cost. These measurements cover retained memory only. They do not establish
peak memory or end-to-end throughput.
