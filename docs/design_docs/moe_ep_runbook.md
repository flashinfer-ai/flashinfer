# moe_ep Runbook

Practical how-to for building, testing, and extending the Expert-Parallel MoE
stack. For the design/architecture, see
[`moe_ep_architecture.md`](./moe_ep_architecture.md).

---

## Build & test environment

### Create the container

Tested on 1×4 GB200 GPUs.

Build the flashinfer-EP PyTorch image (pins NCCL-EP runtime wheels + mega deps:
DeepGEMM, NVSHMEM, CUTLASS DSL) into a `.sqsh`, then launch it:

```shell
export RW=/path/to/flashinfer/repo

# 1. Build the container image
srun --jobid="$SLURM_JOB_ID" -N1 \
  --container-image=nvcr.io/nvidia/pytorch:26.05-py3 \
  --container-save=$RW/flashinfer-ep-pt2605-mega_moe_ep.sqsh \
  --container-mounts=$RW:/host \
  bash -lc 'bash /host/flashinfer/docker/install/build_flashinfer_ep_pytorch.sh'

# 2. Launch an interactive shell in the saved image
export IMG=$RW/flashinfer-ep-pt2605-mega_moe_ep.sqsh
export ROOT=/workspace

srun --jobid="$SLURM_JOB_ID" \
  --overlap \
  --container-image="$IMG" \
  --container-mounts="$ROOT:$ROOT" \
  --container-workdir="$ROOT/flashinfer" \
  --pty bash -l

# 3. (Re)build FlashInfer in editable mode (EP backends are on by default;
#    NCCL-EP needs no build step — nccl-extensions is a base dependency)
BUILD_NIXL_EP=0 \
    pip install --no-cache-dir --no-build-isolation -e .
```

To exercise the NIXL-EP tests, drop `BUILD_NIXL_EP=0` (best-effort build) or set
`BUILD_NIXL_EP=1` (strict — missing build deps abort the install). See
[Running the NIXL-EP tests](#running-the-nixl-ep-tests).

Build flags (tri-state; unset = on, best-effort): `BUILD_NIXL_EP=0` skips the
NIXL-EP meson build, `BUILD_NIXL_EP=1` makes its missing build deps a hard
error, `BUILD_NVEP=0` turns both backends off. Probe availability at runtime
with `have_nccl_ep()`, `have_nixl_ep()`, `available_backends()`.

### CUTLASS DSL version

After the editable install, bring the DSL up to a supported version:

```bash
pip install -U "nvidia-cutlass-dsl[cu13]"   # or pin, e.g. ==4.6.1
```

The pt2605 container ships nvidia-cutlass-dsl **4.5.0**; the cutedsl mega
kernels need ≥ 4.6.x. **4.6.1** is the performance reference. The July 22
microbenchmarks used **4.5.2** with the mainloop workaround.
**4.7.0** passed the drop harness, fused-quant unit tests, and the DeepGEMM,
NVFP4 and MXFP8 MegaMoE multi-rank and oracle suites on 2026-08-10.

History: 4.7.0 used to crash every four-rank
`deep_gemm.fp8_fp4_mega_moe` launch with `CUDA_ERROR_MISALIGNED_ADDRESS`
(bisected on B200 on 2026-08-05). The problem was in `DataPreprocess` in
[`inputs_process.py`](../../flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/comm/inputs_process.py),
which handles fused activation-quant staging. The `50117315d` source drop
fixed it, so the 4.6.1 pin was lifted. The vLLM e2e sections below keep
their own separate **4.5.2** pin (vLLM 0.25.1's requirement) — that pin is for
the vLLM engine env, not for running the moe_ep test suite.

Tolerance note (dsl-version-independent, resolved 2026-08-05): on B200 nodes
`test_moe_ep_mxfp8_cutedsl_mega_multirank_torch_oracle[False]` used to fail by
one bf16 cell (rank 3, |d|=16.0 vs atol=8.0, rel_l2≈0.0017) — the flat atol
was really "1 bf16 ULP at |term|≈2048" calibrated on GB200's rounding, and
where large per-topk terms nearly cancel the achievable agreement is bounded
by the bf16 round-off of the TERMS, not of the final value. The mxfp8 oracle
compares (multirank + single-GPU) now use a per-cell term-magnitude band
derived from the oracle's own pre-reduce terms
(`_assert_mega_oracle_term_band_close` in
`tests/moe_ep/test_mxfp8_cutedsl_preprocess_vs_reference.py`), which is
arch-independent. GB200 verified 2026-08-05; if a B200 run still trips the
band, that is a real signal, not marginality.

### Run tests

`tests/moe_ep/run_tests.sh <target>` — targets and requirements:

| Command | GPUs | Requires |
|---------|------|----------|
| `bash tests/moe_ep/run_tests.sh unit` | 1 (host-only) | none — mocks + single GPU, no multirank |
| `bash tests/moe_ep/run_tests.sh multirank` | 4 | NCCL-EP (NIXL-EP too if built) |
| `bash tests/moe_ep/run_tests.sh split_path_correctness_bf16` | 4 | Blackwell |
| `bash tests/moe_ep/run_tests.sh mega` | 4 | Blackwell sm_100+; DeepGEMM + BF16 + NVFP4 + MXFP8 |

- **unit** — host-only pytest (mocks + single-GPU). The full run accumulates
  native heap damage somewhere in the GPU/DSL/transport stack: with every
  test PASSING, the process aborts either (a) at the first heavy
  import/compile burst — historically
  `test_workspace_pool.py::test_two_nvfp4_layers_share_one_symm_buffer`
  (`Fatal Python error: Aborted` in the nvfp4 warmup's module imports) — or
  (b) in CPython teardown after the pytest summary
  (`malloc(): unaligned tcache chunk detected`). Not a kernel
  or test bug: everything passes standalone, per-file, and in every subset
  tried (observed since 2026-07-22; B200, dsl 4.6.1). `run_tests.sh unit`
  therefore (1) runs that test in its own pytest process and (2) exits both
  processes via `os._exit(pytest_rc)` to skip interpreter finalization. If
  the isolated invocation ever FAILS (not crashes), that is a real signal.
  Root cause still open — needs an ASAN/valgrind pass over the suite.
- **multirank** — 4-GPU split path over NCCL-EP (and NIXL-EP when built).
- **split_path_correctness_bf16** — 4-GPU bf16 split-path numerics vs a
  single-process `MoELayer` reference.
- **mega** — 4-GPU DeepGEMM + BF16 + NVFP4 + MXFP8 mega parity, plus single-rank
  MXFP8 preprocess-vs-reference check.

`all` and `smoke` targets also exist. Split-path numerics are **bf16-only** for
now.

### Running the NIXL-EP tests

NIXL-EP is the second split-path transport (`backend="nixl_ep"`), currently
**low-latency + `EXPERT_MAJOR` only**. Constraints enforced by
`validate_fleet_params`: `max_tokens_per_rank ≤ 1024`, `token_hidden_size ∈
{2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192}`, torch built for CUDA ≥ 13,
sm_90+.

**1. Build with NIXL-EP enabled.** Build deps: `meson`, `ninja`, `pkg-config`,
`nvcc`, UCX (`pkg-config --exists ucx`), `libibverbs-dev`. The build hook
pre-installs the `nixl-cu13` wheel it links against (`_ensure_nixl_wheel`), so
no manual NIXL install is needed.

**UCX caveat:** the UCX found via pkg-config must ship the *device API*
(`ucp/api/device/ucp_device_impl.h`) — NGC images' HPC-X UCX and Ubuntu's apt
UCX both predate it, and the `flashinfer-ep-pt2605*` images skip this
provisioning. Follow `docker/Dockerfile.flashinfer-nvep`: install DOCA 3.2
host packages + GDRCopy, then build UCX `v1.21.x` from source with
`--enable-experimental-api --with-cuda --with-verbs --with-dm` and put its
`lib/pkgconfig` first on `PKG_CONFIG_PATH`. Without it, `BUILD_NIXL_EP=1`
fails compiling `nixl_device.cuh`:

```shell
BUILD_NIXL_EP=1 pip install --no-cache-dir --no-build-isolation -e .

# Verify the backend actually built (best-effort builds skip it silently):
python -c "from flashinfer.moe_ep import available_backends; print(available_backends())"
# expect: [..., 'nixl_ep']
```

**2. Smoke test** (4 GPUs, single node — fixed shape: 64 tokens, 8 experts,
hidden 4096, topk 4, bf16, LL):

```shell
torchrun --nproc_per_node=4 tests/moe_ep/smoke_nixl_ep.py
# each rank prints: SMOKE_RESULT: nixl_ep OK
```

**3. Multirank roundtrip + split kernels** (4 GPUs). The `multirank` target
runs NCCL-EP first, then repeats over NIXL-EP when `have_nixl_ep()` is true:

```shell
bash tests/moe_ep/run_tests.sh multirank
```

or NIXL-only, directly:

```shell
torchrun --nproc_per_node=4 -m pytest tests/moe_ep/test_moe_ep_layer_multirank.py -v \
    -m "nvep and gpu_resources" --backend=nixl_ep
torchrun --nproc_per_node=4 -m pytest tests/moe_ep/test_split_kernels.py -v \
    -m "nvep and gpu_resources" --backend=nixl_ep
```

**4. Host-only mock tests** (no GPU fabric / no NIXL build needed) are part of
the `unit` target — `tests/moe_ep/nixl_ep/test_fleet_mock.py` stubs the NIXL
`Buffer` and checks fleet sizing, `update_topology` rank diffs, and combine
knob validation.

Notes:

- **Rendezvous**: unlike NCCL-EP (which mirrors the torch process group), the
  NIXL `Buffer` rendezvous needs a `torch.distributed.TCPStore` passed via
  `BootstrapConfig(tcp_store=...)`. The tests open one themselves on
  `MASTER_PORT + 1` (sharing torch's port would clash) — see
  `tests/moe_ep/smoke_nixl_ep.py` for the pattern.
- `NPROC_SMOKE` / `NPROC_MULTIRANK` (default 4) override the rank count for
  the `run_tests.sh` targets.
- UCX/ibverbs are **build-time** deps; the tests set no `NIXL_*`/`UCX_*` env.
  When UCX lives in a non-default prefix (e.g. `/opt/ucx` from the source
  build above), put its `lib/` on `LD_LIBRARY_PATH` at **runtime** too —
  loading a different UCX than the one nixl was built against fails at fleet
  creation with `registerMem(...) != NIXL_SUCCESS`.
- **Pin the `nixl-cu13` wheel to the 3rdparty/nixl submodule tag** (currently
  `==1.3.1`; the build hook installs the pinned version via
  `_NIXL_WHEEL_VERSION` in `build_backend.py`). `nixl_ep_cpp.so` compiles the
  submodule's device kernels but loads the wheel's `libnixl.so` at runtime —
  a skewed pair (e.g. a 1.4.x wheel over the v1.3.1 kernels) builds and
  imports fine, then dies at the first dispatch with device asserts
  (`nixlPut(...) == NIXL_IN_PROG` → `cudaErrorIllegalAddress`).
- **Do not run concurrent `BUILD_NIXL_EP=1` installs from one checkout**
  (e.g. several SLURM jobs sharing a network-filesystem clone): the build
  patches `3rdparty/nixl` in place and shares `build_nvep/`, so parallel
  installs race and fail with `git apply` / meson `Unknown option` errors.
  Serialize the first build; later installs reuse the staged `_libs/` .so.
- The install and the launcher must resolve to the **same interpreter**: an
  editable install into a venv is invisible to a `torchrun` that resolves to
  the system python (`ModuleNotFoundError: flashinfer` in the spawned ranks
  while parent-shell imports work). When in doubt, launch with
  `python -m torch.distributed.run` so the launcher is pinned to the python
  that owns the install.
- NIXL-EP coverage today is smoke + multirank + mocked unit tests only; the
  correctness/mega targets are NCCL-EP-only.

### NCCL-EP low-latency device-kernel limits

Two constraints of the `nccl.ep` LL device kernel (probed empirically on
nccl-extensions 0.1.0; not enforced by `validate_fleet_params`, so they surface as
device-side aborts):

- **Per-token row widths are whitelisted**: LL dispatch accepts bf16 rows of
  {2048, 2560, 4096, 5120, 6144, 7168, 8192} elements only — 3072, sub-2048
  widths, and all 1-byte payload dtypes are rejected with
  `low_latency.cu 'Unsupported hidden'`. The sent row may be narrower than
  `FleetParams.token_hidden_size` (recv buffers mirror the sent row), which
  is what the split path's packed-MXFP8 dispatch relies on.
- **top-k is capped at 8** (`numTopk <= kNumMaxTopK`, `low_latency.cu`):
  top-10 models (e.g. Qwen3.5) abort on NCCL-EP LL; use the HT algorithm or
  NIXL-EP (which handles top-10 at LL).

### SM90 mega token sweep

Hopper-only (`sm90_fp8_fp8_bf16_pull_cutedsl`) correctness targets run in their own pytest
process (the SM90/SM100 kernel trees are mutually exclusive per process):
`bash tests/moe_ep/run_tests.sh oracle_sm90` (1 GPU) and
`bash tests/moe_ep/run_tests.sh mega_sm90` (4 GPUs).  The BF16 pull-style
twin (`sm90_bf16_bf16_bf16_pull_cutedsl`) shares both targets, and its token
sweep has its own bench script,
`benchmarks/moe_ep/backends/mega/kernel/sm90/bench_moe_ep_sm90_bf16_pull_mega.py`
(same CLI minus the FP8-only axes; see that tree's `TUNING.md`).

The [SM90 WINT4 x AFP8 backend](../../flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/INT4.md)
uses `bash tests/moe_ep/run_tests.sh oracle_sm90_int4` for single-GPU conversion
and correctness, and `bash tests/moe_ep/run_tests.sh mega_sm90_int4` for public
API multi-rank correctness and Graph replay. The latter defaults to 4 Hopper
GPUs; set `NPROC_MULTIRANK=2` or `8` for the other supported EP sizes.

The SM120 MXFP4 x MXFP8 MegaMoE backend (`sm120_mxfp4_mxfp8_bf16_cake`: one
Cake-generated parametric persistent kernel per deployment, JIT-compiled from
`flashinfer/moe_ep/shims/sm120/cake_mxfp4/`) has its own target,
`bash tests/moe_ep/run_tests.sh mega_sm120_cake` (4 GPUs; `NPROC_CAKE_SM120=8`
for a full host). It needs NCCL 2.30.7 with the Device API (`NCCL_HOME`), and on
multi-GPU PCIe hosts a pinned `NCCL_TOPO_FILE`. The target is not part of `all`; PR CI runs only
this script's `unit` target, which covers the backend's host tests
(`test_sm120_w4a8_cake_host.py`) but none of its multi-GPU tests, so run
`mega_sm120_cake` by hand on such a host before changing the backend, its kernel
package or the shared moe_ep layer code it uses. Sixteen ranks over two hosts run
the same modules under a two-node torchrun (`--nnodes 2 --nproc_per_node 8`,
`NCCL_GIN_ENABLE=1`); cross-host pairs use GIN, the transport table may keep LSA
inside each host. Each EP-rank pair moves dispatch payloads and expert results over
GIN (default `transport_table="all_gin"`) or LSA (load/store over NVLink / PCIe peer
mappings; the copier instances reserve one copier CTA per LSA destination of a rank).
To pick the table per deployment offline, run
`torchrun --nproc_per_node=<EP> -m flashinfer.moe_ep.tune --dtype sm120_mxfp4_mxfp8
--hidden H --intermediate I --num-experts E --topk K --max-tokens <capacities>
[--shared-expert]` once and configure `transport_table="tuned"`: the workspace looks
the winner up in `FLASHINFER_MOE_EP_KNOB_CACHE` (keyed by GPU, geometry, variant,
capacity and the gathered peer topology; all-GIN on a miss). Latency:
`benchmarks/moe_ep/backends/mega/kernel/sm120/bench_moe_ep_sm120_w4a8_cake_mega.py`.
Serving frameworks that know the largest per-rank token count of a call should pass it
as the invocation's token bucket (`layer.stage_inputs(t, compile_tokens_per_rank=bucket)`
then `layer.compute_staged(output=...)`, the same value on every rank): the call then skips
the backend's per-call `[rows, expert histogram]` all-gather and its host read-back, and it
can be captured into a CUDA graph -- one graph per bucket, after one eager call of the layer on
that workspace; every rank replays the same bucket sequence in the same order (see "CUDA
graphs" in the kernel package README).
A rank that stalls or dies mid-call for longer than the kernel's 600 s wait deadline
makes the call fail on every rank with `CUDA error: unspecified launch failure`
(device `trap`) instead of hanging; restart the processes (see the wait-deadline
paragraph in `flashinfer/moe_ep/kernels/cake/mxfp4_megamoe_sm120/README.md`).
On a single host, `all_gin` sends same-host pairs through NIC loopback; with RoCE ECN / DCQCN congestion control
this can throttle large calls (a tail of 10-100 ms at EP4 / 8192 tokens per rank on our PCIe host, CNPs rising on
the NICs).  Prefer an LSA table for same-host pairs there (`lsa_where_reachable`, `all_lsa`, or `"tuned"`).

The native BF16 Hopper backend (`sm90_bf16_bf16_bf16_push_cake`: bf16 dispatch
payload, Cake-generated WGMMA FC1/FC2 with fp32 accumulation, bf16 combine
wire — no FP8 anywhere) has its own target,
`bash tests/moe_ep/run_tests.sh sm90_bf16_push_cake` (2 GPUs; set
`NPROC_SM90_BF16_PUSH_CAKE` for larger worlds). It compares every output
elementwise (atol = rtol = 1e-2) against the independent bf16 torch reference
in `tests/moe_ep/_sm90_bf16_reference.py` over uniform / all-remote / hot /
masked / duplicate / empty-rank routing, uneven token counts, repeated calls
and CUDA-graph replay. Supported geometry: `hidden % 256 == 0`,
`intermediate % 128 == 0`, `top_k in {1, 2, 4, 6, 8}`, experts divisible by
the world size; anything else raises `MoEEpConfigError` at init. The expert
GEMMs ship as generated sources sealed by
`kernels/cake/bf16_megamoe_sm90/cake_sm90_bf16_megamoe_manifest.json`;
the target runs the CPU frozen-sources guard
(`tests/moe_ep/test_sm90_bf16_push_cake_frozen_sources.py`) first, and a
hand-edited generated file fails the JIT loader closed (sha256 mismatch).
On the receiving rank the combine tail (wait for every source, fp32 top-k
reduce, ack) runs as one fused kernel without a per-round combine-inbox fill;
`FLASHINFER_SM90_CAKE_BF16_FUSED_TAIL=0` selects the vendored three-kernel
tail (bit-identical output) for A/B checks, and peers may mix the two. Dedup
rounds below the grid-dispatch bound (513 tokens per rank, 512 at EP 8) by
default dispatch through one cooperative kernel
(count + reserve + store_publish, with the round opening and the receiver-side
prefix folded in), dedup rounds from the bound on through one grid-strided
cooperative kernel over the co-resident blocks; `FLASHINFER_SM90_CAKE_BF16_FUSED_DISPATCH=0`
plus `FLASHINFER_SM90_CAKE_BF16_GRID_DISPATCH_MIN_TOKENS=0` select the vendored
dispatch kernels, which non-dedup pipes always use. The dispatch wire format is
the vendored one in every combination.

The round's other switches are config fields of
`Sm90_Bf16_Bf16_Bf16_PushCake_MegaMoeConfig`; `None` reads the environment
variable `FLASHINFER_SM90_CAKE_BF16_<NAME>` and otherwise the shipped default.
None of them changes an output byte (the section tests compare them bitwise).

| Field (`<NAME>`) | Default | Effect |
|---|---|---|
| `pdl` (`PDL`) | `6` | Edge mask of the kernels launched as programmatic dependent launches: compact 1, FC1 2, FC2 4, publish 8, tail 16 (`True` = all). |
| `pdl_late` (`PDL_LATE`) | `True` | The small kernels release their dependents when they exit. |
| `per_route_publish_pdl` (`PER_ROUTE_PUBLISH_PDL`) | `True` | On the per-route wire, the combine publish is a programmatic dependent launch too. |
| `fused_begin` (`FUSED_BEGIN`) | `2` | Round opening folded into the dispatch launch: 1 = tag bump and ack wait, 2 = also the receiver-side prefix. |
| `fused_dispatch_max_tokens` (`FUSED_DISPATCH_MAX_TOKENS`) | `512` | Largest round (tokens per rank) of the fused dispatch kernel (at most 512). |
| `grid_dispatch_min_tokens` (`GRID_DISPATCH_MIN_TOKENS`) | `512` at EP 8, `513` at other EP sizes | Smallest round of the grid-strided dispatch kernel; `0` = off. |
| `compact_form`, `publish_form` (`COMPACT_FORM`, `PUBLISH_FORM`) | `1` | Latency-pipelined compact and load-hoisted pre-reduced publish; `0` = the one-row-per-block compact and the route-serial publish. |
| `fc2_early_max_tokens` (`FC2_EARLY_MAX_TOKENS`) | `128` | Rounds with 1 to this many tokens on the rank start FC2 inside FC1's tail wave: FC1 releases a readiness counter per 128-row tile and FC2 claims the ready tiles (same tiles and per-tile instructions). Needs at most 1023 local experts and hidden and intermediate sizes of at least 256, otherwise off; `0` = off. Rank-local, so ranks may differ. |
| `fc2_early_windows` (`FC2_EARLY_WINDOWS`) | `True` | Larger rounds of a measured shape also start FC2 inside FC1's tail wave when the rank's token count lies in the shape's window: hidden 7168, intermediate 2048, 256 experts, top-k 8 at EP 8 from 129 to 4096 tokens and at EP 4 from 129 to 1024 tokens; hidden 7168, intermediate 3072, 384 experts, top-k 6 at EP 8 from 513 to 1024 tokens. Other shapes keep the `fc2_early_max_tokens` window only. Needs the same conditions as `fc2_early_max_tokens`; same bits; rank-local. |
| `wcx_max_tokens` (`WCX_MAX_TOKENS`) | `0` (off) | Opt-in. Early-start rounds with 1 to this many tokens on the rank (at most `128`) read lossless compressed copies of the expert weights (WCX) through the swap-AB FC1/FC2 pair: the weight rows are decoded in registers as the wgmma A operand and the token rows are the B operand; same products in the same order, same bits. The compressed copies are kept next to the bf16 weights, so each layer's expert memory on the rank grows by about 0.77x its bf16 expert bytes. A layer whose weights need more than 188 escape slots per stage, or whose hidden size is not a multiple of 512 or intermediate size not a multiple of 256, keeps the bf16 pair (warned once, counted by `wcx_fallback_layers()`). Needs the `fc2_early_max_tokens` window (otherwise off, and no copies are encoded). With WCX on, rounds in a measured shape's window `WCX_WINDOWS` also read the compressed copies through the swap-AB early-start pair: hidden 7168, intermediate 2048, 256 experts, top-k 8 at EP 2 from 129 to 1024 tokens; hidden 7168, intermediate 3072, 384 experts, top-k 6 at EP 8 from 129 to 512 tokens; hidden 4096, intermediate 2048, 256 experts, top-k 6 at EP 8 from 129 to 512 tokens (every expert of those rounds still fits one 128-row tile); other shapes and rounds keep the bf16 path. `0` encodes and builds nothing. Rank-local. |
| `direct_place` (`DIRECT_PLACE`) | `True` at EP 8 and EP 4, `False` at other EP sizes | Grid-dispatch rounds store each token's first row for a rank straight into that rank's activation matrix (a symmetric buffer), so the compact copies only the token's later routes to the same rank. Effective only when every rank requests it and can run it (dedup dispatch, grid dispatch on, compact form `1`, at most 1024 (expert, rank) keys, a token capacity of at least both round bounds); a round is direct only when every rank dispatches it grid-strided with at least `direct_place_min_tokens` (`DIRECT_PLACE_MIN_TOKENS`) tokens: by default at EP 8 and EP 4 the larger of `513` and `ceil(2**25 / (top_k * hidden_size))` (the round's routes carry at least `2**25` elements: `586` at hidden 7168 / top-k 8, `781` at 7168 / 6, `1366` at 4096 / 6), else `513`. Same bits. |
| `prefix_form` (`PREFIX_FORM`) | `1` | Receiver prefix inside the single-launch dispatches (`fused_begin` 2): `1` = the fused dispatch of rounds with `T * top_k <= 1024` and the grid dispatch compute the integer prefix sums with the whole block; `0` = one thread walks the (expert, source) keys in every dispatch. Same values; rank-local. |

The combine wire (expert rank -> token owner) is selected by
`combine_wire` on the config (`None` reads
`FLASHINFER_SM90_CAKE_BF16_COMBINE_WIRE`, default `prereduced`) and must be
the same on every EP rank (checked with an allgather at init; a mixed pipe
raises on every rank). `prereduced`: the expert rank pre-reduces all routes
of a token that landed on it in fp32 (`fmaf` in ascending route order), rounds
once to bf16 and sends ONE row per (token, source rank) into the owner's
top-k inbox (slot = the group's smallest route index); the owner sums the
<= ep_size rows in ascending source-rank order in fp32 and rounds once.
`prereduced_hilo`: as `prereduced`, but a source rank holding >= 2 routes of a
token sends its fp32 partial as two bf16 rows (hi, and the residual `p - hi`
in the slot of its second-smallest route index) so no group partial is rounded
to bf16; single-route groups are `bf16(w * y)` exactly as the per-route wire.
`per_route`: one `bf16(fp32(y_k) * w_k)` row per route, summed over k by the
owner (the original wire, kept for A/B comparison; the only wire that also
runs the vendored three-kernel tail). Both wires are deterministic (fixed
reduction order, no floating-point atomics; repeated calls and CUDA-graph
replay are bitwise identical) but not bitwise identical to each other: the
pre-reduced wire rounds each element twice instead of top_k + 1 times. The
section tests run every routing pattern under both wires, including the
pre-reduce-specific cases (all K routes of a token on one remote rank, all on
the local rank) and the wire-mismatch rejection.

### SM107 (Rubin) mega tests

The Rubin suites cover NVFP4 and MXFP8 E4M3/E5M2 on compute capability 10.7.
Use the strict runner to collect per-rank results and fail on skips, OOMs,
empty selections, or timeouts:

```bash
export CUTE_DSL_ARCH=sm_107a
python tests/moe_ep/qualify_sm107.py --suite all --world-size 4 \
  --output-dir "${FI_RESULTS:?}/sm107-ep4"
```

For individual suites, use `bash tests/moe_ep/run_tests.sh oracle_sm107`
(single GPU) or `NPROC_MULTIRANK=4 bash tests/moe_ep/run_tests.sh mega_sm107`.
The distributed target also accepts 2 or 8 ranks. See the
[validation guide](moe_ep_sm107_qualification.md).

### Hopper performance benchmark

The perf microbenchmark reproduces the kernel drop's Hopper P03 multirank
token sweep (`moe_hopper_fp8/run_token_sweep_benchmark.py`, DSV4 geometry:
topk 6, 384 experts EP4, hidden 7168, intermediate 3072 post-SwiGLU, tokens
per rank 512..32768) through the FI `MoEEpLayer` mega path, on 4×H100:

```bash
torchrun --nproc_per_node=4 benchmarks/moe_ep/backends/mega/kernel/sm90/bench_moe_ep_sm90_mega.py
```

Rank 0 prints one `BENCH_CSV` row per (scale_mode, layout, tokens) point;
each row names the matching drop reference CSV
(`moe_hopper_fp8/benchmark_data/20260720/...`) so comparison is one grep
away. The `compute_*_us` columns map to the drop's per-rank
`mega_us + topk_us`; `e2e_*_us` adds FI staging/validation/output-copy.
Axes: `--scale-mode {per_tensor,blockwise,both}`, `--swap-ab`/`--no-swap-ab`
(default both layouts at the shim default tiles: non-swap M64 N128, swap-AB
M256 N32), `--mma-tiler M,N`, `--tokens`, `--kind`. See the module docstring
for the full timing/mapping notes. Measured results, comparison caveats,
and the reproduce recipe live in
[`shims/sm90/cutedsl_megamoe/TUNING.md`](../../flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/TUNING.md).

The native BF16 backend is benchmarked against the same-precision split
baseline (NCCL-EP + CUTLASS BF16 fused MoE through the same `MoEEpLayer`)
with

```bash
python -m torch.distributed.run --nproc_per_node=8 \
  benchmarks/bench_moe_ep_sm90_bf16_mega.py --geometry A --arms cand,b1
```

(`--geometry {A,B,C}` = DeepSeek-V3 7168/2048/256/top-8, DSV4-Pro
7168/3072/384/top-6, DSV4-Flash 4096/2048/256/top-6; eager and CUDA-graph
series per token count; `--check` compares both arms against the bf16 torch
reference first). See the module docstring for the columns.

---

## Benchmarking

The July 22 microbenchmarks used **4× GB200 (SM100)** with the FlashInfer
mainloop workaround and **nvidia-cutlass-dsl 4.5.2**, the version pinned by
vLLM 0.25.1. With the workaround, 4.5.2 matches the 4.6.1 reference
and is the runtime floor for this setup. Version 4.5.0 fails at
`cute.compile`. See
[`../../flashinfer/moe_ep/shims/sm100/cutedsl_megamoe/TUNING.md`](../../flashinfer/moe_ep/shims/sm100/cutedsl_megamoe/TUNING.md).

### 1. Microbenchmark

The sweep compared five variants across the MoE geometries of real models.
The default geometry is DeepSeek-V3 (7168 / 2048 / 256 / top-8).
The July NVFP4 results use the implementation now selected with
`sm100_nvfp4_nvfp4_bf16_cutedsl_legacy`.

| column          | variant          | backend          | combine |
|-----------------|------------------|------------------|-----|
| `dg`            | `fi_dg`          | `sm100_fp8_fp4_bf16_deepgemm` | — |
| `nvfp4 bf16`    | `fi_fp4`         | `sm100_nvfp4_nvfp4_bf16_cutedsl_legacy` | — |
| `+ikr`          | `fi_ikr`         | `sm100_nvfp4_nvfp4_bf16_cutedsl_legacy` | In-kernel FC2 reduction |
| `+combine_nvfp4`| `fi_combine_fp4` | `sm100_nvfp4_nvfp4_bf16_cutedsl_legacy` | E2M1 with one BF16 scale per 16 values |
| `+combine_mxfp8`| `fi_combine_fp8` | `sm100_nvfp4_nvfp4_bf16_cutedsl_legacy` | E4M3 with one E8M0 scale per 32 values |

- `e2e_pipelined` measures steady-state forward calls enqueued back to back,
  with activations prepared before timing.
- First-time `cute.compile` scales with experts/rank (~12 min per kernel config
  at 64 experts/rank; `qwen3_5_397b` at 128/rank is the worst case). Compiles
  cache under `~/.cache/flashinfer`, so resubmits are cheap.

#### Microbenchmark results (2026-07-22, `e2e_pipelined` p50 µs)

Default geometry (7168 hidden / 2048 inter / 256 experts / top-8), heuristic
knobs, speedup vs `sm100_fp8_fp4_bf16_deepgemm` in parens:

| tok/rank | dg     | nvfp4 bf16     | +ikr           | +combine_nvfp4     | +combine_mxfp8 |
|---------:|-------:|---------------:|---------------:|-------------------:|---------------:|
| 8        | 215.0  | 222.2 (0.97x)  | 234.0 (0.92x)  | 228.3 (0.94x)      | 228.8 (0.94x)  |
| 64       | 288.8  | 287.7 (1.00x)  | 314.8 (0.92x)  | 304.2 (0.95x)      | 308.2 (0.94x)  |
| 512      | 346.1  | 359.3 (0.96x)  | 362.5 (0.95x)  | 328.7 (1.05x)      | 334.8 (1.03x)  |
| 1024     | 474.1  | 428.6 (1.11x)  | 431.8 (1.10x)  | **375.8 (1.26x)**  | 384.0 (1.23x)  |
| 2048     | 822.3  | 621.5 (1.32x)  | 615.4 (1.34x)  | **545.8 (1.51x)**  | 573.4 (1.43x)  |
| 4096     | 1501.7 | 1001.5 (1.50x) | 989.2 (1.52x)  | **931.3 (1.61x)**  | 947.5 (1.58x)  |
| 8192     | 3072.9 | 1896.4 (1.62x) | 1878.3 (1.64x) | **1655.3 (1.86x)** | 1752.0 (1.75x) |

Shape of the curve: **parity with dg through ~512 tok/rank, crossover between
512 and 1024, win growing to 1.62x at 8192** (1.86x with the fp4 combine wire).
The small-batch regime is weight-load bound and fp4-vs-fp4 there is a wash.

**Real-model geometry sweep (2026-07-21)** — same recipe/session/node; pattern
holds everywhere (dg-parity below ~512 tok/rank, fp4 combine-wire best at large
tokens, 1.6-1.9x on 7168-hidden shapes). `e2e_pipelined` p50 µs, speedup vs
`sm100_fp8_fp4_bf16_deepgemm` in parens.

_deepseek_v3_ — hidden 7168, inter 2048, 256 experts, top-8 (independent
same-session re-run of the default table; matches within run noise):

| tok/rank | dg     | nvfp4 bf16     | +ikr           | +combine_nvfp4     | +combine_mxfp8 |
|---------:|-------:|---------------:|---------------:|-------------------:|---------------:|
| 8        | 211.1  | 220.5 (0.96x)  | 233.9 (0.90x)  | 228.3 (0.92x)      | 227.2 (0.93x)  |
| 64       | 286.7  | 285.7 (1.00x)  | 314.4 (0.91x)  | 303.2 (0.95x)      | 306.0 (0.94x)  |
| 512      | 348.2  | 357.4 (0.97x)  | 361.5 (0.96x)  | 326.7 (1.07x)      | 332.8 (1.05x)  |
| 2048     | 830.0  | 612.2 (1.36x)  | 609.2 (1.36x)  | **539.6 (1.54x)**  | 566.2 (1.47x)  |
| 8192     | 3129.4 | 1942.5 (1.61x) | 1916.9 (1.63x) | **1728.0 (1.81x)** | 1784.3 (1.75x) |

_deepseek_v4_flash_ — hidden 4096, inter 2048, 256 experts, top-6:

| tok/rank | dg     | nvfp4 bf16     | +ikr           | +combine_nvfp4    | +combine_mxfp8 |
|---------:|-------:|---------------:|---------------:|------------------:|---------------:|
| 8        | 127.8  | 142.1 (0.90x)  | 148.5 (0.86x)  | 148.3 (0.86x)     | 151.6 (0.84x)  |
| 64       | 176.2  | 190.3 (0.93x)  | 204.7 (0.86x)  | 195.2 (0.90x)     | 197.6 (0.89x)  |
| 512      | 206.8  | 231.1 (0.89x)  | 229.2 (0.90x)  | 216.0 (0.96x)     | 220.2 (0.94x)  |
| 2048     | 401.4  | 344.6 (1.16x)  | 344.1 (1.17x)  | **303.1 (1.32x)** | 318.5 (1.26x)  |
| 8192     | 1294.9 | 1070.1 (1.21x) | 1061.6 (1.22x) | **794.1 (1.63x)** | 901.1 (1.44x)  |

_deepseek_v4_pro_ — hidden 7168, inter 3072, 384 experts, top-6:

| tok/rank | dg     | nvfp4 bf16     | +ikr           | +combine_nvfp4     | +combine_mxfp8 |
|---------:|-------:|---------------:|---------------:|-------------------:|---------------:|
| 8        | 286.7  | 304.2 (0.94x)  | 310.4 (0.92x)  | 309.2 (0.93x)      | 312.8 (0.92x)  |
| 64       | 540.7  | 562.2 (0.96x)  | 575.5 (0.94x)  | 566.0 (0.96x)      | 570.1 (0.95x)  |
| 512      | 603.1  | 621.6 (0.97x)  | 621.8 (0.97x)  | 601.1 (1.00x)      | 607.2 (0.99x)  |
| 2048     | 921.1  | 760.8 (1.21x)  | 758.1 (1.22x)  | **695.3 (1.32x)**  | 715.7 (1.29x)  |
| 8192     | 3093.5 | 1897.4 (1.63x) | 1880.4 (1.65x) | **1773.6 (1.74x)** | 1836.5 (1.68x) |

_kimi_k2_6_ — hidden 7168, inter 2048, 384 experts, top-8:

| tok/rank | dg     | nvfp4 bf16     | +ikr           | +combine_nvfp4     | +combine_mxfp8 |
|---------:|-------:|---------------:|---------------:|-------------------:|---------------:|
| 8        | 247.8  | 253.0 (0.98x)  | 275.4 (0.90x)  | 261.2 (0.95x)      | 263.2 (0.94x)  |
| 64       | 409.6  | 401.2 (1.02x)  | 440.2 (0.93x)  | 416.8 (0.98x)      | 419.8 (0.98x)  |
| 512      | 472.2  | 469.0 (1.01x)  | 470.4 (1.00x)  | 442.4 (1.07x)      | 449.0 (1.05x)  |
| 2048     | 834.5  | 668.8 (1.25x)  | 662.2 (1.26x)  | **603.1 (1.38x)**  | 619.5 (1.35x)  |
| 8192     | 3188.3 | 2000.3 (1.59x) | 1982.9 (1.61x) | **1701.9 (1.87x)** | 1894.4 (1.68x) |

_qwen3_5_397b_ — hidden 4096, inter 1024, 512 experts, top-10:

| tok/rank | dg     | nvfp4 bf16     | +ikr           | +combine_nvfp4     | +combine_mxfp8 |
|---------:|-------:|---------------:|---------------:|-------------------:|---------------:|
| 8        | 129.0  | 145.7 (0.89x)  | 167.8 (0.77x)  | 157.7 (0.82x)      | 161.8 (0.80x)  |
| 64       | 194.6  | 213.0 (0.91x)  | 264.3 (0.74x)  | 234.5 (0.83x)      | 238.6 (0.82x)  |
| 512      | 233.5  | 253.9 (0.92x)  | 256.0 (0.91x)  | 238.6 (0.98x)      | 243.8 (0.96x)  |
| 2048     | 495.6  | 459.0 (1.08x)  | 461.8 (1.07x)  | **361.6 (1.37x)**  | 391.0 (1.27x)  |
| 8192     | 1772.8 | 1506.0 (1.18x) | 1544.7 (1.15x) | **1100.9 (1.61x)** | 1270.8 (1.40x) |

_gpt_oss_120b_ — hidden 2880, inter 2880, 128 experts, top-4. No `dg` column:
2880 fails deep_gemm's hard-%128 wire alignment, so this geometry runs only via
the cutedsl %64 relaxation (fp4 variants only):

| tok/rank | dg | nvfp4 bf16 | +ikr   | +combine_nvfp4 | +combine_mxfp8 |
|---------:|:--:|-----------:|-------:|---------------:|---------------:|
| 8        | —  | 111.6      | 113.9  | 115.1          | 116.7          |
| 64       | —  | 125.9      | 132.5  | 132.1          | 135.6          |
| 512      | —  | 150.5      | 150.5  | 150.5          | 150.0          |
| 2048     | —  | 261.1      | 261.0  | **252.7**      | 259.1          |
| 8192     | —  | 697.3      | 678.9  | **551.9**      | 609.3          |

### 2. End-to-end vLLM benchmark

The vLLM 0.25.1 comparison measures native DeepGEMM, DeepGEMM through
FlashInfer (`fi_dg`), and NVFP4 through FlashInfer (`fi_nvfp4`).

Settings for the **headline cells**:
- **Prefill, 8k-token chunks**: 8192 input tokens, one output token per request,
  and an 8192-token batch limit.
- **Decode @ 1024-seq concurrency**: run the decode workload with CUDA-graph
  capture covering the prefill chunk shapes (vLLM
  `max_cudagraph_capture_size` >= the chunk size). With the default small
  capture list the chunks fall to eager, the extra inter-rank launch skew is
  absorbed as collective spin, and decode reads ~4 % **below** native — a config
  artifact, not a kernel property.
- **Per-role offline knob caches**: build prefill- and decode-tuned caches with
  `python -m flashinfer.moe_ep.tune` before the timed runs.
- **Two-checkpoint fairness**: `fi_nvfp4` consumes the prequantized NVFP4
  checkpoint directly via the weight-pack path; native and `fi_dg` run the mxfp4
  checkpoint. The GSM8K gate must show both in the same accuracy band before a
  throughput delta is apples-to-apples. **Band definition**: both variants run
  the identical 200-question set with greedy decoding, and the gate passes when
  `fi` accuracy ≥ native accuracy − 0.02 (4 questions of 200, ≈2 standard
  errors of the binomial noise at ~0.97 accuracy). The published 0.975 (`fi`)
  vs 0.965 (native) passes with `fi` above native.
- Repeat each cell ≥3× and use medians — prefill-heavy cells showed ±35 %
  cross-restart variance; decode/mixed were stable to ~2 %.

#### End-to-end results (vLLM 0.25.1, 2026-07-20)

DeepSeek-V4-Flash (4096 hidden / 2048 inter / 256 experts / top-6), 4× GB200
TP4/EP4, CUDA graphs capturing all recurring step shapes (incl. the 4096-token
prefill chunks), per-role offline knob caches.

| Workload                                     | native vLLM | fi_dg           | fi_nvfp4            |
|----------------------------------------------|------------:|----------------:|--------------------:|
| Prefill, 8k-token chunks (tok/s)             | 45,701      | 47,534 (1.04x)  | **53,962 (1.18x)**  |
| Decode @ 1024-seq concurrency (output tok/s) | 21,049      | 21,540 (1.02x)  | **22,614 (1.07x)**  |
| GSM8K (200q, greedy)                         | 0.965       | 0.965           | **0.975**           |

- `fi_dg` is the same deep_gemm kernel routed through this integration layer —
  parity-or-better shows the layer itself costs nothing under graphs; the nvfp4
  deltas above it are kernel-side.
- 2026-07-22 revalidation on nvidia-cutlass-dsl 4.5.2 (vLLM 0.25.1's own pin):
  the prefill-8k cell reproduces on the same metric — native 45,582 / fi_nvfp4
  53,623 tok/s = 1.176x, within 0.3 % of the headline cells. The decode-1k
  check was recorded as **total tok/s** (prompt + output: native 32,086 /
  fi_nvfp4 34,263 = 1.068x), a *different metric* from the headline row's
  output tok/s — it corroborates the 1.07x speedup ratio, not the absolute
  output-tok/s cells.

---

## Blackwell standard autotuning

`Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig` selects standard inference
with MXFP4 weights, MXFP8 E4M3 activations and BF16 output. Hidden and
intermediate sizes must be multiples of 128. Supply canonical BF16 weights
or packed E2M1 weights with unswizzled per-32 E8M0 scales; preprocessing
packs the gate/up layout once at construction.

With `MegaConfig.quantize_input=True`, eligible BF16 inputs use fused
quantization and workspace staging. `quantize_input=False` takes E4M3 data
and linear E8M0 scales, copies them into the workspace, and uses the shared
route-staging kernel to convert IDs and scores and zero masked scores.
Unsupported layouts or `FLASHINFER_MEGA_FUSED_STAGE=0` use Torch staging.
As on the other Blackwell paths, callers supply valid routing values.
This configuration supports default/fixed knobs and `knobs="auto"` below;
offline tuning uses `--arch sm100 --dtype mxfp4_mxfp8`.
Set `kernel_variant="genphase"` on the same config to use GenPhase.

Run `tests/moe_ep/test_sm100_mxfp4_mxfp8.py` under `torchrun` for multirank
weight, staging and shared-workspace graph-replay checks.

The `sm100_nvfp4_nvfp4_bf16_cutedsl` and
`sm100_mxfp8_mxfp8_bf16_cutedsl` selectors support `knobs="auto"` through
`autotune_v2()`. With `knobs="cache"`, standard inference uses a compatible
saved profile, then falls back to heuristics. To pin
a result, pass the dictionary returned by `get_tuned_knobs()` to
`create_workspace(..., knobs=knobs)`. Retained NVFP4, BF16, BF16/MXFP8 and
BF16/NVFP4 use the same v2 controls with their native candidate grids and timing.
Retained `knobs="auto"` no longer starts an unconditional first-forward search;
call `warmup()` inside `autotune_v2()` to tune. Replay uses compatible managed
records, then the MegaMoE file, then the existing defaults. The offline CLI
searches afresh and writes managed results and the compatibility file by default.
Candidate-limited CLI runs do not save results.

Blackwell CuTeDSL configs now use `knobs=None` for configured fields and built-in
defaults, without reading tuning caches or searching. This matches Rubin.
Callers that previously relied on Blackwell's default `None` to load offline
results must set `knobs="cache"`. That mode retains cache lookup and heuristic
fallback without searching. GenPhase dictionaries no longer fill unspecified
knobs from a cached profile; those knobs use defaults. Automatic tuning retains
its existing behavior. `create_workspace(..., knobs=None)` still inherits the
layer's configuration; it does not reset the layer's mode.

The standard search varies tile N, uniform or mixed-cluster launch, epilogue
flag batches and FC2 bulk stores. In-kernel reduction is considered only with
`enable_in_kernel_fc2_reduce=True` and a compatible finalization mode. Numerical
attributes, input scalars and per-token scales retain their configured values.
Finalized trials time staging, the collective kernel, and any separate
terminal reducer. Weight preparation happens before timing. Enabling
in-kernel reduction uses a separate tuning cache entry so the expanded
search gets measured.

The offline CLI tunes standard inference by default on SM100:

```bash
torchrun --standalone --nproc_per_node=2 -m flashinfer.moe_ep.tune \
  --arch sm100 --dtype nvfp4 \
  --hidden 4096 --intermediate 1024 --num-experts 256 --topk 8 \
  --max-tokens 128 --live-tokens 65
```

Use `--implementation legacy` to tune the retained SM100 NVFP4 inference
kernel. Its cache entries are separate from standard's.

For a fixed Standard or GenPhase variant, replay prefers an exact live-token
profile, then the smallest compatible saved count above the request at the
same capacity. If there is no upper profile, it uses the largest compatible
count below the request. With no compatible profile, it uses the heuristic.
An unspecified live count uses workspace capacity. Searches and
`kernel_variant="auto"` still use exact live-token profiles. Managed replay
can restore a missing MegaMoE file entry. `persistent_cache=False` disables
both disk paths and uses the tuner's memory partition. Cache placement and
invalidation follow v2. Records without measurement provenance can be replayed;
a tune context searches again. `tuning_buckets` and `round_up=True` are rejected
because workspace capacity and actual staged tokens define these workloads.

## Blackwell GenPhase decoding (explicit opt-in)

The SM100 NVFP4 and MXFP8 configs select standard inference by default.
Set `kernel_variant="genphase"` to use the GenPhase pipeline on SM100/SM103.
Both variants use the `sources/` weight helpers, with separate workspace and
tuning identities. The retained NVFP4 `_legacy` selector uses its own layout.

```python
from flashinfer.moe_ep import (
    MegaConfig,
    MoEEpLayer,
    Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
)

backend = MegaConfig(
    megakernel=Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=3072,
        top_k=6,
        gate_up_clamp=10.0,
        kernel_variant="genphase",
        knobs="cache",  # cached winner, otherwise geometry-based heuristics
    ),
    quantize_input=True,
    preprocess_weights=True,
)
layer = MoEEpLayer(bootstrap, fleet_params, weights, backend=backend)
layer.warmup(tensors)  # collective on every EP rank, before CUDA graph capture
output = layer.forward(tensors)
```

GenPhase supports NVFP4, MXFP8 E4M3/E5M2 and mixed MXFP4 weights with MXFP8
E4M3 activations (`kind="mxfp4_mxfp8"`). It uses standard SwiGLU and separate
BF16 reduction, with physical capacity at most 1024 tokens per rank.

| Format | Hidden alignment | Intermediate alignment | Gather4 geometries |
| --- | --- | --- | --- |
| MXFP8 E4M3/E5M2 | 128 | 64 | K128, N128/CGA4 or N64/CGA2/CGA4 |
| NVFP4 | 64 | 32 | K256, N128/CGA4 |
| MXFP4/MXFP8 | 128 | 128 | K128, N128/CGA4 or N64/CGA4 |

NVFP4 uses `Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig` with
`kernel_name="sm100_nvfp4_nvfp4_bf16_cutedsl"` and
`kernel_variant="genphase"`. E4M3/E5M2 and mixed MXFP4/MXFP8 use the MXFP8
config with `kernel_name="sm100_mxfp8_mxfp8_bf16_cutedsl"`. For example,
set `kind="mxfp8_e5m2"` or `kind="mxfp4_mxfp8"` in the example above.
Early and late routing weights are supported. In-kernel FC2 reduction,
per-token FC1 scales, SiTU and custom finalization remain unsupported.
`finalize_mode=AUTO` with `num_valid_tokens_tensor` requires persistent
finalization and is rejected. Explicit `finalize_mode=DEFAULT` remains a
static-capacity path, even when a live-token count tensor is supplied.

With `knobs="cache"`, GenPhase uses the same fixed-variant replay
rule. Its fallback estimate uses EP size, expert count, top-k, intermediate width,
SM count and the planned live-token bucket (capacity when no bucket is known).
The estimate favors N64 for sparse expert batches and CGA2 when estimated FC1
work underfills a CGA4 wave; the grouped hint starts at four resident-cluster
waves. This is a starting estimate that assumes spread routing. Skew and masked
routes can favor other candidates. No device routing readback occurs during
selection, and a prepared workspace keeps its configuration for replay.

Set `knobs="auto"` and warm up inside `flashinfer.autotune_v2()` to tune.
All EP ranks must enter together before CUDA graph capture. Automatic selection
checks FlashInfer's managed cache, then the MegaMoE file. A replay context uses
cached knobs or the initial estimate without searching. A later tune context
can finish a pending search.

```python
from dataclasses import replace
from flashinfer import autotune_v2

backend = replace(backend, megakernel=replace(backend.megakernel, knobs="auto"))
layer = MoEEpLayer(bootstrap, fleet_params, weights, backend=backend)
with autotune_v2():
    layer.warmup(tensors)
knobs = layer.get_tuned_knobs()
```

To tune both variants, set `kernel_variant="auto"` with `knobs="auto"`.
This applies to SM100 NVFP4/NVFP4, MXFP8/MXFP8 (E4M3 or E5M2), and
MXFP8 activations with MXFP4 weights. Warm up as above, then call
`layer.get_tuned_config()` to get the selected variant and its knobs.
GenPhase participates when its existing feature and geometry checks pass.
Batch-invariant and unfinalized execution require an explicit variant.

The search retains the three admitted geometries and original/two/four/eight-wave
grouped hints. It checks a sampled Torch oracle before and after timing, then
selects the median of per-sample maximum-rank durations. Native timing uses a
warm CUDA graph with eight calls, eight warmup replays and 32 samples. Explicit
v2 measurement policies select eager or graph execution, event or CUPTI timing,
and hot or cold L2. Finalized forward timing includes staging and output
handling. Weight preparation stays outside measurement.

Frameworks that prepare fixed serving workspaces can call
`layer.tune_workspace(tensors, capacity)` collectively in an `autotune_v2`
context. Pass `kernel_variant="inference"` or `"genphase"` to tune one
variant. Supply a representative batch for that capacity. FlashInfer reads a
compatible variant and knobs before allocating workspace storage. On a miss,
tune mode benchmarks candidates and replay mode returns `None`. For a returned
config `winner`, create and warm the serving workspace before capture.

```python
workspace = layer.create_workspace(
    capacity, kernel_variant=winner.kernel_variant, knobs=winner.knobs
)
layer.warmup(tensors, workspace=workspace)
```

Automatic handles created by `create_workspace()` have independent selection
state. Tune before capture in the normal flow. If later selection needs to change
a captured default workspace, the layer allocates a replacement and retains the
old storage until layer destruction. Existing graphs remain usable. Captured
explicit handles cannot be retuned in place; create another handle and let the
application retire its graphs before destroying the old handle. Automatic
workspaces are excluded from pooling. Reacquire borrowed output views after
selection and before capture.

The offline CLI searches afresh and writes FlashInfer managed results and the
MegaMoE file by default:

```bash
torchrun --standalone --nproc_per_node=2 -m flashinfer.moe_ep.tune \
  --arch sm100 --dtype mxfp8_e4m3 --kernel-variant genphase \
  --hidden 4096 --intermediate 1024 --num-experts 256 --topk 8 \
  --max-tokens 1024 --live-tokens 65
```

Use `--kernel-variant auto` to compare the eligible variants and save the choice.
Runs with `--max-candidates` are smoke tests and keep their results in memory.
To replay the overall choice, set both `kernel_variant="auto"` and
`knobs="auto"`, then warm up under `autotune_v2(mode="replay")` with the same
per-rank live-token counts. An explicit variant replays only that variant's
tactics. Fixed-variant file lookup also remains available: construct a layer
with `knobs="cache"` and prepare the profile before capture:

```python
workspace = layer.create_workspace(1024, live_tokens=65)
layer.warmup(tensors, workspace=workspace)
output = layer.forward(tensors, workspace=workspace)
```

Repeat for representative live-token buckets; use `--skew` for skewed routing.
`layer.live_token_buckets(1024)` lists the cached buckets. Calls without a
workspace handle use the layer's default capacity profile; they do not select
a live-token profile from the incoming batch automatically.
`FLASHINFER_MOE_EP_KNOB_CACHE` controls the cache path (`off` disables it).
Entries require matching GPU/SM count, CUDA/Torch/DSL compiler stack, compiler
options, implementation revision, operation attributes and EP geometry.
Enabled tuning requires exact capacity and live-token coverage. Fixed-variant
replay prefers a live-token bucket at the requested capacity, then a compatible
full-capacity record from the smallest upper capacity or largest lower capacity.
The native compiler target has the same cache identity before and after the
first workspace configures CuTe DSL, including its bare architecture alias.
Collective tuning waits for rank 0 to finish the cache write before returning.
Distribute the same cache to every EP rank. Construction checks that ranks
agree on the selected configuration before allocating collective storage.
A warmup result is also available through `layer.get_tuned_knobs()`.

Explicit `mma_tiler_mnk`, `cluster_shape_mn`, and `schedule_policy` fields or
a GenPhase `knobs` dictionary constrain both heuristics and the tuning sweep.
Conflicting explicit fields are rejected. `schedule_policy=("grouped", None)`
retains the original grouped hint; a positive integer supplies a fixed hint.
Legacy inference knob names are not accepted by GenPhase. The low-level
`Sm100GenphaseMoeConfig` keeps its explicit N128/CGA4 defaults.

`quantize_input=True` stages BF16 inputs with the matching fused quantizer.
`False` accepts the selected FP8 dtype with per-32 E8M0 scales, or packed
NVFP4 with per-16 E4M3 scales in `MoEEpTensors.scales`. Mixed MXFP4/MXFP8
uses E4M3 activations and per-32 E8M0 scales. NVFP4 retains the three
per-expert global scales (`fc1_alpha`, `fc2_alpha`, `fc1_norm_const`). Routing accepts int32/int64 global expert IDs, with
`-1` for masked slots, unique valid IDs per token and finite valid scores.
As on the legacy SM100 path, callers provide valid routing; the backend checks
metadata without scanning routing values on every forward.

With `preprocess_weights=True`, canonical BF16 weights or canonical
prequantized weights in the selected format are converted to GenPhase's
16-row gate/up stripes and physical K-major layout. NVFP4 weight scales
use E4M3; MXFP8 and MXFP4 weight scales use E8M0. The backend also accepts
raw `torch.uint8` scale storage. The exported
`preprocess_mxfp8_cutedsl_mega_weights(..., kernel_variant="genphase")` helper produces
the same payload for `preprocess_weights=False` callers. Legacy transformed
weights cannot be reused. GenPhase workspace pooling is isolated by pipeline
and resolved configuration. Rubin source and frontend are independent.

Native dtype and layer coverage is in `test_sm100_genphase_dtypes.py`.
Distributed route changes and graph replay are covered by
`test_mega_cuda_graph_multirank.py::test_blackwell_genphase_dtype_graph`,
runnable with `torchrun --nproc_per_node=<2|4> -m pytest`.

## SM120 NVFP4 Split MegaMoE

`Sm120_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig` selects the same-NUMA
`p2p_direct` SM120/SM121 backend. `intermediate_size` is the post-SwiGLU
width; the kernel receives twice that width for gate/up. BF16 inputs can be
quantized during staging, or callers can supply packed E2M1 activations with
block-16 E4M3 scales.

The default `numerical_contract="owner_bf16"` permits rank-local combine and
the p2p_split owner combine, which round each owner partial to BF16 before
final FP32 accumulation (deterministic, not bit-identical to direct top-k
reduction). Set `numerical_contract="ordinary_topk"` to keep direct top-k
reduction. An explicit `knobs={"rank_local_combine": True}` requires
`owner_bf16`.
The numerical contract is part of the workspace sharing key.

Warm up each compile bucket collectively before outer CUDA Graph capture.
Layers of matching geometry can share workspace storage and Green Context
resources while retaining per-layer weight/output graph bindings. Independent
capacity handles use the public `create_workspace()` API; cold allocation
must happen outside capture. The finalizer and K3 run on the caller stream
after the K1/K2 Green Context graph. See the backend's `VENDOR.md` for source
provenance and lifecycle details.

Host contracts: `tests/moe_ep/test_sm120_nvfp4_cutedsl_host.py`.
GPU replay, bucket and resource-lifetime tests:
`tests/moe_ep/test_moe_ep_sm120_nvfp4_cutedsl_mega.py` (run `-m "not gpu_4"`
on one GPU, and `torchrun --standalone --nproc_per_node=4 -m pytest ... -m gpu_4`
on four same-NUMA GPUs).

## Adding a new mega-kernel backend

A mega kernel owns communication and local MoE execution. Add its backend under
`flashinfer/moe_ep/backends/mega/kernel/sm<arch>/<act>_<weight>_<out>_<style>/`.
Place provider adaptation under `flashinfer/moe_ep/shims/<sm>/` and source
implementations under `flashinfer/moe_ep/kernels/<owner>/`. See the
[source layout](../../flashinfer/moe_ep/kernels/README.md) for the existing
families and their independent source roots.

Backends call the shim package API. The shim imports provider sources, prepares
weights and workspaces, and preserves its provider's compiler and communication
contract. The combined CuTe DSL export uses full FI package namespaces so
Blackwell, Rubin and Hopper can coexist without process-wide `common` or `src`
aliases. Other drops retain the import contracts in their vendoring records.

### 1. Kernel + frontend (the "backend config" it links to)

Every mega kernel exposes exactly **two entry points** through a thin frontend,
and the `MegaKernelBackend` subclass links to nothing else. Keep this contract
stable so new kernels — including future **SM90 (Hopper)** and **SM120
(Blackwell-consumer)** variants — drop in behind the same backend shape without
touching `modes/` or the registry:

**(a) Workspace allocator** — problem sizes first, tuning knobs keyword-only;
returns a symm-buffer object with the staging views the backend fills and a
`.destroy()`. Model it on
`get_symm_buffer_for_mxfp8_mega_moe` / `get_symm_buffer_for_mega_moe`:

```python
def get_symm_buffer_for_<name>_mega_moe(
    num_total_experts: int,
    num_max_tokens: int,        # == fleet_params.max_tokens_per_rank
    num_topk: int,
    hidden: int,                # fleet_params.token_hidden_size
    intermediate: int,          # post-SwiGLU width
    rank: int,                  # self.ep_rank
    world_size: int,            # self.ep_world_size
    *,
    kind=...,                   # dtype selector, if applicable
    # ... session params: clamps, enable_in_kernel_fc2_reduce, ...
    knobs=...,                  # tile/schedule/token-back tactics, or None
) -> <Name>SymmBuffer: ...
```

The returned buffer must expose the staging tensors the backend's `stage_inputs`
writes — at minimum `x`, `x_sf` (quantized paths), `topk_idx`, `topk_weights` —
plus `destroy()`. Expert weights are **not** owned by the workspace; they are
passed to the compute call each launch.

**(b) Compute entry** — output tensor first, then the two kernel-ready
`(weight, scale)` weight tuples, the workspace, and keyword-only knobs. Model it
on `mxfp8_mega_moe` / `nvfp4_mega_moe`:

```python
def <name>_mega_moe(
    y: torch.Tensor,                  # bf16 [num_tokens, hidden] output
    transformed_l1,                   # (w13, w13_scale) kernel-ready fc1
    transformed_l2,                   # (w2, w2_scale)  kernel-ready fc2
    symm_buffer: <Name>SymmBuffer,
    *,
    num_tokens: int | None = None,
    # ... clamps, fast_math (accept for API parity even if a no-op), ...
) -> None: ...
```

`compute` fuses dispatch + fc1 + fc2 + combine and writes `y[:num_tokens]`. The
caller (the backend's `stage_inputs`) must have filled `symm_buffer.x` and the
routing slices first.

Add both functions under the implementation's adapter package, for example
`shims/sm100/cutedsl_megamoe/pre_unification/` for Blackwell kernels (alongside
`nvfp4.py` / `mxfp8.py`), `shims/sm90/cutedsl_megamoe/`
for Hopper — and re-export them from that package's `__init__.py` (or point at
your own kernel module). Raw kernel sources live under `kernels/<owner>/`; see
the source family's `SKILL.md` for how to update that directory when the kernel team
ships a new drop. The kernel-specific tuning knobs
(intermediate size, top_k, clamps, dtype `kind`, fast-math, reduce/dispatch
flags) live on the **config** dataclass in step 2 and are threaded through to
these two calls by the backend in step 4 — so an SM90/SM120 kernel that needs
different knobs only changes its own config + these two signatures, not the
`MegaKernelBackend` plumbing.

### 2. `config.py` — the user-facing config dataclass

```python
@dataclass
class MyMegaMoeConfig:
    intermediate_size: int          # post-SwiGLU width
    top_k: int
    kernel_name: str = "my_mega"    # MUST match the @register_mega_kernel name
    # ... kernel-specific knobs (dtype kind, clamps, fast_math, ...)
```

`kernel_name` is how the registry resolves a config to a backend
(`_kernel_name()` reads this attribute) — it must be a non-empty string equal to
the registration name.

### 3. `weights.py` — weight transform + validation

Provide `preprocess_mega_weights(weights: MoEWeightPack, ...) -> Transformed...`
that turns canonical bf16 (or pre-quantized) `w13`/`w2` into the kernel-ready
layout, and a `validate_transformed_mega_weights(...)` for the
`preprocess_weights=False` path (user supplies `MegaConfig.transformed_weights`).

### 4. `backend.py` — subclass `MegaKernelBackend` + register

```python
from .....core.kernel.base import MegaKernelBackend
from .....core.kernel.registry import register_mega_kernel

@register_mega_kernel("my_mega")           # == config.kernel_name
class MyMegaKernelBackend(MegaKernelBackend):
    @classmethod
    def kernel_name(cls) -> str:
        return "my_mega"

    # Required abstracts:
    def _allocate_workspace(self, fleet_params): ...   # call frontend allocator
    def compute(self, workspace, transformed_weights, *, output): ...  # call frontend kernel

    # Common overrides:
    def runtime_requirements(self, bootstrap): ...     # add "nvshmem" if needed
    def validate_init(self, bootstrap, fleet_params): ...
    def preprocess_weights(self, weights, fleet_params): ...
    def validate_transformed_weights(self, tw, bootstrap, fleet_params): ...
    def validate_forward(self, t, fleet_params, *, quantize_input): ...
    def stage_inputs(self, t, workspace, *, quantize_input): ...  # copy/quantize acts
    def destroy(self, workspace): ...
```

EP rank/world/comm are available via `self.ep_rank`, `self.ep_world_size`,
`self.ep_comm_group` (bound by `bind_ep_bootstrap`, resolved lazily once dist is
up). If the kernel needs NVSHMEM, return it from `runtime_requirements()` (see
`mxfp8_cutedsl_runtime_requirements`).

### 5. Register imports + export

- `<name>/__init__.py`: export the backend, config, transformed-weights type, and
  `preprocess_mega_weights`.
- `backends/mega/kernel/__init__.py`: add `<name>` to the `from . import ...` so
  `@register_mega_kernel` runs on import (registration is import-triggered).
- `flashinfer/moe_ep/__init__.py`: re-export the config (e.g.
  `MyMegaMoeConfig`) and any `preprocess_*` helper for user imports.

### 6. Use it

```python
from flashinfer.moe_ep import MoEEpLayer, MegaConfig, MyMegaMoeConfig

layer = MoEEpLayer(
    bootstrap=..., fleet_params=...,
    weights=...,                       # canonical MoEWeightPack, required
    backend=MegaConfig(megakernel=MyMegaMoeConfig(intermediate_size=1024, top_k=4)),
)
out = layer.forward(tensors)
layer.destroy()
```

The raw megakernel config must be wrapped in `MegaConfig` — `MoEEpLayer` routes
`MegaConfig` → `MoEEpMegaLayer` → `create_mega_kernel(cfg)`, which looks up
`cfg.kernel_name` in `_MEGA_KERNEL_REGISTRY`.

## Blackwell shared-expert fusion

The SM100 NVFP4, MXFP8, and MXFP8-activation/MXFP4-weight CuTe DSL configs
accept `shared_expert=Sm100SharedExpertConfig(intermediate_size=...)` with
`kernel_variant="inference"`, `"genphase"` or `"auto"`.
Nest one replicated `MoEWeightPack` on each rank in the routed pack's
`shared_expert` field. The shared FC1 and FC2 weights have shapes
`[1, 2 * shared_intermediate, hidden]` and `[1, hidden, shared_intermediate]`.
Pass canonical BF16 weights or MXFP8 weights with per-32 E8M0 scales.

The shared FFN uses MXFP8 on both GEMMs and contributes one BF16 row per
live input token to the regular output reduction. BF16 hidden states can
feed both branches. With prequantized routed activations in a different
format, supply BF16 `MoEEpTensors.shared_hidden_states` or matching
MXFP8 data with row-major E8M0 `shared_scales`. The shared FFN applies the
routed `gate_up_clamp`.

`knobs="auto"` and `tune_workspace()` keep the shared expert in every
candidate, and a workspace created from the returned variant and knobs runs
it. Workspaces in a `create_workspace_group()` share scratch and keep their
own shared input and output buffers.

Fusion is opt-in and requires one NVLink domain, default SwiGLU constants,
non-batch-invariant execution, separate BF16 reduction, `finalize_mode=AUTO`
or `DEFAULT`, no `num_valid_tokens_tensor`, no per-token FC1 scales, and
128-aligned hidden and shared intermediate dimensions. Standard inference
returns tokens through the epilogue warps and otherwise accepts the
routed-only launches, including N256 tiles and 4x1 clusters with a 2x1
fallback, so its tuning candidates are the routed-only ones. A mixed-cluster
launch in `atomic_counter` mode rejects a shared expert configured with
`grid_stride` when its kernel is built, and tuning skips those candidates;
leave that shared-expert setting unset for such launches. GenPhase
requires uniform clusters and keeps its 1024-row
capacity limit and grouped schedule. Both variants run
the shared FFN and the top-k reduce on the rows of the launch only and stage
the shared input for those rows rounded up to 256, so a workspace with more
capacity does not pay for the rows beyond that. Shared input rows past the
live rows rounded up to 256 and output rows past the live rows keep their
previous contents; a CUDA graph keeps the row count it was captured with.

## Comparing CuTe DSL MegaMoE providers

The block-scaled Blackwell and Rubin CuTe DSL selectors ending in
`_cutedsl_internal` run the alternate provider. Existing selectors keep
their current dispatch. Both providers use the FlashInfer layer API and
weight preparation, with separate compiled kernels, workspace pools, and
tuning records.

On Blackwell, pass the suffixed `kernel_name` to the existing configuration.
For example, pass `kernel_name="sm100_mxfp8_mxfp4_bf16_cutedsl_internal"`
to `Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig`. On Rubin, use the
corresponding `CutedslInternal_MegaMoeConfig` class.

Use `--implementation internal` with `python -m flashinfer.moe_ep.tune`
and the SM107 block-scaled benchmark. Use matching quantization, expert
routing, live rows, capacity, and reduction for both implementations.
Tune each provider within the configurations it supports. An explicit
`AutoConfig` can use both as separate MegaMoE candidates alongside other
eligible complete-EP implementations.

For Blackwell GenPhase the alternate provider uses N128 and 4×1 clusters.
Its Rubin GenPhase runs only the Decode schedule. Rubin GenPhase on the
existing provider defaults to the grouped schedule, so select Decode there
as well to compare the same schedule. Allocate independent workspaces when
comparing GenPhase plans across providers. Select Rubin GenPhase
explicitly when applying routing weights after FC2.

## Sharing scratch between MegaMoE workspaces

Create a group to share scratch between fixed CuTe DSL plans on one layer.
Each entry takes the same arguments as `create_workspace()`. Blackwell unified
inference and GenPhase require an EP group within one NVLink domain and the
default separate output reduction. Rubin also supports inference and GenPhase.

```python
small, full = layer.create_workspace_group([
    dict(max_tokens_per_rank=256, kernel_variant="genphase", knobs=small_knobs),
    dict(max_tokens_per_rank=max_capacity, kernel_variant="inference", knobs=full_knobs),
])
layer.warmup(tensors, workspace=small)
output = layer.forward(tensors, workspace=small)
```

Use the same profile order on every EP rank. The handles keep separate output,
communication and persistent buffers. Run forwards and graph replays in order
on one stream and retire graphs before destroying the handles they use.
Use individual `create_workspace()` calls for independent allocations.

## Logical routes for block-scaled MegaMoE

On SM100, SM103, and SM107, pass `EplbRouting` as `eplb_routing` to
`warmup()` and `forward()`. For BF16 inputs, staging maps logical top-k
IDs during quantization when the fused quantizer is used. For prequantized
inputs, the route-staging kernel maps the IDs as it writes them.

This is available for native NVFP4, MXFP4 weights with MXFP8 activations,
and MXFP8 E4M3/E5M2. SM107 also supports MXFP4 activations with MXFP4
weights. Use finalized output and fixed knobs with fused staging enabled
and batch invariance disabled. On SM107, disable route-value checks. Warm
each staging path with a nonempty batch and disable recording during warmup.

The caller owns the replica tables and load counters. Keep their allocations
alive across graph replay. Copy weights into their prepared physical slots
before publishing updated logical maps on the execution stream.

## CUDA graphs (split layer)

`MoEEpSplitLayer.forward()` on its own is **not** capturable, by construction:
it creates a `Handle` per call and destroys it in a `finally`, so a graph --
which records the device pointers it sees at capture time -- would replay
against freed memory. That failure is silent at capture and only surfaces at
replay, as an illegal memory access, so `forward()` now refuses capture
outright and points at the API below.

Capture with `create_graph_state()`, which holds one long-lived handle across
forwards (the allocating half outside the capture, `Handle.update()` recorded
inside it). `MoEEpCommunication` backends (e.g. `nvlink_one_sided`) are
long-lived already; their graph state carries no handle and only pins the
bound buffers, and the same capture recipe applies:

```python
state = layer.create_graph_state(t)          # outside any capture, ALL ranks
layer.forward(t, graph_state=state)          # warmup, still eager -- REQUIRED
torch.cuda.synchronize()

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    y = layer.forward(t, graph_state=state)

t.hidden_states.copy_(new_x)                 # in place -- same buffers
t.topk_ids.copy_(new_ids)
g.replay()                                   # y now holds this step's result
```

Rules, in rough order of how easily they are violated:

- **Update the registered tensors in place, never rebind them.** `t`'s
  tensors become the graph's bound buffers (`topk_weights` is bound into the
  handle at creation; `out` is the address combine writes). `forward()`
  re-checks their addresses and tensor metadata, including shape, dtype, device,
  and strides, and also validates the state's output buffer. Only the contents
  may change: rebinding or changing the layout would leave an existing graph
  using its original pointers and layout.
- **The warmup forward is not optional, and `forward()` enforces it.**
  Capturing through a `graph_state` on a layer that has never completed an
  eager forward raises instead of proceeding. The first round trip is what
  builds and autotunes the inner MoE kernel — whose backend selection captures
  a graph of its own, and nested capture is illegal — and what gives the
  transport its steady state; neither can happen during capture, and the
  symptom otherwise surfaces from inside the inner kernel and names nothing in
  the EP layer. What satisfies the check is one *eager* (non-capturing)
  forward on **this layer** that returns normally: `layer.forward(t)` and
  `layer.forward(t, graph_state=state)` both count, since both run the same
  round trip over the same fleet and kernel. `create_graph_state()` alone does
  not — it builds the fleet and the handle but runs no round trip. Warm on
  every EP rank.
- **One shape per state and per graph — and one live state per layer.**
  `top_k` and the token count are baked into the handle *and* into the graph,
  so a different batch size needs its own state and its own graph, the usual
  multi-size-graph pattern. But `create_graph_state()` refuses a second state
  while the first is live, and destroying the live one to make room frees the
  buffers every graph already captured from it replays against. So today a
  second shape needs a second `MoEEpSplitLayer`, not a second state on this
  one.
- **Pass each layer the state its own `create_graph_state()` returned, and
  keep that layer alive.** Fleets are per layer, so a state carries one
  layer's handle: that layer's communicator, its transport buffers, its `out`.
  `forward()` re-checks the owner on every call because the mixed-up case is
  silent — with the usual homogeneous `FleetParams` no shape disagrees
  anywhere, so the call just runs this layer's tokens over the other layer's
  transport and writes the other state's `out`, and both forwards hand back
  the same tensor. (A model with N MoE layers holds N layers and N states,
  which is exactly the shape of code an off-by-one over `states[i]` lives in.)
  The state holds only a weakref to its layer, so a `forward()` through a
  state whose layer has already been collected is refused too, rather than
  running on a handle whose fleet is gone — keep the layer alive at least as
  long as the state and every graph captured from it.
- **`enable_timing` is off-limits under capture.** It synchronizes the device
  to read its CUDA events, which capture forbids. Time `g.replay()` instead
  (`benchmarks/moe_ep/bench_moe_ep_fleet.py --cuda-graph` does exactly this),
  or set `stage_hook` to record external CUDA events around each stage and read
  them after the replay (`benchmarks/moe_ep/bench_moe_ep_split_layer.py`).
- **All EP ranks must run the same sequence of eager calls and replays.**
  Ordinary collective discipline, but nixl_ep makes it sharper: its Buffer
  toggles a *host-side* double-buffer index (`buffer_idx ^= 1`) on every
  dispatch and combine. Replays run no host code, so every replay reuses the
  slot that was current at capture. That stays consistent only while the ranks
  agree on the call sequence.
- **Retire the graphs before `state.destroy()` or `layer.destroy()`.** They
  hold pointers into the handle's buffers. `layer.destroy()` tears down state
  → fleet → comm runtime in that order (the handle borrows fleet buffers, the
  fleet's group lives on the runtime) and is terminal: afterwards `forward()`
  and `create_graph_state()` raise, rather than lazily rebuilding a second
  fleet on an already-finalized comm runtime.

Backend notes:

- **nccl_ep** implements the real split: `ncclEpInitHandle` (via
  `create_handle`) stays outside the capture and `ncclEpUpdateHandle` is
  recorded inside, mirroring `contrib/nccl_ep/ep_test.cu --use_cuda_graph`.
  Covered for LL *and* HT.
- **nixl_ep** has no handle-init step at all — LL dispatch recomputes routing
  in-kernel from `topk_idx`, and the recv buffers live in the Buffer's
  persistent RDMA arena. Its `update()` therefore exists to guarantee the
  *binding* (when this build's index width differs from the caller's, the ids
  cast lands in a handle-owned buffer, so the
  captured address keeps receiving new routing). Under capture the handle also
  disables the recv hook (`return_recv_hook=False`) and records the combined
  send/receive kernel. The hook only defers the receive-phase kernel launch;
  it performs no host-side wait. A receive kernel launched through a hook on
  a captured stream would also be recorded. Combining the phases avoids that
  host orchestration, while retaining the same device-side arrival waits.

### Scope of validation, and how a stall surfaces

What is covered: 4xGB200, single node, 4 ranks, 64 tokens/rank, one
dispatch/combine pair per replay. What is **not**: the sustained serving load
(DP8, 2048-token, ~256 concurrent prompts) under which the nixl_ep combine
deadlock of PR #4139 appeared, and multi-node. On one NVLink node `p2p_ptr_get`
succeeds, so the LL transfers are plain stores and the `nixlPut` /
`nixlAtomicAdd` network path is likely never exercised under capture at all.
The argument that dropping the recv hook is safe (it defers a kernel launch
rather than performing a wait) is a source-reading argument, not a measurement.

Know how a stall ends, because **the two backends end it differently** and
neither raises a Python exception. LL arrival is a device-side spin on a
peer-written flag, bounded by a timeout:

| backend | timeout | on expiry |
|---|---|---|
| `nixl_ep` | 30 s (`DEFAULT_TIMEOUT_MS`) | printf, then the **mask** branch -- `update_memory_buffers` always allocates the mask buffer, so `trap()` is never reached. The peer is masked, its tokens are dropped, and the mask is sticky device state every later replay inherits: **output silently degrades**. |
| `nccl_ep` | ~97 s (compile-time default) | `rankMask` is null unless `FleetAlgoKnobFaultTolerance` set `enable_mask`, so the default path **`trap()`s** -- a hard CUDA error on the next sync. Loud, not silent. |

So on nixl_ep treat an unexplained accuracy drop after a long run as a candidate
symptom and check stderr for `NIXL-EP timeout`; on nccl_ep you will get an error
instead.

What actually causes a replay to stall: a replay runs no host code, so anything
the transport keeps on the host freezes. Concretely, nixl_ep toggles a
double-buffer index (`buffer_idx ^= 1`) per dispatch and per combine on the
**host**, so under replay it stays at its capture-time value forever. If one
rank's sequence of eager calls and replays diverges from its peers', the sender
writes slot A while the receiver polls slot B, and the receiver spins to
timeout. That is the concrete failure behind the lockstep rule above, and it is
why the capture tests assert that output tracks in-place input rewrites --
nothing weaker proves a replay actually ran.

### Why this is opt-in rather than the default

The explicit API makes the lifetime and buffer-reuse requirements visible to
the caller. It avoids repeating `create_handle`, `empty_like(out)`, and
`destroy()` on every forward, and eager forwards using a graph state were faster
in the measured cases. Those measurements do not establish a performance
guarantee for every backend or workload. The reasons to retain the opt-in are:

* `out` is a **reused** buffer. A caller retaining the previous result observes
  it change on the next forward or replay; retaining a snapshot requires a copy.
* The input tensors, handle, and output remain live for the state's lifetime.
  Every graph using them must be retired before destroying that state or layer.
  An implicit cache miss cannot safely evict an old state while a graph still
  refers to its buffers.
* An address alone is not a binding contract: the shape, dtype, device, layout,
  stream, and routing state also matter. Explicit state lets `forward()` reject
  an incompatible binding rather than silently replace buffers that a graph
  still uses.
* State creation and transport calls must follow the same sequence on every EP
  rank. Independent address-cache misses on different ranks cannot determine
  when to rebuild collective resources safely. The caller also has to maintain
  that ordering across eager forwards and replays.

This is separate from the NCCL tensor-wrapper memo. That memo is cleared after
passing its 256-entry threshold and bypasses tensors larger than 2 MiB. Caching
a fresh eager output there retained it until a cache flush, causing bounded
memory retention and allocation churn, rather than unbounded growth. Eager
combine outputs bypass that memo; graph-state outputs may be cached because
their addresses are reused.
Wrapper eviction preserves the fleet's receive buffers, counters, and configs.
Those allocations must retain their addresses when eager forwards interleave
with replay of an existing graph.

The smoke harness includes the layer graph tests for both available backends,
the W4A16 graph tests on Blackwell, and the NCCL handle graph and output-memo
regressions. `BACKEND` selects a backend; an unavailable backend is skipped only
when selecting `both`.

The checked-in CI workflows do not invoke this harness. A distributed run on a
CUDA 13 host with at least four supported GPUs is still required to execute
these regressions; ordinary pytest collection skips them without `torchrun`.

```bash
NPROC=4 BACKEND=both bash scripts/infra/task_test_moe_ep_smoke.sh
```

To run just the layer graph tests (`--backend=nixl_ep` selects NIXL instead):

```bash
torchrun --nproc_per_node=4 -m pytest \
    tests/moe_ep/test_split_layer_cudagraph_multirank.py \
    -v -m "nvep and gpu_resources" --backend=nccl_ep
```

## Fault tolerance

Enable with `FleetAlgoKnobFaultTolerance()` in `fleet_knobs`. Check support
first — it needs more than the backend being built:

```python
from flashinfer.moe_ep import supports_fault_tolerance
supports_fault_tolerance("nccl_ep")   # needs nccl-extensions with GroupConfig.enable_mask
                                      # AND a libnccl_ep exporting ncclEpMask*
supports_fault_tolerance("nixl_ep")   # true whenever the backend is staged
```

If `nccl_ep` returns False, upgrade the nccl-extensions wheel that ships
`libnccl_ep.so` and confirm it is the one actually loaded
(`python -m nccl show_versions`). The probe never raises, and the Fleet
constructor fails with the same diagnosis rather than waiting for a real fault.

### Recovery state machine

```
HEALTHY ──query_fault()──> FAULT_DETECTED      (local; quiesce in-flight combine/complete)
   ──reconcile_active_mask()──> RECONCILING     (store-collective, tolerates dead ranks)
   ──clear_faults(readmit=False)──> DEGRADED    (serving continues; dead ranks' tokens dropped)

DEGRADED ──peer came back──> clear_faults(readmit=True)    [COLLECTIVE, blocking] ──> HEALTHY
DEGRADED ──peer gone for good──> update_topology(...)      [COLLECTIVE, blocking] ──> HEALTHY
```

### Ordering rules (all load-bearing)

0. **The steady state is read-only.** The transport discovers the fault: its
   kernel times out on the peer and masks it. The application's job is to
   *notice* — `query_fault()`, then `query_active_mask()`. `set_active_mask()`
   is **not** a normal-path call; it exists so that reconciliation can impose an
   agreed vector once survivors have compared views, and most callers should
   only reach it indirectly through `reconcile_active_mask()`.

1. **If you do write the mask, write it only between iterations.** Both
   transports read it *live* from the dispatch/combine kernels, so changing it
   while a collective is in flight is a race that can produce a half-masked
   dispatch. Retire the iteration's `combine` (and `Handle.complete()` under
   `HandleAlgoKnobSplitOperation`) first.

2. **All survivors must reconcile in the same iteration slot** — they must pass
   the same `active_mask_epoch`. Make the host's fault poll a synchronous
   decision point.

3. **`clear_faults(readmit=True)` and `update_topology()` are alternatives, not
   a sequence.**

   * `clear_faults(readmit=True)` runs `ncclEpMaskClean` on the *same*
     communicator: it re-admits a rank that was merely delayed.
   * `update_topology()` destroys the group and builds a **new communicator**
     (a fresh `ncclComm_t`, unless you adopted one via
     `BootstrapConfig.nccl_comm`). That is the only way to add or replace a
     process — matching `nccl_ep.h`, which notes that rank replacement needs
     `ncclCommGrow` and a new EP group.

   Re-admitting after a rebuild is meaningless (the group it targeted is gone)
   and before one is wasted work. If you genuinely do both, `MaskClean` must
   come first, since it needs a live handle on the *current* group.

4. **No FT call may be issued during CUDA-graph capture** — but not for the
   reason you might expect. Neither transport compacts the surviving ranks'
   data layout, so **dispatch and combine are safe to capture**: they re-read
   the mask on every replay, and a rank that fails later is still skipped.
   Data from a masked rank is simply left in an unknown state with the error
   flag raised.

   What must not be captured is a *decision about* the fault state:

   * `query_fault()` is a host-side read, not stream work, so it cannot be
     captured at all. Inside a capture region it returns the capture-time
     answer, and the branch taken on it is frozen into the graph's structure —
     a graph that ignores faults forever because none had happened when it was
     recorded. This is the quietest failure of the three, which is why it is
     guarded even though it touches no stream.
   * `set_active_mask()` bakes the rank and value into the captured operation,
     so every replay re-applies that one mask.
   * `query_active_mask()` can only be consumed on the host, which needs a sync
     that capture forbids.

   All four raise on capture with a per-operation explanation. Call them from
   the host between replays.

### Backend asymmetries worth knowing

* **`nixl_ep` cannot evict a rank from the middle.** `disconnect_ranks`
  requires the removed ranks to form a *suffix*, so masked-and-degraded is the
  terminal state for a mid-list failure; only a highest-numbered failure can be
  shrunk away with `update_topology`.
* **`nccl_ep` re-admission under `EXPERT_MAJOR` warns.** `ncclEpMaskClean`
  computes its buffer-reset offsets assuming `RANK_MAJOR`, so re-admission may
  leave stale bytes in the LL staging buffer. Prefer degraded serving or a full
  `update_topology` rebuild there. (Degraded serving itself is sound under
  `EXPERT_MAJOR`.)
* **Growing past the topology capacity is rejected.** Every per-rank array is
  sized to the capacity at construction; pass
  `FleetAlgoKnobTopologyCapacity(n=<max ranks>)` up front.

### Dropped tokens — no renormalization

A masked rank's experts contribute nothing and combine does **not** renormalize
`topk_weights`. An affected token therefore comes out scaled by the surviving
weight fraction:

```
y_degraded[t] = y_healthy[t] * sum(topk_weights[t][k] for k where the owning rank is alive)
```

This is deliberate. Renormalizing implicitly would add an unconditional kernel
to every forward for a case that is almost never active, hide a serving-quality
event the operator must see, and divide by zero for a token whose entire top-k
landed on dead ranks.

**FlashInfer does not re-home the dead rank's experts either.** That is an
EPLB-style job and belongs to the framework: re-route the routing map away from
the failed rank, leave the rank masked, and keep serving on a partial mask —
no `update_topology()` and no new communicator required. The sequence is

```
query_fault() → reconcile_active_mask() → clear_faults(readmit=False) → keep going
```

where `clear_faults(readmit=False)` is purely "re-arm fault detection"
(`ncclEpErrorClear`); it does not touch the mask. FlashInfer's contribution is
to surface an agreed mask and the formula below; what you do with the routing is
yours.

To preserve magnitude yourself:

```python
alive = fleet.query_active_mask()                       # [world], 1 = active
owner = torch.arange(num_experts, device=d) // (num_experts // world_size)
ok = (topk_ids >= 0) & alive[owner[topk_ids.clamp_min(0)]].bool()
surviving_w = (topk_weights * ok).sum(-1)               # [num_tokens]
out.div_(surviving_w.clamp_min(1e-6).unsqueeze(-1))     # or drop requests below a threshold
```

### Being evicted

`reconcile_active_mask()` raises `MoEEpRankEvictedError` when the survivors
agreed *this* rank is dead — it stalled long enough for their kernels to give
up on it. It cannot apply that decision (a rank may not mask itself) and must
not keep serving (its peers stopped sending it tokens). Tear the worker down,
or rejoin through a fresh Fleet after the survivors call
`clear_faults(readmit=True)`.

### No coordinator published a mask

If a rank starts with no eligible coordinator after intersecting votes, it
waits one `coordinator_takeover_s` interval for a peer with a different view
to publish. A rank that already waited on its candidates gets no extra wait.

Once its wait budget is exhausted, the rank attempts to publish an all-zero
abort on the same decision key. If a coordinator publishes first, its mask
stands, including any single-rank evictions. Only if the abort wins does
every participant see a `RuntimeError` ("no coordinator published an active
mask"). In that case, stop the whole EP group and rebuild the Fleets with a
fresh rendezvous store namespace. Retrying on the same key will only read
the same abort; no all-zero mask is applied to the transport.

### Running the FT tests

```bash
bash tests/moe_ep/run_tests.sh ft          # both backends, gated on support
```

Or directly (needs ≥4 GPUs):

```bash
# stalled-rank pytest half — every process survives
torchrun --nproc_per_node=4 -m pytest \
  tests/moe_ep/test_moe_ep_fault_tolerance_multirank.py -v \
  -m "nvep and gpu_resources" --backend=nccl_ep      # then --backend=nixl_ep

# hard-kill half — a rank really dies, so judge by SMOKE_RESULT count, not exit code
torchrun --nproc_per_node=4 --max-restarts=0 \
  tests/moe_ep/smoke_ft_ep.py --backend nixl_ep
```

The kill half is a script rather than a pytest test on purpose: torchrun
reports the victim's non-zero exit, which would fail the survivors' pytest
session even when they behaved correctly. `run_tests.sh ft` counts
`SMOKE_RESULT:` lines (expects `nproc - 1`) and is **not** part of `run_all`.

The host-only protocol tests need no GPU at all:

```bash
pytest tests/moe_ep/test_fault_tolerance_reconcile.py \
       tests/moe_ep/test_fault_tolerance_api.py \
       tests/moe_ep/nccl_ep/test_mask_ffi.py -q
```
