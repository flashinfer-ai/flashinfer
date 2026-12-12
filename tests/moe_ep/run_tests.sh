#!/usr/bin/env bash
# Run moe_ep tests (unit + multirank + smoke + mega).
#
# Usage (from repo root):
#   bash tests/moe_ep/run_tests.sh
#   bash tests/moe_ep/run_tests.sh unit          # host-only pytest
#   bash tests/moe_ep/run_tests.sh multirank     # 4-GPU split path (NCCL-EP)
#   bash tests/moe_ep/run_tests.sh comm          # MoEEpCommunication backends (NVLink one-sided, Cake, two-sided)
#   bash tests/moe_ep/run_tests.sh mega          # Blackwell mega multirank
#   bash tests/moe_ep/run_tests.sh bf16-rank-major # 8-rank SM100/SM107 BF16 rank-major GPU regression
#   bash tests/moe_ep/run_tests.sh mega_sm90     # 4-GPU Hopper sm90 pull FP8 + BF16 mega multirank
#   bash tests/moe_ep/run_tests.sh mega_sm90_mxfp4 # 4-GPU Hopper MXFP4 accuracy
#   bash tests/moe_ep/run_tests.sh mega_sm90_nvfp4 # 4-GPU Hopper NVFP4 accuracy + graph replay
#   bash tests/moe_ep/run_tests.sh mega_sm90_int4 # 4-GPU Hopper INT4 accuracy + graph replay
#   bash tests/moe_ep/run_tests.sh mega_sm120_cake # 4/8-GPU Blackwell-consumer sm120_mxfp4_mxfp8_bf16_cake (NCCL LSA + GIN)
#   bash tests/moe_ep/run_tests.sh mega_sm107    # Rubin EP2/4/8 (NPROC_MULTIRANK, default 4), all three formats
#   bash tests/moe_ep/run_tests.sh mega_sm103_nvlink_one_sided # Blackwell (B300 / B200) W4A8 NVLinkOneSided MegaMoE: staging on one GPU, then EP2, EP4 and (8 GPUs) EP8
#   bash tests/moe_ep/run_tests.sh qualify_sm107 # strict Rubin host/single/multirank suite; rejects skips
#   bash tests/moe_ep/run_tests.sh qualify_bi    # strict MegaMoE BI + Lean + EP2/4/8; rejects skips
#   bash tests/moe_ep/run_tests.sh sm90_push     # 2-GPU Hopper sm90_fp8_fp8_bf16_push_cuda kernel + backend
#   bash tests/moe_ep/run_tests.sh sm90_bf16_push_cake # 2-GPU Hopper sm90_bf16_bf16_bf16_push_cake (native BF16) backend
#   bash tests/moe_ep/run_tests.sh split_path_correctness_bf16   # 4-GPU bf16 split-path numerics
#   bash tests/moe_ep/run_tests.sh split_path_correctness_nvfp4  # 4-GPU NVFP4 split-path numerics
#   bash tests/moe_ep/run_tests.sh split_path_correctness_ht     # 4-GPU HT (FLAT) split-path numerics
#   bash tests/moe_ep/run_tests.sh oracle        # 1-GPU torch-oracle correctness (all paths)
#   bash tests/moe_ep/run_tests.sh oracle_sm90   # 1-GPU Hopper sm90 pull FP8 + BF16 vs drop reference
#   bash tests/moe_ep/run_tests.sh oracle_sm90_mxfp4 # 1-GPU Hopper MXFP4 accuracy
#   bash tests/moe_ep/run_tests.sh oracle_sm90_int4 # 1-GPU Hopper INT4 conversion + accuracy
#   bash tests/moe_ep/run_tests.sh oracle_sm107  # 1-GPU Rubin sm107 block-scaled (mxfp8 + nvfp4) vs torch oracle
#   bash tests/moe_ep/run_tests.sh smoke         # torchrun smoke scripts
#   bash tests/moe_ep/run_tests.sh ft            # 4-GPU fault tolerance (kills a rank)
#
# Install (transport libs build by default, best-effort):
#   pip install --no-build-isolation -e .
#   # strict (missing NIXL-EP build deps become hard errors): BUILD_NIXL_EP=1
#
# Requires:
#   - FLASHINFER repo root on PYTHONPATH (handled below)
#   - multirank/smoke/correctness: nccl.ep importable (built by the install above)
#   - multirank/smoke/correctness: >=4 GPUs
#   - mega: Blackwell (sm_100+), nvshmem, deep_gemm, triton
#   - mega_sm120_cake: >=4 sm_120 GPUs (NPROC_CAKE_SM120), NCCL 2.30.7 with the
#     Device API (NCCL_HOME or the nvidia-nccl-cu13==2.30.7 wheel), CUDA 13 nvcc
#   - bf16-rank-major: eight SM100 or SM107 GPUs in one NVLink
#     domain, CUDA 12.8+ nvcc (13.4+ for SM107), cuda-bindings, and PyTorch
#     NVSHMEM symmetric-memory support; NNODES>1 needs RDZV_ENDPOINT
#   - optional NIXL smoke: BUILD_NIXL_EP=1 install

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-1}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

PY="${PYTHON:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
NPROC_MULTIRANK="${NPROC_MULTIRANK:-4}"
NPROC_SMOKE="${NPROC_SMOKE:-4}"
# NOTE: no --confcutdir. The moe_ep pytest hooks (--backend option, nvep/gpu_resources/
# arch_blackwell markers, env/GPU/arch auto-skips) live in the root
# tests/conftest.py. Cutting conftest discovery at tests/moe_ep would drop them
# and break --backend / marker-based selection below.
MOE_EP_PYTEST_FLAGS=()

declare -a SECTION_NAMES=()
declare -a SECTION_STATUS=()

have_nccl_ep() {
  "${PY}" -c "from flashinfer.moe_ep import have_nccl_ep; raise SystemExit(0 if have_nccl_ep() else 1)"
}

have_nixl_ep() {
  "${PY}" -c "from flashinfer.moe_ep import have_nixl_ep; raise SystemExit(0 if have_nixl_ep() else 1)"
}

require_nccl_ep() {
  if have_nccl_ep; then
    return 0
  fi
  echo "nccl_ep backend not available." >&2
  echo "Install with: pip install --no-build-isolation -e .  (transport libs build by default)" >&2
  return 1
}

run_section() {
  local name="$1"
  shift
  echo ""
  echo "################################################################"
  echo "### ${name}"
  echo "################################################################"
  if "$@"; then
    SECTION_NAMES+=("${name}")
    SECTION_STATUS+=("PASS")
    echo "### ${name}: PASS"
  else
    SECTION_NAMES+=("${name}")
    SECTION_STATUS+=("FAIL")
    echo "### ${name}: FAIL (continuing)" >&2
  fi
}

# Run pytest and exit the interpreter WITHOUT finalization (os._exit).
# The full unit suite accumulates native heap damage somewhere in the
# GPU/DSL/transport stack: with every test PASSING, the process can still
# abort in CPython teardown ("malloc(): unaligned tcache chunk detected"
# after the pytest summary, observed 2026-08-12 job 2388315) or, earlier,
# inside the first heavy import after the suite (the nvfp4 warmup case
# below). Skipping interpreter finalization sidesteps the teardown
# detonation; the pytest exit code (all-tests result) is preserved.
# Root-causing the corruption needs an ASAN/valgrind pass — tracked in the
# runbook's unit-suite notes.
pytest_no_finalize() {
  "${PY}" -c '
import os, sys
import pytest
rc = int(pytest.main(sys.argv[1:]))
sys.stdout.flush()
sys.stderr.flush()
os._exit(rc)
' "$@"
}

run_unit() {
  pytest_no_finalize tests/moe_ep/ -v \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    --ignore=tests/moe_ep/test_moe_ep_layer_multirank.py \
    --ignore=tests/moe_ep/test_nvlink_one_sided.py \
    --ignore=tests/moe_ep/test_moe_ep_deep_gemm_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_nvfp4_cutedsl_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_mxfp8_cutedsl_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_bf16_cutedsl_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_bf16_mxfp8_cutedsl_mega_multirank.py \
    --ignore=tests/moe_ep/test_mega_native_topk_reduce_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_bf16_rank_major_cuda_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_fault_tolerance_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_cudagraph_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_sm90_pull_fp8_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_sm90_pull_bf16_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_sm90_pull_mxfp4_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_sm90_pull_nvfp4_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_sm90_pull_int4_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_sm120_mxfp8_cutedsl_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_sm107_block_scaled_mega_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_nvlink_one_sided_megamoe_multirank.py \
    --ignore=tests/moe_ep/test_moe_ep_sm120_w4a8_cake_mega.py \
    --ignore=tests/moe_ep/test_moe_ep_sm120_w4a8_cake_tables.py \
    --ignore=tests/moe_ep/test_moe_ep_sm120_w4a8_cake_eplb.py \
    --ignore=tests/moe_ep/test_mxfp8_cutedsl_preprocess_vs_reference.py \
    --ignore=tests/moe_ep/test_nvfp4_cutedsl_kernel_vs_reference.py \
    --ignore=tests/moe_ep/test_deep_gemm_mega_kernel_vs_reference.py \
    --ignore=tests/moe_ep/test_sm90_pull_fp8_kernel_vs_reference.py \
    --ignore=tests/moe_ep/test_sm90_pull_bf16_kernel_vs_reference.py \
    --ignore=tests/moe_ep/test_sm90_pull_mxfp4_kernel_vs_reference.py \
    --ignore=tests/moe_ep/test_sm90_int4_conversion.py \
    --ignore=tests/moe_ep/test_sm90_pull_int4_kernel_vs_reference.py \
    --ignore=tests/moe_ep/test_sm107_block_scaled_kernel_vs_reference.py \
    --ignore=tests/moe_ep/test_sm107_kernel_boundaries.py \
    --ignore=tests/moe_ep/test_sm107_genphase_kernel.py \
    --ignore=tests/moe_ep/test_sm107_combine_kernel.py \
    --ignore=tests/moe_ep/test_sm90_pull_fp8_tuner.py \
    --ignore=tests/moe_ep/test_sm90_pull_bf16_tuner.py \
    --ignore=tests/moe_ep/test_sm120_w4a8_cutedsl_host.py \
    --ignore=tests/moe_ep/test_split_fused_moe_kernel_vs_reference.py \
    --ignore=tests/moe_ep/test_moe_ep_compute_correctness.py \
    --ignore=tests/moe_ep/test_moe_ep_compute_correctness_nvfp4.py \
    --ignore=tests/moe_ep/test_moe_ep_ht_correctness.py \
    --ignore=tests/moe_ep/test_mega_cuda_graph.py \
    -k "not multirank_roundtrip" \
    --deselect "tests/moe_ep/test_workspace_pool.py::test_two_nvfp4_layers_share_one_symm_buffer" \
    || return 1
  # Run the nvfp4 symm-buffer-sharing test in its own interpreter. In-suite it
  # crashes the process (Fatal Python error: Aborted) inside the nvfp4 layer
  # warmup's kernel-module imports — the same suite-accumulated heap damage
  # (see pytest_no_finalize above), detonating at the first big
  # import/compile burst instead of at teardown. Passes 100% standalone,
  # per-file, and in every subset tried (see moe_ep runbook "unit suite"
  # notes; observed since 2026-07-22).
  pytest_no_finalize -v "${MOE_EP_PYTEST_FLAGS[@]}" \
    "tests/moe_ep/test_workspace_pool.py::test_two_nvfp4_layers_share_one_symm_buffer" \
    || return 1
  # The SM120 split shim prepends raw packages named src/common that overlap
  # the SM100 drop. Keep its host contracts covered in a separate process.
  pytest_no_finalize -v "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm120_w4a8_cutedsl_host.py \
    || return 1
  # The SM90 pull tuner tests import the sm90 pull_style_cutedsl_megakernel
  # tree, which shares top-level module names (common, src, moe_nvfp4_swapab)
  # with the SM100 cutedsl_megamoe tree the tests above load; the shim's
  # bootstrap_paths guard refuses to mix them in one process, so they get
  # their own interpreter.
  pytest_no_finalize -v "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm90_pull_fp8_tuner.py \
    tests/moe_ep/test_sm90_pull_bf16_tuner.py
}

# MoEEpCommunication dispatch/combine on NPROC_MULTIRANK GPUs. Backends that
# are unavailable on the host (no NVLink fabric, or no Cake kernels for the
# GPU) skip.
run_comm() {
  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_communication_multirank.py -v || return 1
  # NVLink one-sided's sentinel protocol against its fence protocol.
  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_nvlink_one_sided_sentinel.py -v || return 1
  # Spawns one process per EP rank itself; cases needing more GPUs skip.
  "${PY}" -m pytest "${MOE_EP_PYTEST_FLAGS[@]}" tests/moe_ep/test_nvlink_one_sided.py -v
}

run_multirank() {
  require_nccl_ep || return 1

  local rc=0

  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_layer_multirank.py -v \
    --gpu-resources-mode multi -m "nvep and gpu_resources" --backend=nccl_ep || rc=1

  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_split_kernels.py -v \
    --gpu-resources-mode multi -m "nvep and gpu_resources" --backend=nccl_ep || rc=1

  # CUDA-graph capture of the split path (Handle.update). nccl_ep only --
  # nixl_ep has no update()/InitHandle split to capture.
  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_cudagraph_multirank.py -v \
    --gpu-resources-mode multi -m "nvep and gpu_resources" || rc=1

  if have_nixl_ep; then
    "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
      "${MOE_EP_PYTEST_FLAGS[@]}" \
      tests/moe_ep/test_moe_ep_layer_multirank.py -v \
      --gpu-resources-mode multi -m "nvep and gpu_resources" --backend=nixl_ep || rc=1

    "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
      "${MOE_EP_PYTEST_FLAGS[@]}" \
      tests/moe_ep/test_split_kernels.py -v \
      --gpu-resources-mode multi -m "nvep and gpu_resources" --backend=nixl_ep || rc=1
  else
    echo "nixl_ep not built; skipping NIXL multirank (rebuild with BUILD_NIXL_EP=1 pip install -e .)"
  fi

  return "${rc}"
}

run_split_path_correctness_bf16() {
  require_nccl_ep || return 1

  NPROC_CORRECTNESS="${NPROC_CORRECTNESS:-4}"
  "${TORCHRUN}" --nproc_per_node="${NPROC_CORRECTNESS}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_compute_correctness.py -v \
    --gpu-resources-mode multi -m "nvep and gpu_resources and arch_blackwell" --backend=nccl_ep
}

run_split_path_correctness_nvfp4() {
  require_nccl_ep || return 1

  NPROC_CORRECTNESS="${NPROC_CORRECTNESS:-4}"
  "${TORCHRUN}" --nproc_per_node="${NPROC_CORRECTNESS}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_compute_correctness_nvfp4.py -v \
    --gpu-resources-mode multi -m "nvep and gpu_resources and arch_blackwell" --backend=nccl_ep
}

run_split_path_correctness_ht() {
  require_nccl_ep || return 1

  NPROC_CORRECTNESS="${NPROC_CORRECTNESS:-4}"
  "${TORCHRUN}" --nproc_per_node="${NPROC_CORRECTNESS}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_ht_correctness.py -v \
    --gpu-resources-mode multi -m "nvep and gpu_resources and arch_blackwell" --backend=nccl_ep
}

# Single-GPU torch-oracle correctness: every compute path (split trtllm
# bf16/nvfp4, mega cutedsl mxfp8/nvfp4, mega deep_gemm) vs an independent
# pure-torch reference. EP-vs-kernel equality is covered by the multirank
# sections; this anchors the kernels themselves to textbook math.
run_oracle() {
  # Accumulate failures: a section with several pytest invocations must not
  # report PASS just because the LAST one passed.
  local rc=0

  "${PY}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_split_fused_moe_kernel_vs_reference.py -v \
    -m arch_blackwell || rc=1

  MEGA_NO_DIST=1 "${TORCHRUN}" --standalone --nproc_per_node=1 -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_mxfp8_cutedsl_preprocess_vs_reference.py \
    tests/moe_ep/test_bf16_mxfp8_cutedsl_kernel_vs_reference.py \
    tests/moe_ep/test_bf16_cutedsl_kernel_vs_reference.py \
    tests/moe_ep/test_nvfp4_cutedsl_kernel_vs_reference.py -v \
    -m arch_blackwell || rc=1

  # CUDA graph capture/replay for the cutedsl mega layer paths (1 GPU).
  MEGA_NO_DIST=1 "${PY}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_mega_cuda_graph.py -v \
    -m arch_blackwell || rc=1

  # deep_gemm's symm buffer needs an initialized process group (no
  # MEGA_NO_DIST equivalent). The test self-bootstraps a 1-rank group under
  # plain pytest; the 1-proc torchrun here also exercises its env:// path.
  "${TORCHRUN}" --standalone --nproc_per_node=1 -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_deep_gemm_mega_kernel_vs_reference.py -v \
    -m arch_blackwell || rc=1

  return "${rc}"
}

# Single-GPU Hopper torch-oracle correctness: sm90 pull FP8 + BF16 mega kernels
# (sm90_fp8_fp8_bf16_pull_cutedsl, sm90_bf16_bf16_bf16_pull_cutedsl) vs the
# kernel drop's own pure-torch references (compute_megamoe_reference_fp8/_bf16).
# Run separately from run_unit with MEGA_NO_DIST=1 for single-rank execution.
run_oracle_sm90() {
  MEGA_NO_DIST=1 "${PY}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm90_pull_fp8_kernel_vs_reference.py \
    tests/moe_ep/test_sm90_pull_bf16_kernel_vs_reference.py -v \
    -m arch_hopper
}

run_oracle_sm90_mxfp4() {
  MEGA_NO_DIST=1 "${PY}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm90_pull_mxfp4_kernel_vs_reference.py -v \
    -m arch_hopper
}

run_oracle_sm90_int4() {
  MEGA_NO_DIST=1 "${PY}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm90_int4_conversion.py \
    tests/moe_ep/test_sm90_pull_int4_kernel_vs_reference.py -v \
    -m arch_hopper
}

run_mega() {
  local rc=0

  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_deep_gemm_mega_multirank.py \
    tests/moe_ep/test_moe_ep_nvfp4_cutedsl_mega_multirank.py \
    tests/moe_ep/test_moe_ep_bf16_cutedsl_mega_multirank.py \
    tests/moe_ep/test_moe_ep_mxfp8_cutedsl_mega_multirank.py \
    tests/moe_ep/test_moe_ep_bf16_mxfp8_cutedsl_mega_multirank.py \
    tests/moe_ep/test_mega_native_topk_reduce_multirank.py -v \
    --gpu-resources-mode multi -m "gpu_resources and arch_blackwell" || rc=1

  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_mega_cuda_graph_multirank.py -v \
    -k "tail_reset_multirank_graph or sparse_dispatch_graph or sparse_to_dense_graph or blackwell_genphase_graph" \
    --gpu-resources-mode multi -m "gpu_resources and arch_blackwell" || rc=1

  MEGA_NO_DIST=1 "${TORCHRUN}" --nproc_per_node=1 -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_mxfp8_cutedsl_preprocess_vs_reference.py \
    tests/moe_ep/test_bf16_mxfp8_cutedsl_kernel_vs_reference.py \
    tests/moe_ep/test_bf16_cutedsl_kernel_vs_reference.py \
    tests/moe_ep/test_nvfp4_cutedsl_kernel_vs_reference.py -v \
    -m arch_blackwell || rc=1

  return "${rc}"
}

# The rank-major source bundle has an exact eight-rank contract. Keep this
# separate from the four-rank mega/all targets and do not honor NPROC_MULTIRANK.
# See docs/design_docs/moe_ep_bf16_rank_major_gpu_tests.md for requirements.
# One node runs all eight ranks. With NNODES=2 (for example two 4-GPU SM107
# nodes in one NVLink domain), run this target on every node with the same
# RDZV_ENDPOINT=host:port.
run_bf16_rank_major() {
  local nnodes="${NNODES:-1}"
  if (( nnodes < 1 || 8 % nnodes != 0 )); then
    echo "BF16 rank-major regression: NNODES must divide 8, got ${nnodes}" >&2
    return 1
  fi
  local nproc=$(( 8 / nnodes ))
  "${PY}" -c '
import sys
import torch

nproc = int(sys.argv[1])
if torch.cuda.device_count() != nproc:
    raise SystemExit(f"BF16 rank-major regression requires exactly {nproc} visible GPUs per node")
for device in range(nproc):
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) not in ((10, 0), (10, 7)):
        raise SystemExit(f"BF16 rank-major regression requires SM100 or SM107; GPU {device}: capability {(props.major, props.minor)}")
' "${nproc}" || return 1
  local launch=(--standalone)
  if (( nnodes > 1 )); then
    if [[ -z "${RDZV_ENDPOINT:-}" ]]; then
      echo "BF16 rank-major regression on ${nnodes} nodes needs RDZV_ENDPOINT=host:port" >&2
      return 1
    fi
    launch=(--nnodes="${nnodes}" --rdzv_backend=c10d
      --rdzv_endpoint="${RDZV_ENDPOINT}" --rdzv_id="${RDZV_ID:-bf16-rank-major}")
    # Across nodes, NVSHMEM's default NVLS setup exhausts its internal teams
    # ("No more teams available"). The ranks share one NVLink domain, so use
    # the direct peer-memory path without NVLS or a remote transport.
    export NVSHMEM_DISABLE_NVLS="${NVSHMEM_DISABLE_NVLS:-1}"
    export NVSHMEM_REMOTE_TRANSPORT="${NVSHMEM_REMOTE_TRANSPORT:-none}"
  fi
  "${TORCHRUN}" "${launch[@]}" --nproc_per_node="${nproc}" \
    -m pytest "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_bf16_rank_major_cuda_multirank.py -v --gpu-resources-mode multi -m gpu_resources
}

# Single-GPU Rubin oracle and kernel-boundary tests.
run_oracle_sm107() {
  # Keep numerical error measurements in the log.
  MEGA_NO_DIST=1 CUTE_DSL_ARCH=sm_107a "${PY}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm107_block_scaled_kernel_vs_reference.py -v -s \
    tests/moe_ep/test_sm107_kernel_boundaries.py \
    tests/moe_ep/test_sm107_genphase_kernel.py \
    tests/moe_ep/test_sm107_genphase_cga2_kernel.py \
    tests/moe_ep/test_sm107_masked_combine.py \
    tests/moe_ep/test_sm107_routing_graph.py \
    tests/moe_ep/test_sm107_combine_kernel.py \
    -m arch_rubin
}

# 4-GPU Hopper sm90 pull FP8 + BF16 mega multirank (layer-vs-direct-shim parity
# on real cross-rank EP traffic). FP8 and BF16 use separate torchrun pytest
# invocations so each owns its NVSHMEM session.
run_mega_sm90() {
  local rc=0
  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_sm90_pull_fp8_mega_multirank.py -v \
    --gpu-resources-mode multi -m "gpu_resources and arch_hopper" || rc=1
  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_sm90_pull_bf16_mega_multirank.py -v \
    --gpu-resources-mode multi -m "gpu_resources and arch_hopper" || rc=1
  return "${rc}"
}

run_mega_sm90_mxfp4() {
  "${TORCHRUN}" --standalone --nproc_per_node="${NPROC_SM90_MXFP4:-4}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_sm90_pull_mxfp4_mega_multirank.py -v \
    -m arch_hopper
}

run_mega_sm90_nvfp4() {
  FAIL_ON_DISTRIBUTED_SKIP=1 "${TORCHRUN}" --standalone --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_sm90_pull_nvfp4_mega_multirank.py -v \
    -m arch_hopper
}

run_mega_sm90_int4() {
  FAIL_ON_DISTRIBUTED_SKIP=1 "${TORCHRUN}" --standalone --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_sm90_pull_int4_mega_multirank.py -v \
    -m arch_hopper
}

# Distributed Rubin MoEEpLayer tests against the Torch oracle.
run_mega_sm107() {
  CUTE_DSL_ARCH=sm_107a "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_sm107_block_scaled_mega_multirank.py -v \
    tests/moe_ep/test_sm107_routing_graph_multirank.py \
    tests/moe_ep/test_sm107_shared_expert.py \
    --gpu-resources-mode multi -m "gpu_resources and arch_rubin"
}

# Blackwell sm103_mxfp8_mxfp4_bf16_nvlink_one_sided MoEEpLayer tests against the
# Torch oracle, once per EP size in NPROC_SM103_NVLINK_ONE_SIDED (each needs that many
# SM103 or SM100 GPUs of GPU 0's architecture). The default is "2 4", plus 8
# when eight such GPUs are visible: the Kimi-K3 cases, SiTU's included, run at EP8 only.
# CUTE_DSL_ARCH must name GPU 0's target (sm_103a on B300, sm_100a on B200)
# before cutlass is first imported, which already happens while pytest loads
# the conftests.
sm103_gpu_count() {
  "${PY}" -c '
import torch

first = torch.cuda.get_device_capability(0)
print(
    sum(torch.cuda.get_device_capability(d) == first for d in range(torch.cuda.device_count()))
    if first in ((10, 0), (10, 3))
    else 0
)
' 2>/dev/null || echo 0
}

sm103_nvlink_one_sided_cute_dsl_arch() {
  "${PY}" -c '
import torch

major, minor = torch.cuda.get_device_capability(0)
print(f"sm_{major}{minor}a")
' 2>/dev/null || echo sm_103a
}

run_mega_sm103_nvlink_one_sided() {
  local rc=0
  local nproc
  local available
  available="$(sm103_gpu_count)"
  local sizes="${NPROC_SM103_NVLINK_ONE_SIDED:-}"
  if [[ -z "${sizes}" ]]; then
    if (( available >= 8 )); then
      sizes="2 4 8"
    elif (( available >= 4 )); then
      sizes="2 4"
    elif (( available >= 2 )); then
      sizes="2"
    else
      echo "sm103 nvlink_one_sided mega: need at least 2 matching SM100/SM103 GPUs, found ${available}" >&2
      return 1
    fi
  else
    for nproc in ${sizes}; do
      if ! [[ "${nproc}" =~ ^[0-9]+$ ]] || (( nproc < 2 || nproc > available )); then
        echo "sm103 nvlink_one_sided mega: invalid EP size '${nproc}' for ${available} matching SM100/SM103 GPUs" >&2
        return 1
      fi
    done
  fi
  local arch
  arch="$(sm103_nvlink_one_sided_cute_dsl_arch)"
  echo "sm103 nvlink_one_sided mega: EP sizes ${sizes}, ${arch}"
  # The one-launch staging against the Torch staging, on one GPU.
  CUTE_DSL_ARCH="${arch}" "${PY}" -m pytest "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_nvlink_one_sided_megamoe_staging.py -v || rc=1
  for nproc in ${sizes}; do
    CUTE_DSL_ARCH="${arch}" "${TORCHRUN}" --standalone --nproc_per_node="${nproc}" -m pytest \
      "${MOE_EP_PYTEST_FLAGS[@]}" \
      tests/moe_ep/test_moe_ep_nvlink_one_sided_megamoe_multirank.py -v || rc=1
  done
  return "${rc}"
}

# 2-GPU Hopper push-style FP8 (sm90_fp8_fp8_bf16_push_cuda) kernel + backend.
# Own target rather than folded into `multirank` (upstream PR #4069 runs it
# there): on non-Hopper nodes the arch-marked files collect 0 tests and
# torchrun turns pytest exit 5 into a failure.
NPROC_SM90_PUSH="${NPROC_SM90_PUSH:-2}"
run_sm90_push() {
  "${TORCHRUN}" --nproc_per_node="${NPROC_SM90_PUSH}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm90_push_fp8_kernel.py \
    tests/moe_ep/test_sm90_push_fp8_backend.py -v
}

# 2-GPU Hopper native BF16 (sm90_bf16_bf16_bf16_push_cake) backend: bf16
# dispatch payload, generated WGMMA FC1 (fused SwiGLU) + FC2 with fp32
# accumulation, bf16 combine wire.  Single-GPU (EP1) cases run first under
# plain pytest, then the EP>=2 torchrun cases; the file compares every output
# elementwise against the bf16-contract torch reference at atol=rtol=1e-2.
NPROC_SM90_BF16_PUSH_CAKE="${NPROC_SM90_BF16_PUSH_CAKE:-2}"
run_sm90_bf16_push_cake() {
  local rc=0
  "${PY}" -m pytest "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm90_bf16_push_cake_frozen_sources.py -v || rc=1
  "${PY}" -m pytest "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm90_bf16_push_cake_backend.py -k ep1 -v || rc=1
  "${TORCHRUN}" --nproc_per_node="${NPROC_SM90_BF16_PUSH_CAKE}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm90_bf16_push_cake_backend.py -k "ep_" -v || rc=1
  return "${rc}"
}

# 4-GPU Blackwell-consumer sm120_mxfp8_mxfp8_bf16_cutedsl mega multirank.
# Run in its own torchrun pytest process with an independent NVSHMEM session.
run_mega_sm120() {
  "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
    "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_moe_ep_sm120_mxfp8_cutedsl_mega_multirank.py -v \
    --gpu-resources-mode multi -m "gpu_resources and arch_sm120"
}

# 4- or 8-GPU Blackwell-consumer sm120_mxfp4_mxfp8_bf16_cake persistent
# MegaMoE (hybrid LSA + GIN transport, requires NCCL 2.30.7 with the device
# API). Own torchrun pytest processes: each layer opens a transport session on
# the EP process group's communicator and must not share a process with the
# NVSHMEM-based sm120 CuTeDSL drop; the table-independence test creates and
# destroys one session per transport table, the EPLB test one per expert placement.
NPROC_CAKE_SM120="${NPROC_CAKE_SM120:-${NPROC_MULTIRANK}}"
run_mega_sm120_cake() {
  local rc=0
  "${PY}" -m pytest "${MOE_EP_PYTEST_FLAGS[@]}" \
    tests/moe_ep/test_sm120_w4a8_cake_host.py -v || rc=1
  local test_file
  for test_file in \
    tests/moe_ep/test_moe_ep_sm120_w4a8_cake_mega.py \
    tests/moe_ep/test_moe_ep_sm120_w4a8_cake_tables.py \
    tests/moe_ep/test_moe_ep_sm120_w4a8_cake_eplb.py; do
    "${TORCHRUN}" --nproc_per_node="${NPROC_CAKE_SM120}" -m pytest \
      "${MOE_EP_PYTEST_FLAGS[@]}" "${test_file}" -v \
      --gpu-resources-mode multi -m "gpu_resources and arch_sm120" || rc=1
  done
  return "${rc}"
}

# Fault tolerance. Split into a pytest half (a STALLED rank -- every process
# survives, so it runs under torchrun -m pytest) and a smoke half (a rank that
# really dies). The smoke half cannot be a pytest test: torchrun reports the
# victim's non-zero exit, which would fail the survivors' session even when
# they behaved correctly. Judge it by counting SMOKE_RESULT lines instead.
run_ft() {
  local rc=0
  local expected_ok=$(( NPROC_SMOKE - 1 ))

  for backend in nccl_ep nixl_ep; do
    if ! "${PY}" -c "from flashinfer.moe_ep import supports_fault_tolerance as s; raise SystemExit(0 if s('${backend}') else 1)"; then
      echo "${backend} cannot serve the FT API here; skipping its FT tests"
      continue
    fi

    "${TORCHRUN}" --nproc_per_node="${NPROC_MULTIRANK}" -m pytest \
      "${MOE_EP_PYTEST_FLAGS[@]}" \
      tests/moe_ep/test_moe_ep_fault_tolerance_multirank.py -v \
      --gpu-resources-mode multi -m "nvep and gpu_resources" --backend="${backend}" || rc=1

    local out
    out="$("${TORCHRUN}" --nproc_per_node="${NPROC_SMOKE}" --max-restarts=0 \
      tests/moe_ep/smoke_ft_ep.py --backend "${backend}" 2>&1)" || true
    echo "${out}"
    local ok
    # Count occurrences, not lines: the survivors' prints go through
    # torchrun's stdout multiplexing and can interleave onto a single line.
    ok="$(printf '%s' "${out}" | grep -o 'SMOKE_RESULT:' | wc -l)"
    if [ "${ok}" -ne "${expected_ok}" ]; then
      echo "FT smoke (${backend}): expected ${expected_ok} SMOKE_RESULT lines, got ${ok}" >&2
      rc=1
    fi
  done

  return "${rc}"
}

run_smoke() {
  require_nccl_ep || return 1

  local rc=0

  "${TORCHRUN}" --nproc_per_node="${NPROC_SMOKE}" tests/moe_ep/smoke_nccl_ep.py || rc=1

  if have_nixl_ep; then
    "${TORCHRUN}" --nproc_per_node="${NPROC_SMOKE}" tests/moe_ep/smoke_nixl_ep.py || rc=1
  else
    echo "nixl_ep not built; skipping smoke_nixl_ep.py"
  fi

  return "${rc}"
}

print_summary() {
  echo ""
  echo "################################################################"
  echo "### summary"
  echo "################################################################"
  local failed=0
  for i in "${!SECTION_NAMES[@]}"; do
    echo "  ${SECTION_STATUS[$i]}  ${SECTION_NAMES[$i]}"
    if [[ "${SECTION_STATUS[$i]}" != "PASS" ]]; then
      failed=$((failed + 1))
    fi
  done
  if (( failed > 0 )); then
    echo ""
    echo "${failed} section(s) failed."
    return 1
  fi
  echo ""
  echo "all sections passed."
  return 0
}

run_all() {
  run_section "unit + mock (no multirank)" run_unit
  run_section "torch-oracle correctness (1 GPU)" run_oracle
  run_section "split-path multirank (NCCL-EP)" run_multirank
  run_section "MoEEpCommunication multirank" run_comm
  run_section "split_path_correctness_bf16 (4 GPU)" run_split_path_correctness_bf16
  run_section "split_path_correctness_nvfp4 (4 GPU)" run_split_path_correctness_nvfp4
  run_section "split_path_correctness_ht (4 GPU)" run_split_path_correctness_ht
  run_section "mega multirank (Blackwell)" run_mega
  run_section "sm90 NVFP4 accuracy + graph replay (Hopper)" run_mega_sm90_nvfp4
  run_section "sm90 INT4 accuracy + graph replay (Hopper)" run_mega_sm90_int4
  run_section "smoke scripts" run_smoke
  print_summary
}

# Single-target runs must still propagate failure (print_summary returns
# non-zero if any section failed) so CI callers see a real exit code.
case "${1:-all}" in
  qualify_bi) "${PY}" tests/moe_ep/qualify_batch_invariant.py --suite all --world-size "${NPROC_MULTIRANK}" --output-dir "${BI_QUALIFICATION_OUTPUT:-${TMPDIR:-/tmp}/flashinfer-bi-$$}" ;;
  qualify_sm107) "${PY}" tests/moe_ep/qualify_sm107.py --suite all --world-size "${NPROC_MULTIRANK}" --output-dir "${SM107_RESULTS_DIR:-/tmp/flashinfer-sm107-qualification}" ;;
  unit) run_section "unit + mock (no multirank)" run_unit; print_summary ;;
  oracle) run_section "torch-oracle correctness (1 GPU)" run_oracle; print_summary ;;
  oracle_sm90) run_section "sm90 pull FP8 + BF16 torch-oracle correctness (1 Hopper GPU)" run_oracle_sm90; print_summary ;;
  oracle_sm90_mxfp4) run_section "sm90_fp8_mxfp4_bf16_pull_cutedsl torch-oracle correctness (1 Hopper GPU)" run_oracle_sm90_mxfp4; print_summary ;;
  oracle_sm90_int4) run_section "sm90_fp8_int4_bf16_pull_cutedsl conversion + torch-oracle correctness (1 Hopper GPU)" run_oracle_sm90_int4; print_summary ;;
  oracle_sm107) run_section "sm107 block-scaled torch-oracle correctness (1 Rubin GPU)" run_oracle_sm107; print_summary ;;
  multirank) run_section "split-path multirank (NCCL-EP)" run_multirank; print_summary ;;
  comm) run_section "MoEEpCommunication multirank" run_comm; print_summary ;;
  split_path_correctness_bf16) run_section "split_path_correctness_bf16 (4 GPU)" run_split_path_correctness_bf16; print_summary ;;
  split_path_correctness_nvfp4) run_section "split_path_correctness_nvfp4 (4 GPU)" run_split_path_correctness_nvfp4; print_summary ;;
  split_path_correctness_ht) run_section "split_path_correctness_ht (4 GPU)" run_split_path_correctness_ht; print_summary ;;
  mega) run_section "mega multirank (Blackwell)" run_mega; print_summary ;;
  bf16-rank-major) run_section "BF16 rank-major GPU regression (8 SM100/SM107 GPUs)" run_bf16_rank_major; print_summary ;;
  mega_sm120_cake) run_section "sm120_mxfp4_mxfp8_bf16_cake mega multirank (Blackwell-consumer, NCCL LSA + GIN)" run_mega_sm120_cake; print_summary ;;
  mega_sm90) run_section "sm90 pull FP8 + BF16 mega multirank (Hopper)" run_mega_sm90; print_summary ;;
  mega_sm90_nvfp4) run_section "sm90_fp8_nvfp4_bf16_pull_cutedsl mega multirank (Hopper)" run_mega_sm90_nvfp4; print_summary ;;
  mega_sm90_mxfp4) run_section "sm90_fp8_mxfp4_bf16_pull_cutedsl mega multirank (Hopper)" run_mega_sm90_mxfp4; print_summary ;;
  mega_sm90_int4) run_section "sm90_fp8_int4_bf16_pull_cutedsl mega multirank (Hopper)" run_mega_sm90_int4; print_summary ;;
  mega_sm120) run_section "sm120_mxfp8_mxfp8_bf16_cutedsl mega multirank (Blackwell-consumer)" run_mega_sm120; print_summary ;;
  mega_sm107) run_section "sm107 block-scaled mega multirank (Rubin)" run_mega_sm107; print_summary ;;
  mega_sm103_nvlink_one_sided) run_section "sm103_mxfp8_mxfp4_bf16_nvlink_one_sided mega multirank (Blackwell)" run_mega_sm103_nvlink_one_sided; print_summary ;;
  sm90_push) run_section "sm90_fp8_fp8_bf16_push_cuda kernel + backend (2 Hopper GPUs)" run_sm90_push; print_summary ;;
  sm90_bf16_push_cake) run_section "sm90_bf16_bf16_bf16_push_cake native BF16 backend (2 Hopper GPUs)" run_sm90_bf16_push_cake; print_summary ;;
  smoke) run_section "smoke scripts" run_smoke; print_summary ;;
  ft) run_section "fault tolerance (4 GPU)" run_ft; print_summary ;;
  all) run_all ;;
  *)
    echo "Usage: $0 [unit|oracle|oracle_sm90|oracle_sm90_mxfp4|oracle_sm90_int4|oracle_sm107|qualify_sm107|qualify_bi|multirank|comm|sm90_push|sm90_bf16_push_cake|split_path_correctness_bf16|split_path_correctness_nvfp4|split_path_correctness_ht|mega|bf16-rank-major|mega_sm90|mega_sm90_mxfp4|mega_sm90_nvfp4|mega_sm90_int4|mega_sm120|mega_sm120_cake|mega_sm107|mega_sm103_nvlink_one_sided|smoke|ft|all]" >&2
    exit 1
    ;;
esac
