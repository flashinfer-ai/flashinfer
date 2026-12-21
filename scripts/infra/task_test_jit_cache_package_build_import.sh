#!/bin/bash

set -eo pipefail
set -x

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# Source test environment setup (handles package overrides like TVM-FFI)
# shellcheck source=scripts/infra/setup_test_env.sh
source "${SCRIPT_DIR}/setup_test_env.sh"
# shellcheck source=scripts/infra/jit_cache_build_common.sh
source "${SCRIPT_DIR}/jit_cache_build_common.sh"

: "${AOT_MEMORY_MONITOR:=true}"
: "${AOT_MEMORY_MONITOR_INTERVAL:=2}"
: "${AOT_MEMORY_LOG_INTERVAL:=60}"
: "${AOT_MEMORY_REPORT_DIR:=aot-memory-reports}"

AOT_MEMORY_MONITOR_SCRIPT="${SCRIPT_DIR}/aot_memory_monitor.py"
python3 "${AOT_MEMORY_MONITOR_SCRIPT}" validate-config \
    --interval "${AOT_MEMORY_MONITOR_INTERVAL}" \
    --log-interval "${AOT_MEMORY_LOG_INTERVAL}"

AOT_MEMORY_REPORT_FILES=()
LAST_AOT_MEMORY_MONITOR_PID=""
LAST_AOT_MEMORY_REPORT=""

mkdir -p "${AOT_MEMORY_REPORT_DIR}"
AOT_MEMORY_REPORT_DIR=$(cd "${AOT_MEMORY_REPORT_DIR}" && pwd)

start_aot_memory_monitor() {
    local root_pid=$1
    local label=$2
    local safe_label
    safe_label=$(python3 "${AOT_MEMORY_MONITOR_SCRIPT}" safe-label "$label")
    local report_file="${AOT_MEMORY_REPORT_DIR}/${safe_label}.memory.csv"

    LAST_AOT_MEMORY_MONITOR_PID=""
    LAST_AOT_MEMORY_REPORT="$report_file"
    AOT_MEMORY_REPORT_FILES+=("$report_file")

    if [ "$AOT_MEMORY_MONITOR" != "true" ]; then
        return
    fi

    python3 "${AOT_MEMORY_MONITOR_SCRIPT}" monitor \
        --pid "$root_pid" \
        --label "$label" \
        --report "$report_file" \
        --interval "${AOT_MEMORY_MONITOR_INTERVAL}" \
        --log-interval "${AOT_MEMORY_LOG_INTERVAL}" &

    LAST_AOT_MEMORY_MONITOR_PID=$!
}

wait_for_aot_memory_monitor() {
    local monitor_pid=$1

    if [ -n "$monitor_pid" ]; then
        wait "$monitor_pid" 2>/dev/null || true
    fi
}

print_aot_memory_summary() {
    local label=$1
    local report_file=$2

    if [ "$AOT_MEMORY_MONITOR" != "true" ] || [ ! -f "$report_file" ]; then
        return
    fi

    python3 "${AOT_MEMORY_MONITOR_SCRIPT}" summary \
        --label "$label" \
        --report "$report_file" || true
}

run_with_aot_memory_monitor() {
    local label=$1
    shift

    echo ""
    echo "[MEMORY] Monitoring step: ${label}"
    echo "[MEMORY] Command: $*"

    local cmd_pid monitor_pid report_file cmd_ec=0
    "$@" &
    cmd_pid=$!
    start_aot_memory_monitor "$cmd_pid" "$label"
    monitor_pid=$LAST_AOT_MEMORY_MONITOR_PID
    report_file=$LAST_AOT_MEMORY_REPORT
    wait "$cmd_pid" || cmd_ec=$?
    wait_for_aot_memory_monitor "$monitor_pid"
    print_aot_memory_summary "$label" "$report_file"

    return "$cmd_ec"
}

print_aot_memory_report_index() {
    if [ "$AOT_MEMORY_MONITOR" != "true" ] || [ ${#AOT_MEMORY_REPORT_FILES[@]} -eq 0 ]; then
        return
    fi

    echo ""
    echo "AOT memory report files:"
    printf '  %s\n' "${AOT_MEMORY_REPORT_FILES[@]}"
}

print_aot_memory_diagnostics() {
    python3 "${AOT_MEMORY_MONITOR_SCRIPT}" diagnostics || true
}

finish_aot_memory_monitoring() {
    local exit_code=$?
    print_aot_memory_report_index
    if [ "$exit_code" -ne 0 ]; then
        print_aot_memory_diagnostics
    fi
    collect_sccache_stats || true
}

trap finish_aot_memory_monitoring EXIT

echo "========================================"
echo "Starting flashinfer-jit-cache test script"
echo "========================================"

: "${CUDA_VISIBLE_DEVICES:=}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# Clean Python bytecode cache to avoid stale imports (e.g., after module refactoring)
echo "Cleaning Python bytecode cache..."
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
find . -type f -name '*.pyc' -delete 2>/dev/null || true
echo "Cache cleaned."

echo ""
echo "Current PyTorch version:"
python -c "import torch; print(torch.__version__)"

# Detect CUDA version from the container
CUDA_VERSION=$(python3 -c 'import torch; print(torch.version.cuda)' | cut -d'.' -f1,2 | tr -d '.')
CUDA_LABEL="cu${CUDA_VERSION}"
CPU_ARCHITECTURE=$(uname -m)
if [ "${CPU_ARCHITECTURE}" = "arm64" ]; then
    CPU_ARCHITECTURE=aarch64
fi
PROVIDER_ARCHITECTURES=$(python3 - "${CUDA_LABEL}" "${CPU_ARCHITECTURE}" <<'PY'
import json
import sys
from pathlib import Path

cuda_label, cpu_architecture = sys.argv[1:]
config = json.loads(Path("ci/cuda-versions.json").read_text())
entry = next(item for item in config["jit_cache"] if item["label"] == cuda_label)
print(" ".join(entry[f"{cpu_architecture}_provider_architectures"]))
PY
)
read -ra PROVIDER_ARCHITECTURE_LIST <<< "${PROVIDER_ARCHITECTURES}"
echo "Detected CUDA version: ${CUDA_LABEL}"
echo "CPU architecture: ${CPU_ARCHITECTURE}"
echo "Provider architectures: ${PROVIDER_ARCHITECTURES}"

compute_jit_cache_parallelism

echo "System Information:"
echo "  - Available Memory: $(free -g | awk '/^Mem:/ {print $7}') GB"
echo "  - Number of Processors: $(nproc)"
echo "  - AOT MAX_JOBS Memory Budget: ${MEM_PER_JOB} GB/job"
if (( ${AOT_MAX_JOBS_CAP:-0} > 0 )); then
  echo "  - AOT MAX_JOBS Cap: ${AOT_MAX_JOBS_CAP}"
fi
echo "  - MAX_JOBS: ${MAX_JOBS}"
echo "  - NVCC_THREADS: ${FLASHINFER_NVCC_THREADS}"

echo ""
echo "========================================"
echo "Installing the provider runtime stack"
echo "========================================"
# Builds below use this environment as is (--no-isolation), so pin the stack the
# release provider build uses; provider validation rejects any other.
install_provider_runtime_stack || {
    echo "ERROR: Failed to install the provider runtime stack"
    exit 1
}

echo ""
echo "========================================"
echo "Installing flashinfer package"
echo "========================================"
FLASHINFER_EDITABLE_SPEC="."
if [[ "${CUDA_VERSION}" == 13* ]]; then
    FLASHINFER_EDITABLE_SPEC=".[cu13]"
fi
run_with_aot_memory_monitor "pip_install_flashinfer_editable" \
    env FLASHINFER_BUILD_NO_PIP=1 \
    pip install --no-build-isolation --no-deps -e "${FLASHINFER_EDITABLE_SPEC}" -v || {
    echo "ERROR: Failed to install flashinfer package"
    exit 1
}
echo "✓ Flashinfer package installed successfully"

# Fail fast on providers whose spec list names CUDA targets the provider cannot
# carry. The release validation rejects these after the whole build (see
# verify_jit_cache_provider_architectures.py below); this finds them from the
# generated specs alone, in minutes instead of after hours of compiling. One process
# per provider: the target list is fixed when flashinfer is first imported.
# The post-merge cache seed (aot-cache-seed.yml) sets AOT_SKIP_SPEC_LINT=1: its
# job is to fill the cache for code that already passed the lint on its PR, and a
# lint failure would leave the cache cold until the next merge.
if [ "${AOT_SKIP_SPEC_LINT:-0}" = "1" ]; then
    echo "Skipping the provider spec lint (AOT_SKIP_SPEC_LINT=1)"
    # Still run the lint's header prefetch: provider builds overlap and would
    # otherwise race on the same cold downloads, and a peer past the artifact
    # lock timeout fails its build (see run_provider_spec_lint).
    python3 "${SCRIPT_DIR}/prefetch_jit_spec_headers.py" || {
        echo "ERROR: Failed to prefetch provider spec headers"
        exit 1
    }
else
    echo ""
    echo "========================================"
    echo "Linting provider spec CUDA targets"
    echo "========================================"
    : "${AOT_SPEC_LINT_CONCURRENCY:=3}"
    run_provider_spec_lint "${AOT_SPEC_LINT_CONCURRENCY}" "${PROVIDER_ARCHITECTURE_LIST[@]}" || exit 1
fi

# Set up sccache for compiler caching with S3 backend.
# Uses read-write mode when AWS credentials are available (nightly/release builds),
# otherwise falls back to read-only anonymous access to the public cache bucket.
echo ""
echo "========================================"
echo "Setting up sccache"
echo "========================================"

export SCCACHE_BUCKET="${SCCACHE_BUCKET:-flashinfer-build-cache}"
# The PR AOT lane caches nvcc with the rapidsai/sccache fork (see setup_sccache);
# release/nightly builds and the GPU test lanes stay on upstream sccache.
export FLASHINFER_SCCACHE_NVCC_IMPL="${FLASHINFER_SCCACHE_NVCC_IMPL:-rapids}"
setup_sccache "cuda${CUDA_VERSION}-$(uname -m)" "$(pwd -P)"

echo ""
echo "========================================"
echo "Building flashinfer-jit-cache provider wheels"
echo "========================================"
# The image satisfies this package's build requires except wheel, until the
# images carrying it are rolled out.
python -c "import wheel" 2>/dev/null || pip install --no-deps wheel
# --no-isolation keeps build from re-downloading torch, but it then verifies the
# build requires transitively, and the image's torch declares an nvidia-cudnn
# wheel the image does not install. Testing what the image ships is the point.
WHEELHOUSE=$(pwd)/dist-jit-cache-provider-test
rm -rf "${WHEELHOUSE}"
mkdir -p "${WHEELHOUSE}"

# Providers build as a pool of AOT_PROVIDER_CONCURRENCY at a time (default 1:
# one after another). Each build is CPU-bound on cache hits, so overlapping them
# adds no cores; it fills the gaps one build leaves: the 60-75 s of spec
# generation before ninja starts, and the tail where fewer TUs than MAX_JOBS
# remain. The total ninja parallelism stays MAX_JOBS, split between the builds.
: "${AOT_PROVIDER_CONCURRENCY:=1}"
if ! [[ "${AOT_PROVIDER_CONCURRENCY}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: AOT_PROVIDER_CONCURRENCY must be a positive integer, got '${AOT_PROVIDER_CONCURRENCY}'"
    exit 1
fi
# No more builds than providers, and no more than MAX_JOBS: every build needs at
# least one ninja job, so more would exceed the total parallelism.
if (( AOT_PROVIDER_CONCURRENCY > ${#PROVIDER_ARCHITECTURE_LIST[@]} )); then
    AOT_PROVIDER_CONCURRENCY=${#PROVIDER_ARCHITECTURE_LIST[@]}
fi
if (( AOT_PROVIDER_CONCURRENCY > MAX_JOBS )); then
    AOT_PROVIDER_CONCURRENCY=${MAX_JOBS}
fi
TOTAL_MAX_JOBS=${MAX_JOBS}
PER_PROVIDER_MAX_JOBS=$(( TOTAL_MAX_JOBS / AOT_PROVIDER_CONCURRENCY ))
if (( PER_PROVIDER_MAX_JOBS < 1 )); then PER_PROVIDER_MAX_JOBS=1; fi
echo "Provider concurrency: ${AOT_PROVIDER_CONCURRENCY}, MAX_JOBS per provider: ${PER_PROVIDER_MAX_JOBS}"

# Builds in a private copy of the provider package: `python -m build` writes
# dist/, build/, the egg-info, the generated manifest and the packaged modules
# into the package directory, which concurrent builds must not share. The copy
# sits beside the original so the package config still finds the repository root.
# The AOT build and generated-source directories are already per provider.
build_provider_wheel() {
    local provider_architecture=$1
    local provider_dir="flashinfer-jit-cache-provider-build-${provider_architecture//./}"
    # Explicit returns: errexit is off inside a function the caller guards with ||.
    rm -rf "${provider_dir}" || return 1
    cp -a flashinfer-jit-cache-provider "${provider_dir}" || return 1
    rm -rf "${provider_dir}/dist" "${provider_dir}/build" \
        "${provider_dir}"/*.egg-info \
        "${provider_dir}/flashinfer_jit_cache_provider/jit_cache" || return 1
    rm -f "${provider_dir}/flashinfer_jit_cache_provider/manifest.json" \
        "${provider_dir}/flashinfer_jit_cache_provider/_build_meta.py" || return 1
    # Prefix each line so interleaved output stays attributable. pipefail (set
    # above) keeps the build's exit status.
    {
        run_with_aot_memory_monitor "build_jit_cache_provider_${provider_architecture}" \
            env FLASHINFER_JIT_CACHE_PROVIDER_ARCH="${provider_architecture}" \
            FLASHINFER_LOCAL_VERSION="${CUDA_LABEL}" \
            MAX_JOBS="${PER_PROVIDER_MAX_JOBS}" \
            python -m build --wheel --no-isolation --skip-dependency-check \
            "${provider_dir}"
    } 2>&1 | sed -u "s/^/[${provider_architecture}] /" || return 1
    cp "${provider_dir}"/dist/*.whl "${WHEELHOUSE}/" || return 1
    rm -rf "${provider_dir}" || return 1
}

# The pool runs each build in a subshell, whose additions to the report list would
# be lost, so the expected report paths are registered here.
for provider_architecture in "${PROVIDER_ARCHITECTURE_LIST[@]}"; do
    report_label=$(python3 "${AOT_MEMORY_MONITOR_SCRIPT}" safe-label \
        "build_jit_cache_provider_${provider_architecture}")
    AOT_MEMORY_REPORT_FILES+=("${AOT_MEMORY_REPORT_DIR}/${report_label}.memory.csv")
done

PROVIDER_BUILD_STARTED_AT=${SECONDS}
run_bounded_parallel "${AOT_PROVIDER_CONCURRENCY}" build_provider_wheel \
    "${PROVIDER_ARCHITECTURE_LIST[@]}" || {
    echo "ERROR: A provider wheel build failed"
    exit 1
}
echo "Provider wheels built in $(( SECONDS - PROVIDER_BUILD_STARTED_AT )) s"

# The same inspection the release and nightly builds apply to every provider
# wheel: cuobjdump must find no SASS for another architecture and no PTX.
CUOBJDUMP=$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump)
run_with_aot_memory_monitor "verify_provider_wheel_architectures" \
    python3 "${SCRIPT_DIR}/verify_jit_cache_provider_architectures.py" \
    --wheelhouse "${WHEELHOUSE}" \
    --version "$(tr -d '[:space:]' < version.txt)+${CUDA_LABEL}" \
    --cuobjdump "${CUOBJDUMP}" || {
    echo "ERROR: A provider wheel contains CUDA targets or PTX it must not"
    exit 1
}

rm -rf flashinfer-jit-cache/dist flashinfer-jit-cache/build \
    flashinfer-jit-cache/*.egg-info
rm -f flashinfer-jit-cache/flashinfer_jit_cache/_build_meta.py \
    flashinfer-jit-cache/flashinfer_jit_cache/_provider_requirements.txt
run_with_aot_memory_monitor "build_flashinfer_jit_cache_shim" \
    env FLASHINFER_JIT_CACHE_PROVIDER_ARCHS="${PROVIDER_ARCHITECTURES}" \
    FLASHINFER_LOCAL_VERSION="${CUDA_LABEL}" \
    python -m build --wheel --no-isolation --skip-dependency-check \
    flashinfer-jit-cache
cp flashinfer-jit-cache/dist/*.whl "${WHEELHOUSE}/"

echo "Built provider wheelhouse:"
ls -lh "${WHEELHOUSE}"

echo ""
echo "========================================"
echo "Installing flashinfer-jit-cache wheel"
echo "========================================"
PACKAGE_VERSION=$(tr -d '[:space:]' < version.txt)+${CUDA_LABEL}
run_with_aot_memory_monitor "pip_install_flashinfer_jit_cache_wheel" \
    pip install --no-index --find-links "${WHEELHOUSE}" \
    "flashinfer-jit-cache==${PACKAGE_VERSION}" || {
    echo "ERROR: Failed to install flashinfer-jit-cache wheel"
    exit 1
}
echo "✓ Flashinfer-jit-cache wheel installed successfully"

# Verify installation
echo ""
echo "========================================"
echo "Running verification tests"
echo "========================================"

# Test with show-config. Offline: no cubin wheel is installed here, and step 2
# checks every provider's modules, so listing the cubin repository adds nothing
# but its timeouts.
echo "[STEP 1/2] Running 'python -m flashinfer show-config --offline'..."
run_with_aot_memory_monitor "flashinfer_show_config" python -m flashinfer show-config --offline || {
    echo "ERROR: Failed to run 'python -m flashinfer show-config --offline'"
    exit 1
}
echo "✓ show-config completed successfully"

# Verify each provider's module inventory
echo ""
echo "[STEP 2/2] Verifying each provider module inventory..."
for provider_architecture in "${PROVIDER_ARCHITECTURE_LIST[@]}"; do
    run_with_aot_memory_monitor "verify_provider_${provider_architecture}" \
        env FLASHINFER_CUDA_ARCH_LIST="${provider_architecture}" \
        python scripts/infra/verify_all_modules_compiled.py || {
        echo "ERROR: Provider ${provider_architecture} is missing compiled modules!"
        exit 1
    }
done
echo "✓ All provider modules verified successfully"

echo ""
echo "========================================"
echo "✓✓✓ ALL TESTS PASSED! ✓✓✓"
echo "========================================"
