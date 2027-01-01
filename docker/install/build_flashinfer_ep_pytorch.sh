#!/usr/bin/env bash
# Build the FlashInfer NCCL-EP environment INSIDE the NVIDIA PyTorch base image
# (nvcr.io/nvidia/pytorch:26.05-py3), mirroring docker/Dockerfile.flashinfer-ep-pytorch
# but as a script so it can run under `srun --container-save=<out>.sqsh` on
# SLURM/pyxis (the same pattern as ep_bench/scripts/setup_container.sh).
#
# Uses the base image's own python + torch (no venv) so the whole CUDA / NCCL /
# torch / IB-GDAKI stack stays self-consistent — this is what makes cross-node
# NCCL-EP HIGH_THROUGHPUT work (vs the CUDA-13.0 devel image, which 2884s).
#
# Env:
#   FI_SRC        FlashInfer checkout (default /host/flashinfer)
#   CUDA_MAJOR    CUDA major for the cuXX wheel suffix (default: auto from torch.version.cuda)
#   FI_NCCL_VERSION  nvidia-nccl-<cuXX> pin (default: installed wheel, at least
#                 2.30.7). FI_-prefixed because NVIDIA base images export NCCL_VERSION as the Debian
#                 package version (e.g. 2.28.3-1), which is not a valid pip pin.
#   NCCL_EXT_SPEC nccl-extensions pin (default nccl-extensions[<cuXX>]==0.2.0,
#                 containing NCCL EP 0.3).
#                 nccl.ep lives here since it moved out of nccl4py (0.4.1).
#   NCCL4PY_SPEC  nccl4py pin (default nccl4py[<cuXX>]==0.6.0); supplies
#                 nccl.core.Communicator in the same `nccl` namespace.
#   FI_EP_PREWARM 1 runs the ~25-min trtllm fused-MoE JIT prewarm (default 0).
#                 Set to 1 when baking container-save images for torchrun jobs
#                 (lazy JIT under torchrun outlives the NCCL watchdog); PR CI
#                 doesn't exercise the prewarmed modules.
#
# Without root, callers must also prepend the NCCL wheel's lib directory to
# LD_LIBRARY_PATH in the process that launches their tests or application.
set -euo pipefail

# Derive the CUDA major (cu12 / cu13 / ...) from the base image's torch so the
# wheel suffixes below track the base image instead of being hardcoded. Override
# with CUDA_MAJOR=<n> if torch can't be imported for some reason.
CUDA_MAJOR="${CUDA_MAJOR:-$(python -c 'import torch; v = torch.version.cuda or ""; print(v.split(".")[0])' 2>/dev/null || true)}"
: "${CUDA_MAJOR:?could not detect CUDA major from torch.version.cuda; set CUDA_MAJOR explicitly}"
CU="cu${CUDA_MAJOR}"
CUTLASS_DSL_SPEC="nvidia-cutlass-dsl>=4.8.0"
NVSHMEM4PY_SPEC="nvshmem4py-${CU}"
if [[ "${CUDA_MAJOR}" == "13" ]]; then
    CUTLASS_DSL_SPEC="nvidia-cutlass-dsl[cu13]>=4.8.0"
    NVSHMEM4PY_SPEC="nvshmem4py-cu13>=0.3.1"
fi

FI_SRC="${FI_SRC:-/host/flashinfer}"
# Preserve newer NCCL wheels required by torch while enforcing the EP floor.
NCCL_VERSION="${FI_NCCL_VERSION:-$(python -c "
from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version
try:
    installed = version('nvidia-nccl-${CU}')
except PackageNotFoundError:
    installed = '2.30.7'
print(max(Version(installed), Version('2.30.7')))
")}"
NCCL_EXT_SPEC="${NCCL_EXT_SPEC:-nccl-extensions[${CU}]==0.2.0}"
NCCL4PY_SPEC="${NCCL4PY_SPEC:-nccl4py[${CU}]==0.6.0}"
CUDA_CORE_VERSION="${CUDA_CORE_VERSION:-1.0.1}"
CUDA_BINDINGS_VERSION="${CUDA_BINDINGS_VERSION:-13.2.0}"
DEEPGEMM_SRC="${DEEPGEMM_SRC:-/tmp/DeepGEMM}"
DEEPGEMM_COMMIT="${DEEPGEMM_COMMIT:-891d57b4db1071624b5c8fa0d1e51cb317fa709f}"

echo "== base python / torch / cuda =="
python --version
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
nvcc --version | grep release || true

echo "== pin NCCL EP 0.3 runtime wheels =="
# PIP_CONSTRAINT= overrides the base image's older NCCL pin when EP needs a
# newer runtime. --no-deps on the NCCL wheels keeps the base torch intact;
# nccl.ep additionally imports cuda.core / cuda.bindings, installed explicitly at
# ep_bench's exact versions (cuda-core 1.0.1, cuda-bindings 13.2.0).
PIP_CONSTRAINT="" pip install --no-cache-dir --no-deps \
    "nvidia-nccl-${CU}==${NCCL_VERSION}" \
    "${NCCL4PY_SPEC}" \
    "${NCCL_EXT_SPEC}"
PIP_CONSTRAINT="" pip install --no-cache-dir \
    "cuda-core==${CUDA_CORE_VERSION}" \
    "cuda-bindings==${CUDA_BINDINGS_VERSION}"

# Put the wheel's libnccl AHEAD of any system copy. Installing the 2.30.7 wheel
# is not enough: NGC images ship /usr/lib/<triple>/libnccl.so.2.30.4, the linker
# finds it first, and torch loads it before flashinfer is imported. Since
# nccl-extensions 0.1.0, libnccl_ep is built against 2.30.7 and hard-refuses an
# older runtime ("NCCL library is too old" -> ncclInvalidUsage, process abort),
# so the older system copy silently breaks every NCCL-EP collective. nccl-ep
# 0.1.0 tolerated 2.30.4, which is why this only began to matter with the move
# off nccl4py. Persist it too, so later `srun`/exec shells in a saved container
# inherit it.
NCCL_WHEEL_LIB="$(python -c "import nvidia.nccl, os; print(os.path.join(list(nvidia.nccl.__path__)[0], 'lib'))")"
export LD_LIBRARY_PATH="${NCCL_WHEEL_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# Image builds persist the library selection. An unprivileged test job must
# pass LD_LIBRARY_PATH to its test process instead.
if [ "${EUID}" -eq 0 ]; then
    echo "${NCCL_WHEEL_LIB}" > /etc/ld.so.conf.d/000-flashinfer-nccl.conf
    ldconfig
    cat > /etc/profile.d/flashinfer-nccl.sh <<EOF
export LD_LIBRARY_PATH="${NCCL_WHEEL_LIB}\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
EOF
    chmod +x /etc/profile.d/flashinfer-nccl.sh
    ldconfig -p | grep -E "libnccl\.so\.2" || true
else
    echo "== non-root setup: pass ${NCCL_WHEEL_LIB} in LD_LIBRARY_PATH to subsequent processes =="
fi
echo "== using libnccl from ${NCCL_WHEEL_LIB} =="

python -c "import nccl.ep; from nccl.core import Communicator; print('nccl.ep (nccl-extensions) + nccl.core (nccl4py) import OK')"

# Assert the libnccl that actually LOADS meets libnccl_ep's build-time floor.
# Cheap here, and far clearer than a mid-collective abort on a compute node.
python - <<'PYEOF'
import ctypes
lib = ctypes.CDLL("libnccl.so.2")
out = ctypes.c_int()
assert lib.ncclGetVersion(ctypes.byref(out)) == 0, "ncclGetVersion failed"
code = out.value
got = (code // 10000, (code // 100) % 100, code % 100)
print("loaded libnccl version:", ".".join(map(str, got)))
assert got >= (2, 30, 7), (
    f"loaded libnccl {got} < 2.30.7 required by nccl-extensions' libnccl_ep; "
    "a system libnccl is shadowing the wheel (check ldconfig -p / LD_LIBRARY_PATH)"
)
PYEOF

# Same check with LD_LIBRARY_PATH cleared: proves the ldconfig pin holds for
# processes that do not inherit the image-build script's environment.
if [ "${EUID}" -eq 0 ]; then
env -u LD_LIBRARY_PATH python - <<'PYEOF'
import ctypes
lib = ctypes.CDLL("libnccl.so.2")
out = ctypes.c_int()
assert lib.ncclGetVersion(ctypes.byref(out)) == 0, "ncclGetVersion failed"
code = out.value
got = (code // 10000, (code // 100) % 100, code % 100)
print("loaded libnccl version (clean env):", ".".join(map(str, got)))
assert got >= (2, 30, 7), (
    f"loaded libnccl {got} < 2.30.7 with LD_LIBRARY_PATH unset — the ldconfig "
    "pin in /etc/ld.so.conf.d/000-flashinfer-nccl.conf did not take effect"
)
PYEOF
fi

echo "== install DeepGEMM + NVSHMEM / CUTLASS DSL deps =="
PIP_CONSTRAINT="" python -m pip install --no-cache-dir \
    "${NVSHMEM4PY_SPEC}" \
    pytest \
    "nvidia-nvshmem-${CU}" \
    filelock \
    "${CUTLASS_DSL_SPEC}"
(
    if [ ! -d "${DEEPGEMM_SRC}/.git" ]; then
        git clone --recursive https://github.com/deepseek-ai/DeepGEMM.git "${DEEPGEMM_SRC}"
    fi
    cd "${DEEPGEMM_SRC}"
    git checkout "${DEEPGEMM_COMMIT}"
    git submodule update --init --recursive
    # DeepGEMM's install.sh runs `python setup.py bdist_wheel` in its own checkout.
    # DeepGEMM's pinned setup.py uses setuptools'
    # build_ext and an explicit C++17 flag, which overrides environment flags.
    # Patching setup.py to use torch's BuildExtension without that flag lets the
    # installed torch select its standard. Preserve other commands and skip Ninja.
    sed -i \
        -e 's/^from torch\.utils\.cpp_extension import CUDAExtension, CUDA_HOME$/from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME/' \
        -e "s/'-std=c++17', //g" \
        -e "/cmdclass={/{
            N
            s/'build_py':/'build_ext': BuildExtension.with_options(use_ninja=False),\n            'build_py':/
        }" \
        setup.py
    ./install.sh
)

echo "== build & install FlashInfer (NCCL-EP + Mega path) =="
# The EP backends are ON by default now: NCCL-EP needs no build step
# (nccl-extensions is a base dependency of flashinfer-python), so only NIXL-EP
# is opted out.
# PIP_CONSTRAINT= so the build hook's --no-deps NCCL floor upgrade
# (_ensure_nccl_floor, nvidia-nccl-cu13>=2.30.7) isn't blocked by the base
# image's constraint file — a no-op here since the selected NCCL is installed above.
cd "${FI_SRC}"
# --no-build-isolation makes pyproject's [build-system] requires OUR job:
# setuptools>=77 (PEP 639 SPDX `license = "Apache-2.0"`), packaging>=24, and
# apache-tvm-ffi. The flashinfer-ci Conda environment ships an older
# setuptools that fails metadata generation on the SPDX license string
# without this upgrade.
PIP_CONSTRAINT="" pip install --no-cache-dir -U \
    "setuptools>=77" "packaging>=24" \
    "apache-tvm-ffi>=0.1.11,<0.2"
PIP_CONSTRAINT="" BUILD_NIXL_EP=0 \
    pip install --no-cache-dir --no-build-isolation -e .

# The full-dep editable install above lets pip's resolver downgrade
# nvidia-nccl-<cuXX> to torch's exact pin (2.28.9 on the 26.05 image), undoing
# the selected pin from the top of this script — and _ensure_nccl_floor runs at
# build time, before that final resolution. Re-assert the pin last.
PIP_CONSTRAINT="" pip install --no-cache-dir --no-deps \
    "nvidia-nccl-${CU}==${NCCL_VERSION}"

if [ "${FI_EP_PREWARM:-0}" = "1" ]; then
echo "== pre-warm FlashInfer JIT cache (trtllm fused-MoE reference kernels) =="
# First-use JIT of fused_moe_trtllm_sm100 costs ~25 min of nvcc. Compiled
# lazily under torchrun, that outlives torch's 10-min NCCL watchdog and
# SIGABRTs the job (rank 0 compiles while the others wait in a collective).
# Bake the compiled modules into the image instead: they land in
# ~/.cache/flashinfer, which --container-save captures.
FLASHINFER_CUDA_ARCH_LIST="${FLASHINFER_CUDA_ARCH_LIST:-10.0a}" python - <<'PYEOF'
from flashinfer.jit.fp4_quantization import gen_fp4_quantization_sm100_module
from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

for gen in (gen_trtllm_gen_fused_moe_sm100_module, gen_fp4_quantization_sm100_module):
    spec = gen()
    print(f"[prewarm] building {spec.name} ...", flush=True)
    spec.build_and_load()
    print(f"[prewarm] {spec.name} OK", flush=True)
PYEOF
else
    echo "== FI_EP_PREWARM=0: skipping JIT prewarm =="
fi

echo "== smoke probe =="
python -c "\
from flashinfer.moe_ep import available_backends; \
b = available_backends(); print('moe_ep backends:', b); \
assert 'nccl_ep' in b, 'nccl_ep backend missing'; \
from importlib.metadata import version; \
nccl = version('nvidia-nccl-${CU}'); print('nvidia-nccl-${CU}:', nccl); \
assert nccl == '${NCCL_VERSION}', f'NCCL pin lost: {nccl} != ${NCCL_VERSION}'"
echo "BUILD OK"
