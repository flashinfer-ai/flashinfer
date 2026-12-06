"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import base64
import csv
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

from setuptools import build_meta as orig
from build_utils import (
    apply_cutlass_patches,
    get_cuda_tile_compile_dependency_requirements,
    get_git_version,
)

_root = Path(__file__).parent.resolve()
_data_dir = _root / "flashinfer" / "data"


def _load_spdlog_patch():
    # The JIT and the wheel build share one definition of the spdlog rewrite; the
    # package itself is not importable at build time, so load the module by path.
    import importlib.util

    path = _root / "flashinfer" / "jit" / "spdlog_patch.py"
    spec = importlib.util.spec_from_file_location("flashinfer_spdlog_patch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# moe_ep build infra. Both EP backends are ON BY DEFAULT since the moe_ep
# runtime deps moved into the base dependencies (`pip install .` is enough):
#   NCCL-EP  — provided by the `nccl-extensions>=0.2.0` wheel (a base dep
#              now); NO in-tree build. (nccl.ep used to ship in nccl4py;
#              nccl4py 0.4.1 dropped it — see requirements.txt.)
#   NIXL-EP  — built in-tree from 3rdparty/nixl (meson). Missing build deps
#              (meson/ninja/nvcc/UCX/...) skip the backend with a warning
#              instead of failing the install (best-effort).
#
# Env switches (tri-state; unset means "default on, best-effort"):
#   BUILD_NIXL_EP=0   → skip the NIXL-EP submodule build
#   BUILD_NIXL_EP=1   → strict: a missing build dep FAILS the install
#   BUILD_NCCL_EP=0/1 → same idea for NCCL-EP (no build step; only affects
#                       the informational logging)
#   BUILD_NVEP=0      → legacy alias: turns BOTH off
#   BUILD_NVEP=1      → legacy alias: both on, best-effort (back-compat)
def _flag(name: str) -> bool:
    v = os.environ.get(name, "")
    return v == "1" or v.lower() in ("true", "yes", "on")


def _tri_flag(name: str) -> bool | None:
    """Tri-state env flag: True / False when set, None when unset/empty."""
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return None
    return v == "1" or v.lower() in ("true", "yes", "on")


@contextmanager
def _time_phase(label: str):
    """Emit a wall-clock duration line for a build phase.

    Docker buffers the entire `RUN` layer's output, so without these markers
    you can't tell from a finished build log how long each backend took. The
    lines are flushed explicitly so they survive a SIGKILL on the parent.
    """
    print(f"[BUILD_NVEP] {label}: start", flush=True)
    t0 = time.monotonic()
    try:
        yield
    finally:
        dt = time.monotonic() - t0
        print(f"[BUILD_NVEP] {label}: done in {dt:.1f}s", flush=True)


# Resolution order per backend: explicit BUILD_{NIXL,NCCL}_EP, then the
# legacy BUILD_NVEP alias, then the default (ON).
_BUILD_NVEP = _tri_flag("BUILD_NVEP")


def _backend_enabled(name: str) -> bool:
    explicit = _tri_flag(name)
    if explicit is not None:
        return explicit
    if _BUILD_NVEP is not None:
        return _BUILD_NVEP
    return True


_BUILD_NCCL_EP = _backend_enabled("BUILD_NCCL_EP")
_BUILD_NIXL_EP = _backend_enabled("BUILD_NIXL_EP")

# Missing build-time deps skip the backend with a warning instead of aborting
# the install — EXCEPT when the user explicitly asked for the NIXL-EP build
# with BUILD_NIXL_EP=1; then a missing dep is a hard error. Only NIXL-EP goes
# through _gate_backend (NCCL-EP has no build step), so strictness is keyed
# solely off the NIXL-EP flag — an explicit BUILD_NCCL_EP=1 must not force
# NIXL-EP into strict mode. The default-on install and the legacy
# BUILD_NVEP=1 alias are both best-effort.
_BUILD_NVEP_BEST_EFFORT = _tri_flag("BUILD_NIXL_EP") is not True

_nvep_build_root = _root / "build_nvep"
_moe_ep_pkg = _root / "flashinfer" / "moe_ep"


def _in_isolated_build_env() -> bool:
    """Heuristic: are we running inside a PEP 517 isolated build env?

    pip's isolated build envs live in a ``pip-build-env-*`` temp dir injected
    on sys.path; uv's ephemeral build envs live under a ``builds-v0`` cache
    dir. In such an env, wheels installed by this hook (nixl-cu13) vanish
    when the build finishes and never reach the user's target environment —
    and the env usually has no ``pip`` module at all, so the installs fail
    outright. The moe_ep build path therefore needs --no-build-isolation.
    """
    markers = ("pip-build-env-", f"{os.sep}builds-v0{os.sep}")
    paths = [sys.prefix, *sys.path]
    return any(m in p for m in markers for p in paths)


def _no_pip_installs() -> bool:
    """True when the environment is preprovisioned and the hooks must not install.

    Set by the CI scripts: they build with --no-build-isolation, which would
    otherwise turn hook installs that isolation always swallowed into downloads.
    """
    return os.environ.get("FLASHINFER_BUILD_NO_PIP") == "1"


def _detect_cuda_release() -> tuple[int, int] | None:
    """Best-effort detection of the CUDA major/minor release on the host."""
    try:
        out = subprocess.check_output(["nvcc", "--version"]).decode()
        for line in out.splitlines():
            if "release" in line:
                # e.g. "Cuda compilation tools, release 13.0, V13.0.48"
                token = line.split("release", 1)[1].split(",", 1)[0].strip()
                major, minor = token.split(".", 1)
                return int(major), int(minor)
    except Exception:
        pass
    return None


def _detect_cuda_major() -> int:
    """Best-effort detection of the CUDA major version on the host."""
    release = _detect_cuda_release()
    if release is not None:
        return release[0]
    return 13  # default — pyproject's nvep extras pin cu13 packages


def _apply_patches(submodule_dir: Path, patches_dir: Path) -> None:
    """Apply every *.patch in patches_dir to the submodule working tree.

    No-ops if patches_dir doesn't exist. Idempotent: skips patches that are
    already applied by checking `git apply --reverse --check` first.
    """
    if not patches_dir.is_dir():
        return
    for patch in sorted(patches_dir.glob("*.patch")):
        # Already applied?
        already = subprocess.run(
            ["git", "apply", "--reverse", "--check", str(patch)],
            cwd=submodule_dir,
            capture_output=True,
        )
        if already.returncode == 0:
            print(f"[BUILD_NVEP] patch already applied, skipping: {patch.name}")
            continue
        # Check we *can* apply, then apply.
        subprocess.run(
            ["git", "apply", "--check", str(patch)],
            cwd=submodule_dir,
            check=True,
        )
        subprocess.run(
            ["git", "apply", str(patch)],
            cwd=submodule_dir,
            check=True,
        )
        print(f"[BUILD_NVEP] applied patch: {patch.name}")


# NIXL wheel version for the non-hermetic EP build. Pin EXACTLY to the
# 3rdparty/nixl submodule tag: nixl_ep_cpp.so is compiled from the submodule's
# device kernels but loads the wheel's libnixl.so at runtime, and a version
# skew (e.g. a 1.4.x wheel against the v1.3.1 kernels) fails at runtime with
# device asserts (nixlPut != NIXL_IN_PROG -> illegal memory access). Bump this
# and the submodule gitlink together.
_NIXL_WHEEL_VERSION = "1.3.1"


def _find_nixl_wheel_lib_dir() -> Path | None:
    """Locate the nixl-cu* pip wheel's libnixl.so directory.

    Layout of the current nixl-cu13 wheel (meson-python packaging):
        <site-packages>/nixl_cu13/                  — importable python module
        <site-packages>/.nixl_cu13.mesonpy.libs/    — libnixl.so + sibling libs
        <site-packages>/nixl_cu13.libs/             — auditwheel deps + plugins

    We probe by importing `nixl_cu13` / `nixl_cu12` / `nixl` (legacy), then
    look for `.{name}.mesonpy.libs/libnixl.so` next to it.

    `<machine>-linux-gnu` follows the Debian multiarch convention used by
    auditwheel-tagged wheels — `x86_64-linux-gnu` on x86_64, and
    `aarch64-linux-gnu` on ARM64 (e.g. NVIDIA Grace / AWS Graviton hosts).
    """
    import platform

    multiarch = f"{platform.machine()}-linux-gnu"
    for pkg_name in ("nixl_cu13", "nixl_cu12", "nixl"):
        try:
            mod = __import__(pkg_name)
        except ImportError:
            continue
        try:
            pkg_root = Path(mod.__path__[0])
        except Exception:
            continue
        site_packages = pkg_root.parent
        # Prefer the meson-python sibling layout.
        for candidate in (
            site_packages / f".{pkg_name}.mesonpy.libs",
            pkg_root / "lib" / multiarch,
            pkg_root / "lib",
            pkg_root,
        ):
            if (candidate / "libnixl.so").exists():
                return candidate
    # Last resort: a glob-walk of site-packages for any .nixl_*.mesonpy.libs/.
    try:
        sp = Path(__import__("site").getsitepackages()[0])  # type: ignore[no-untyped-call]
    except Exception:
        return None
    for candidate in sp.glob(".nixl*.mesonpy.libs"):
        if (candidate / "libnixl.so").exists():
            return candidate
    return None


def _build_nixl_ep() -> None:
    src = _root / "3rdparty" / "nixl"
    build = _nvep_build_root / "nixl"
    prefix = _nvep_build_root / "nixl_install"
    _apply_patches(src, _root / "3rdparty_patches" / "nixl")

    # Default path: skip the parent libnixl build and link the EP example
    # against the libnixl.so shipped by the nixl-cu13 pip wheel — mirrors the
    # contrib/nccl_ep wheel-driven path (Section 9 of the integration plan).
    # The hermetic env var falls back to the full parent build for hosts
    # without the wheel pre-installed.
    hermetic = _flag("BUILD_NIXL_EP_HERMETIC")
    setup_args = [
        "meson",
        "setup",
        str(build),
        str(src),
        "-Dbuild_nixl_ep=true",
        # SM90, SM100 and SM103 native SASS; upstream also emits PTX for the
        # highest listed arch (compute_103) for forward-compat. Option exists
        # since NIXL v1.2.0 (ai-dynamo/nixl#1639) — replaces the former
        # 0001-meson-add-blackwell-arches.patch overlay.
        "-Dnixl_cuda_arch_list=90,100,103",
        f"-Dprefix={prefix}",
        "--buildtype=release",
    ]
    if hermetic:
        print("[BUILD_NVEP] BUILD_NIXL_EP_HERMETIC=1 — building full NIXL tree")
        setup_args.append("-Dbuild_examples=true")
    else:
        wheel_lib_dir = _find_nixl_wheel_lib_dir()
        if wheel_lib_dir is None:
            raise RuntimeError(
                "The NIXL-EP build requires the nixl-cu13 wheel (the build "
                "hook normally pre-installs it; see _ensure_nixl_wheel).\n"
                "Run: uv pip install --no-deps 'nixl-cu13==1.3.1'\n"
                "Or set BUILD_NIXL_EP_HERMETIC=1 to build the full NIXL tree."
            )
        setup_args += [
            "-Dbuild_examples=false",
            "-Dnixl_ep_only=true",
            f"-Dnixl_wheel_lib_dir={wheel_lib_dir}",
        ]
        print(
            f"[BUILD_NVEP] nixl_ep_only=true; linking against wheel libnixl.so "
            f"at {wheel_lib_dir}. Set BUILD_NIXL_EP_HERMETIC=1 to opt out."
        )

    # Re-run meson setup with --reconfigure when the build dir already
    # exists, so patch / option changes (e.g. a different wheel path,
    # flipping HERMETIC mode) take effect on subsequent installs without
    # requiring the user to `rm -rf build_nvep/nixl` manually.
    if build.exists():
        setup_args.append("--reconfigure")
    subprocess.run(setup_args, check=True)

    # `install` only makes sense in hermetic mode (it populates `prefix/` with
    # libnixl + headers + plugins). In ep_only mode there's nothing to install
    # — we just compile and pluck nixl_ep_cpp.so out of the build tree.
    ninja_cmd = ["ninja", "-C", str(build)]
    if hermetic:
        ninja_cmd.append("install")
    subprocess.run(ninja_cmd, check=True)

    dst = _moe_ep_pkg / "backends" / "split" / "comm" / "nixl_ep" / "_libs"
    dst.mkdir(parents=True, exist_ok=True)

    # We do NOT stage the base NIXL libraries (libnixl.so, libnixl_capi.so,
    # libserdes.so, etc.) — they come from the `nixl-cu13` pip wheel installed
    # by _install_nvep_runtime_wheels(). The runtime loader in
    # flashinfer/moe_ep/backends/split/comm/nixl_ep/__init__.py ctypes-preloads them via the wheel's
    # site-packages path before loading nixl_ep_cpp.so. This keeps the
    # FlashInfer wheel small.

    # The torch extension lands either in build/ or build/examples/device/ep/
    for cand in (build / "examples/device/ep").glob("nixl_ep_cpp*.so"):
        shutil.copy(cand, dst / cand.name)
        print(f"[BUILD_NVEP] staged: {cand.name}")

    # Vendor the python wrapper as an importable `nixl_ep` package under
    # _vendored/ (the runtime loader puts _vendored on sys.path and does
    # `import nixl_ep`), and stage the extension INSIDE the package —
    # buffer.py binds it with a relative `from . import nixl_ep_cpp`.
    vendored_src = src / "examples/device/ep/nixl_ep"
    if vendored_src.exists():
        vendored_pkg = (
            _moe_ep_pkg
            / "backends"
            / "split"
            / "comm"
            / "nixl_ep"
            / "_vendored"
            / "nixl_ep"
        )
        shutil.copytree(vendored_src, vendored_pkg, dirs_exist_ok=True)
        for cand in (build / "examples/device/ep").glob("nixl_ep_cpp*.so"):
            shutil.copy(cand, vendored_pkg / cand.name)


def _find_nccl_wheel_root() -> Path | None:
    """Locate the nvidia-nccl-cu13 pip wheel's nvidia/nccl/ directory.

    Returns the resolved path or None if the wheel isn't installed in the
    Python environment used by this build hook.
    """
    try:
        import nvidia.nccl  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        return Path(nvidia.nccl.__path__[0])
    except Exception:
        return None


def _synthesize_nccl_builddir(build: Path) -> None:
    """Symlink the pip wheel's NCCL include + lib into a fake BUILDDIR.

    contrib/nccl_ep's Makefile references $(BUILDDIR)/include and
    $(BUILDDIR)/lib/libnccl.so. These were historically populated by
    `make src.build` (~10 min, building libnccl.so.2 from source). The
    nvidia-nccl-cu13 pip wheel ships the exact same public headers
    (verified against the submodule's src/include/nccl_device.h via
    `diff -q`) and an ABI-compatible libnccl.so.2, so we can just point
    BUILDDIR at it and skip the source build entirely.

    Header/SHA drift between the wheel and our submodule pin is checked
    via NCCL_VERSION_CODE comparison; a mismatch warns but does not
    hard-fail (user might be intentionally pinning a different version).
    """
    wheel = _find_nccl_wheel_root()
    if wheel is None:
        raise RuntimeError(
            "BUILD_NCCL_EP requires nvidia-nccl-cu13 to be pre-installed.\n"
            "Run: uv pip install --no-deps 'nvidia-nccl-cu13>=2.30.4'\n"
            "(the FlashInfer Dockerfile does this automatically; bare-host\n"
            "installs need to do it before `pip install -e .[nvep]`)."
        )
    build.mkdir(parents=True, exist_ok=True)

    # include/ — symlink the entire dir from the wheel
    inc_target = build / "include"
    if inc_target.is_symlink() or inc_target.exists():
        if inc_target.is_symlink() or inc_target.is_file():
            inc_target.unlink()
        else:
            shutil.rmtree(inc_target)
    inc_target.symlink_to(wheel / "include", target_is_directory=True)

    # lib/ — symlink libnccl.so and libnccl.so.2 to the wheel's libnccl.so.2.
    # Two names because contrib/nccl_ep's Makefile uses -lnccl (which resolves
    # via libnccl.so SONAME), and the linker may also reference libnccl.so.2
    # for SONAME resolution.
    lib_dir = build / "lib"
    lib_dir.mkdir(exist_ok=True)
    libnccl = wheel / "lib" / "libnccl.so.2"
    if not libnccl.exists():
        raise RuntimeError(
            f"Found nvidia-nccl-cu13 wheel at {wheel} but its lib/libnccl.so.2 "
            "is missing. Reinstall the wheel."
        )
    for soname in ("libnccl.so", "libnccl.so.2"):
        link = lib_dir / soname
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(libnccl)

    # SHA/version sanity check between submodule and wheel — warn only.
    _check_nccl_version_drift(wheel)

    print(f"[BUILD_NVEP] synthesized BUILDDIR={build} from wheel at {wheel}")


def _check_nccl_version_drift(wheel: Path) -> None:
    """Compare NCCL_VERSION_CODE between the wheel's nccl.h and our submodule.

    The submodule's nccl.h.in has e.g. `NCCL_VERSION_CODE = 23004` (NCCL 2.30.4).
    If the wheel's installed nccl.h has a different code, warn — we'll build
    against the wheel's ABI which may differ from the submodule we patched.
    """

    src = _root / "3rdparty" / "nccl" / "src" / "nccl.h.in"
    wheel_h = wheel / "include" / "nccl.h"

    def _version(path: Path) -> int | None:
        try:
            text = path.read_text()
        except Exception:
            return None
        m = re.search(r"NCCL_VERSION_CODE\s+(\d+)", text)
        return int(m.group(1)) if m else None

    sub_v, whl_v = _version(src), _version(wheel_h)
    if sub_v is None or whl_v is None:
        return  # can't parse; silently skip
    if sub_v != whl_v:
        print(
            f"[BUILD_NVEP] WARNING: NCCL_VERSION_CODE drift — "
            f"submodule={sub_v}, wheel={whl_v}. "
            "Building contrib/nccl_ep against the wheel's ABI. If you need "
            "the submodule's ABI, set BUILD_NCCL_EP_HERMETIC=1 to fall back "
            "to `make src.build`."
        )


def _build_nccl_ep() -> None:
    src = _root / "3rdparty" / "nccl"
    build = _nvep_build_root / "nccl"
    _apply_patches(src, _root / "3rdparty_patches" / "nccl")

    # Skip the heavy `make src.build` (~10 min) by pointing BUILDDIR at the
    # pip-installed nvidia-nccl-cu13 wheel. The opt-out env var falls back
    # to the from-source build for users who can't pre-install the wheel.
    if _flag("BUILD_NCCL_EP_HERMETIC"):
        print("[BUILD_NVEP] BUILD_NCCL_EP_HERMETIC=1 — building libnccl from source")
        subprocess.run(
            ["make", "src.build", f"BUILDDIR={build}", "-j"],
            cwd=src,
            check=True,
        )
    else:
        _synthesize_nccl_builddir(build)

    # contrib/nccl_ep's Makefile refuses any gencode below sm_90 (see
    # 3rdparty/nccl/contrib/nccl_ep/Makefile:15). Override NVCC_GENCODE to only
    # Cover the EP-supported architectures: sm_90, sm_100 and sm_103.
    nccl_ep_gencode = " ".join(
        [
            "-gencode=arch=compute_90,code=sm_90",
            "-gencode=arch=compute_100,code=sm_100",
            "-gencode=arch=compute_103,code=sm_103",
        ]
    )
    subprocess.run(
        [
            "make",
            "-C",
            "contrib/nccl_ep",
            f"BUILDDIR={build}",
            f"NVCC_GENCODE={nccl_ep_gencode}",
            "-j",
        ],
        cwd=src,
        check=True,
    )

    dst = _moe_ep_pkg / "backends" / "split" / "comm" / "nccl_ep" / "_libs"
    dst.mkdir(parents=True, exist_ok=True)
    # We do NOT stage libnccl.so.2 — it comes from the `nvidia-nccl-cu13`
    # pip wheel installed by _install_nvep_runtime_wheels(). The runtime
    # loader in flashinfer/moe_ep/backends/split/comm/nccl_ep/__init__.py ctypes-preloads it
    # via the wheel's site-packages path before loading libnccl_ep.so.
    # This keeps the FlashInfer wheel ~200 MB smaller.
    for soname in ("libnccl_ep.so",):
        sopath = build / "lib" / soname
        if sopath.exists():
            shutil.copy(sopath, dst / soname)
            print(f"[BUILD_NVEP] staged: {soname}")

    # NOTE: nccl_ep (ctypes wrapper from contrib/nccl_ep/python) and the
    # nccl Python bindings (Cython bindings + Communicator(ptr=...) bridge)
    # are NOT pip-installed
    # from this build hook. When `uv pip install` runs the FlashInfer build,
    # sys.executable points to uv's isolated build env (which has no pip), so
    # `python -m pip install` from here fails. Install them as a separate
    # post-build step against the target venv:
    #
    #   pip install -e 3rdparty/nccl/contrib/nccl_ep/python
    #   CUDA_HOME=/usr/local/cuda pip install -e 3rdparty/nccl/bindings/nccl4py[cu13]
    #   CUDA_HOME=/usr/local/cuda pip install -e 3rdparty/nccl-extensions/python[cu13]
    #
    # docker/Dockerfile.flashinfer-nvep already chains these after the main
    # `BUILD_NVEP=1 uv pip install ...` step.
    print(
        "[BUILD_NVEP] nccl_ep + nccl4py/nccl-extensions pip-installs deferred to post-build "
        "step (see docker/Dockerfile.flashinfer-nvep). Skipping in hook."
    )


def _fix_rpaths() -> None:
    """Rewrite RPATHs on staged .so files so they find siblings without LD_LIBRARY_PATH.

    Since we no longer stage the base libs (libnccl.so.2, libnixl.so) inside
    the package, the RPATH only needs to cover $ORIGIN and $ORIGIN/_libs for
    co-located plugin files. The base libs are loaded explicitly at Python
    import time via the runtime preloaders in
    flashinfer/moe_ep/backends/split/comm/{nccl,nixl}_ep/__init__.py.
    """
    patchelf_ok = shutil.which("patchelf") is not None
    if not patchelf_ok:
        print("[BUILD_NVEP] patchelf not found; skipping RPATH fix-up")
        return
    rpath = "$ORIGIN:$ORIGIN/_libs"
    for so in _moe_ep_pkg.rglob("*.so*"):
        # Skip symlinks
        if so.is_symlink():
            continue
        # Use check=False because patchelf legitimately exits nonzero on
        # files that already have the desired RPATH or that aren't ELFs
        # we care about. Surface anything else as a warning so a real
        # failure (e.g. binary lacks .dynamic section) isn't silently lost.
        r = subprocess.run(
            ["patchelf", "--set-rpath", rpath, str(so)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "").strip()
            print(f"[BUILD_NVEP] WARNING: patchelf failed on {so.name}: {err}")


def _ensure_nixl_wheel() -> None:
    """Pre-install the nixl-cu* wheel the NIXL-EP build links against.

    The default (non-hermetic) NIXL-EP build links nixl_ep_cpp.so against the
    libnixl.so shipped by the `nixl-cu13` pip wheel. Since the EP build now
    runs by default on `pip install .`, install that wheel up front instead of
    requiring users to pre-install it. `--no-deps` for the same reason as
    _install_nvep_runtime_wheels: the wheel's transitive constraints downgrade
    torch. Best-effort: on failure the _nixl_buildable probe reports the
    missing wheel and the backend is gated as usual (skip or hard error).
    """
    if _find_nixl_wheel_lib_dir() is not None:
        # A wheel is present — but only the pinned version is safe (see
        # _NIXL_WHEEL_VERSION). Warn on skew instead of silently linking
        # against a mismatched libnixl; --no-deps reinstalls are cheap, but
        # downgrading behind the user's back would be surprising.
        try:
            from importlib.metadata import PackageNotFoundError, version

            for pkg in ("nixl-cu13", "nixl-cu12", "nixl"):
                try:
                    found = version(pkg)
                except PackageNotFoundError:
                    continue
                if found != _NIXL_WHEEL_VERSION:
                    print(
                        f"[BUILD_NVEP] WARNING: {pkg} {found} is installed but "
                        f"the 3rdparty/nixl kernels are v{_NIXL_WHEEL_VERSION}; "
                        "a version skew fails at runtime with device asserts. "
                        f"Run: pip install --no-deps '{pkg}=={_NIXL_WHEEL_VERSION}'"
                    )
                break
        except Exception:
            pass
        return
    if _no_pip_installs():
        print(
            "[BUILD_NVEP] FLASHINFER_BUILD_NO_PIP=1; no NIXL wheel to "
            "pre-install, so the pre-flight probe will skip NIXL-EP"
        )
        return
    cuda_major = _detect_cuda_major()
    wheel = f"nixl-cu{cuda_major}=={_NIXL_WHEEL_VERSION}"
    print(f"[BUILD_NVEP] pre-installing NIXL wheel --no-deps: {wheel}")

    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--no-deps", wheel]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--no-deps", wheel]
    print(f"[BUILD_NVEP] $ {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(
            f"[BUILD_NVEP] WARNING: could not pre-install {wheel} ({e}); "
            "the NIXL-EP pre-flight probe will decide whether to skip or fail."
        )


def _ensure_nccl_floor() -> None:
    """Best-effort upgrade of nvidia-nccl-cu13 to the NCCL EP floor (>=2.30.7).

    Deliberately NOT a base dependency: torch's cu13 wheels pin
    nvidia-nccl-cu13 EXACTLY (e.g. ==2.29.7), so declaring a >=2.30.7 floor
    in package metadata makes pip's resolver evict torch — on aarch64 it
    backtracks to the CPU-only torch wheel. Installing here with --no-deps
    (mirroring the nixl-cu13 pattern) upgrades the wheel without ever
    entering the resolver. Failures only warn: torch's own NCCL is
    sufficient everywhere except NCCL-EP group creation, and
    moe_ep/_validators.py enforces the floor at runtime with an actionable
    error where it actually matters.
    """
    cuda_major = _detect_cuda_major()
    if cuda_major < 13:
        return  # EP is CUDA-13-only; nothing to upgrade on cu12 hosts.
    if _no_pip_installs():
        print("[BUILD_NVEP] FLASHINFER_BUILD_NO_PIP=1; leaving NCCL as installed")
        return
    wheel = "nvidia-nccl-cu13>=2.30.7"
    print(f"[BUILD_NVEP] ensuring NCCL-EP floor --no-deps: {wheel}")

    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--no-deps", wheel]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--no-deps", wheel]
    print(f"[BUILD_NVEP] $ {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(
            f"[BUILD_NVEP] WARNING: could not install {wheel} ({e}). "
            "NCCL-EP needs NCCL >= 2.30.7 (group-create fails on "
            "older releases); the runtime validator will raise there. "
            "Install manually if needed: pip install --no-deps "
            f"'{wheel}'"
        )


def _nixl_buildable() -> tuple[bool, str]:
    """Probe for hard NIXL-EP build-time deps. Returns (ok, reason_if_not).

    In the default (wheel-driven) flow, the EP example links against the
    nixl-cu13 pip wheel — so it must be importable. In hermetic mode
    (BUILD_NIXL_EP_HERMETIC=1), we build libnixl from source and the wheel
    isn't required.
    """
    if not shutil.which("meson"):
        return False, "meson not on PATH (apt install meson)"
    if not shutil.which("ninja"):
        return False, "ninja not on PATH (apt install ninja-build)"
    if not shutil.which("nvcc"):
        return False, (
            "nvcc not on PATH (install CUDA toolkit and put "
            "/usr/local/cuda/bin on $PATH); needed for nixl_ep CUDA kernels"
        )
    if not shutil.which("git"):
        return False, "git not on PATH; needed for `git apply` of patch overlays"
    pkgconfig = shutil.which("pkg-config")
    if not pkgconfig:
        return False, "pkg-config not on PATH (apt install pkg-config)"
    r = subprocess.run([pkgconfig, "--exists", "ucx"], capture_output=True)
    if r.returncode:
        return False, (
            "UCX not found via pkg-config (no ucx.pc); "
            "build UCX from source or set PKG_CONFIG_PATH"
        )
    # libibverbs is needed by NIXL's UCX + EP transports.
    r = subprocess.run([pkgconfig, "--exists", "libibverbs"], capture_output=True)
    if r.returncode:
        return False, "libibverbs not found via pkg-config (apt install libibverbs-dev)"
    if not _flag("BUILD_NIXL_EP_HERMETIC"):
        if _find_nixl_wheel_lib_dir() is None:
            return False, (
                "nixl pip wheel not importable (or libnixl.so missing); install with "
                "`uv pip install --no-deps 'nixl-cu13==1.3.1'` "
                "or set BUILD_NIXL_EP_HERMETIC=1 to build the full NIXL tree"
            )
    return True, ""


def _install_nvep_runtime_wheels(built_nixl: bool) -> None:
    """Install the NIXL runtime wheel with --no-deps when NIXL-EP was built.

    The wheel supplies the BASE libraries (libnixl.so + siblings) that the
    nixl_ep_cpp.so plugin dynamically loads at runtime. We do NOT stage the
    base libs into the FlashInfer package tree — relying on the pip wheel
    keeps the wheel small and avoids the duplication. (NCCL-EP's libnccl
    comes from torch's own nvidia-nccl-cu13 pin; see _ensure_nccl_floor.)

    The wheel carries transitive constraints (e.g. an nvidia-nccl-cu12 pin via
    the `nixl` meta-package) that conflict with a recent torch and force a
    downgrade when resolved normally. SGLang's Dockerfile mirrors this with
    `pip install nixl nixl-cu13 --no-deps`; we do the same.

    Two pip backends are tried, in order:
      1. `uv pip install` — works in venvs created by `uv venv` (which have
         no pip module). This is the path most users hit.
      2. `python -m pip install` — for venvs with pip seeded.

    Gated on what was ACTUALLY built (not what was requested), so `pip list`
    stays honest when the backend was skipped due to missing build-time deps
    in best-effort mode.

    This step is FATAL on failure. Since we no longer stage the base libs, a
    half-installed env where the wheel failed to install would leave the EP
    plugin unable to load at runtime. Better to fail loudly at install time.
    """
    cuda_major = _detect_cuda_major()
    wheels: list[str] = []
    if built_nixl:
        wheels.append(f"nixl-cu{cuda_major}=={_NIXL_WHEEL_VERSION}")
    if not wheels:
        return
    if _no_pip_installs():
        # Reachable only if the wheel was already present, since the pre-flight
        # probe needs it to import before anything is built.
        print(
            "[BUILD_NVEP] FLASHINFER_BUILD_NO_PIP=1; runtime wheels left as installed"
        )
        return

    print(f"[BUILD_NVEP] installing runtime wheels --no-deps: {' '.join(wheels)}")

    # Prefer uv (works in a uv-created venv that has no pip module).
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [
            uv_bin,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--no-deps",
            *wheels,
        ]
        print(f"[BUILD_NVEP] $ {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        return

    # Fall back to python -m pip (requires pip in the venv).
    cmd = [sys.executable, "-m", "pip", "install", "--no-deps", *wheels]
    print(f"[BUILD_NVEP] $ {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "Failed to install moe_ep runtime wheels and `uv` is not on "
            "PATH. Either install uv (https://docs.astral.sh/uv/) so the "
            "build hook can use `uv pip install`, or `--seed` your venv so "
            "it has a pip module. The wheels we tried to install: "
            f"{wheels}"
        ) from e


def _compile_deps_installed(specs) -> bool:
    """True when every spec is already satisfied. False on any doubt, so that an
    unreadable environment still reaches the install below."""
    try:
        from importlib.metadata import PackageNotFoundError, version
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.version import InvalidVersion
    except ImportError:
        return False

    for spec in specs:
        try:
            req = Requirement(spec)
            if not req.specifier.contains(version(req.name), prereleases=True):
                return False
        except (PackageNotFoundError, InvalidRequirement, InvalidVersion):
            return False
    return True


def _system_cuda_tile_compiler_available() -> bool:
    """Return whether CUDA 13.4+ provides an executable toolkit TileIRAS."""
    release = _detect_cuda_release()
    if release is None or release < (13, 4):
        return False
    if os.name == "nt":
        # Windows has no /usr/local/cuda; the toolkit root comes from
        # CUDA_HOME/CUDA_PATH or from the nvcc on PATH.
        nvcc = shutil.which("nvcc")
        root = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if not root and nvcc:
            root = str(Path(nvcc).resolve().parent.parent)
        if not root:
            return False
        compiler = Path(root) / "bin" / "tileiras.exe"
        return compiler.is_file()
    compiler = Path("/usr/local/cuda/bin/tileiras")
    return compiler.is_file() and os.access(compiler, os.X_OK)


def _install_cuda_tile_compile_deps() -> None:
    """Install cuda-tile's compile chain with ``--no-deps`` to dodge libcudart.so.13.

    Background: ``cuda-tile[tileiras]>=1.4.0`` transitively pulls
    ``cuda-toolkit[nvcc,nvvm,tileiras]<13.4,>=13.2``, which in turn pulls
    ``nvidia-cuda-runtime==13.3.*`` (libcudart.so.13). That conflicts at
    *cudnn import* time with ``nvidia-cuda-runtime-cu12`` (libcudart.so.12)
    shipped by torch — cudnn's helper raises ``Multiple libcudart libraries
    found: libcudart.so.12 and libcudart.so.13`` and every cudnn_decode /
    cudnn_prefill test in the suite fails.

    To work around this we drop the ``[tileiras]`` extra from
    ``requirements.txt`` and instead install the compile-side wheels here
    with ``--no-deps``. The chain (nvcc + tileiras + nvvm + nvjitlink + crt)
    doesn't need libcudart at *compile* time — nvcc emits PTX/cubin; cubins
    run against whatever libcudart torch ships (cu12) at *test* time. So
    skipping the transitive ``nvidia-cuda-runtime`` (cu13) install is safe.

    Mirrors ``_install_nvep_runtime_wheels`` for the uv-first / pip-fallback
    path.

    Best-effort — PEP 517 build isolation limits what we can install here.
    When ``pip install`` runs without ``--no-build-isolation`` (the default),
    pip creates a **clean isolated build environment** that contains only the
    declared build dependencies (such as ``setuptools`` and ``packaging``) and
    does *not* include ``pip`` itself or ``uv``.  As a result, we cannot invoke
    ``pip install`` from within that environment to resolve the
    ``nvidia-cuda-runtime`` version conflict described above.

    CUDA toolkits that provide ``/usr/local/cuda/bin/tileiras`` (CUDA 13.4 and
    newer) do not need the pip compiler overlay. In isolated builds (e.g. the
    AOT Build Import workflow) without that system compiler, the compile chain
    is already present on flashinfer-ci images, so we *warn and continue*
    instead of blocking the build. A clean PyPI install on a system that lacks
    both ``uv`` and the compile chain will surface a clear ``ImportError`` the
    first time the user calls a cuTile kernel — a better failure mode than
    aborting the install entirely.
    """
    if _system_cuda_tile_compiler_available():
        print(
            "[BUILD] using system cuda-tile compiler; skipping pip compile deps",
            flush=True,
        )
        return

    wheels = get_cuda_tile_compile_dependency_requirements()

    if _compile_deps_installed(wheels):
        print("[BUILD] cuda-tile compile deps already installed; skipping", flush=True)
        return

    if _no_pip_installs():
        print(
            "[BUILD] FLASHINFER_BUILD_NO_PIP=1; not installing cuda-tile compile deps",
            flush=True,
        )
        return

    print(f"[BUILD] cuda-tile compile deps (--no-deps): {' '.join(wheels)}", flush=True)

    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [
            uv_bin,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--no-deps",
            *wheels,
        ]
        print(f"[BUILD] $ {' '.join(cmd)}", flush=True)
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(
                f"[BUILD] WARNING: uv pip install of cuda-tile compile deps "
                f"failed ({e}); continuing — wheels may already be present.",
                flush=True,
            )
        return

    cmd = [sys.executable, "-m", "pip", "install", "--no-deps", *wheels]
    print(f"[BUILD] $ {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        # PEP 517 isolated build envs (the default when ``pip install -e .`` is
        # invoked without ``--no-build-isolation``) have no ``pip`` module and
        # no ``uv``. Don't block the build — log and continue. The compile
        # chain is preinstalled in flashinfer-ci images, and a clean PyPI
        # install would surface a clear ImportError at first cuTile use.
        print(
            f"[BUILD] WARNING: could not install cuda-tile compile deps "
            f"(no `uv` on PATH and no `pip` module in this venv: {e}). "
            f"Skipping — install these wheels manually if cuTile JIT compile "
            f"fails at runtime: {wheels}",
            flush=True,
        )


def _gate_backend(name: str, requested: bool, probe) -> bool:
    """Decide whether to actually build `name` given its requested flag.

    Returns True if the backend should be built, False if it should be
    skipped. Raises RuntimeError if the user explicitly asked for this
    backend (not via the legacy BUILD_NVEP=1 alias) and a build-time dep
    is missing.
    """
    if not requested:
        return False
    ok, reason = probe()
    if ok:
        return True
    msg = f"[BUILD_NVEP] {name}: build skipped — {reason}"
    if _BUILD_NVEP_BEST_EFFORT:
        print(msg)
        return False
    # User opted in explicitly (BUILD_NCCL_EP=1 or BUILD_NIXL_EP=1) — fail hard.
    raise RuntimeError(
        f"{name} build requested but a hard dep is missing: {reason}. "
        "Either install the missing dependency, unset the BUILD_*_EP flag "
        "(the default build is best-effort and skips this backend with a "
        "warning), or set it to 0 to skip the backend entirely."
    )


def _build_nvep_if_enabled() -> None:
    if not (_BUILD_NCCL_EP or _BUILD_NIXL_EP):
        return

    requested = [
        b
        for b, is_enabled in (("NIXL-EP", _BUILD_NIXL_EP), ("NCCL-EP", _BUILD_NCCL_EP))
        if is_enabled
    ]
    mode = "best-effort" if _BUILD_NVEP_BEST_EFFORT else "strict"
    print(f"[BUILD_NVEP] requested: {', '.join(requested)} (mode: {mode})")

    if _BUILD_NIXL_EP and _in_isolated_build_env():
        print(
            "[BUILD_NVEP] WARNING: PEP 517 build isolation detected. Wheels "
            "installed by this hook (nixl-cu13) land in the throwaway build "
            "env — the NIXL-EP build will most likely be skipped, and even "
            "if it succeeds its runtime wheel will NOT persist into the "
            "target environment. To enable NIXL-EP when installing from "
            "source, disable isolation:\n"
            "    pip install --no-build-isolation .\n"
            "If NIXL-EP libs were still staged, install the runtime wheel "
            "manually afterwards: pip install --no-deps 'nixl-cu13==1.3.1'.",
            flush=True,
        )

    # NCCL-EP is not built from source — it is provided by the released
    # `nccl-extensions` wheel (>=0.2.0, the `nccl.ep` API + bundled
    # libnccl_ep.so), which is a base dependency now. So BUILD_NCCL_EP
    # requires no in-tree build step; we only note it here.
    if _BUILD_NCCL_EP:
        print(
            "[BUILD_NVEP] NCCL-EP is provided by the nccl-extensions wheel (>=0.2.0), "
            "a base dependency of flashinfer-python; no in-tree build."
        )
        # torch's cu13 wheels pin nvidia-nccl-cu13 exactly (< the NCCL EP
        # floor), so upgrade it out-of-band; best-effort by design.
        _ensure_nccl_floor()

    # The default (non-hermetic) NIXL-EP build links against the nixl-cu13
    # wheel's libnixl.so — install it up front so plain `pip install .` works
    # without a manual pre-install step.
    if _BUILD_NIXL_EP and not _flag("BUILD_NIXL_EP_HERMETIC"):
        _ensure_nixl_wheel()

    # Pre-flight gating — probe the NIXL-EP build-time deps (NCCL-EP needs none).
    will_build_nixl = _gate_backend("NIXL-EP", _BUILD_NIXL_EP, _nixl_buildable)

    if not will_build_nixl:
        print("[BUILD_NVEP] no submodule backend to build after pre-flight; skipping")
        return

    # Make sure each backend's submodule is initialized. Only fetch what we
    # actually need — saves ~300MB and a network round-trip per backend.
    # Guarded on `.git` because an sdist install has no git metadata: the
    # submodule trees travel inside the sdist as plain directories and
    # `git submodule update` would fail with "not a git repository".
    in_git_repo = (_root / ".git").exists()
    if will_build_nixl and not (_root / "3rdparty/nixl/meson.build").exists():
        if not in_git_repo:
            raise RuntimeError(
                "3rdparty/nixl/meson.build is missing and this is not a git "
                "checkout (likely an sdist install where the submodule wasn't "
                "packaged). Either install from a git clone or fetch the "
                "submodule tree manually into 3rdparty/nixl."
            )
        subprocess.run(
            ["git", "submodule", "update", "--init", "--recursive", "3rdparty/nixl"],
            cwd=_root,
            check=True,
        )

    # Actual builds. If best-effort and the build raises despite the probe
    # passing, swallow the error so the other backend still has a chance.
    overall_t0 = time.monotonic()
    built_nixl = False
    if will_build_nixl:
        try:
            with _time_phase("_build_nixl_ep"):
                _build_nixl_ep()
            built_nixl = True
        except Exception as e:
            if not _BUILD_NVEP_BEST_EFFORT:
                raise
            print(f"[BUILD_NVEP] NIXL-EP build failed in best-effort mode: {e}")

    if built_nixl:
        with _time_phase("_fix_rpaths"):
            _fix_rpaths()
        with _time_phase("_install_nvep_runtime_wheels"):
            _install_nvep_runtime_wheels(built_nixl=built_nixl)

    print(
        f"[BUILD_NVEP] total build phase wall time: "
        f"{time.monotonic() - overall_t0:.1f}s",
        flush=True,
    )

    built = [b for b, is_enabled in (("NIXL-EP", built_nixl),) if is_enabled]
    if _BUILD_NCCL_EP:
        built.append("NCCL-EP (via nccl-extensions wheel)")
    print(f"[BUILD_NVEP] done — built: {', '.join(built) if built else 'nothing'}")


def _create_build_metadata():
    """Create build metadata file with version information."""
    version_file = _root / "version.txt"
    if version_file.exists():
        with open(version_file, "r") as f:
            version = f.read().strip()
    else:
        version = "0.0.0+unknown"

    # Add dev suffix if specified
    dev_suffix = os.environ.get("FLASHINFER_DEV_RELEASE_SUFFIX", "")
    if dev_suffix:
        version = f"{version}.dev{dev_suffix}"

    # Get git version
    git_version = get_git_version(cwd=_root)

    # Append local version suffix if available
    local_version = os.environ.get("FLASHINFER_LOCAL_VERSION")
    if local_version:
        # Use + to create a local version identifier that will appear in wheel name
        version = f"{version}+{local_version}"

    # Create build metadata in the source tree
    package_dir = Path(__file__).parent / "flashinfer"
    build_meta_file = package_dir / "_build_meta.py"

    # Check if we're in a git repository
    git_dir = Path(__file__).parent / ".git"
    in_git_repo = git_dir.exists()

    # If file exists and not in git repo (installing from sdist), keep existing file
    if build_meta_file.exists() and not in_git_repo:
        print("Build metadata file already exists (not in git repo), keeping it")
        return version

    # In git repo (editable) or file doesn't exist, create/update it
    content = (
        '"""Build metadata for flashinfer package."""\n'
        f'__version__ = "{version}"\n'
        f'__git_commit__ = "{git_version}"\n'
    )
    # Concurrent AOT provider builds import this module at start-up while
    # others import flashinfer, so a reader must never see a truncated file:
    # skip an identical rewrite and replace the file atomically otherwise.
    if build_meta_file.exists() and build_meta_file.read_text() == content:
        return version
    tmp_file = build_meta_file.with_name(f"{build_meta_file.name}.{os.getpid()}.tmp")
    tmp_file.write_text(content)
    os.replace(tmp_file, build_meta_file)

    print(f"Created build metadata file with version {version}")
    return version


# Create build metadata as soon as this module is imported
_create_build_metadata()


def write_if_different(path: Path, content: str) -> None:
    if path.exists() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _create_data_dir(use_symlinks=True):
    # Both source packaging and AOT use this populated CUTLASS checkout.
    if os.name == "nt":
        apply_cutlass_patches(_root / "3rdparty" / "cutlass")
    _data_dir.mkdir(parents=True, exist_ok=True)

    def ln(source: str, target: str) -> None:
        src = _root / source
        dst = _data_dir / target
        if use_symlinks and dst.is_symlink() and dst.resolve() == src.resolve():
            # Already correct. Concurrent provider builds call this at start-up,
            # and unlinking a link another build is compiling through breaks it.
            return
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink():
                dst.unlink()
            elif dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()

        if use_symlinks:
            dst.symlink_to(src, target_is_directory=True)
        else:
            # For wheel/sdist, copy actual files instead of symlinks
            if src.exists():
                shutil.copytree(src, dst, symlinks=False, dirs_exist_ok=True)

    ln("3rdparty/cutlass", "cutlass")
    ln("3rdparty/spdlog", "spdlog")
    ln("3rdparty/cccl", "cccl")
    ln("csrc", "csrc")
    ln("include", "include")


def _prepare_for_wheel():
    # For wheel, copy actual files instead of symlinks so they are included in the wheel
    _install_cuda_tile_compile_deps()
    _build_nvep_if_enabled()
    if _data_dir.exists():
        shutil.rmtree(_data_dir)
    _create_data_dir(use_symlinks=False)

    # Copy license files from licenses/ to root to avoid nested path in wheel
    licenses_dir = _root / "licenses"
    if licenses_dir.exists():
        for license_file in licenses_dir.glob("*.txt"):
            shutil.copy2(
                license_file,
                _root / f"LICENSE.{license_file.stem.removeprefix('LICENSE.')}.txt",
            )


def _prepare_for_editable():
    # For editable install, use symlinks so changes are reflected immediately
    _install_cuda_tile_compile_deps()
    _build_nvep_if_enabled()
    if _data_dir.exists():
        shutil.rmtree(_data_dir)
    _create_data_dir(use_symlinks=True)


def _prepare_for_sdist():
    # For sdist, copy actual files instead of symlinks so they are included in the tarball
    # NOTE: do NOT build moe_ep here — submodules + patches travel in the sdist
    # itself and get built during the *install* of the sdist.
    if _data_dir.exists():
        shutil.rmtree(_data_dir)
    _create_data_dir(use_symlinks=False)


def get_requires_for_build_wheel(config_settings=None):
    _prepare_for_wheel()
    return []


def get_requires_for_build_sdist(config_settings=None):
    _prepare_for_sdist()
    return []


def get_requires_for_build_editable(config_settings=None):
    _prepare_for_editable()
    return []


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    _prepare_for_wheel()
    return orig.prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    _prepare_for_editable()
    return orig.prepare_metadata_for_build_editable(metadata_directory, config_settings)


def _install_guardword_hooks():
    # Does nothing outside NVIDIA; see "Guardword Hooks" in CONTRIBUTING.md.
    script = _root / "scripts" / "infra" / "guardword_hooks.py"
    if script.is_file():
        subprocess.run([sys.executable, str(script), "ensure"], cwd=_root, check=False)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    _prepare_for_editable()
    _install_guardword_hooks()
    return orig.build_editable(wheel_directory, config_settings, metadata_directory)


def build_sdist(sdist_directory, config_settings=None):
    _prepare_for_sdist()
    return orig.build_sdist(sdist_directory, config_settings)


# Wheel post-processing (flashinfer-ai/flashinfer#7977).
#
# setuptools writes every zip entry at zlib level 6 and has no level knob, and
# `packages.find` sweeps the vendored 3rdparty Python trees (cutlass/python,
# cutlass/examples, cccl/python, ...) into the wheel although only the header
# trees listed in [tool.setuptools.package-data] are meant to ship. Both are
# corrected on the finished wheel: every kept entry is re-deflated at level 9
# and the 3rdparty entries outside the header trees are dropped.
#
# With FLASHINFER_WHEEL_EXCLUDE_EXPERIMENTAL_SOURCES=1 (set by the release
# workflow for the wheel published to PyPI, not by nightlies or source
# installs) generated sources under flashinfer/experimental/<pkg>/csrc/** and
# flashinfer/data/csrc/experimental/** are dropped, except the exact paths in
# _EXPERIMENTAL_SOURCES_KEEP.
# Experimental features are JIT-only and intended for main-branch users
# (flashinfer/experimental/README.md), and PyPI caps flashinfer-python files at
# 100 MB. Python modules, build.json manifests and route catalogs stay,
# so `import flashinfer` is unchanged. Loads requiring omitted sources fail on
# first use; the marker file below explains how to obtain those sources.
_EXPERIMENTAL_SOURCES_FLAG = "FLASHINFER_WHEEL_EXCLUDE_EXPERIMENTAL_SOURCES"
_EXPERIMENTAL_SOURCES_MARKER = "flashinfer/experimental/KERNEL_SOURCES_EXCLUDED.txt"
_EXPERIMENTAL_SOURCES_RE = re.compile(
    r"^(flashinfer/experimental/[^/]+/csrc/|flashinfer/data/csrc/experimental/)"
)
# HC needs these small sources for JIT even in release installs (#8944).
_EXPERIMENTAL_SOURCES_KEEP = frozenset(
    {
        "flashinfer/experimental/hc_sum_sm100/csrc/binding.cu",
        "flashinfer/experimental/hc_sum_sm100/csrc/kernels.cuh",
        "flashinfer/experimental/hc_sum_sm100/csrc/weight_only.cuh",
        "flashinfer/experimental/hc_sum_sm100/csrc/weight_only_binding.cu",
        "flashinfer/experimental/hc_sum_sm100/csrc/weight_only_down_nt.cuh",
        "flashinfer/experimental/hc_sum_sm100/csrc/weight_only_up.cuh",
    }
)
_THIRD_PARTY_ROOTS = (
    "flashinfer/data/cutlass/",
    "flashinfer/data/spdlog/",
    "flashinfer/data/cccl/",
)
# Mirrors the package-data globs of flashinfer.data.cutlass / .spdlog / .cccl.
_THIRD_PARTY_KEEP = (
    "flashinfer/data/cutlass/include/",
    "flashinfer/data/cutlass/tools/util/include/",
    "flashinfer/data/spdlog/include/",
    "flashinfer/data/cccl/cub/cub/",
    "flashinfer/data/cccl/libcudacxx/include/",
    "flashinfer/data/cccl/thrust/thrust/",
)
_EXPERIMENTAL_SOURCES_MARKER_TEXT = """\
This wheel was built with FLASHINFER_WHEEL_EXCLUDE_EXPERIMENTAL_SOURCES=1: most
generated kernel sources under flashinfer/experimental/*/csrc and csrc/experimental
are omitted so that the release wheel stays under PyPI's per-file size limit.
The HC sum-state JIT sources are exempt from this filter. APIs whose required
sources are omitted raise when they first try to compile a kernel. To use those
backends, install a nightly wheel from
https://flashinfer.ai/whl or install from source:
    pip install git+https://github.com/flashinfer-ai/flashinfer.git@<tag>
See flashinfer/experimental/README.md and flashinfer-ai/flashinfer#7977.
"""


def _wheel_entry_dropped(name: str, exclude_experimental: bool) -> bool:
    if name.startswith(_THIRD_PARTY_ROOTS):
        return not name.startswith(_THIRD_PARTY_KEEP)
    if exclude_experimental and _EXPERIMENTAL_SOURCES_RE.match(name):
        return name not in _EXPERIMENTAL_SOURCES_KEEP
    return False


def _record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _slim_wheel(wheel_path: Path) -> dict[str, int]:
    """Rewrite ``wheel_path`` in place: drop the entries described above and
    re-deflate the rest at level 9, regenerating RECORD. Returns counters."""
    exclude_experimental = _flag(_EXPERIMENTAL_SOURCES_FLAG)
    before = wheel_path.stat().st_size
    stats = {"dropped_entries": 0, "dropped_bytes": 0}
    buf = io.BytesIO()
    record_name = None
    with (
        zipfile.ZipFile(wheel_path) as src,
        zipfile.ZipFile(
            buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as dst,
    ):
        records: list[tuple[str, str, int]] = []

        def put(info: zipfile.ZipInfo, data: bytes) -> None:
            out = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            out.compress_type = zipfile.ZIP_DEFLATED
            out.external_attr = info.external_attr
            out.create_system = info.create_system
            dst.writestr(out, data, compresslevel=9)
            records.append((info.filename, _record_hash(data), len(data)))

        for info in src.infolist():
            name = info.filename
            if name.endswith("/"):
                continue
            if name.endswith(".dist-info/RECORD") and name.count("/") == 1:
                record_name = name
                record_info = info
                continue
            if name == _EXPERIMENTAL_SOURCES_MARKER:
                # Regenerated below when the flag is set; never duplicated.
                continue
            if _wheel_entry_dropped(name, exclude_experimental):
                stats["dropped_entries"] += 1
                stats["dropped_bytes"] += info.compress_size
                continue
            put(info, src.read(info))
        if record_name is None:
            raise RuntimeError(f"{wheel_path} has no .dist-info/RECORD")
        if exclude_experimental:
            marker = zipfile.ZipInfo(
                _EXPERIMENTAL_SOURCES_MARKER, date_time=record_info.date_time
            )
            marker.external_attr = record_info.external_attr
            marker.create_system = record_info.create_system
            put(marker, _EXPERIMENTAL_SOURCES_MARKER_TEXT.encode("utf-8"))
        text = io.StringIO()
        writer = csv.writer(text, delimiter=",", quotechar='"', lineterminator="\n")
        for row in records:
            writer.writerow(row)
        writer.writerow((record_name, "", ""))
        out = zipfile.ZipInfo(record_name, date_time=record_info.date_time)
        out.compress_type = zipfile.ZIP_DEFLATED
        out.external_attr = record_info.external_attr
        out.create_system = record_info.create_system
        dst.writestr(out, text.getvalue().encode("utf-8"), compresslevel=9)
    wheel_path.write_bytes(buf.getvalue())
    after = wheel_path.stat().st_size
    print(
        f"[flashinfer build] wheel post-processing: {before:,} -> {after:,} bytes; "
        f"dropped {stats['dropped_entries']} entries ({stats['dropped_bytes']:,} compressed bytes); "
        f"experimental kernel sources {'excluded' if exclude_experimental else 'kept'}",
        file=sys.stderr,
    )
    stats["before"] = before
    stats["after"] = after
    return stats


@contextmanager
def _staged_header(header: Path, patched: bytes, stage: Path):
    """Hold ``patched`` in ``header`` for the block, then restore the original.

    ``stage`` holds the backup of the original and the temporary files; it lies
    outside the packaged ``include`` tree, so no wheel ships them.
    """
    backup = stage / (header.name + ".flashinfer-orig")
    for leftover in stage.glob(f"{header.name}.*.tmp"):
        leftover.unlink()
    if backup.exists():
        os.replace(backup, header)
    original = header.read_bytes()
    if patched == original:
        yield
        return

    def write(path: Path, data: bytes) -> None:
        """Write ``data`` through a temporary file in ``stage`` and ``os.replace``."""
        temporary = stage / f"{path.name}.{os.getpid()}.tmp"
        try:
            temporary.write_bytes(data)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    write(backup, original)
    try:
        write(header, patched)
        yield
    finally:
        os.replace(backup, header)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _prepare_for_wheel()
    if os.name != "nt":
        name = orig.build_wheel(wheel_directory, config_settings, metadata_directory)
        _slim_wheel(Path(wheel_directory) / name)
        return name

    spdlog_patch = _load_spdlog_patch()
    spdlog = _root / "3rdparty" / "spdlog"
    header = spdlog / "include" / spdlog_patch.SPDLOG_FORMAT_HEADER
    original = header.read_bytes()
    patched = spdlog_patch.patch_bundled_format_h(original.decode("utf-8")).encode(
        "utf-8"
    )
    with _staged_header(header, patched, stage=spdlog):
        name = orig.build_wheel(wheel_directory, config_settings, metadata_directory)
    _slim_wheel(Path(wheel_directory) / name)
    return name
