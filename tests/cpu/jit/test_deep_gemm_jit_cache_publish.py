# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of the DeepGEMM JIT cache publish/lookup race (no GPU, no nvcc)."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only
REPO_ROOT = Path(__file__).resolve().parents[3]
DEEP_GEMM = REPO_ROOT / "csrc/nv_internal/tensorrt_llm/deep_gemm"
STUBS = (
    "cuda.h",
    "cuda_runtime.h",
    "nvrtc.h",
    "scheduler.cuh",
    "tensorrt_llm/common/assert.h",
    "tensorrt_llm/common/cudaUtils.h",
    "tensorrt_llm/common/logger.h",
)
PRELUDE = r"""
#pragma once
#include <bits/stdc++.h>
#define __device__
#define __host__
typedef int CUresult; typedef struct CUlibrary_st* CUlibrary; typedef struct CUkernel_st* CUkernel;
#define CUDA_SUCCESS 0
extern "C" { const char* cuGetErrorString(CUresult, const char**); CUresult cuLibraryUnload(CUlibrary); CUresult cuLibraryLoadData(CUlibrary*, const void*, void*, void*, unsigned, void*, void*, unsigned); CUresult cuLibraryGetKernelCount(unsigned*, CUlibrary); CUresult cuLibraryEnumerateKernels(CUkernel*, unsigned, CUlibrary); CUresult cuKernelGetName(const char**, CUkernel); }
typedef int nvrtcResult; typedef struct _nvrtcProgram* nvrtcProgram;
#define NVRTC_SUCCESS 0
inline const char* nvrtcGetErrorString(...) { return "stub"; }
#define NV(name) inline nvrtcResult name(...) { return 1; }
NV(nvrtcCreateProgram) NV(nvrtcCompileProgram) NV(nvrtcGetProgramLogSize) NV(nvrtcGetProgramLog) NV(nvrtcDestroyProgram) NV(nvrtcGetCUBINSize) NV(nvrtcGetCUBIN)
namespace tensorrt_llm::common { int getSMVersion(); }
template <typename... Args> inline std::string dg_fmt(char const* f, Args... a) { if constexpr (sizeof...(Args) == 0) return f; char b[4096]; std::snprintf(b, sizeof(b), f, a...); return b; }
#define TLLM_THROW(...) throw std::runtime_error(dg_fmt(__VA_ARGS__))
template <typename... Args> inline void dg_log(char const* lv, char const* f, Args... a) { std::fprintf(stderr, "[TensorRT-LLM][%s] %s\n", lv, dg_fmt(f, a...).c_str()); }
#define TLLM_LOG_INFO(...) dg_log("INFO", __VA_ARGS__)
#define TLLM_LOG_ERROR(...) dg_log("ERROR", __VA_ARGS__)
#include "utils.cuh"
namespace deep_gemm { enum class GemmType { Normal, GroupedContiguous, GroupedMasked, GroupedWithOffset, StridedBatched }; }
"""
SRC = r"""
#ifdef SHIM
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sys/stat.h>
static int g_stat;
extern "C" int stat(const char* p, struct stat* b) {
  static auto real = (int(*)(const char*, struct stat*))dlsym(RTLD_NEXT, "stat");
  char const* fail = std::getenv("DG_STAT_FAIL");
  if (fail && p && std::strstr(p, "/cachebase/cache/") && std::strstr(p, "nvcc_kernel.cubin") && ++g_stat == std::atoi(fail)) {
    std::fprintf(stderr, "DG_STAT_INJECTED\n");
    errno = ENOENT;
    return -1;
  }
  return real(p, b);
}
extern "C" int rename(const char* a, const char* b) {
  static auto real = (int(*)(const char*, const char*))dlsym(RTLD_NEXT, "rename");
  char const* fail = std::getenv("DG_RENAME_FAIL");
  if (fail && b && std::strstr(b, fail)) {
    std::fprintf(stderr, "DG_RENAME_INJECTED\n");
    errno = EIO;
    return -1;
  }
  return real(a, b);
}
#else
#include "compiler.cuh"
struct CUlibrary_st {}; struct CUkernel_st {};
static CUlibrary_st g_lib; static CUkernel_st g_kernel; static int g_loads; static bool g_magic;
extern "C" {
const char* cuGetErrorString(CUresult, const char** m) { *m = "stub"; return nullptr; }
CUresult cuLibraryUnload(CUlibrary) { return CUDA_SUCCESS; }
CUresult cuLibraryLoadData(CUlibrary* l, const void* d, void*, void*, unsigned, void*, void*, unsigned) {
  ++g_loads; auto const* p = static_cast<unsigned char const*>(d);
  g_magic = p && std::memcmp(p, "DGCUBIN1", 8) == 0; *l = &g_lib; return CUDA_SUCCESS;
}
CUresult cuLibraryGetKernelCount(unsigned* n, CUlibrary) { *n = 1; return CUDA_SUCCESS; }
CUresult cuLibraryEnumerateKernels(CUkernel* k, unsigned, CUlibrary) { k[0] = &g_kernel; return CUDA_SUCCESS; }
CUresult cuKernelGetName(const char** n, CUkernel) { *n = "fp8_gemm_kernel"; return CUDA_SUCCESS; }
}
namespace tensorrt_llm::common { int getSMVersion() { return 90; } }
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  if (std::string(argv[1]) == "probe") {
    auto const dir = deep_gemm::jit::getCacheDir() / "probe";
    std::filesystem::create_directories(dir);
    { std::ofstream(dir / "nvcc_kernel.cubin") << "DGCUBIN1"; }
    bool const valid = deep_gemm::jit::Runtime::isPathValid(dir.string());
    std::printf("PROBE valid=%d\n", valid ? 1 : 0);
    return valid ? 5 : 0;
  }
  deep_gemm::jit::Compiler::setIncludeDirs({std::filesystem::path("/nonexistent")});
  auto const name = deep_gemm::jit::kernel_cache_name(256, 256, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
  std::filesystem::create_directories(deep_gemm::jit::getCacheDir() / name);
  try {
    auto* rt = deep_gemm::jit::getGlobalCompiler().build(256, 256, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal);
    if (rt->getKernel() == nullptr) return 3;
    auto* rt2 = deep_gemm::jit::getGlobalCompiler().build(256, 256, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal);
    if (!g_magic || g_loads != 1 || rt2 != rt) return 4;
    std::printf("OK %s\n", argv[1]);
    return 0;
  } catch (std::exception const& e) { std::printf("EXCEPTION: %s\n", e.what()); return 1; }
}
#endif
"""


def _gnu_cxx():
    for c in ("g++", "c++"):
        try:
            v = subprocess.run(
                [c, "--version"], capture_output=True, text=True, check=True
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        if "Free Software Foundation" in v:
            return c
    return None


@pytest.fixture(scope="module")
def dg(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("LD_PRELOAD shim is Linux-only")
    cxx = _gnu_cxx()
    if cxx is None:
        pytest.skip("needs GNU g++")
    root = tmp_path_factory.mktemp("deep_gemm_jit_cache")
    hdr, stub = root / "hdr", root / "stub"
    hdr.mkdir()
    for n in ("compiler.cuh", "runtime.cuh", "jit_utils.cuh", "utils.cuh"):
        shutil.copy(DEEP_GEMM / n, hdr / n)
    for n in STUBS:
        (stub / n).parent.mkdir(parents=True, exist_ok=True)
        (stub / n).write_text("#pragma once\n")
    (root / "prelude.h").write_text(PRELUDE)
    (root / "src.cpp").write_text(SRC)
    nvcc = root / "nvcc"
    nvcc.write_text(
        '#!/bin/sh\nout=\nwhile [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done\n[ -n "$out" ] || exit 4\nprintf \'DGCUBIN1%056d\' 0 > "$out"\n'
    )
    nvcc.chmod(0o755)
    common = [cxx, "-std=c++17", "-O1"]
    subprocess.run(
        common
        + [
            "-include",
            str(root / "prelude.h"),
            "-I",
            str(stub),
            "-I",
            str(hdr),
            str(root / "src.cpp"),
            "-o",
            str(root / "harness"),
        ],
        check=True,
        timeout=120,
    )
    subprocess.run(
        common
        + [
            "-shared",
            "-fPIC",
            "-DSHIM",
            str(root / "src.cpp"),
            "-o",
            str(root / "shim.so"),
            "-ldl",
        ],
        check=True,
        timeout=120,
    )
    return {"harness": root / "harness", "shim": root / "shim.so", "nvcc": nvcc}


def run_dg(dg, tmp_path, env_extra, arg="run"):
    cache = tmp_path / "cachebase"
    cache.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(
        TRTLLM_DG_CACHE_DIR=str(cache),
        TRTLLM_DG_NVCC_COMPILER=str(dg["nvcc"]),
        LD_PRELOAD=str(dg["shim"]),
        **env_extra,
    )
    return subprocess.run(
        [str(dg["harness"]), arg], env=env, capture_output=True, text=True, timeout=60
    )


def _stat_shim_supported():
    libc, version = platform.libc_ver()
    if libc != "glibc":
        return (
            False,
            f"stat shim supports glibc >= 2.33; found {libc or 'unknown libc'}",
        )
    try:
        major, minor = (int(part) for part in version.split(".")[:2])
    except ValueError:
        return False, f"stat shim supports glibc >= 2.33; cannot parse {version}"
    if (major, minor) < (2, 33):
        return False, f"stat shim supports glibc >= 2.33; glibc {version} calls __xstat"
    return True, ""


def test_publish_not_seen_by_lookup(dg, tmp_path):
    supported, reason = _stat_shim_supported()
    if not supported:
        pytest.skip(reason)
    probe = run_dg(dg, tmp_path, {"DG_STAT_FAIL": "1"}, arg="probe")
    assert "DG_STAT_INJECTED" in probe.stderr, probe.stdout + probe.stderr
    assert probe.returncode == 0, probe.stdout + probe.stderr
    assert "PROBE valid=0" in probe.stdout
    res = run_dg(dg, tmp_path, {"DG_STAT_FAIL": "2"})
    assert res.returncode == 0, res.stdout + res.stderr
    assert "OK" in res.stdout
    assert "Assertion failed" not in res.stderr


def test_rename_failure_uses_own_bytes(dg, tmp_path):
    res = run_dg(dg, tmp_path, {"DG_RENAME_FAIL": "nvcc_kernel.cubin"})
    assert res.stderr.count("DG_RENAME_INJECTED") == 1, res.stdout + res.stderr
    assert res.returncode == 0, res.stdout + res.stderr
    assert "OK" in res.stdout
    assert res.stderr.count("Warning: Failed to copy kernel files to cache") == 1
    assert "Assertion failed" not in res.stderr
