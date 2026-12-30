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

SM107a long-prefill specialization of the two gated V6 launches.

Both programs have 384 threads per CTA and the same tensor map encodings.
After the probe, all CTAs take the same branch. The split branch ignores
excess CTAs and reads its own CSR offsets. The exact branch uses the full
grid. Each program keeps its own plan guard and its complete TMEM lifetime.
"""

import array
import functools
import hashlib
import re

from . import cake_build

SPLIT = "cake_gdp_09bb00edd78db7943b84"
EXACT = "cake_gdp_23c5a451c4db0d5dddff"


def _once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected GDP export near {old[:64]!r}")
    return text.replace(old, new)


def _body(source, end_args):
    start = end_args + ")\n{"
    stop = '\n}\n\n} // extern "C"'
    if source.count(start) != 1 or source.count(stop) != 1:
        raise ValueError("Unexpected GDP kernel signature or terminator")
    header, rest = source.split(start)
    body, end = rest.split(stop)
    return header + end_args, body, stop + end


def _render(split, exact, binding):
    # These exports have no separate device functions for the warp programs.
    # Reuse their verified bodies, including the shared memory layouts, without
    # a second checked-in copy of the generated CUDA.
    prefix, slow, end = _body(exact, "int tcap")
    _, fast, _ = _body(split, "int num_seqs")
    fast = _once(
        fast, "const int num_bids = gridDim.x;", "const int num_bids = c_grid;"
    )
    # A regular stream launch here already depends on the probe.
    fast = _once(fast, 'asm volatile("griddepcontrol.wait;" ::: "memory");', "")
    slow = _once(
        slow,
        """    if (reinterpret_cast<unsigned int*>(tmap_ws)[(long long)num_bids * 32ll] == 0) {
        return;
    }""",
        "",
    )
    # Barrier offset macros in the two exports can have different definitions.
    undef = "\n".join(
        "#undef " + m for m in re.findall(r"^ +#define (\w+)", slow, re.M)
    )
    extra = ", int* __restrict__ c_items, int c_count, int c_grid, int c_flags"
    source = (
        prefix
        + extra
        + """)
{
    if (reinterpret_cast<unsigned int*>(tmap_ws)[(long long)gridDim.x * 32ll] != 0) {
"""
        + slow
        + "\n"
        + undef
        + """
    } else {
        if (blockIdx.x >= c_grid) return;
        int* items = c_items;
        int num_items = c_count;
        int flags = c_flags;
"""
        + fast
        + "\n    }"
        + end
    )
    binding = _once(binding, "int tcap);", "int tcap" + extra + ");")
    binding = _once(
        binding,
        "int64_t a_tcap, int64_t grid_x",
        "int64_t a_tcap, TensorView a_citems, int64_t a_ccount, "
        "int64_t a_cgrid, int64_t a_cflags, int64_t grid_x",
    )
    binding = _once(
        binding,
        "  void* kernel_args[] = {",
        """  check_cuda_tensor(a_citems, "c_items");
  check_dtype(a_citems, DLDataType{kDLInt, 32, 1}, "c_items");
  check_contiguous(a_citems, "c_items");
  check_same_device(a_citems, a_Q, "c_items", "Q");
  TVM_FFI_ICHECK(a_cgrid > 0 && a_cgrid <= grid_x);
  TVM_FFI_ICHECK(a_ccount > 0 && a_ccount <= 2147483647LL);
  TVM_FFI_ICHECK(a_citems.ndim() == 1 && a_citems.size(0) >= 4*a_ccount + a_cgrid + 4);
  void* v_citems = DataPtr(a_citems);
  int32_t v_ccount = a_ccount, v_cgrid = a_cgrid, v_cflags = a_cflags;
  void* kernel_args[] = {""",
    )
    binding = _once(
        binding, "&v_tcap};", "&v_tcap, &v_citems, &v_ccount, &v_cgrid, &v_cflags};"
    )
    return source, binding


@functools.cache
def module():
    arch = "sm_107a"
    libs = cake_build.libraries_by_name()
    split = libs[f"{SPLIT}_{arch}"]
    exact = libs[f"{EXACT}_{arch}"]
    source, _ = cake_build._verified_sources(split)
    kernel, binding = cake_build._verified_sources(exact)
    bodies = _render(source.read_text(), kernel.read_text(), binding.read_text())
    return build_variant("combined", arch, bodies, binding, exact, split)


def build_variant(kind, arch, bodies, binding, exact, *dependencies):
    """Build a specialization with the source program's toolchain and flags."""
    from ..jit.env import FLASHINFER_GEN_SRC_DIR
    from ..jit.utils import write_if_different

    gen_jit_spec, version = cake_build._jit_toolchain(exact["name"])
    cuda = cake_build._local_cuda_version(version)
    if not all(cake_build._toolkit_builds(e, cuda) for e in (*dependencies, exact)):
        raise RuntimeError(f"The {arch} GDP programs need a newer CUDA toolkit")
    manifest = cake_build.manifest()
    flags = [
        *manifest["arch_flags"][arch],
        *exact["nvcc_flags"],
        *cake_build._conditional_flags(exact["nvcc_flags_if"], cuda),
    ]
    digest = hashlib.sha256()
    for part in (*bodies, *flags):
        digest.update(part.encode())
        digest.update(b"\0")
    name = f"cake_gdp_{kind}_{arch}_{digest.hexdigest()[:20]}"
    root = FLASHINFER_GEN_SRC_DIR / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [root / "kernel.cu", root / "binding.cu"]
    for path, text in zip(paths, bodies, strict=True):
        write_if_different(path, text)
    return gen_jit_spec(
        name,
        paths,
        extra_cuda_cflags=flags,
        extra_ldflags=list(manifest["common"]["link_flags"]),
        extra_include_paths=[binding.parent],
        use_fast_math=False,
    ).build_and_load()


def launcher(make, probe, probe_args, record, own):
    """Pack a probe and a combined program into the native launcher."""
    args = []
    for kind, param in record["arg_plan"]:
        if kind == "grid":
            break
        field = record["logical"][param]
        args.append(own.get(field, field))
    # Both branches share the tensor-map workspace. Only the regular split
    # needs the split workspace. The exact program uses its own tile buffers.
    args[args.index("@zx_split")] = "@c_split"
    args.extend(("@c_items", "@c_num_items", "@c_grid", "@c_flags"))
    args.extend(("@zx_grid", "@one", "@one"))
    program = module().run
    pair = make(
        probe,
        array.array("i", [0, *range(probe_args)]).tobytes(),
        program,
        array.array("i", [0, *range(probe_args, probe_args + len(args))]).tobytes(),
        program,
        b"",
    )
    return pair, tuple(args)
