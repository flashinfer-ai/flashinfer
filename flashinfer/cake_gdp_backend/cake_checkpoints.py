# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Intermediate states from the regular dense FP32 GDP split program.

The regular recurrence writes complete prefix states. Long slow-decay
calls can seed several such recurrences in parallel.
"""

import array
import functools

import torch

from . import cake_build, cake_checkpoint_split, cake_jit
from .cake_zx_combined import _once, build_variant


@functools.lru_cache(maxsize=64)
def plan(arch, cu, total, heads, n, sm_count, interval, after):
    """Append packed checkpoint offsets to the guarded CSR item table."""
    bases = array.array("i")
    count = 0
    for start, end in zip(cu[:-1], cu[1:], strict=True):
        if not 0 <= start <= end <= total:
            raise ValueError(
                "checkpoint offsets must be nondecreasing and within the input"
            )
        bases.append(count)
        count += ((end - start) * n + (0 if after else interval - 1)) // interval

    record = cake_jit.prefill_v6_record_plan(
        cu,
        num_heads=heads,
        num_householder=n,
        sm_count=sm_count,
        arch=arch,
        total_tokens=total,
    )
    if not record.split:
        # A zero cut and span encode a full sequence in the split program.
        rows = tuple((s, h, 0, 0) for s in range(len(bases)) for h in range(heads))
        grid = min(sm_count, len(rows))
        offsets = tuple(i * len(rows) // grid for i in range(grid + 1))
        record = cake_jit.V6Plan(rows, True, grid, offsets)
    launch = cake_jit.v6_launch_of_plan(arch, record, cu)
    # Four words per item, grid+1 row offsets, sequence count and N+1 offsets.
    if len(launch.words) != 4 * (4 * launch.num_items + launch.grid + len(cu) + 2):
        raise ValueError("Unexpected GDP split table layout")
    return launch._replace(words=launch.words + bases.tobytes())


# Each lane holds two adjacent columns in two rows eight apart. Reuse
# the second state load, after publishing the operands of the next MMA
# and before applying decay. Offset views can be only scalar-aligned.
_STORE = """
__device__ __forceinline__ void save_gdp_half(
    checkpoint_t* dst, int row, int quad, const float* frag) {
    #pragma unroll
    for (int group = 0; group < 8; ++group) {
        int offset = row * 128 + group * 8 + quad * 2;
        if constexpr (vector_store) {
            *reinterpret_cast<float2*>(dst + offset) =
                make_float2(frag[4 * group], frag[4 * group + 1]);
            *reinterpret_cast<float2*>(dst + offset + 1024) =
                make_float2(frag[4 * group + 2], frag[4 * group + 3]);
        } else {
            dst[offset]        = checkpoint_t(frag[4 * group]);
            dst[offset + 1]    = checkpoint_t(frag[4 * group + 1]);
            dst[offset + 1024] = checkpoint_t(frag[4 * group + 2]);
            dst[offset + 1025] = checkpoint_t(frag[4 * group + 3]);
        }
    }
}
"""

# An outgoing snapshot at a cut belongs to the preceding item. An incoming
# snapshot there belongs to the next item. Never save warm-up or padding.
_PROLOGUE = """
                const int cp_base = items[4LL * num_items + num_bids + num_seqs + 3 + seq_1];
                const long long cp_steps = (long long)(end_1 - start_1) * num_hh;
                auto checkpoint_at = [&](int chunk) -> checkpoint_t* {
                    if (chunk < cut_1 + cp_after || chunk >= sp_wend_1 + cp_after ||
                        64LL * chunk >= cp_steps + cp_after || chunk % cp_stride != 0)
                        return nullptr;
                    long long row = cp_base + chunk / cp_stride - cp_after;
                    return checkpoints + (row * num_heads + head_1) * 8192LL;
                };
"""
_INCOMING = """
                    if (auto* dst = checkpoint_at(cstart_1 + c1)) {
                        save_gdp_half(dst, row_top1, lane_quad1, s0);
                        save_gdp_half(dst + 64, row_top1, lane_quad1, s1);
                    }
"""
_OUTGOING = """
                    auto* last_cp = cp_after ? checkpoint_at(cstart_1 + nch_1) : nullptr;
                    const bool save_final = owns_end_1 != 0 && (flags & 2) != 0 &&
                                            (!suffix || seq_1 == num_seqs - 1);
                    if (save_final || last_cp) {"""
_SAVE_LAST = """
                            if (last_cp)
                                save_gdp_half(last_cp + half2 * 64, row_top1, lane_quad1, fsr);
                            if (!save_final) continue;
"""

_BIND = """
  check_cuda_tensor(a_cp, "state_checkpoints");
  check_dtype(a_cp, DLDataType{CHECKPOINT_DTYPE, 1}, "state_checkpoints");
  check_contiguous(a_cp, "state_checkpoints");
  check_same_device(a_cp, a_Q, "state_checkpoints", "Q");
  TVM_FFI_ICHECK(a_cp_stride > 0 && a_cp_stride <= 2147483647LL / 64);
  TVM_FFI_ICHECK(a_cp_after == 0 || a_cp_after == 1);
  const int64_t bound = a_total_tokens * a_num_householder / (64 * a_cp_stride)
                          + (a_cp_after ? 0 : a_num_seqs);
  TVM_FFI_ICHECK(a_cp.ndim() == 4 && a_cp.size(0) >= bound && a_cp.size(1) == a_num_heads
                 && a_cp.size(2) == 64 && a_cp.size(3) == 128);
  TVM_FFI_ICHECK(a_items.ndim() == 1 &&
                 a_items.size(0) >= 4 * a_num_items + grid_x + 2 * a_num_seqs + 3);
  void* v_cp = DataPtr(a_cp);
  int32_t v_cp_stride = a_cp_stride, v_cp_after = a_cp_after;
"""


def _render(source, binding, dtype, vector_store):
    """Specialize only verified exports with the expected state load sites."""
    ctype, dltype = {
        torch.float32: ("float", "kDLFloat, 32"),
        torch.bfloat16: ("__nv_bfloat16", "kDLBfloat, 16"),
        torch.float16: ("__half", "kDLFloat, 16"),
    }[dtype]
    extra = f", {ctype}* __restrict__ checkpoints, int cp_stride, int cp_after"
    types = f"using checkpoint_t = {ctype};\nconstexpr bool vector_store = {int(vector_store)};\n"
    source = _once(source, 'extern "C" {', types + _STORE + '\nextern "C" {')
    source = _once(source, "int num_seqs)\n{", "int num_seqs" + extra + ")\n{")
    # For seeded pieces, check the caller's original offsets before using
    # the static piece offsets from the plan. The regular launch signals
    # a stale plan. Only the last piece writes the caller's final state.
    anchor = "const int tid = threadIdx.x;"
    source = _once(
        source,
        anchor,
        anchor
        + f"""
    const bool suffix = (flags & {cake_checkpoint_split._SUFFIX}) != 0;
    if (suffix) {{
        if (reinterpret_cast<unsigned int*>(tmap_ws)[gridDim.x * 32] !=
                ((flags & {cake_checkpoint_split._SINGLE}) ? 2 : 1) ||
            cu_seqlens[0] != 0 || cu_seqlens[1] != total_tokens) return;
        cu_seqlens = items + 4 * num_items + gridDim.x + 2;
    }}
""",
    )
    source = _once(
        source,
        "long long fs_top = head_off1 +",
        "long long fs_top = (suffix ? (long long)head_1 * 8192 : head_off1) +",
    )
    anchor = "int wstart_1 = cut_1;"
    source = _once(source, anchor, anchor + _PROLOGUE)
    anchor = "                    float gamma1 = approx_exp2(cs63);"
    source = _once(source, anchor, _INCOMING + anchor)
    # Reuse the last TMEM load even without output_final_state. The initial
    # state overwrite handshake applies only to the ordinary final store.
    anchor = 'asm volatile("tcgen05.fence::after_thread_sync;");'
    source = _once(
        source,
        anchor + "\n                    if (owns_end_1 != 0 && (flags & 2) != 0) {",
        anchor + _OUTGOING,
    )
    handshake = "if (wstart_1 != 0 && (flags & 1) != 0)"
    if source.count(handshake) != 2:
        raise ValueError("Unexpected GDP final state handshake")
    source = source.replace(
        handshake, "if (save_final && wstart_1 != 0 && (flags & 1) != 0)"
    )
    anchor = "                            #pragma unroll\n                            for (int group2 = 0;"
    source = _once(source, anchor, _SAVE_LAST + anchor)
    binding = _once(binding, "int num_seqs);", "int num_seqs" + extra + ");")
    binding = _once(
        binding,
        "int64_t a_num_seqs, int64_t grid_x",
        "int64_t a_num_seqs, TensorView a_cp, int64_t a_cp_stride, int64_t a_cp_after, int64_t grid_x",
    )
    anchor = "  void* kernel_args[] = {"
    binding = _once(binding, anchor, _BIND.replace("CHECKPOINT_DTYPE", dltype) + anchor)
    binding = _once(
        binding, "&v_num_seqs};", "&v_num_seqs, &v_cp, &v_cp_stride, &v_cp_after};"
    )
    return source, binding


@functools.cache
def _module(name, arch, dtype, vector_store):
    entry = cake_build.libraries_by_name()[f"{name}_{arch}"]
    kernel, binding = cake_build._verified_sources(entry)
    bodies = _render(kernel.read_text(), binding.read_text(), dtype, vector_store)
    bodies = tuple(text.replace(name, name + "_checkpoints") for text in bodies)
    return build_variant("checkpoints", arch, bodies, binding, entry)


def run(
    arch,
    launch,
    values,
    checkpoints,
    interval,
    after,
    device_index,
    stream,
    sm_count,
    cu,
):
    # Specialize on alignment once, outside the hot recurrence.
    aligned = checkpoints.data_ptr() % 8 == 0
    vector_store = checkpoints.dtype == torch.float32 and aligned
    entry = _module(launch.name, arch, checkpoints.dtype, vector_store).run

    def regular(plan, operands):
        args = [
            operands[key] for axis, key in cake_jit._arg_plan(plan.name) if axis < 0
        ]
        with cake_jit.tvm_ffi.use_raw_stream(
            cake_jit.ffi_cuda_device(device_index), stream
        ):
            entry(*args, checkpoints, interval // 64, int(after), plan.grid, 1, 1)

    total = values["total_tokens"]
    if (
        (arch, sm_count) in cake_checkpoint_split._LAYOUT
        and values["num_heads"] == 40
        and 8192 <= total <= 262144
        and cu == (0, total)
        and interval == 192
        and after
        and vector_store
        and checkpoints.data_ptr() % 128 == 0
    ):
        return cake_checkpoint_split.run(
            arch, sm_count, launch, values, checkpoints, device_index, stream, regular
        )
    regular(launch, values)
