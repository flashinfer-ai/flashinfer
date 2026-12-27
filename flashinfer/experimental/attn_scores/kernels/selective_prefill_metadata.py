# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Per-layer numerical validation and causal bounds for single-request prefill."""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass.utils.smem_allocator import SmemAllocator


class SelectivePrefillMetadata:
    """Validate the active prefix before publishing row bounds.
    Validation launches normally so all input bounds are ready. With PDL, publication
    may preload those bounds but must wait before reading flags or updating outputs.
    """

    packed = False
    uniform_weights = False

    def __init__(
        self,
        heads,
        qwen,
        fast,
        block_scaled,
        check_ctas=256,
        top_k=512,
        pdl=True,
        uniform_weights=False,
        early_sampler=False,
    ):
        self.top_k = top_k
        self.heads = heads
        self.qwen = qwen
        self.fast = fast
        self.block_scaled = block_scaled
        if uniform_weights:
            self.uniform_weights = True
        self.early_sampler = early_sampler or uniform_weights
        self.check = qwen or (fast and not uniform_weights)
        self.check_ctas = check_ctas
        # Without validate there is no predecessor in this module to depend on.
        self.pdl = self.check and bool(pdl)

    @cute.jit
    def __call__(
        self,
        weights: cute.Tensor,
        scales: cute.Tensor,
        q_scales: cute.Tensor,
        active: cute.Tensor,
        physical_kv: cute.Tensor,
        row_ends: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        score_ends: cute.Tensor,
        flags: cute.Tensor,
        error: cute.Tensor,
        step_error: cute.Tensor,
        key_extent: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.check):
            # Not a dependent launch (see the class docstring): publish relies on it.
            self.validate(
                weights, scales, q_scales, active, physical_kv, flags, key_extent
            ).launch(
                grid=(self.check_ctas, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=False,
            )
        self.publish(
            active,
            physical_kv,
            row_ends,
            starts,
            ends,
            score_ends,
            flags,
            error,
            step_error,
            key_extent,
        ).launch(
            grid=(cute.ceil_div(ends.shape[0], 32), 1, 1),
            block=(32, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def validate(
        self,
        weights: cute.Tensor,
        scales: cute.Tensor,
        q_scales: cute.Tensor,
        active: cute.Tensor,
        physical_kv: cute.Tensor,
        flags: cute.Tensor,
        key_extent=None,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        warp = tid // 32
        if cutlass.const_expr(self.packed):
            request, block, _ = cute.arch.block_idx()
        else:
            block, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        bad = cutlass.Int32(0)
        # Eight warps per CTA cover live weights/scales without the long
        # strided loop of a single-warp CTA. Publish one flag per CTA.
        index = block * 256 + tid
        if cutlass.const_expr(self.packed):
            weight_base = cutlass.Int64(active[request]) * self.heads
            live_weights = (active[request + 1] - active[request]) * self.heads
            key_base = physical_kv[request]
            live_keys = physical_kv[request + 1] - key_base
        else:
            weight_base = key_base = 0
            live_weights = active[0] * self.heads
            live_keys = physical_kv[1]
            if cutlass.const_expr(key_extent is not None):
                live_keys = min(live_keys, key_extent)
        if cutlass.const_expr(not self.uniform_weights):
            while index < live_weights:
                w = weights[weight_base + index]
                if cutlass.const_expr(self.qwen):
                    # Compare against the representable input constant. The DSL
                    # can fold a BF16/FP16 -> FP32 constant cast before rounding it.
                    expected = (
                        181 / 2048
                        if cutlass.const_expr(
                            weights.element_type in (cutlass.BFloat16, cutlass.Float16)
                        )
                        else 128**-0.5
                    )
                    good = cutlass.Float32(w) == cutlass.Float32(expected)
                else:
                    magnitude = abs(w)
                    good = (
                        (magnitude == 0) | (magnitude >= cutlass.Float32(2**-125))
                    ) & (magnitude < cutlass.Float32(float("inf")))
                bad = bad | cutlass.Int32(not good)
                if cutlass.const_expr(self.fast and self.block_scaled):
                    bits = cutlass.Uint32(q_scales[weight_base + index])
                    for shift in cutlass.range_constexpr(4):
                        bad = bad | cutlass.Int32(((bits >> (shift * 8)) & 255) > 159)
                index += self.check_ctas * 256
        if cutlass.const_expr(
            (self.qwen and not self.block_scaled) or (self.fast and self.block_scaled)
        ):
            index = block * 256 + tid
            while index < live_keys:
                if cutlass.const_expr(self.block_scaled):
                    bits = cutlass.Uint32(scales[key_base + index])
                    for shift in cutlass.range_constexpr(4):
                        bad = bad | cutlass.Int32(((bits >> (shift * 8)) & 255) > 159)
                else:
                    bad = bad | cutlass.Int32(
                        scales[key_base + index] != cutlass.Float32(1)
                    )
                index += self.check_ctas * 256
        bad = cute.arch.warp_redux_sync(bad, "max")
        warp_flags = SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout(8), byte_alignment=4
        )
        if lane == 0:
            warp_flags[warp] = bad
        cute.arch.barrier()
        if warp == 0:
            bad = cutlass.Int32(0)
            if lane < 8:
                bad = warp_flags[lane]
            bad = cute.arch.warp_redux_sync(bad, "max")
            if lane == 0:
                if cutlass.const_expr(self.packed):
                    flags[cutlass.Int64(request) * self.check_ctas + block] = bad
                else:
                    flags[block] = bad

    @cute.kernel
    def publish(
        self,
        active: cute.Tensor,
        physical_kv: cute.Tensor,
        row_ends: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        score_ends: cute.Tensor,
        flags: cute.Tensor,
        error: cute.Tensor,
        step_error: cute.Tensor,
        key_extent: cutlass.Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pdl):
            # Wait before reading validation flags or reusing row outputs still owned by K4.
            if cutlass.const_expr(self.early_sampler):
                # SASS: let K1 set up before the validation acquire. Its own
                # dependency wait still orders reads of the published bounds.
                cute.arch.griddepcontrol_launch_dependents()
            pre_row = block * 32 + lane
            pre_live = active[0]
            pre_end = cutlass.Int32(0)
            if pre_row < ends.shape[0]:
                pre_end = cutlass.Int32(row_ends[min(pre_row, max(pre_live - 1, 0))])
            cute.arch.griddepcontrol_wait()
        bad = cutlass.Int32(0)
        if cutlass.const_expr(self.check):
            for offset in cutlass.range_constexpr(cute.ceil_div(self.check_ctas, 32)):
                index = offset * 32 + lane
                if index < self.check_ctas:
                    bad = bad | flags[index]
            bad = cute.arch.warp_redux_sync(bad, "max")
        capacity_bad = cutlass.Int32(physical_kv[active[1]] > key_extent)
        numerical_bad = bad
        bad = bad | capacity_bad
        row = block * 32 + lane
        if row < ends.shape[0]:
            if cutlass.const_expr(self.pdl):
                live = pre_live
                end = pre_end
            else:
                live = active[0]
                end = row_ends[min(row, max(live - 1, 0))]
            starts[row] = cutlass.Int32(0) if row < live or bad != 0 else end
            bound = end if bad == 0 else cutlass.Int32(0)
            ends[row] = bound
            start = cutlass.Int32(0) if row < live or bad != 0 else end
            # K3 emits all keys directly for these rows. K1/K2 see an empty
            # scoring interval, while K3/K4 retain the original valid bounds.
            score_ends[row] = bound if bound - start > self.top_k else start
        if block == 0 and lane == 0 and numerical_bad != 0:
            cute.arch.atomic_or(
                error.iterator.llvm_ptr, cutlass.Int32(16), sem="relaxed", scope="gpu"
            )
        if block == 0 and lane == 0 and capacity_bad != 0:
            cute.arch.atomic_or(
                step_error.iterator.llvm_ptr,
                cutlass.Int32(4),
                sem="relaxed",
                scope="gpu",
            )


class PackedPrefillValidation(SelectivePrefillMetadata):
    """Validate all request ranges before their scoring workspaces are populated."""

    packed = True

    @cute.jit
    def __call__(self, args, stream: cuda.CUstream):
        self.validate(*args).launch(
            grid=(args[3].shape[0] - 1, self.check_ctas, 1),
            block=(256, 1, 1),
            stream=stream,
        )
