"""Dedicated communication CTAs: the split's warp branches and SMEM placement, as part of a token-comm component."""

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32

from ...helpers.smem_workspace import SmemWorkspace


class CtaSplitMixin:
    """What a token-comm component does on a communication CTA and on the CTA that carries standalone token-back.

    Device buffers and counters stay with the component's shared protocol. Each transfer operation initializes
    and drains its own asynchronous copies; the enclosing kernel performs the all-CTA reset.
    """

    # Standalone token-back runs on the compute CTAs instead of the communication CTAs.
    token_back_on_compute_ctas: bool = False
    # The dispatch warps take token-back work from the shared counter once their token-in is done.
    comm_cta_join_combine: bool = False

    def configure_cta_split(self, *, token_back_on_compute_ctas: bool, join_token_back: bool = False) -> None:
        """Fix the split's placement before any of its SMEM is declared."""
        self.token_back_on_compute_ctas = token_back_on_compute_ctas
        self.comm_cta_join_combine = join_token_back
        self._validate_cta_split()

    def _validate_cta_split(self) -> None:
        if self.token_back_mode != "standalone_warps":
            raise ValueError("Dedicated communication CTAs require standalone token-back warps.")
        if self.comm_cta_join_combine and not (
            self.token_back_on_compute_ctas
            and self.token_back_schedule_mode == "atomic_counter"
            and self.combine_stage_depth == 1
        ):
            raise ValueError(
                "Dispatch warps joining token-back need token_back_on_compute_ctas, the atomic_counter "
                "token-back schedule and a combine depth of one."
            )
        if not self.token_back_on_compute_ctas:
            dispatch_end = self.dispatch_warp_start + self.dispatch_warp_count
            combine_end = self.combine_warp_start + self.combine_warp_count
            if self.dispatch_warp_start < combine_end and self.combine_warp_start < dispatch_end:
                raise ValueError("Concurrent token-in and token-back warp intervals must not overlap.")

    def register_comm_cta_smem_regions(self, workspace: SmemWorkspace) -> None:
        """Declare a communication CTA's scratch independently of the fused placement."""
        self.register_comm_cta_token_in_smem(workspace)
        if not self.token_back_on_compute_ctas:
            self.register_split_token_back_smem(workspace)

    def register_comm_cta_token_in_smem(self, workspace: SmemWorkspace) -> None:
        """Declare input scratch for the dedicated dispatch warps."""
        workspace.register_mbarrier(
            self.token_in_mbarrier_region,
            self.dispatch_warp_count * self.dispatch_stage_depth,
        )
        workspace.register_tensor(
            self.expert_sizes_smem_region,
            cutlass.Int32,
            (self.experts_per_rank,),
            byte_alignment=16,
        )
        overlay = workspace.create_overlay("nvlink.token_comm.main_smem.transfer")
        self._register_token_in_staging(overlay.add_lifetime("token_in"))
        if self.comm_cta_join_combine and self.token_back_enabled:
            self._register_joined_token_back_smem(workspace)

    def _register_joined_token_back_smem(self, workspace: SmemWorkspace) -> None:
        """Token-back scratch of the dispatch warps: its own storage, so a warp switches while its neighbours pull."""
        workspace.register_mbarrier(self.token_back_mbarrier_region, self.dispatch_warp_count)
        back_overlay = workspace.create_overlay("nvlink.token_comm.main_smem.standalone_token_back")
        self._register_token_back_staging(back_overlay.add_lifetime("token_back"), rings=self.dispatch_warp_count)

    def register_split_token_back_smem(self, workspace: SmemWorkspace) -> None:
        """Declare output scratch on whichever CTA executes standalone token-back."""
        if not self.token_back_enabled:
            return
        workspace.register_mbarrier(
            self.token_back_mbarrier_region,
            self.combine_warp_count * self.combine_stage_depth,
        )
        staging = workspace.create_overlay("nvlink.token_comm.main_smem.standalone_token_back").add_lifetime(
            "token_back"
        )
        self._register_token_back_staging(staging)

    @cute.jit
    def run_comm_cta(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        """Run a communication CTA's warp groups without joining them before their drains."""
        thread_idx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        if (warp_idx >= Int32(self.dispatch_warp_start)) & (
            warp_idx < Int32(self.dispatch_warp_start + self.dispatch_warp_count)
        ):
            self.token_in(smem_workspace, smem_base)
            if cutlass.const_expr(self.comm_cta_join_combine and self.token_back_enabled):
                self.token_back(smem_workspace, smem_base, self._dispatch_warp_idx)
        elif cutlass.const_expr(not self.token_back_on_compute_ctas):
            if (warp_idx >= Int32(self.combine_warp_start)) & (
                warp_idx < Int32(self.combine_warp_start + self.combine_warp_count)
            ):
                self.token_back(smem_workspace, smem_base)
