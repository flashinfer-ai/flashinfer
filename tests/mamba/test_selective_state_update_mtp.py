"""
Multi-Token Prediction (MTP) tests for selective_state_update.

These tests verify the selective_state_update kernel works correctly with
multi-token inputs (batch, T, nheads, dim) for speculative decoding scenarios.
"""

import numpy as np
import pytest
import torch

import flashinfer
from flashinfer.utils import is_cvt_rs_supported, is_sm100a_supported

_requires_sm100 = pytest.mark.skipif(
    not is_sm100a_supported(torch.device("cuda")),
    reason="Vertical/horizontal MTP kernel requires SM100+ (Blackwell)",
)

from .triton_reference.selective_state_update import selective_state_update_triton
from .utils import create_test_inputs, clone_preserving_strides


# Base combination: batch=64, nheads=64, dim=64, dstate=128, cache_steps=4,
#                   state_dtype=bf16, weight_dtype=f32, use_out_tensor=True
# Each additional row varies exactly one parameter from the base.
# fmt: off
_BASE_PARAMS = (
    # (batch, nheads, dim, dstate, cache_steps, state_dtype,        weight_dtype,   use_out_tensor)
    (  64,    64,     64,  128,    4,           torch.bfloat16,     torch.float32,  True ),  # base
    (   1,    64,     64,  128,    4,           torch.bfloat16,     torch.float32,  True ),  # batch=1
    (   4,    64,     64,  128,    4,           torch.bfloat16,     torch.float32,  True ),  # batch=4
    (  64,     8,     64,  128,    4,           torch.bfloat16,     torch.float32,  True ),  # nheads=8
    (  64,    64,    128,  128,    4,           torch.bfloat16,     torch.float32,  True ),  # dim=128
    (  64,    64,     80,  128,    4,           torch.bfloat16,     torch.float32,  True ),  # dim=80
    (  64,    64,     96,  128,    4,           torch.bfloat16,     torch.float32,  True ),  # dim=96
    (   1,    64,     96,  128,    4,           torch.bfloat16,     torch.float32,  True ),  # batch=1, dim=96: 48 rows per CTA
    (  64,    64,    288,  128,    4,           torch.bfloat16,     torch.float32,  True ),  # dim=288
    (  64,    64,     64,   64,    4,           torch.bfloat16,     torch.float32,  True ),  # dstate=64
    (  64,    64,     64,   96,    4,           torch.bfloat16,     torch.float32,  True ),  # dstate=96
    (  64,    64,     64,  128,    1,           torch.bfloat16,     torch.float32,  True ),  # cache_steps=1
    (  64,    64,     64,  128,    8,           torch.bfloat16,     torch.float32,  True ),  # cache_steps=8
    (  64,    64,     64,  128,    4,           torch.float32,      torch.float32,  True ),  # state_dtype=f32
    (  64,    64,     64,  128,    4,           torch.float16,      torch.float32,  True ),  # state_dtype=f16
    (  64,    64,     64,  128,    4,           torch.bfloat16,     torch.float32,  False),  # use_out_tensor=False
)
# fmt: on


def _skip_unsupported_dim(algorithm, dim):
    """Skip head dims that the vertical and horizontal MTP kernels do not support."""
    # Vertical needs dim divisible by warpSize (32); horizontal by TMA_STATE_ROWS (32).
    if algorithm in ("vertical", "horizontal") and dim % 32 != 0:
        pytest.skip(f"{algorithm} kernel requires dim divisible by 32, got {dim}")
    # Both load a whole head as one TMA box, which holds at most 256 elements per dimension.
    if algorithm in ("vertical", "horizontal") and dim > 256:
        pytest.skip(f"{algorithm} kernel requires dim <= 256, got {dim}")


class TestSelectiveStateUpdateMTP:
    """Test class for multi-token selective state update kernels."""

    # Test configuration
    ATOL = 1e-3
    RTOL = 1e-2
    NGROUPS = 8
    INPUT_DTYPE = torch.bfloat16
    MATRIX_A_DTYPE = torch.float32

    @pytest.fixture(
        autouse=True,
        params=[
            "simple",
            pytest.param("vertical", marks=_requires_sm100),
            pytest.param("horizontal", marks=_requires_sm100),
        ],
    )
    def _algorithm(self, request):
        self._algo = request.param

    def make_inputs(
        self, batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
    ):
        """Create test inputs for given parameters."""
        return create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            self.NGROUPS,
            self.INPUT_DTYPE,
            weight_dtype=weight_dtype,
            matrixA_dtype=self.MATRIX_A_DTYPE,
            state_dtype=state_dtype,
            generate_z=False,
            generate_intermediate_states_buffer=False,
            cache_steps=cache_steps,
            seed=0,
        )

    def make_reference_output(self, inputs):
        """Compute reference output using triton implementation."""
        state_ref = clone_preserving_strides(inputs["state_cache"])
        y_ref = selective_state_update_triton(
            state_ref,
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
        )
        return y_ref, state_ref

    def run_kernel(self, inputs, out=None, disable_state_update=False):
        """Run the flashinfer kernel and return output."""
        return flashinfer.mamba.selective_state_update(
            inputs["state_cache"],
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            out=out,
            disable_state_update=disable_state_update,
            algorithm=self._algo,
        )

    def assert_outputs_match(self, y_ref, y_test, msg_prefix=""):
        """Assert outputs match with detailed error reporting."""
        outputs_match = torch.allclose(y_ref, y_test, atol=self.ATOL, rtol=self.RTOL)

        if outputs_match:
            print(
                f"✓ {msg_prefix}Outputs match within tolerance (atol={self.ATOL}, rtol={self.RTOL})"
            )
        else:
            print(
                f"✗ {msg_prefix}Outputs do NOT match within tolerance (atol={self.ATOL}, rtol={self.RTOL})"
            )
            self._print_mismatch_details(y_ref, y_test, "output")

        assert outputs_match

    def assert_states_match(self, state_ref, state_test, slot_idx, msg_prefix=""):
        """Assert states match with detailed error reporting."""
        state_ref_batch = state_ref[slot_idx]
        state_test_batch = state_test[slot_idx]
        states_match = torch.allclose(
            state_ref_batch, state_test_batch, atol=self.ATOL, rtol=self.RTOL
        )

        if states_match:
            print(
                f"✓ {msg_prefix}States match within tolerance (atol={self.ATOL}, rtol={self.RTOL})"
            )
        else:
            print(
                f"✗ {msg_prefix}States do NOT match within tolerance (atol={self.ATOL}, rtol={self.RTOL})"
            )
            self._print_mismatch_details(state_ref_batch, state_test_batch, "state")

        assert states_match

    def _print_mismatch_details(self, ref, test, name):
        """Print detailed mismatch analysis."""
        ref_np = ref.detach().cpu().float().numpy()
        test_np = test.detach().cpu().float().numpy()

        mismatch_mask = ~np.isclose(ref_np, test_np, atol=self.ATOL, rtol=self.RTOL)
        num_mismatches = np.sum(mismatch_mask)
        total_elements = ref_np.size

        print(f"\nDetailed {name} mismatch analysis:")
        print(
            f"Number of mismatched elements: {num_mismatches} / {total_elements} "
            f"({100 * num_mismatches / total_elements:.2f}%)"
        )

        mismatch_indices = np.argwhere(mismatch_mask)
        print(f"First few {name} mismatch locations (up to 10):")
        for idx in mismatch_indices[:10]:
            idx_tuple = tuple(int(i) for i in idx)
            ref_val = ref_np[idx_tuple]
            test_val = test_np[idx_tuple]
            diff = abs(ref_val - test_val)
            rel_diff = diff / (abs(ref_val) + 1e-8)
            print(
                f"  Index {idx_tuple}: ref={ref_val:.6f}, test={test_val:.6f}, "
                f"diff={diff:.6e}, rel_diff={rel_diff:.6e}"
            )

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        _BASE_PARAMS,
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        """Test that kernel output matches reference within tolerance."""
        _skip_unsupported_dim(self._algo, dim)
        inputs = self.make_inputs(
            batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
        )
        y_ref, state_ref = self.make_reference_output(inputs)

        # Prepare output tensor if requested
        if use_out_tensor:
            # Start from NaN, so an element that the kernel does not write fails the check.
            out = torch.full_like(inputs["x"], float("nan"))
        else:
            out = None

        y_test = self.run_kernel(inputs, out=out)

        # Verify output tensor identity if provided
        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr(), (
                "Returned tensor should be the same object as the provided output tensor"
            )

        prefix = f"[{self._algo}] "
        self.assert_states_match(
            state_ref, inputs["state_cache"], inputs["slot_idx"], msg_prefix=prefix
        )
        self.assert_outputs_match(y_ref, y_test, msg_prefix=prefix)


class TestSelectiveStateUpdateMTPPadSlots(TestSelectiveStateUpdateMTP):
    """Test that pad slots produce correct output (zero state, valid B/C/x).

    When a batch entry maps to pad_slot_id, the kernel should treat the state as
    zero but still load B/C/x and compute y = D * x (since dA * 0 + dB * x with
    zero initial state reduces through the recurrence).  The state for pad slots
    must not be written back.
    """

    PAD_SLOT_ID = 99

    def make_inputs(
        self, batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
    ):
        inputs = super().make_inputs(
            batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
        )
        # Mark ~25% of batch entries as pad slots
        num_pad = max(1, batch // 4)
        pad_indices = torch.randperm(batch)[:num_pad]
        inputs["slot_idx"][pad_indices] = self.PAD_SLOT_ID
        inputs["pad_indices"] = pad_indices
        return inputs

    def make_reference_output(self, inputs):
        state_ref = clone_preserving_strides(inputs["state_cache"])
        y_ref = selective_state_update_triton(
            state_ref,
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=self.PAD_SLOT_ID,
        )
        return y_ref, state_ref

    def run_kernel(self, inputs, out=None, disable_state_update=False):
        return flashinfer.mamba.selective_state_update(
            inputs["state_cache"],
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=self.PAD_SLOT_ID,
            out=out,
            disable_state_update=disable_state_update,
            algorithm=self._algo,
        )


class TestSelectiveStateUpdateMTPWithZ(TestSelectiveStateUpdateMTP):
    """Test multi-token selective_state_update with z tensor (gating)."""

    def make_inputs(
        self, batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
    ):
        """Create test inputs with z tensor."""
        return create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            self.NGROUPS,
            self.INPUT_DTYPE,
            weight_dtype=weight_dtype,
            matrixA_dtype=self.MATRIX_A_DTYPE,
            state_dtype=state_dtype,
            generate_z=True,
            generate_intermediate_states_buffer=False,
            cache_steps=cache_steps,
            seed=0,
        )

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        [
            (64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True),
            # dim=80 runs the strided epilogue with z gating
            (64, 64, 80, 128, 4, torch.bfloat16, torch.float32, True),
        ],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        super().test_output_correctness(
            batch,
            nheads,
            dim,
            dstate,
            cache_steps,
            state_dtype,
            weight_dtype,
            use_out_tensor,
        )


class TestSelectiveStateUpdateMTPDisableStateUpdate(TestSelectiveStateUpdateMTP):
    """Test multi-token selective_state_update with disable_state_update=True."""

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        [(64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True)],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        """Test that kernel output matches reference but state is not updated."""
        inputs = self.make_inputs(
            batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
        )
        y_ref, _ = self.make_reference_output(inputs)

        # Save the initial state before running the kernel
        state_initial = inputs["state_cache"].clone()

        # Prepare output tensor if requested
        if use_out_tensor:
            out = torch.empty_like(inputs["x"])
        else:
            out = None

        y_test = self.run_kernel(inputs, out=out, disable_state_update=True)

        # Verify output tensor identity if provided
        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr(), (
                "Returned tensor should be the same object as the provided output tensor"
            )

        # Check that output is still correct
        self.assert_outputs_match(y_ref, y_test, msg_prefix="[disable_state_update] ")

        # Check that state was NOT updated (should remain the same as initial)
        state_after = inputs["state_cache"]
        state_unchanged = torch.allclose(
            state_initial, state_after, atol=1e-8, rtol=1e-8
        )

        if state_unchanged:
            print("✓ [disable_state_update] State cache was not modified (as expected)")
        else:
            print(
                "✗ [disable_state_update] State cache was modified (should remain unchanged!)"
            )
            # Show where state changed
            state_initial_np = state_initial.detach().cpu().float().numpy()
            state_after_np = state_after.detach().cpu().float().numpy()
            mismatch_mask = ~np.isclose(
                state_initial_np, state_after_np, atol=1e-8, rtol=1e-8
            )
            num_changed = np.sum(mismatch_mask)
            print(
                f"Number of changed state elements: {num_changed} / {state_initial_np.size}"
            )

        assert state_unchanged, (
            "State should not be updated when disable_state_update=True"
        )


class TestSelectiveStateUpdateMTPWithIntermediateStates(TestSelectiveStateUpdateMTP):
    """Test multi-token selective_state_update with intermediate states buffer."""

    def make_inputs(
        self, batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
    ):
        """Create test inputs with intermediate states buffer."""
        return create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            self.NGROUPS,
            self.INPUT_DTYPE,
            weight_dtype=weight_dtype,
            matrixA_dtype=self.MATRIX_A_DTYPE,
            state_dtype=state_dtype,
            generate_z=False,
            generate_intermediate_states_buffer=True,
            cache_steps=cache_steps,
            seed=0,
        )

    def make_reference_output(self, inputs, disable_state_update=True):
        """Compute reference output using triton implementation with intermediate states."""
        state_ref = clone_preserving_strides(inputs["state_cache"])
        intermediate_states_ref = inputs["intermediate_states_buffer"].clone()

        y_ref = selective_state_update_triton(
            state_ref,
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            disable_state_update=disable_state_update,
            intermediate_states_buffer=intermediate_states_ref,
            cache_steps=inputs["cache_steps"],
            intermediate_state_indices=inputs["intermediate_slot_idx"],
        )
        return y_ref, state_ref, intermediate_states_ref

    def run_kernel_with_intermediate_states(
        self, inputs, out=None, disable_state_update=True
    ):
        """Run the flashinfer kernel with intermediate states buffer."""
        return flashinfer.mamba.selective_state_update(
            inputs["state_cache"],
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            out=out,
            disable_state_update=disable_state_update,
            intermediate_states_buffer=inputs["intermediate_states_buffer"],
            intermediate_state_indices=inputs["intermediate_slot_idx"],
            cache_steps=inputs["cache_steps"],
            algorithm=self._algo,
        )

    # fmt: off
    _INTERMEDIATE_PARAMS = (
        # (batch, nheads, dim, dstate, cache_steps, state_dtype,    weight_dtype,   use_out_tensor)
        (  64,    64,     64,  128,    4,           torch.bfloat16, torch.float32,  True ),  # base bf16
        (  64,    64,     64,   64,    4,           torch.bfloat16, torch.float32,  True ),  # dstate=64
        (  64,    64,     64,  128,    2,           torch.bfloat16, torch.float32,  True ),  # cache_steps=2
        (  64,    64,     64,  128,    8,           torch.bfloat16, torch.float32,  True ),  # cache_steps=8
        (  64,    64,     64,  128,    4,           torch.bfloat16, torch.float32,  False),  # use_out_tensor=False
        (  64,    64,     64,  128,    4,           torch.float16,  torch.float32,  True ),  # state_dtype=f16
        (  64,    64,     64,  128,    4,           torch.float32,  torch.float32,  True ),  # state_dtype=f32
    )
    # fmt: on

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        _INTERMEDIATE_PARAMS,
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        """Test that kernel output matches and intermediate states are cached correctly."""
        inputs = self.make_inputs(
            batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
        )
        y_ref, _state_ref, intermediate_states_ref = self.make_reference_output(inputs)

        # Prepare output tensor if requested
        if use_out_tensor:
            out = torch.empty_like(inputs["x"])
        else:
            out = None

        y_test = self.run_kernel_with_intermediate_states(inputs, out=out)

        # Verify output tensor identity if provided
        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr(), (
                "Returned tensor should be the same object as the provided output tensor"
            )

        # Check output
        self.assert_outputs_match(y_ref, y_test, msg_prefix="[intermediate_states] ")

        # Check intermediate states were cached correctly
        cache_steps = inputs["cache_steps"]
        intermediate_states_test = inputs["intermediate_states_buffer"]

        for t in range(cache_steps):
            cached_state_ref = intermediate_states_ref[:, t, :, :, :]
            cached_state_test = intermediate_states_test[:, t, :, :, :]

            states_match = torch.allclose(
                cached_state_ref, cached_state_test, atol=self.ATOL, rtol=self.RTOL
            )

            max_diff = (cached_state_ref - cached_state_test).abs().max().item()
            if states_match:
                print(f"✓ Intermediate state {t} matches (max_diff={max_diff:.6e})")
            else:
                print(f"✗ Intermediate state {t} mismatch (max_diff={max_diff:.6e})")
                self._print_mismatch_details(
                    cached_state_ref, cached_state_test, f"intermediate_state_{t}"
                )

            assert states_match, f"Intermediate state at step {t} mismatch"

    @pytest.mark.parametrize("batch", [4, 64])
    @pytest.mark.parametrize(
        "state_dtype",
        [torch.bfloat16, torch.float16, torch.float32],
    )
    def test_updates_state_when_disable_state_update_false(self, batch, state_dtype):
        """Passing intermediate_states_buffer with disable_state_update=False must update both."""
        nheads, dim, dstate, cache_steps = 64, 64, 128, 4
        inputs = self.make_inputs(
            batch, nheads, dim, dstate, cache_steps, state_dtype, torch.float32
        )
        # Mark row 0 as padded to confirm padded rows do not write state or intermediate cache.
        pad_state_slot = inputs["slot_idx"][0].item()
        pad_islot = inputs["intermediate_slot_idx"][0].item()
        inputs["slot_idx"][0] = -1
        initial_state = inputs["state_cache"].clone()
        initial_intermediate = inputs["intermediate_states_buffer"].clone()

        y_ref, state_ref, intermediate_states_ref = self.make_reference_output(
            inputs, disable_state_update=False
        )
        y_test = self.run_kernel_with_intermediate_states(
            inputs, disable_state_update=False
        )

        valid_rows = slice(1, batch)
        valid_slots = inputs["slot_idx"][valid_rows]
        valid_islots = inputs["intermediate_slot_idx"][valid_rows]

        self.assert_outputs_match(
            y_ref[valid_rows], y_test[valid_rows], msg_prefix="[intermediate+state] "
        )
        self.assert_states_match(
            state_ref,
            inputs["state_cache"],
            valid_slots,
            msg_prefix="[intermediate+state] ",
        )
        assert not torch.equal(
            inputs["state_cache"][valid_slots], initial_state[valid_slots]
        ), "state_cache was not updated when disable_state_update=False"
        assert torch.equal(
            inputs["state_cache"][pad_state_slot], initial_state[pad_state_slot]
        ), "padded row unexpectedly modified state_cache"
        assert torch.equal(
            inputs["intermediate_states_buffer"][pad_islot],
            initial_intermediate[pad_islot],
        ), "padded row unexpectedly modified intermediate_states_buffer"
        assert torch.equal(
            inputs["state_cache"][valid_slots],
            inputs["intermediate_states_buffer"][valid_islots, -1],
        ), "final state_cache does not match last cached intermediate step"
        for t in range(cache_steps):
            assert torch.allclose(
                intermediate_states_ref[valid_islots, t],
                inputs["intermediate_states_buffer"][valid_islots, t],
                atol=self.ATOL,
                rtol=self.RTOL,
            ), f"Intermediate state at step {t} mismatch"


class TestSelectiveStateUpdateMTPNonContiguous(TestSelectiveStateUpdateMTP):
    """Test multi-token selective_state_update with non-contiguous state cache."""

    def make_inputs(
        self, batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
    ):
        """Create test inputs with non-contiguous state cache (2x batch stride)."""
        noncontiguous_batch_stride = 2 * nheads * dim * dstate

        return create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            self.NGROUPS,
            self.INPUT_DTYPE,
            weight_dtype=weight_dtype,
            matrixA_dtype=self.MATRIX_A_DTYPE,
            state_dtype=state_dtype,
            generate_z=False,
            generate_intermediate_states_buffer=False,
            state_cache_batch_stride=noncontiguous_batch_stride,
            cache_steps=cache_steps,
            seed=0,
        )

    def make_reference_output(self, inputs):
        """Compute reference output, preserving non-contiguous strides."""
        state_ref = clone_preserving_strides(inputs["state_cache"])
        y_ref = selective_state_update_triton(
            state_ref,
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
        )
        return y_ref, state_ref

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        [(64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True)],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        super().test_output_correctness(
            batch,
            nheads,
            dim,
            dstate,
            cache_steps,
            state_dtype,
            weight_dtype,
            use_out_tensor,
        )


class TestSelectiveStateUpdateMTPInt32Indices(TestSelectiveStateUpdateMTP):
    """Test multi-token selective_state_update with int32 state_batch_indices."""

    def run_kernel(self, inputs, out=None, disable_state_update=False):
        """Run the flashinfer kernel with int32 state_batch_indices."""
        # Cast slot_idx to int32
        slot_idx_int32 = inputs["slot_idx"].to(torch.int32)

        return flashinfer.mamba.selective_state_update(
            inputs["state_cache"],
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=slot_idx_int32,
            pad_slot_id=-1,
            out=out,
            disable_state_update=disable_state_update,
            algorithm=self._algo,
        )

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        [(64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True)],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        super().test_output_correctness(
            batch,
            nheads,
            dim,
            dstate,
            cache_steps,
            state_dtype,
            weight_dtype,
            use_out_tensor,
        )


class TestSelectiveStateUpdateMTPVariousNgroups(TestSelectiveStateUpdateMTP):
    """Test multi-token selective_state_update with various ngroups values."""

    # fmt: off
    _NGROUPS_PARAMS = (
        # (batch, nheads, dim, dstate, cache_steps, state_dtype,    weight_dtype,   use_out_tensor, ngroups)
        (  64,    64,     64,  128,    4,           torch.bfloat16, torch.float32,  True,           1),
        (  64,    64,     64,  128,    4,           torch.bfloat16, torch.float32,  True,           2),
        (  64,    64,     64,  128,    4,           torch.bfloat16, torch.float32,  True,           4),
        (  64,    64,     64,  128,    4,           torch.bfloat16, torch.float32,  True,           8),
    )
    # fmt: on

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor,ngroups",
        _NGROUPS_PARAMS,
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
        ngroups,
    ):
        """Test that kernel output matches reference within tolerance."""
        inputs = create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            ngroups,
            self.INPUT_DTYPE,
            weight_dtype=weight_dtype,
            matrixA_dtype=self.MATRIX_A_DTYPE,
            state_dtype=state_dtype,
            generate_z=False,
            generate_intermediate_states_buffer=False,
            cache_steps=cache_steps,
            seed=0,
        )
        y_ref, state_ref = self.make_reference_output(inputs)

        if use_out_tensor:
            out = torch.empty_like(inputs["x"])
        else:
            out = None

        y_test = self.run_kernel(inputs, out=out)

        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr(), (
                "Returned tensor should be the same object as the provided output tensor"
            )

        self.assert_outputs_match(y_ref, y_test)
        self.assert_states_match(state_ref, inputs["state_cache"], inputs["slot_idx"])


class TestSelectiveStateUpdateMTPLargeBatch(TestSelectiveStateUpdateMTP):
    """Test multi-token selective_state_update with larger batch sizes."""

    # fmt: off
    _LARGE_BATCH_PARAMS = (
        # (batch, nheads, dim, dstate, cache_steps, state_dtype,    weight_dtype,   use_out_tensor)
        (  16,    64,     64,  128,    4,           torch.bfloat16, torch.float32,  True ),  # batch=16
        ( 256,    64,     64,  128,    4,           torch.bfloat16, torch.float32,  True ),  # batch=256
    )
    # fmt: on

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        _LARGE_BATCH_PARAMS,
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        super().test_output_correctness(
            batch,
            nheads,
            dim,
            dstate,
            cache_steps,
            state_dtype,
            weight_dtype,
            use_out_tensor,
        )


# fmt: off
_INT16_MTP_PARAMS = (
    # (batch, nheads, dim, dstate, cache_steps, weight_dtype, use_out_tensor)
    (  64,    64,     64,  128,    4,           torch.float32,     True ),  # base
    (  64,    64,    128,  128,    4,           torch.float32,     True ),  # dim=128
    (  64,    64,     64,  128,    4,           torch.bfloat16,    True ),  # weight_dtype=bf16
)
# fmt: on


class TestSelectiveStateUpdateMTPInt16(TestSelectiveStateUpdateMTP):
    """Test multi-token selective_state_update with int16 quantized state and block scaling."""

    ATOL = 1e-1
    RTOL = 1e-2

    def make_inputs(
        self, batch, nheads, dim, dstate, cache_steps, _state_dtype, weight_dtype
    ):
        """Create test inputs with int16 state."""
        return create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            self.NGROUPS,
            self.INPUT_DTYPE,
            weight_dtype=weight_dtype,
            matrixA_dtype=self.MATRIX_A_DTYPE,
            state_dtype=torch.int16,
            generate_z=False,
            generate_intermediate_states_buffer=False,
            cache_steps=cache_steps,
            seed=0,
        )

    def make_reference_output(self, inputs):
        """Compute reference output using Triton with state_scale."""
        state_ref = clone_preserving_strides(inputs["state_cache"])
        state_scale_ref = inputs["state_scale"].clone()
        y_ref = selective_state_update_triton(
            state_ref,
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            state_scale=state_scale_ref,
        )
        return y_ref, state_ref, state_scale_ref

    def run_kernel(self, inputs, out=None, disable_state_update=False):
        """Run the flashinfer kernel with state_scale."""
        return flashinfer.mamba.selective_state_update(
            inputs["state_cache"],
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            out=out,
            disable_state_update=disable_state_update,
            state_scale=inputs["state_scale"],
            algorithm=self._algo,
        )

    def assert_states_match(
        self,
        state_ref,
        state_test,
        slot_idx,
        msg_prefix="",
        state_scale_ref=None,
        state_scale_test=None,
    ):
        """Compare dequantized int16 states."""
        state_ref_batch = state_ref[slot_idx].float()
        state_test_batch = state_test[slot_idx].float()

        # Dequantize using the respective scales
        if state_scale_ref is not None:
            scale_ref = state_scale_ref[slot_idx]
            if scale_ref.dim() == 3:
                scale_ref = scale_ref.unsqueeze(-1)
            state_ref_batch = state_ref_batch * scale_ref
        if state_scale_test is not None:
            scale_test = state_scale_test[slot_idx]
            if scale_test.dim() == 3:
                scale_test = scale_test.unsqueeze(-1)
            state_test_batch = state_test_batch * scale_test

        states_match = torch.allclose(
            state_ref_batch, state_test_batch, atol=self.ATOL, rtol=self.RTOL
        )

        if states_match:
            print(
                f"✓ {msg_prefix}Dequantized states match within tolerance (atol={self.ATOL}, rtol={self.RTOL})"
            )
        else:
            print(f"✗ {msg_prefix}Dequantized states do NOT match")
            diff = (state_ref_batch - state_test_batch).abs()
            print(
                f"  Max diff: {diff.max().item():.6f}, Mean diff: {diff.mean().item():.6f}"
            )

        assert states_match

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        [
            (b, nh, d, ds, cs, torch.int16, wd, uo)
            for b, nh, d, ds, cs, wd, uo in _INT16_MTP_PARAMS
        ],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        inputs = self.make_inputs(
            batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
        )

        # Vertical/horizontal don't support scaled (quantized) state
        if self._algo in ("vertical", "horizontal"):
            with pytest.raises(RuntimeError, match="does not support scaled"):
                self.run_kernel(inputs)
            return

        y_ref, state_ref, state_scale_ref = self.make_reference_output(inputs)

        if use_out_tensor:
            out = torch.empty_like(inputs["x"])
        else:
            out = None

        y_test = self.run_kernel(inputs, out=out)

        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr()

        self.assert_outputs_match(y_ref, y_test)
        self.assert_states_match(
            state_ref,
            inputs["state_cache"],
            inputs["slot_idx"],
            state_scale_ref=state_scale_ref,
            state_scale_test=inputs["state_scale"],
        )


class TestSelectiveStateUpdateMTPInt16IntermediateStates(
    TestSelectiveStateUpdateMTPWithIntermediateStates
):
    """Test int16 scaled state with intermediate_states buffer."""

    ATOL = 1e-1
    RTOL = 1e-2

    def make_inputs(
        self, batch, nheads, dim, dstate, cache_steps, _state_dtype, weight_dtype
    ):
        """Create test inputs with int16 state and intermediate states buffer."""
        return create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            self.NGROUPS,
            self.INPUT_DTYPE,
            weight_dtype=weight_dtype,
            matrixA_dtype=self.MATRIX_A_DTYPE,
            state_dtype=torch.int16,
            generate_z=False,
            generate_intermediate_states_buffer=True,
            cache_steps=cache_steps,
            seed=0,
        )

    def make_reference_output(self, inputs, disable_state_update=True):
        """Compute reference output using Triton with state_scale and intermediate states."""
        state_ref = clone_preserving_strides(inputs["state_cache"])
        state_scale_ref = inputs["state_scale"].clone()
        intermediate_states_ref = inputs["intermediate_states_buffer"].clone()
        intermediate_state_scales_ref = inputs["intermediate_state_scales"].clone()

        y_ref = selective_state_update_triton(
            state_ref,
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            disable_state_update=disable_state_update,
            intermediate_states_buffer=intermediate_states_ref,
            cache_steps=inputs["cache_steps"],
            intermediate_state_indices=inputs["intermediate_slot_idx"],
            state_scale=state_scale_ref,
            intermediate_state_scales=intermediate_state_scales_ref,
        )
        return (
            y_ref,
            state_ref,
            state_scale_ref,
            intermediate_states_ref,
            intermediate_state_scales_ref,
        )

    def run_kernel_with_intermediate_states(
        self, inputs, out=None, disable_state_update=True
    ):
        """Run the flashinfer kernel with int16 state and intermediate states."""
        return flashinfer.mamba.selective_state_update(
            inputs["state_cache"],
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            out=out,
            disable_state_update=disable_state_update,
            intermediate_states_buffer=inputs["intermediate_states_buffer"],
            intermediate_state_indices=inputs["intermediate_slot_idx"],
            cache_steps=inputs["cache_steps"],
            state_scale=inputs["state_scale"],
            intermediate_state_scales=inputs["intermediate_state_scales"],
            algorithm=self._algo,
        )

    # fmt: off
    _INT16_INTERMEDIATE_PARAMS = (
        # (batch, nheads, dim, dstate, cache_steps, state_dtype,  weight_dtype,   use_out_tensor)
        (  64,    64,     64,  128,    4,           torch.int16,  torch.float32,  True ),  # base
        (  64,    64,     64,  128,    2,           torch.int16,  torch.float32,  True ),  # cache_steps=2
        (  64,    64,     64,  128,    8,           torch.int16,  torch.float32,  True ),  # cache_steps=8
    )
    # fmt: on

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        _INT16_INTERMEDIATE_PARAMS,
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        """Test output and dequantized intermediate states match."""
        inputs = self.make_inputs(
            batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
        )

        # Vertical/horizontal don't support scaled (quantized) state
        if self._algo in ("vertical", "horizontal"):
            with pytest.raises(RuntimeError, match="does not support scaled"):
                self.run_kernel_with_intermediate_states(inputs)
            return

        y_ref, _state_ref, _state_scale_ref, intermediate_states_ref, iscales_ref = (
            self.make_reference_output(inputs)
        )

        if use_out_tensor:
            out = torch.empty_like(inputs["x"])
        else:
            out = None

        y_test = self.run_kernel_with_intermediate_states(inputs, out=out)

        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr()

        self.assert_outputs_match(y_ref, y_test, msg_prefix="[int16_intermediate] ")

        # Compare dequantized intermediate states
        cache_steps_val = inputs["cache_steps"]
        intermediate_states_test = inputs["intermediate_states_buffer"]
        iscales_test = inputs["intermediate_state_scales"]

        for t in range(cache_steps_val):
            # Dequantize: int16 * scale → float
            ref_deq = (
                intermediate_states_ref[:, t, :, :, :].float()
                * iscales_ref[:, t, :, :, None]
            )
            test_deq = (
                intermediate_states_test[:, t, :, :, :].float()
                * iscales_test[:, t, :, :, None]
            )

            states_match = torch.allclose(
                ref_deq, test_deq, atol=self.ATOL, rtol=self.RTOL
            )

            max_diff = (ref_deq - test_deq).abs().max().item()
            if states_match:
                print(
                    f"✓ Intermediate state {t} (dequantized) matches "
                    f"(max_diff={max_diff:.6e})"
                )
            else:
                print(
                    f"✗ Intermediate state {t} (dequantized) mismatch "
                    f"(max_diff={max_diff:.6e})"
                )
                self._print_mismatch_details(
                    ref_deq, test_deq, f"intermediate_state_{t}"
                )

            assert states_match, f"Intermediate state at step {t} mismatch"

    @pytest.mark.parametrize("batch", [4, 64])
    @pytest.mark.parametrize("state_dtype", [torch.int16])
    def test_updates_state_when_disable_state_update_false(self, batch, state_dtype):
        """Passing intermediate_states_buffer with disable_state_update=False updates int16 state and scale."""
        nheads, dim, dstate, cache_steps = 64, 64, 128, 4
        inputs = self.make_inputs(
            batch, nheads, dim, dstate, cache_steps, state_dtype, torch.float32
        )

        if self._algo in ("vertical", "horizontal"):
            with pytest.raises(RuntimeError, match="does not support scaled"):
                self.run_kernel_with_intermediate_states(
                    inputs, disable_state_update=False
                )
            return

        initial_state = inputs["state_cache"].clone()
        initial_scale = inputs["state_scale"].clone()

        (
            y_ref,
            state_ref,
            state_scale_ref,
            intermediate_states_ref,
            iscales_ref,
        ) = self.make_reference_output(inputs, disable_state_update=False)
        y_test = self.run_kernel_with_intermediate_states(
            inputs, disable_state_update=False
        )

        self.assert_outputs_match(
            y_ref, y_test, msg_prefix="[int16_intermediate+state] "
        )
        slot_idx = inputs["slot_idx"]
        islot_idx = inputs["intermediate_slot_idx"]
        assert not torch.equal(inputs["state_cache"][slot_idx], initial_state[slot_idx])
        assert not torch.equal(inputs["state_scale"][slot_idx], initial_scale[slot_idx])
        assert torch.equal(
            inputs["state_cache"][slot_idx],
            inputs["intermediate_states_buffer"][islot_idx, -1],
        )
        state_scale_3d = inputs["state_scale"][slot_idx].squeeze(-1)
        assert torch.equal(
            state_scale_3d,
            inputs["intermediate_state_scales"][islot_idx, -1],
        )

        ref_scale = state_scale_ref[slot_idx]
        if ref_scale.dim() == 3:
            ref_scale = ref_scale.unsqueeze(-1)
        test_scale = inputs["state_scale"][slot_idx]
        if test_scale.dim() == 3:
            test_scale = test_scale.unsqueeze(-1)
        ref_final_deq = state_ref[slot_idx].float() * ref_scale
        test_final_deq = inputs["state_cache"][slot_idx].float() * test_scale
        assert torch.allclose(
            ref_final_deq, test_final_deq, atol=self.ATOL, rtol=self.RTOL
        )
        for t in range(cache_steps):
            ref_deq = (
                intermediate_states_ref[:, t].float() * iscales_ref[:, t, :, :, None]
            )
            test_deq = (
                inputs["intermediate_states_buffer"][:, t].float()
                * inputs["intermediate_state_scales"][:, t, :, :, None]
            )
            assert torch.allclose(ref_deq, test_deq, atol=self.ATOL, rtol=self.RTOL)


class TestSelectiveStateUpdateMTPIndicesDtypeMismatch:
    """Test that selective_state_update fails with dtype mismatch between indices."""

    def test_state_batch_idx_and_intermediate_idx_dtype_mismatch_should_fail(self):
        """Test that state_batch_indices and intermediate_state_indices dtype mismatch raises an error."""
        batch = 4
        nheads = 32
        dim = 64
        dstate = 128
        ngroups = 8
        cache_steps = 4

        # Create inputs with intermediate states buffer
        inputs = create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            ngroups,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.float32,
            matrixA_dtype=torch.float32,
            state_dtype=torch.bfloat16,
            generate_z=False,
            generate_intermediate_states_buffer=True,
            cache_steps=cache_steps,
            seed=0,
        )

        # Convert state_batch_indices to int64 (default is typically int64)
        inputs["slot_idx"] = inputs["slot_idx"].to(torch.int64)

        # Convert intermediate_state_indices to int32 (different dtype)
        inputs["intermediate_slot_idx"] = inputs["intermediate_slot_idx"].to(
            torch.int32
        )

        # This should fail due to dtype mismatch between indices
        with pytest.raises((RuntimeError, ValueError)):
            flashinfer.mamba.selective_state_update(
                inputs["state_cache"],
                inputs["x"],
                inputs["dt"],
                inputs["A"],
                inputs["B"],
                inputs["C"],
                D=inputs["D"],
                z=inputs.get("z"),
                dt_bias=inputs["dt_bias"],
                dt_softplus=True,
                state_batch_indices=inputs["slot_idx"],
                pad_slot_id=-1,
                disable_state_update=True,
                intermediate_states_buffer=inputs["intermediate_states_buffer"],
                intermediate_state_indices=inputs["intermediate_slot_idx"],
                cache_steps=inputs["cache_steps"],
            )


class TestSelectiveStateUpdateMTPIntermediateBufferValidation:
    """Test host validation of cache_steps and intermediate_states_buffer dimensions."""

    @pytest.mark.parametrize(
        "cache_steps,buf_steps,match",
        [
            (0, 4, "cache_steps"),
            (2, 4, "cache_steps"),
            (4, 2, "intermediate_states_buffer"),
        ],
    )
    def test_rejects_undersized_cache_steps_or_buffer(
        self, cache_steps, buf_steps, match
    ):
        batch, nheads, dim, dstate, ngroups, ntokens = 4, 64, 64, 128, 8, 4
        inputs = create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            ngroups,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.float32,
            matrixA_dtype=torch.float32,
            state_dtype=torch.bfloat16,
            generate_z=False,
            generate_intermediate_states_buffer=True,
            cache_steps=ntokens,
            seed=0,
        )
        buf = inputs["intermediate_states_buffer"][:, :buf_steps].contiguous()
        with pytest.raises((RuntimeError, ValueError), match=match):
            flashinfer.mamba.selective_state_update(
                inputs["state_cache"],
                inputs["x"],
                inputs["dt"],
                inputs["A"],
                inputs["B"],
                inputs["C"],
                D=inputs["D"],
                dt_bias=inputs["dt_bias"],
                dt_softplus=True,
                state_batch_indices=inputs["slot_idx"],
                pad_slot_id=-1,
                disable_state_update=False,
                intermediate_states_buffer=buf,
                intermediate_state_indices=inputs["intermediate_slot_idx"],
                cache_steps=cache_steps,
                algorithm="simple",
            )


class TestSelectiveStateUpdateMTPStochasticRounding(TestSelectiveStateUpdateMTP):
    """Test fp16 state with stochastic rounding vs Triton reference."""

    ATOL = 0.001
    RTOL = 0.01

    @pytest.fixture(autouse=True)
    def _rand_seed(self):
        self.rand_seed = torch.tensor(42, dtype=torch.int64, device="cuda")

    def make_inputs(
        self, batch, nheads, dim, dstate, cache_steps, _state_dtype, weight_dtype
    ):
        """Create test inputs with fp16 state."""
        return create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            self.NGROUPS,
            self.INPUT_DTYPE,
            weight_dtype=weight_dtype,
            matrixA_dtype=self.MATRIX_A_DTYPE,
            state_dtype=torch.float16,
            generate_z=False,
            generate_intermediate_states_buffer=False,
            cache_steps=cache_steps,
            seed=0,
        )

    def make_reference_output(self, inputs):
        """Compute reference output using Triton with stochastic rounding."""
        state_ref = clone_preserving_strides(inputs["state_cache"])
        # Triton cvt.rs.f16x2.f32 requires SM100a (non-forward-compatible);
        # on unsupported GPUs the Triton reference falls back to regular
        # rounding while the CUDA kernel still exercises its software
        # stochastic rounding path.
        rand_seed = self.rand_seed if is_cvt_rs_supported() else None
        y_ref = selective_state_update_triton(
            state_ref,
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            rand_seed=rand_seed,
        )
        return y_ref, state_ref

    def run_kernel(self, inputs, out=None, disable_state_update=False):
        """Run the flashinfer kernel with stochastic rounding."""
        return flashinfer.mamba.selective_state_update(
            inputs["state_cache"],
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            out=out,
            disable_state_update=disable_state_update,
            rand_seed=self.rand_seed,
            algorithm=self._algo,
        )

    def assert_states_match(self, state_ref, state_test, slot_idx, msg_prefix=""):
        """Assert states match within tolerance (SR path has different FP operation order than Triton)."""
        state_ref_batch = state_ref[slot_idx]
        state_test_batch = state_test[slot_idx]
        states_match = torch.allclose(
            state_ref_batch.float(),
            state_test_batch.float(),
            atol=self.ATOL,
            rtol=self.RTOL,
        )

        if states_match:
            print(
                f"✓ {msg_prefix}States match within tolerance (atol={self.ATOL}, rtol={self.RTOL})"
            )
        else:
            max_diff = (
                (state_ref_batch.float() - state_test_batch.float()).abs().max().item()
            )
            print(f"✗ {msg_prefix}States do NOT match (max_diff={max_diff:.6e})")
            self._print_mismatch_details(state_ref_batch, state_test_batch, "state")

        assert states_match

    # fmt: off
    _SR_PARAMS = (
        # (batch, nheads, dim, dstate, cache_steps, state_dtype,    weight_dtype,   use_out_tensor)
        (  64,    64,     64,  128,    4,           torch.float16,  torch.float32,  True ),  # base
        (  64,    64,     64,   64,    4,           torch.float16,  torch.float32,  True ),  # dstate=64
        (  64,    64,     64,   96,    4,           torch.float16,  torch.float32,  True ),  # dstate=96 (odd stateValuesPerThread)
    )
    # fmt: on

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        _SR_PARAMS,
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        super().test_output_correctness(
            batch,
            nheads,
            dim,
            dstate,
            cache_steps,
            state_dtype,
            weight_dtype,
            use_out_tensor,
        )


class TestSelectiveStateUpdateMTPStochasticRoundingWithIntermediateStates(
    TestSelectiveStateUpdateMTPWithIntermediateStates
):
    """Test fp16 state with stochastic rounding + intermediate states."""

    ATOL = 0.001
    RTOL = 0.01

    @pytest.fixture(autouse=True)
    def _rand_seed(self):
        self.rand_seed = torch.tensor(42, dtype=torch.int64, device="cuda")

    def make_inputs(
        self, batch, nheads, dim, dstate, cache_steps, _state_dtype, weight_dtype
    ):
        """Create test inputs with fp16 state and intermediate states."""
        return create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            self.NGROUPS,
            self.INPUT_DTYPE,
            weight_dtype=weight_dtype,
            matrixA_dtype=self.MATRIX_A_DTYPE,
            state_dtype=torch.float16,
            generate_z=False,
            generate_intermediate_states_buffer=True,
            cache_steps=cache_steps,
            seed=0,
        )

    def make_reference_output(self, inputs, disable_state_update=True):
        """Compute reference output using Triton with SR and intermediate states."""
        state_ref = clone_preserving_strides(inputs["state_cache"])
        intermediate_states_ref = inputs["intermediate_states_buffer"].clone()
        # Triton cvt.rs.f16x2.f32 requires SM100a (non-forward-compatible);
        # on unsupported GPUs the Triton reference falls back to regular
        # rounding while the CUDA kernel still exercises its software
        # stochastic rounding path.
        rand_seed = self.rand_seed if is_cvt_rs_supported() else None

        y_ref = selective_state_update_triton(
            state_ref,
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            disable_state_update=disable_state_update,
            intermediate_states_buffer=intermediate_states_ref,
            cache_steps=inputs["cache_steps"],
            intermediate_state_indices=inputs["intermediate_slot_idx"],
            rand_seed=rand_seed,
        )
        return y_ref, state_ref, intermediate_states_ref

    def run_kernel_with_intermediate_states(
        self, inputs, out=None, disable_state_update=True
    ):
        """Run the flashinfer kernel with SR and intermediate states."""
        return flashinfer.mamba.selective_state_update(
            inputs["state_cache"],
            inputs["x"],
            inputs["dt"],
            inputs["A"],
            inputs["B"],
            inputs["C"],
            D=inputs["D"],
            z=inputs.get("z"),
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
            state_batch_indices=inputs["slot_idx"],
            pad_slot_id=-1,
            out=out,
            disable_state_update=disable_state_update,
            intermediate_states_buffer=inputs["intermediate_states_buffer"],
            intermediate_state_indices=inputs["intermediate_slot_idx"],
            cache_steps=inputs["cache_steps"],
            rand_seed=self.rand_seed,
            algorithm=self._algo,
        )

    # fmt: off
    _SR_INTERMEDIATE_PARAMS = (
        # (batch, nheads, dim, dstate, cache_steps, state_dtype,    weight_dtype,   use_out_tensor)
        (  64,    64,     64,  128,    4,           torch.float16,  torch.float32,  True ),  # base
        (  64,    64,     64,   64,    4,           torch.float16,  torch.float32,  True ),  # dstate=64
        (  64,    64,     64,   96,    4,           torch.float16,  torch.float32,  True ),  # dstate=96 (odd stateValuesPerThread)
    )
    # fmt: on

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor",
        _SR_INTERMEDIATE_PARAMS,
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        cache_steps,
        state_dtype,
        weight_dtype,
        use_out_tensor,
    ):
        """Test output and intermediate states match bitwise with SR."""
        inputs = self.make_inputs(
            batch, nheads, dim, dstate, cache_steps, state_dtype, weight_dtype
        )
        y_ref, _state_ref, intermediate_states_ref = self.make_reference_output(inputs)

        if use_out_tensor:
            out = torch.empty_like(inputs["x"])
        else:
            out = None

        y_test = self.run_kernel_with_intermediate_states(inputs, out=out)

        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr()

        # Output comparison (approximate — output is fp32 sum, not directly SR'd)
        outputs_match = torch.allclose(y_ref, y_test, atol=1e-3, rtol=1e-2)
        if outputs_match:
            print("✓ [SR_intermediate] Outputs match within tolerance")
        else:
            print("✗ [SR_intermediate] Outputs do NOT match")
            self._print_mismatch_details(y_ref, y_test, "output")
        assert outputs_match

        # Intermediate states: tolerance-based match (SR uses different FP op order than Triton)
        cache_steps_val = inputs["cache_steps"]
        intermediate_states_test = inputs["intermediate_states_buffer"]

        for t in range(cache_steps_val):
            ref_state = intermediate_states_ref[:, t, :, :, :]
            test_state = intermediate_states_test[:, t, :, :, :]

            states_match = torch.allclose(
                ref_state.float(), test_state.float(), atol=self.ATOL, rtol=self.RTOL
            )

            if states_match:
                max_diff = (ref_state.float() - test_state.float()).abs().max().item()
                print(f"✓ Intermediate state {t} matches (max_diff={max_diff:.6e})")
            else:
                max_diff = (ref_state.float() - test_state.float()).abs().max().item()
                print(f"✗ Intermediate state {t} mismatch (max_diff={max_diff:.6e})")
                self._print_mismatch_details(
                    ref_state, test_state, f"intermediate_state_{t}"
                )

            assert states_match, f"Intermediate state at step {t} mismatch"

    @pytest.mark.parametrize("batch", [4, 64])
    @pytest.mark.parametrize("state_dtype", [torch.float16])
    def test_updates_state_when_disable_state_update_false(self, batch, state_dtype):
        """Passing intermediate_states_buffer with SR and disable_state_update=False updates both identically."""
        super().test_updates_state_when_disable_state_update_false(batch, state_dtype)
