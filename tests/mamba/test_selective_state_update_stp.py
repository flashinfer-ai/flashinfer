import numpy as np
import pytest
import torch

import flashinfer
from flashinfer.utils import get_compute_capability, is_cvt_rs_supported

from .triton_reference.selective_state_update import selective_state_update_triton
from .utils import create_test_inputs, clone_preserving_strides


def _get_algorithms():
    """Return list of algorithms supported on the current GPU."""
    major, _ = get_compute_capability(torch.device("cuda"))
    algos = ["simple"]
    if major >= 9:
        algos.extend(["vertical", "horizontal"])
    return algos


def _skip_unsupported_dim(algorithm, dim):
    """Skip head dims that the horizontal and vertical kernels do not support."""
    if algorithm == "horizontal" and (dim % 64 != 0 or dim > 256):
        pytest.skip(
            f"horizontal kernel requires dim divisible by 64 and at most 256, got {dim}"
        )
    if algorithm == "vertical" and (dim % 16 != 0 or dim < 48):
        pytest.skip(
            f"vertical kernel requires dim divisible by 16 and >= 48, got {dim}"
        )


# Base combination: batch=64, nheads=64, dim=64, dstate=128, state_dtype=bf16,
#                   weight_dtype=f32, use_out_tensor=True
# Each additional row varies exactly one parameter from the base.
# fmt: off
_BASE_PARAMS = [
    # (batch, nheads, dim, dstate,  state_dtype,        weight_dtype,      use_out_tensor)
    (  64,    64,     64,  128,     torch.bfloat16,     torch.float32,     True ),  # base bf16
    (  64,    64,     64,  128,     torch.float32,      torch.float32,     True ),  # state_dtype=f32
    (   1,    64,     64,  128,     torch.bfloat16,     torch.float32,     True ),  # batch=1
    (  64,     8,     64,  128,     torch.bfloat16,     torch.float32,     True ),  # nheads=8
    (  64,    64,    128,  128,     torch.bfloat16,     torch.float32,     True ),  # dim=128
    (  64,    64,     80,  128,     torch.bfloat16,     torch.float32,     True ),  # dim=80
    (  64,    64,     96,  128,     torch.bfloat16,     torch.float32,     True ),  # dim=96
    (  64,    64,     32,  128,     torch.bfloat16,     torch.float32,     True ),  # dim=32
    (  64,    64,    160,  128,     torch.bfloat16,     torch.float32,     True ),  # dim=160
    (  64,    64,    320,  128,     torch.bfloat16,     torch.float32,     True ),  # dim=320
    (  64,    64,     64,   64,     torch.bfloat16,     torch.float32,     True ),  # dstate=64
    (  64,    64,     64,   96,     torch.bfloat16,     torch.float32,     True ),  # dstate=96
    (  64,    64,     64,  256,     torch.bfloat16,     torch.float32,     True ),  # dstate=256
    (  64,    64,     64,  128,     torch.float16,      torch.float32,     True ),  # state_dtype=f16
    (  64,    64,     64,  128,     torch.bfloat16,     torch.bfloat16,    True ),  # weight_dtype=bf16
    (  64,    64,     64,  128,     torch.bfloat16,     torch.float32,     False),  # use_out_tensor=False
]
# fmt: on


class TestSelectiveStateUpdate:
    """Test class for selective state update kernels."""

    # Test configuration
    ATOL = 1e-3
    RTOL = 1e-2
    NGROUPS = 8
    INPUT_DTYPE = torch.bfloat16
    MATRIX_A_DTYPE = torch.float32

    def make_inputs(self, batch, nheads, dim, dstate, state_dtype, weight_dtype):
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
            seed=0,
        )

    def make_reference_output(self, inputs):
        """Compute reference output using triton implementation."""
        state_ref = inputs["state_cache"].clone()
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

    def run_kernel(self, inputs, out=None, algorithm="auto"):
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
            algorithm=algorithm,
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

    @pytest.mark.parametrize("algorithm", _get_algorithms())
    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor", _BASE_PARAMS
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        state_dtype,
        weight_dtype,
        use_out_tensor,
        algorithm,
    ):
        """Test that kernel output matches reference within tolerance."""
        _skip_unsupported_dim(algorithm, dim)
        inputs = self.make_inputs(batch, nheads, dim, dstate, state_dtype, weight_dtype)
        y_ref, state_ref = self.make_reference_output(inputs)

        # Prepare output tensor if requested
        if use_out_tensor:
            # Start from NaN, so an element that the kernel does not write fails the check.
            out = torch.full(
                (batch, nheads, dim),
                float("nan"),
                dtype=self.INPUT_DTYPE,
                device="cuda",
            )
        else:
            out = None

        y_test = self.run_kernel(inputs, out=out, algorithm=algorithm)

        # Verify output tensor identity if provided
        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr(), (
                "Returned tensor should be the same object as the provided output tensor"
            )

        self.assert_outputs_match(y_ref, y_test, msg_prefix=f"[{algorithm}] ")
        self.assert_states_match(
            state_ref,
            inputs["state_cache"],
            inputs["slot_idx"],
            msg_prefix=f"[{algorithm}] ",
        )


class TestSelectiveStateUpdateWithZ(TestSelectiveStateUpdate):
    """Test selective_state_update with z tensor (gating)."""

    def make_inputs(self, batch, nheads, dim, dstate, state_dtype, weight_dtype):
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
            seed=0,
        )

    @pytest.mark.parametrize("algorithm", _get_algorithms())
    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor",
        [(64, 64, 64, 128, torch.bfloat16, torch.float32, True)],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        state_dtype,
        weight_dtype,
        use_out_tensor,
        algorithm,
    ):
        super().test_output_correctness(
            batch,
            nheads,
            dim,
            dstate,
            state_dtype,
            weight_dtype,
            use_out_tensor,
            algorithm,
        )


class TestSelectiveStateUpdateDisableStateUpdate(TestSelectiveStateUpdate):
    """Test selective_state_update with disable_state_update=True."""

    def run_kernel(self, inputs, out=None, algorithm="auto"):
        """Run the flashinfer kernel with disable_state_update=True."""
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
            disable_state_update=True,
            algorithm=algorithm,
        )

    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor",
        [(64, 64, 64, 128, torch.bfloat16, torch.float32, True)],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        state_dtype,
        weight_dtype,
        use_out_tensor,
        algorithm="auto",
    ):
        """Test that kernel output matches reference but state is not updated."""
        inputs = self.make_inputs(batch, nheads, dim, dstate, state_dtype, weight_dtype)
        y_ref, _state_ref = self.make_reference_output(inputs)

        # Save the initial state before running the kernel
        state_initial = inputs["state_cache"].clone()

        # Prepare output tensor if requested
        if use_out_tensor:
            out = torch.empty(batch, nheads, dim, dtype=self.INPUT_DTYPE, device="cuda")
        else:
            out = None

        y_test = self.run_kernel(inputs, out=out, algorithm=algorithm)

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


class TestSelectiveStateUpdateNonContiguous(TestSelectiveStateUpdate):
    """Test selective_state_update with non-contiguous state cache."""

    def make_inputs(self, batch, nheads, dim, dstate, state_dtype, weight_dtype):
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
            state_cache_batch_stride=noncontiguous_batch_stride,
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

    @pytest.mark.parametrize("algorithm", _get_algorithms())
    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor",
        [(64, 64, 64, 128, torch.bfloat16, torch.float32, True)],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        state_dtype,
        weight_dtype,
        use_out_tensor,
        algorithm,
    ):
        super().test_output_correctness(
            batch,
            nheads,
            dim,
            dstate,
            state_dtype,
            weight_dtype,
            use_out_tensor,
            algorithm,
        )


class TestSelectiveStateUpdateInt32Indices(TestSelectiveStateUpdate):
    """Test selective_state_update with int32 state_batch_indices."""

    def run_kernel(self, inputs, out=None, algorithm="auto"):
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
            algorithm=algorithm,
        )

    @pytest.mark.parametrize("algorithm", _get_algorithms())
    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor",
        [(64, 64, 64, 128, torch.bfloat16, torch.float32, True)],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        state_dtype,
        weight_dtype,
        use_out_tensor,
        algorithm,
    ):
        super().test_output_correctness(
            batch,
            nheads,
            dim,
            dstate,
            state_dtype,
            weight_dtype,
            use_out_tensor,
            algorithm,
        )


# fmt: off
_INT16_PARAMS = [
    # (batch, nheads, dim, dstate, weight_dtype, use_out_tensor)
    (  64,    64,     64,  128,    torch.float32,     True ),  # base
    (   1,    64,     64,  128,    torch.float32,     True ),  # batch=1
    (  64,     8,     64,  128,    torch.float32,     True ),  # nheads=8
    (  64,    64,    128,  128,    torch.float32,     True ),  # dim=128
    (  64,    64,     64,   64,    torch.float32,     True ),  # dstate=64
    (  64,    64,     64,  256,    torch.float32,     True ),  # dstate=256
    (  64,    64,     64,  128,    torch.bfloat16,    True ),  # weight_dtype=bf16
]
# fmt: on


class TestSelectiveStateUpdateInt16(TestSelectiveStateUpdate):
    """Test selective_state_update with int16 quantized state and block scaling."""

    ATOL = 1e-1
    RTOL = 1e-2

    def make_inputs(self, batch, nheads, dim, dstate, _state_dtype, weight_dtype):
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
            seed=0,
        )

    def make_reference_output(self, inputs):
        """Compute reference output using Triton with state_scale."""
        state_ref = inputs["state_cache"].clone()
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

    def run_kernel(self, inputs, out=None, algorithm="auto"):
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
            state_scale=inputs["state_scale"],
            algorithm=algorithm,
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
            scale_ref = state_scale_ref[
                slot_idx
            ]  # (batch, nheads, dim, 1) or (batch, nheads, dim)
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
        "algorithm", [a for a in _get_algorithms() if a != "horizontal"]
    )
    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor",
        [(b, nh, d, ds, torch.int16, wd, uo) for b, nh, d, ds, wd, uo in _INT16_PARAMS],
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        state_dtype,
        weight_dtype,
        use_out_tensor,
        algorithm,
    ):
        inputs = self.make_inputs(batch, nheads, dim, dstate, state_dtype, weight_dtype)
        y_ref, state_ref, state_scale_ref = self.make_reference_output(inputs)

        if use_out_tensor:
            out = torch.empty(batch, nheads, dim, dtype=self.INPUT_DTYPE, device="cuda")
        else:
            out = None

        y_test = self.run_kernel(inputs, out=out, algorithm=algorithm)

        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr()

        self.assert_outputs_match(y_ref, y_test, msg_prefix=f"[{algorithm}] ")
        self.assert_states_match(
            state_ref,
            inputs["state_cache"],
            inputs["slot_idx"],
            msg_prefix=f"[{algorithm}] ",
            state_scale_ref=state_scale_ref,
            state_scale_test=inputs["state_scale"],
        )


def _get_algorithms_no_horizontal():
    """Return algorithms that support stochastic rounding (no horizontal)."""
    major, _ = get_compute_capability(torch.device("cuda"))
    algos = ["simple"]
    if major >= 9:
        algos.append("vertical")
    return algos


class TestSelectiveStateUpdateStochasticRounding(TestSelectiveStateUpdate):
    """Test fp16 state with stochastic rounding vs Triton reference."""

    ATOL = 0.001
    RTOL = 0.01

    @pytest.fixture(autouse=True)
    def _rand_seed(self):
        self.rand_seed = torch.tensor(42, dtype=torch.int64, device="cuda")

    def make_inputs(self, batch, nheads, dim, dstate, _state_dtype, weight_dtype):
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
            seed=0,
        )

    def make_reference_output(self, inputs):
        """Compute reference output using Triton with stochastic rounding."""
        state_ref = inputs["state_cache"].clone()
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

    def run_kernel(self, inputs, out=None, algorithm="auto"):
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
            algorithm=algorithm,
            rand_seed=self.rand_seed,
        )

    def assert_states_match(
        self, state_ref, state_test, slot_idx, msg_prefix="", **_kwargs
    ):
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
        # (batch, nheads, dim, dstate,  state_dtype,    weight_dtype,   use_out_tensor)
        (  64,    64,     64,  128,     torch.float16,  torch.float32,  True ),  # base
        (  64,    64,     64,   64,     torch.float16,  torch.float32,  True ),  # dstate=64
    )
    # fmt: on

    @pytest.mark.parametrize("algorithm", _get_algorithms_no_horizontal())
    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor",
        _SR_PARAMS,
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        state_dtype,
        weight_dtype,
        use_out_tensor,
        algorithm,
    ):
        super().test_output_correctness(
            batch,
            nheads,
            dim,
            dstate,
            state_dtype,
            weight_dtype,
            use_out_tensor,
            algorithm,
        )


class TestSelectiveStateUpdateDtypeMismatch:
    """Test that selective_state_update fails with dtype mismatch between D and dt."""

    def test_d_f32_dt_bf16_should_fail(self):
        """Test that D (f32) and dt (bf16) dtype mismatch raises an error."""
        batch = 1
        nheads = 8
        dim = 64
        dstate = 128
        ngroups = 8

        # Create inputs with standard dtypes
        inputs = create_test_inputs(
            batch,
            nheads,
            dim,
            dstate,
            ngroups,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            matrixA_dtype=torch.float32,
            state_dtype=torch.bfloat16,
            generate_z=False,
            seed=0,
        )

        # Override D to be float32 (while dt remains bfloat16)
        inputs["D"] = inputs["D"].to(torch.float32)

        # This should fail due to dtype mismatch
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
            )


class TestSelectiveStateUpdateVariousNgroups(TestSelectiveStateUpdate):
    """Test selective_state_update with various ngroups values (different nheads/ngroups ratios)."""

    # fmt: off
    _NGROUPS_PARAMS = (
        # (batch, nheads, dim, dstate, state_dtype,        weight_dtype,   use_out_tensor, ngroups)
        (  64,    64,     64,  128,    torch.bfloat16,     torch.float32,  True,           1),   # ratio=64
        (  64,    64,     64,  128,    torch.bfloat16,     torch.float32,  True,           2),   # ratio=32
        (  64,    64,     64,  128,    torch.bfloat16,     torch.float32,  True,           4),   # ratio=16
        (  64,    64,     64,  128,    torch.bfloat16,     torch.float32,  True,           8),   # ratio=8
        (  64,    64,     64,  128,    torch.bfloat16,     torch.float32,  True,           16),  # ratio=4
        (  64,    64,     64,  128,    torch.bfloat16,     torch.float32,  True,           32),  # ratio=2
        (  64,    64,     64,  128,    torch.bfloat16,     torch.float32,  True,           64),  # ratio=1
    )
    # fmt: on

    @pytest.mark.parametrize("algorithm", _get_algorithms())
    @pytest.mark.parametrize(
        "batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor,ngroups",
        _NGROUPS_PARAMS,
    )
    def test_output_correctness(
        self,
        batch,
        nheads,
        dim,
        dstate,
        state_dtype,
        weight_dtype,
        use_out_tensor,
        ngroups,
        algorithm,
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
            seed=0,
        )
        y_ref, state_ref = self.make_reference_output(inputs)

        if use_out_tensor:
            out = torch.empty(batch, nheads, dim, dtype=self.INPUT_DTYPE, device="cuda")
        else:
            out = None

        y_test = self.run_kernel(inputs, out=out, algorithm=algorithm)

        if use_out_tensor:
            assert y_test.data_ptr() == out.data_ptr()

        self.assert_outputs_match(y_ref, y_test, msg_prefix=f"[{algorithm}] ")
        self.assert_states_match(
            state_ref,
            inputs["state_cache"],
            inputs["slot_idx"],
            msg_prefix=f"[{algorithm}] ",
        )


def test_dim_not_divisible_by_16():
    """Auto uses the simple kernel at any batch size when the head dim is not divisible
    by 16, and the multi-token path raises an error instead of leaving the output unwritten."""
    test = TestSelectiveStateUpdate()
    # batch * nheads is large enough that auto would otherwise pick a producer-consumer kernel
    inputs = test.make_inputs(64, 64, 72, 128, torch.bfloat16, torch.float32)
    y_ref, state_ref = test.make_reference_output(inputs)
    y_test = test.run_kernel(inputs, algorithm="auto")
    test.assert_outputs_match(y_ref, y_test)
    test.assert_states_match(state_ref, inputs["state_cache"], inputs["slot_idx"])

    mtp_inputs = create_test_inputs(
        64,
        64,
        72,
        128,
        test.NGROUPS,
        test.INPUT_DTYPE,
        weight_dtype=torch.float32,
        matrixA_dtype=test.MATRIX_A_DTYPE,
        state_dtype=torch.bfloat16,
        cache_steps=4,
        seed=0,
    )
    with pytest.raises(
        RuntimeError, match="Simple MTP kernel requires DIM divisible by"
    ):
        test.run_kernel(mtp_inputs)


@pytest.mark.parametrize("algorithm", _get_algorithms())
@pytest.mark.parametrize("scaled", [False, True], ids=["bf16", "int16_scaled"])
def test_dst_pad_slot_skips_state_writeback(algorithm, scaled):
    """Reading a valid state slot with dst_state_batch_indices[i] == pad_slot_id must
    compute output without writing before state/state_scale or mutating the source slot."""
    if scaled and algorithm == "horizontal":
        pytest.skip("horizontal kernel does not support state_scale")

    batch, nheads, dim, dstate, ngroups = 2, 8, 64, 128, 2
    state_dtype = torch.int16 if scaled else torch.bfloat16
    pool = torch.zeros((3, nheads, dim, dstate), dtype=state_dtype, device="cuda")
    state = pool[1:]
    state[0].fill_(1)
    state[1].fill_(2)
    initial_slot0 = state[0].clone()
    initial_slot1 = state[1].clone()

    scale_pool = None
    state_scale = None
    initial_scale0 = None
    initial_scale1 = None
    if scaled:
        scale_pool = torch.zeros((3, nheads, dim), dtype=torch.float32, device="cuda")
        state_scale = scale_pool[1:]
        state_scale.fill_(0.25)
        initial_scale0 = state_scale[0].clone()
        initial_scale1 = state_scale[1].clone()

    x = torch.ones((batch, nheads, dim), dtype=torch.bfloat16, device="cuda")
    dt = torch.full((batch, nheads, 1), 0.1, dtype=torch.bfloat16, device="cuda").expand(
        -1, -1, dim
    )
    A = torch.full((nheads, 1, 1), -1.0, dtype=torch.float32, device="cuda").expand(
        -1, dim, dstate
    )
    B = torch.ones((batch, ngroups, dstate), dtype=torch.bfloat16, device="cuda")
    C = torch.ones((batch, ngroups, dstate), dtype=torch.bfloat16, device="cuda")
    D = torch.ones((nheads, 1), dtype=torch.bfloat16, device="cuda").expand(-1, dim)
    src_indices = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    dst_indices = torch.tensor([-1, 1], device="cuda", dtype=torch.int64)

    ref_out = flashinfer.mamba.selective_state_update(
        state.clone(),
        x,
        dt,
        A,
        B,
        C,
        D=D,
        dt_softplus=True,
        state_batch_indices=src_indices,
        pad_slot_id=-1,
        disable_state_update=True,
        state_scale=state_scale.clone() if scaled else None,
        algorithm=algorithm,
    )
    out = flashinfer.mamba.selective_state_update(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        dt_softplus=True,
        state_batch_indices=src_indices,
        dst_state_batch_indices=dst_indices,
        pad_slot_id=-1,
        disable_state_update=False,
        state_scale=state_scale,
        algorithm=algorithm,
    )

    assert int(pool[0].count_nonzero()) == 0
    assert torch.equal(state[0], initial_slot0)
    assert not torch.equal(state[1], initial_slot1)
    if scaled:
        assert int(scale_pool[0].count_nonzero()) == 0
        assert torch.equal(state_scale[0], initial_scale0)
        assert not torch.equal(state_scale[1], initial_scale1)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)


@pytest.mark.parametrize("algorithm", [a for a in _get_algorithms() if a != "horizontal"])
def test_src_pad_slot_skips_state_scale_read(algorithm):
    """Reading a pad source slot with scaled int16 state must not read before state_scale."""
    batch, nheads, dim, dstate, ngroups = 2, 8, 64, 128, 2
    pool = torch.zeros((3, nheads, dim, dstate), dtype=torch.int16, device="cuda")
    state = pool[1:]
    state[0].fill_(1)
    state[1].fill_(2)
    initial_slot0 = state[0].clone()
    initial_slot1 = state[1].clone()

    scale_pool = torch.full((3, nheads, dim), 0.25, dtype=torch.float32, device="cuda")
    scale_pool[0].fill_(float("nan"))
    state_scale = scale_pool[1:]
    initial_scale0 = state_scale[0].clone()
    initial_scale1 = state_scale[1].clone()

    x = torch.ones((batch, nheads, dim), dtype=torch.bfloat16, device="cuda")
    dt = torch.full((batch, nheads, 1), 0.1, dtype=torch.bfloat16, device="cuda").expand(
        -1, -1, dim
    )
    A = torch.full((nheads, 1, 1), -1.0, dtype=torch.float32, device="cuda").expand(
        -1, dim, dstate
    )
    B = torch.ones((batch, ngroups, dstate), dtype=torch.bfloat16, device="cuda")
    C = torch.ones((batch, ngroups, dstate), dtype=torch.bfloat16, device="cuda")
    D = torch.ones((nheads, 1), dtype=torch.bfloat16, device="cuda").expand(-1, dim)
    src_indices = torch.tensor([-1, 1], device="cuda", dtype=torch.int64)
    dst_indices = torch.tensor([0, 1], device="cuda", dtype=torch.int64)

    out = flashinfer.mamba.selective_state_update(
        state,
        x,
        dt,
        A,
        B,
        C,
        D=D,
        dt_softplus=True,
        state_batch_indices=src_indices,
        dst_state_batch_indices=dst_indices,
        pad_slot_id=-1,
        disable_state_update=False,
        state_scale=state_scale,
        algorithm=algorithm,
    )

    assert torch.isfinite(out[0]).all()
    assert int(pool[0].count_nonzero()) == 0
    assert torch.isnan(scale_pool[0]).all()
    assert torch.equal(state[0], initial_slot0)
    assert not torch.equal(state[1], initial_slot1)
    assert torch.equal(state_scale[0], initial_scale0)
    assert not torch.equal(state_scale[1], initial_scale1)
