"""
Varlen / speculative-decoding tests for selective_state_update.

Tests the new features for speculative decoding integration:
- dst_state_batch_indices: separate read/write state cache slots
- cu_seqlens: variable-length sequences (tokens flattened into batch dim)
- num_accepted_tokens: initial state selection for speculative decoding
- 2D state_batch_indices: (N, max_seqlen) index tensors
"""

import numpy as np
import pytest
import torch

import flashinfer
from flashinfer.utils import get_compute_capability, is_sm100a_supported

from .triton_reference.selective_state_update_varlen import (
    selective_state_update_varlen_triton,
)


PAD_SLOT_ID = -1


def _make_base_tensors(
    total_tokens,
    nheads,
    dim,
    dstate,
    ngroups,
    state_cache_size,
    input_dtype=torch.bfloat16,
    weight_dtype=torch.float32,
    matrixA_dtype=torch.float32,
    state_dtype=torch.bfloat16,
    device="cuda",
):
    """Create base input tensors for total_tokens in varlen (3D) layout."""
    x = torch.randn(total_tokens, nheads, dim, device=device, dtype=input_dtype)

    dt_base = torch.randn(total_tokens, nheads, device=device, dtype=weight_dtype)
    dt = dt_base.as_strided((total_tokens, nheads, dim), (nheads, 1, 0))

    A_base = -torch.rand(nheads, device=device, dtype=matrixA_dtype) - 1.0
    A = A_base.as_strided((nheads, dim, dstate), (1, 0, 0))

    B = torch.randn(total_tokens, ngroups, dstate, device=device, dtype=input_dtype)
    C = torch.randn(total_tokens, ngroups, dstate, device=device, dtype=input_dtype)

    D_base = torch.randn(nheads, device=device, dtype=weight_dtype)
    D = D_base.as_strided((nheads, dim), (1, 0))

    dt_bias_base = torch.rand(nheads, device=device, dtype=weight_dtype) - 4.0
    dt_bias = dt_bias_base.as_strided((nheads, dim), (1, 0))

    state = torch.randn(
        state_cache_size, nheads, dim, dstate, device=device, dtype=state_dtype
    )

    return dict(state=state, x=x, dt=dt, A=A, B=B, C=C, D=D, dt_bias=dt_bias)


def _assert_match(ref, test, name, atol=1e-3, rtol=1e-2):
    """Assert tensors match with detailed error reporting."""
    match = torch.allclose(ref, test, atol=atol, rtol=rtol)
    if match:
        print(f"  {name}: PASSED")
    else:
        ref_np = ref.detach().cpu().float().numpy()
        test_np = test.detach().cpu().float().numpy()
        mismatch = ~np.isclose(ref_np, test_np, atol=atol, rtol=rtol)
        num_mismatch = np.sum(mismatch)
        print(
            f"  {name}: FAILED ({num_mismatch}/{ref_np.size} elements differ, "
            f"max diff = {(ref - test).abs().max().item():.6e})"
        )
    assert match, f"{name} mismatch: max diff = {(ref - test).abs().max().item()}"


class TestSelectiveStateUpdateDstIndices:
    """Test dst_state_batch_indices in single-token (STP) path."""

    ATOL = 1e-3
    RTOL = 1e-2
    NHEADS = 64
    DIM = 64
    DSTATE = 128
    NGROUPS = 8
    STATE_CACHE_SIZE = 256

    @pytest.mark.parametrize("algorithm", ["simple"])
    @pytest.mark.parametrize("batch", [1, 4, 32, 64])
    def test_dst_different_from_src(self, batch, algorithm):
        """State is read from src slots and written to disjoint dst slots (STP path only)."""
        torch.manual_seed(42)
        tensors = _make_base_tensors(
            batch,
            self.NHEADS,
            self.DIM,
            self.DSTATE,
            self.NGROUPS,
            self.STATE_CACHE_SIZE,
        )
        out = torch.empty(
            batch, self.NHEADS, self.DIM, device="cuda", dtype=torch.bfloat16
        )

        perm = torch.randperm(self.STATE_CACHE_SIZE, device="cuda")
        src_indices = perm[:batch].to(torch.int32)
        dst_indices = perm[batch : 2 * batch].to(torch.int32)

        src_2d = src_indices.unsqueeze(1)
        dst_2d = dst_indices.unsqueeze(1)

        state_ref = tensors["state"].clone()
        out_ref = out.clone()
        selective_state_update_varlen_triton(
            state_ref,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_2d,
            dst_state_batch_indices=dst_2d,
            pad_slot_id=PAD_SLOT_ID,
            out=out_ref,
        )

        state_test = tensors["state"].clone()
        out_test = out.clone()
        flashinfer.mamba.selective_state_update(
            state_test,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_2d,
            dst_state_batch_indices=dst_2d,
            pad_slot_id=PAD_SLOT_ID,
            out=out_test,
            algorithm=algorithm,
        )

        _assert_match(out_ref, out_test, "output", self.ATOL, self.RTOL)
        _assert_match(
            state_ref[dst_indices.long()],
            state_test[dst_indices.long()],
            "dst_state",
            self.ATOL,
            self.RTOL,
        )

        src_orig = tensors["state"][src_indices.long()]
        src_after = state_test[src_indices.long()]
        assert torch.equal(src_orig, src_after), "Source state slots were modified"


class TestSelectiveStateUpdateDstIndices2D:
    """Test 2D state_batch_indices with shape (batch, 1)."""

    ATOL = 1e-3
    RTOL = 1e-2
    NHEADS = 64
    DIM = 64
    DSTATE = 128
    NGROUPS = 8
    STATE_CACHE_SIZE = 256

    @pytest.mark.parametrize("algorithm", ["simple"])
    @pytest.mark.parametrize("batch", [1, 16, 64])
    def test_2d_indices_seqlen1(self, batch, algorithm):
        """2D indices with max_seqlen=1 should behave identically to STP (STP path only)."""
        torch.manual_seed(42)
        tensors = _make_base_tensors(
            batch,
            self.NHEADS,
            self.DIM,
            self.DSTATE,
            self.NGROUPS,
            self.STATE_CACHE_SIZE,
        )
        out = torch.empty(
            batch, self.NHEADS, self.DIM, device="cuda", dtype=torch.bfloat16
        )

        perm = torch.randperm(self.STATE_CACHE_SIZE, device="cuda")
        src_indices = perm[:batch].to(torch.int32).unsqueeze(1)
        dst_indices = perm[batch : 2 * batch].to(torch.int32).unsqueeze(1)

        state_ref = tensors["state"].clone()
        out_ref = out.clone()
        selective_state_update_varlen_triton(
            state_ref,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_indices,
            dst_state_batch_indices=dst_indices,
            pad_slot_id=PAD_SLOT_ID,
            out=out_ref,
        )

        state_test = tensors["state"].clone()
        out_test = out.clone()
        flashinfer.mamba.selective_state_update(
            state_test,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_indices,
            dst_state_batch_indices=dst_indices,
            pad_slot_id=PAD_SLOT_ID,
            out=out_test,
            algorithm=algorithm,
        )

        _assert_match(out_ref, out_test, "output", self.ATOL, self.RTOL)

        dst_long = dst_indices.squeeze(1).long()
        _assert_match(
            state_ref[dst_long],
            state_test[dst_long],
            "dst_state",
            self.ATOL,
            self.RTOL,
        )


class TestSelectiveStateUpdateVarlen:
    """Test varlen (cu_seqlens) multi-token support."""

    ATOL = 1e-3
    RTOL = 1e-2
    NHEADS = 64
    DIM = 64
    DSTATE = 128
    NGROUPS = 8
    STATE_CACHE_SIZE = 512

    @pytest.mark.parametrize("algorithm", ["simple"])
    @pytest.mark.parametrize(
        "n_seqs,max_seqlen",
        [
            (1, 1),
            (1, 4),
            (4, 1),
            (4, 2),
            (4, 4),
            (16, 2),
            (16, 4),
        ],
    )
    def test_varlen_uniform(self, n_seqs, max_seqlen, algorithm):
        """All sequences have the same length."""
        torch.manual_seed(42)
        total_tokens = n_seqs * max_seqlen
        tensors = _make_base_tensors(
            total_tokens,
            self.NHEADS,
            self.DIM,
            self.DSTATE,
            self.NGROUPS,
            self.STATE_CACHE_SIZE,
        )

        cu_seqlens = torch.arange(
            0, total_tokens + 1, max_seqlen, device="cuda", dtype=torch.int32
        )

        perm = torch.randperm(self.STATE_CACHE_SIZE, device="cuda")
        src_indices = (
            perm[: n_seqs * max_seqlen].reshape(n_seqs, max_seqlen).to(torch.int32)
        )
        dst_indices = (
            perm[n_seqs * max_seqlen : 2 * n_seqs * max_seqlen]
            .reshape(n_seqs, max_seqlen)
            .to(torch.int32)
        )

        num_accepted = torch.ones(n_seqs, device="cuda", dtype=torch.int64)
        out = torch.empty(
            total_tokens, self.NHEADS, self.DIM, device="cuda", dtype=torch.bfloat16
        )

        state_ref = tensors["state"].clone()
        out_ref = out.clone()
        selective_state_update_varlen_triton(
            state_ref,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_indices,
            dst_state_batch_indices=dst_indices,
            pad_slot_id=PAD_SLOT_ID,
            out=out_ref,
            num_accepted_tokens=num_accepted,
            cu_seqlens=cu_seqlens,
        )

        state_test = tensors["state"].clone()
        out_test = out.clone()
        flashinfer.mamba.selective_state_update(
            state_test,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_indices,
            dst_state_batch_indices=dst_indices,
            pad_slot_id=PAD_SLOT_ID,
            out=out_test,
            num_accepted_tokens=num_accepted,
            cu_seqlens=cu_seqlens,
            cache_steps=max_seqlen,
            algorithm=algorithm,
        )

        _assert_match(out_ref, out_test, "output", self.ATOL, self.RTOL)

        for s in range(n_seqs):
            for t in range(max_seqlen):
                dst_slot = dst_indices[s, t].long().item()
                _assert_match(
                    state_ref[dst_slot],
                    state_test[dst_slot],
                    f"state[seq={s},token={t},slot={dst_slot}]",
                    self.ATOL,
                    self.RTOL,
                )

    @pytest.mark.parametrize("algorithm", ["simple"])
    @pytest.mark.parametrize("n_seqs", [4, 8])
    def test_varlen_variable_lengths(self, n_seqs, algorithm):
        """Sequences have different lengths (padded with PAD_SLOT_ID)."""
        max_seqlen = 6
        torch.manual_seed(42)

        seq_lens = torch.randint(1, max_seqlen + 1, (n_seqs,), device="cuda")
        total_tokens = seq_lens.sum().item()
        cu_seqlens = torch.zeros(n_seqs + 1, device="cuda", dtype=torch.int32)
        cu_seqlens[1:] = torch.cumsum(seq_lens, dim=0).to(torch.int32)

        tensors = _make_base_tensors(
            total_tokens,
            self.NHEADS,
            self.DIM,
            self.DSTATE,
            self.NGROUPS,
            self.STATE_CACHE_SIZE,
        )

        src_indices = torch.full(
            (n_seqs, max_seqlen), PAD_SLOT_ID, device="cuda", dtype=torch.int32
        )
        dst_indices = torch.full(
            (n_seqs, max_seqlen), PAD_SLOT_ID, device="cuda", dtype=torch.int32
        )
        perm = torch.randperm(self.STATE_CACHE_SIZE, device="cuda").to(torch.int32)
        slot_offset = 0
        for s in range(n_seqs):
            sl = seq_lens[s].item()
            src_indices[s, :sl] = perm[slot_offset : slot_offset + sl]
            dst_indices[s, :sl] = perm[
                slot_offset + self.STATE_CACHE_SIZE // 2 : slot_offset
                + self.STATE_CACHE_SIZE // 2
                + sl
            ]
            slot_offset += sl

        num_accepted = torch.ones(n_seqs, device="cuda", dtype=torch.int64)
        out = torch.empty(
            total_tokens, self.NHEADS, self.DIM, device="cuda", dtype=torch.bfloat16
        )

        state_ref = tensors["state"].clone()
        out_ref = out.clone()
        selective_state_update_varlen_triton(
            state_ref,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_indices,
            dst_state_batch_indices=dst_indices,
            pad_slot_id=PAD_SLOT_ID,
            out=out_ref,
            num_accepted_tokens=num_accepted,
            cu_seqlens=cu_seqlens,
        )

        state_test = tensors["state"].clone()
        out_test = out.clone()
        flashinfer.mamba.selective_state_update(
            state_test,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_indices,
            dst_state_batch_indices=dst_indices,
            pad_slot_id=PAD_SLOT_ID,
            out=out_test,
            num_accepted_tokens=num_accepted,
            cu_seqlens=cu_seqlens,
            cache_steps=max_seqlen,
            algorithm=algorithm,
        )

        _assert_match(out_ref, out_test, "output", self.ATOL, self.RTOL)


class TestSelectiveStateUpdateNumAcceptedTokens:
    """Test num_accepted_tokens for initial state selection."""

    ATOL = 1e-3
    RTOL = 1e-2
    NHEADS = 64
    DIM = 64
    DSTATE = 128
    NGROUPS = 8
    STATE_CACHE_SIZE = 512

    @pytest.mark.parametrize("algorithm", ["simple"])
    @pytest.mark.parametrize("n_seqs", [4, 8, 16])
    @pytest.mark.parametrize("num_accepted_dtype", [torch.int32, torch.int64])
    def test_num_accepted_selects_initial_state(
        self, n_seqs, num_accepted_dtype, algorithm
    ):
        """num_accepted_tokens controls which state slot to read as initial."""
        max_seqlen = 4
        total_tokens = n_seqs * max_seqlen
        torch.manual_seed(42)

        tensors = _make_base_tensors(
            total_tokens,
            self.NHEADS,
            self.DIM,
            self.DSTATE,
            self.NGROUPS,
            self.STATE_CACHE_SIZE,
        )

        cu_seqlens = torch.arange(
            0, total_tokens + 1, max_seqlen, device="cuda", dtype=torch.int32
        )

        num_accepted = torch.randint(
            1, max_seqlen + 1, (n_seqs,), device="cuda", dtype=num_accepted_dtype
        )

        perm = torch.randperm(self.STATE_CACHE_SIZE, device="cuda").to(torch.int32)
        src_indices = perm[: n_seqs * max_seqlen].reshape(n_seqs, max_seqlen)
        dst_indices = perm[n_seqs * max_seqlen : 2 * n_seqs * max_seqlen].reshape(
            n_seqs, max_seqlen
        )

        out = torch.empty(
            total_tokens, self.NHEADS, self.DIM, device="cuda", dtype=torch.bfloat16
        )

        state_ref = tensors["state"].clone()
        out_ref = out.clone()
        selective_state_update_varlen_triton(
            state_ref,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_indices,
            dst_state_batch_indices=dst_indices,
            pad_slot_id=PAD_SLOT_ID,
            out=out_ref,
            num_accepted_tokens=num_accepted,
            cu_seqlens=cu_seqlens,
        )

        state_test = tensors["state"].clone()
        out_test = out.clone()
        flashinfer.mamba.selective_state_update(
            state_test,
            tensors["x"],
            tensors["dt"],
            tensors["A"],
            tensors["B"],
            tensors["C"],
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src_indices,
            dst_state_batch_indices=dst_indices,
            pad_slot_id=PAD_SLOT_ID,
            out=out_test,
            num_accepted_tokens=num_accepted,
            cu_seqlens=cu_seqlens,
            cache_steps=max_seqlen,
            algorithm=algorithm,
        )

        _assert_match(out_ref, out_test, "output", self.ATOL, self.RTOL)

        for s in range(n_seqs):
            for t in range(max_seqlen):
                dst_slot = dst_indices[s, t].long().item()
                if dst_slot == PAD_SLOT_ID:
                    continue
                _assert_match(
                    state_ref[dst_slot],
                    state_test[dst_slot],
                    f"state[seq={s},token={t},num_accepted={num_accepted[s].item()}]",
                    self.ATOL,
                    self.RTOL,
                )


class TestSelectiveStateUpdateFixedLengthIndices:
    """Test state index options with fixed-length (4D) inputs and no cu_seqlens.

    On SM100+, "auto" picks the horizontal kernel from batch 32 on.
    """

    NHEADS = 64
    DIM = 64
    DSTATE = 128
    NGROUPS = 8
    NTOKENS = 4

    def _run(self, batch, algorithm, use_dst=False, use_num_accepted=False):
        """Return (reference, test) pairs of (output, full state cache)."""
        ntokens = self.NTOKENS
        total_tokens = batch * ntokens
        cache_size = 2 * total_tokens
        torch.manual_seed(42)
        tensors = _make_base_tensors(
            total_tokens,
            self.NHEADS,
            self.DIM,
            self.DSTATE,
            self.NGROUPS,
            cache_size,
        )
        slots = torch.randperm(cache_size, device="cuda").to(torch.int32)
        src = slots[:total_tokens].reshape(batch, ntokens)
        dst = slots[total_tokens:].reshape(batch, ntokens) if use_dst else None
        num_accepted = (
            torch.arange(batch, device="cuda") % ntokens + 1
            if use_num_accepted
            else None
        )

        # The reference only writes to destination slots. Without them the kernel writes the
        # last state back to the slot it was read from.
        ref_dst = dst
        if not use_dst:
            ref_dst = torch.full_like(src, PAD_SLOT_ID)
            if not use_num_accepted:
                ref_dst[:, -1] = src[:, 0]

        state_ref = tensors["state"].clone()
        out_ref = torch.empty_like(tensors["x"])
        selective_state_update_varlen_triton(
            state_ref,
            *(tensors[k] for k in ("x", "dt", "A", "B", "C")),
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src,
            dst_state_batch_indices=ref_dst,
            pad_slot_id=PAD_SLOT_ID,
            out=out_ref,
            # The reference writes per-token destination slots only when this is given. One
            # accepted token means the first slot, the same as leaving it out.
            num_accepted_tokens=(
                num_accepted
                if use_num_accepted
                else torch.ones(batch, device="cuda", dtype=torch.int64)
            ),
            cu_seqlens=torch.arange(
                0, total_tokens + 1, ntokens, device="cuda", dtype=torch.int32
            ),
        )

        state_test = tensors["state"].clone()
        x, dt, B, C = (
            tensors[k].unflatten(0, (batch, ntokens)) for k in ("x", "dt", "B", "C")
        )
        out_test = flashinfer.mamba.selective_state_update(
            state_test,
            x,
            dt,
            tensors["A"],
            B,
            C,
            D=tensors["D"],
            dt_bias=tensors["dt_bias"],
            dt_softplus=True,
            state_batch_indices=src,
            dst_state_batch_indices=dst,
            pad_slot_id=PAD_SLOT_ID,
            num_accepted_tokens=num_accepted,
            disable_state_update=use_num_accepted and not use_dst,
            algorithm=algorithm,
        )
        return (out_ref, state_ref), (out_test.flatten(0, 1), state_test)

    @pytest.mark.parametrize("batch", [31, 32])
    @pytest.mark.parametrize(
        "use_dst,use_num_accepted",
        [(False, False), (True, False), (False, True), (True, True)],
    )
    def test_auto(self, batch, use_dst, use_num_accepted):
        ref, test = self._run(batch, "auto", use_dst, use_num_accepted)
        _assert_match(ref[0], test[0], "output")
        _assert_match(ref[1], test[1], "state")

    @pytest.mark.parametrize("algorithm", ["vertical", "horizontal"])
    def test_2d_state_indices(self, algorithm):
        if get_compute_capability(torch.device("cuda"))[0] < 10:
            pytest.skip("Vertical/horizontal MTP kernel requires SM100+ (Blackwell)")
        if algorithm == "vertical" and not is_sm100a_supported(torch.device("cuda")):
            pytest.skip("Vertical MTP kernel is only tested on SM100")
        ref, test = self._run(4, algorithm)
        _assert_match(ref[0], test[0], "output")
        _assert_match(ref[1], test[1], "state")

    @pytest.mark.parametrize("algorithm", ["vertical", "horizontal"])
    @pytest.mark.parametrize(
        "option", ["dst_state_batch_indices", "num_accepted_tokens"]
    )
    def test_unsupported_option_raises(self, algorithm, option):
        if get_compute_capability(torch.device("cuda"))[0] < 10:
            pytest.skip("Vertical/horizontal MTP kernel requires SM100+ (Blackwell)")
        with pytest.raises(RuntimeError, match=f"does not support {option}"):
            self._run(
                4,
                algorithm,
                use_dst=option == "dst_state_batch_indices",
                use_num_accepted=option == "num_accepted_tokens",
            )
