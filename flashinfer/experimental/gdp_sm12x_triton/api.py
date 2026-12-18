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

"""Experimental SM12x Gated DeltaProduct (GDP) prefill, opt-in backend.

This is an explicit opt-in backend of
:func:`flashinfer.gdp_prefill.chunk_gated_delta_product`
(``backend="triton_sm12x"``).  It runs self-contained Triton kernels on
SM120 / SM121 (RTX 50-series, RTX PRO 5000/6000, DGX Spark) and follows the
caller's backend choice: it never reroutes a call to another backend.
"""

from __future__ import annotations

import numbers

import torch

from . import kernels as _k

_SUPPORTED_CAPABILITIES = ((12, 0), (12, 1))
_INDEX_DTYPES = (torch.int32, torch.int64)
_FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_QKV_DTYPES = (torch.bfloat16, torch.float16)
_MAX_HOUSEHOLDER = 4
_MIN_LOG_DECAY = -100.0


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Byte-range overlap of two dense tensors (both must be contiguous)."""
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def _check_pool_layout(tensor: torch.Tensor, H: int, V: int, K: int, name: str) -> None:
    """Require dense [H, V, K] rows and non-overlapping pool slots."""
    _check(
        tensor.stride(3) == 1
        and (V == 1 or tensor.stride(2) == K)
        and (H == 1 or tensor.stride(1) == V * K),
        f"{name} rows must be dense [H, V, K], got strides {tensor.stride()}",
    )
    _check(
        tensor.shape[0] <= 1 or tensor.stride(0) >= H * V * K,
        f"{name} slots must not overlap, got strides {tensor.stride()}",
    )


def _host_offsets(cu_seqlens: torch.Tensor, cu_seqlens_cpu):
    if cu_seqlens_cpu is not None:
        _check(
            isinstance(cu_seqlens_cpu, torch.Tensor)
            and cu_seqlens_cpu.device.type == "cpu"
            and cu_seqlens_cpu.ndim == 1
            and cu_seqlens_cpu.dtype in _INDEX_DTYPES
            and cu_seqlens_cpu.numel() == cu_seqlens.numel(),
            "cu_seqlens_cpu must be a CPU int32/int64 1-D tensor matching "
            "cu_seqlens length",
        )
        host = cu_seqlens_cpu.to(torch.int64)
    else:
        host = cu_seqlens.detach().to("cpu", torch.int64)
    return host


def _chunk_meta_lists(lengths, chunk_size: int):
    """Host-side chunk lists: (sequence, chunk) pairs and per-sequence offsets."""
    indices: list[tuple[int, int]] = []
    offsets = [0]
    for seq, length in enumerate(lengths):
        n_chunks = (length + chunk_size - 1) // chunk_size
        offsets.append(offsets[-1] + n_chunks)
        indices.extend((seq, c) for c in range(n_chunks))
    return indices, offsets


def _plan_tensors(host_offsets, lengths, num_householder: int, device: torch.device):
    """Upload the whole call plan with one host-to-device copy.

    The host offsets define both the chunk tables and the device addressing used
    by the kernels, so a stale ``cu_seqlens_cpu`` cannot size ``h`` from one plan
    and index it with another.  The upload is a blocking pageable copy (the route
    is eager-only); see the README.
    """
    real_indices, real_offsets = _chunk_meta_lists(lengths, _k.BT)
    sub_indices, sub_offsets = _chunk_meta_lists(
        [length * num_householder for length in lengths], _k.BT
    )
    num_seqs = len(lengths)
    flat = torch.cat(
        [
            torch.tensor(host_offsets, dtype=torch.int64),
            torch.tensor(real_offsets, dtype=torch.int64),
            torch.tensor(sub_offsets, dtype=torch.int64),
            torch.tensor(real_indices, dtype=torch.int64).reshape(-1),
            torch.tensor(sub_indices, dtype=torch.int64).reshape(-1),
        ]
    ).to(device)
    pos = 0
    cu_dev = flat[pos : pos + num_seqs + 1]
    pos += num_seqs + 1
    chunk_offsets_real = flat[pos : pos + num_seqs + 1]
    pos += num_seqs + 1
    chunk_offsets_sub = flat[pos : pos + num_seqs + 1]
    pos += num_seqs + 1
    n_real = len(real_indices)
    chunk_indices_real = (
        flat[pos : pos + 2 * n_real].view(n_real, 2)
        if n_real
        else flat.new_empty((0, 2))
    )
    pos += 2 * n_real
    n_sub = len(sub_indices)
    chunk_indices_sub = (
        flat[pos : pos + 2 * n_sub].view(n_sub, 2) if n_sub else flat.new_empty((0, 2))
    )
    return (
        cu_dev,
        chunk_indices_real,
        chunk_offsets_real,
        chunk_indices_sub,
        chunk_offsets_sub,
    )


def chunk_gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    num_householder: int = 1,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    output: torch.Tensor | None = None,
    output_state: torch.Tensor | None = None,
    *,
    state_indices: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
):
    """Run the experimental SM12x Triton GDP prefill on packed THD inputs."""
    _check(
        isinstance(num_householder, int)
        and not isinstance(num_householder, bool)
        and 1 <= num_householder <= _MAX_HOUSEHOLDER,
        f"num_householder must be an integer in [1, {_MAX_HOUSEHOLDER}], "
        f"got {num_householder!r}",
    )
    n = num_householder

    _check(
        isinstance(q, torch.Tensor) and q.ndim == 3 and q.device.type == "cuda",
        "q must be a 3-D CUDA tensor [T, H, K]",
    )
    device = q.device
    capability = torch.cuda.get_device_capability(device)
    _check(
        capability in _SUPPORTED_CAPABILITIES,
        f"backend='triton_sm12x' runs on SM120/SM121 only, got {capability}",
    )
    _check(
        q.dtype in _QKV_DTYPES,
        f"q/k/v must be bfloat16 or float16, got {q.dtype}",
    )
    _check(
        isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and k.device == device
        and v.device == device,
        "q, k and v must share device and dtype",
    )
    T, H, K = (int(x) for x in q.shape)
    _check(K > 0, f"head_size K must be positive, got {K}")
    _check(
        k.ndim == 3 and v.ndim == 3 and k.shape == (T * n, H, K),
        f"k must have shape {((T * n, H, K))}, got {tuple(k.shape)}",
    )
    _check(
        v.shape[0] == T * n and v.shape[1] == H and v.shape[2] >= 16,
        f"v must have shape [{T * n}, {H}, V>=16], got {tuple(v.shape)}",
    )
    V = int(v.shape[2])
    _check(K <= 128, f"head_size K <= 128 is supported, got {K}")

    _check(
        isinstance(cu_seqlens, torch.Tensor)
        and cu_seqlens.ndim == 1
        and cu_seqlens.dtype in _INDEX_DTYPES
        and cu_seqlens.device == device
        and cu_seqlens.numel() >= 1,
        "cu_seqlens must be a 1-D int32/int64 CUDA tensor [N + 1]",
    )
    cu_seqlens = cu_seqlens.contiguous()
    num_seqs = int(cu_seqlens.numel()) - 1
    host = _host_offsets(cu_seqlens, cu_seqlens_cpu)
    offsets_list = host.tolist()
    _check(
        offsets_list[0] == 0
        and all(b >= a for a, b in zip(offsets_list, offsets_list[1:], strict=False))
        and offsets_list[-1] <= T,
        "cu_seqlens must start at 0, be non-decreasing and end at most at T",
    )
    lengths = [b - a for a, b in zip(offsets_list, offsets_list[1:], strict=False)]
    _check(sum(lengths) == T, "cu_seqlens[-1] must equal the real token count T")

    if g is not None:
        _check(
            isinstance(g, torch.Tensor)
            and g.device == device
            and g.ndim == 2
            and tuple(g.shape) == (T, H)
            and g.dtype in _FLOAT_DTYPES,
            f"g must be a [{T}, {H}] float32/bfloat16/float16 tensor on {device}",
        )
    if beta is not None:
        _check(
            isinstance(beta, torch.Tensor)
            and beta.device == device
            and beta.ndim == 2
            and tuple(beta.shape) == (T * n, H)
            and beta.dtype in (torch.float32, q.dtype),
            f"beta must be a [{T * n}, {H}] float32 or q.dtype tensor on {device}",
        )

    if scale is None:
        scale_f = float(K) ** -0.5
    else:
        _check(
            isinstance(scale, numbers.Real) and not isinstance(scale, bool),
            f"scale must be a real number or None, got {scale!r}",
        )
        scale_f = float(K) ** -0.5 if float(scale) == 0.0 else float(scale)

    if not isinstance(output_final_state, bool):
        raise ValueError(
            f"output_final_state must be a bool, got {output_final_state!r}"
        )
    output_final_state = bool(output_final_state)
    use_qk_l2norm_in_kernel = bool(use_qk_l2norm_in_kernel)

    state_dtypes = (torch.float32, torch.bfloat16, torch.float16)
    pool_mode = state_indices is not None
    if pool_mode:
        _check(
            isinstance(state_indices, torch.Tensor)
            and state_indices.device == device
            and state_indices.ndim == 1
            and state_indices.shape[0] == num_seqs
            and state_indices.dtype in _INDEX_DTYPES,
            f"state_indices must be a [{num_seqs}] int32/int64 tensor on {device}",
        )
        state_indices = state_indices.contiguous()
        _check(
            isinstance(initial_state, torch.Tensor)
            and initial_state.device == device
            and initial_state.ndim == 4
            and initial_state.shape[0] >= 1
            and tuple(initial_state.shape[1:]) == (H, V, K)
            and initial_state.dtype in state_dtypes,
            "state_indices requires an initial_state pool [P, H, V, K] "
            "float32/bfloat16/float16",
        )
        if output_final_state:
            _check(
                isinstance(output_state, torch.Tensor)
                and output_state.device == device
                and output_state.ndim == 4
                and output_state.shape[0] >= 1
                and tuple(output_state.shape[1:]) == (H, V, K)
                and output_state.dtype in state_dtypes,
                "state_indices with output_final_state requires an output_state "
                "pool [P, H, V, K]",
            )
            _check_pool_layout(output_state, H, V, K, "output_state")
    else:
        if initial_state is not None:
            _check(
                isinstance(initial_state, torch.Tensor)
                and initial_state.device == device
                and initial_state.ndim == 4
                and tuple(initial_state.shape) == (num_seqs, H, V, K)
                and initial_state.dtype in state_dtypes,
                f"initial_state must be a [{num_seqs}, {H}, {V}, {K}] "
                "float32/bfloat16/float16 tensor",
            )
        if output_final_state and output_state is not None:
            _check(
                isinstance(output_state, torch.Tensor)
                and output_state.device == device
                and output_state.ndim == 4
                and tuple(output_state.shape) == (num_seqs, H, V, K)
                and output_state.dtype in state_dtypes,
                f"output_state must be a [{num_seqs}, {H}, {V}, {K}] "
                "float32/bfloat16/float16 tensor",
            )
            _check(
                output_state.is_contiguous(),
                "dense output_state must be contiguous",
            )
            if initial_state is not None and initial_state.dtype != output_state.dtype:
                _check(
                    output_state.dtype == torch.float32,
                    "initial_state and output_state must share a dtype, except a "
                    "bfloat16/float16 initial_state into a float32 output_state",
                )

    if output is not None:
        _check(
            isinstance(output, torch.Tensor)
            and output.device == device
            and output.ndim == 3
            and tuple(output.shape) == (T, H, V)
            and output.dtype == v.dtype,
            f"output must be a [{T}, {H}, {V}] {v.dtype} tensor on {device}",
        )

    # ---- host-side chunk metadata (no chunk work for empty batches) ----------
    (
        cu_dev,
        chunk_indices_real,
        chunk_offsets_real,
        chunk_indices_sub,
        chunk_offsets_sub,
    ) = _plan_tensors(offsets_list, lengths, n, device)
    num_chunks_real = int(chunk_indices_real.shape[0])
    cu_sub = (cu_dev * n).contiguous()

    # ---- gate preparation ---------------------------------------------------
    if g is None:
        g_log = torch.zeros((T, H), dtype=torch.float32, device=device)
    else:
        # ``g`` is linear-space alpha in (0, 1].  Non-positive values (outside
        # the contract, and reachable when an FP16 alpha underflows) are mapped
        # to a finite very negative log so the pairwise exp2 differences stay
        # finite and the state decays to zero instead of producing NaN.  Positive
        # values, including FP32 subnormals, are logged as supplied; Triton's
        # fp32 exp2 flushes decay factors below the normal range to zero.
        g_f = g.to(torch.float32).contiguous()
        positive = g_f > 0
        g_log = torch.where(
            positive,
            torch.log(torch.where(positive, g_f, torch.ones_like(g_f))),
            torch.full_like(g_f, _MIN_LOG_DECAY),
        ).contiguous()
    if beta is None:
        beta_f = torch.ones((T * n, H), dtype=torch.float32, device=device)
    else:
        beta_f = beta.to(torch.float32).contiguous()

    with torch.cuda.device(device):
        g_sub = torch.zeros((T * n, H), dtype=torch.float32, device=device)
        if T > 0:
            g_sub[::n] = g_log

        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        if use_qk_l2norm_in_kernel:
            q_c = _k.l2norm_rows(q_c)
            k_c = _k.l2norm_rows(k_c)

        g2_real = _k.local_cumsum(g_log, cu_dev, chunk_indices_real, H)
        g2_sub = _k.local_cumsum(g_sub, cu_sub, chunk_indices_sub, H)
        A = _k.scaled_dot_kkt(k_c, g2_sub, beta_f, cu_sub, chunk_indices_sub, H, K)
        M = _k.solve_tril(A, cu_sub, chunk_indices_sub, H, torch.float32)
        w, u = _k.compute_wy(
            k_c, v_c, beta_f, g2_sub, M, cu_sub, chunk_indices_sub, H, K, V
        )

        # ---- incoming state -------------------------------------------------
        h0 = None
        if initial_state is not None:
            if pool_mode:
                pool_size = int(initial_state.shape[0])
                slots = state_indices.to(torch.int64)
                valid = (slots >= 0) & (slots < pool_size)
                safe = torch.where(valid, slots, torch.zeros_like(slots))
                gathered = (
                    initial_state.index_select(0, safe)
                    .transpose(2, 3)
                    .to(torch.float32)
                    .contiguous()
                )
                h0 = torch.where(
                    valid[:, None, None, None], gathered, torch.zeros_like(gathered)
                )
            else:
                h0 = initial_state.transpose(2, 3).to(torch.float32).contiguous()

        h, v_new, ht = _k.fwd_h(
            k_c,
            w,
            u,
            g2_sub,
            cu_sub,
            chunk_offsets_real,
            chunk_offsets_sub,
            num_chunks_real,
            num_seqs,
            H,
            K,
            V,
            n,
            h0=h0,
            output_final_state=output_final_state,
        )

        # ---- output ---------------------------------------------------------
        copy_back = False
        if output is None:
            out = torch.empty((T, H, V), dtype=v_c.dtype, device=device)
            out_target = out
        elif output.is_contiguous() and not (
            _overlaps(output, q_c) or _overlaps(output, k_c)
        ):
            out_target = output
            out = output
        else:
            out_target = torch.empty((T, H, V), dtype=v_c.dtype, device=device)
            out = output
            copy_back = True
        out_target = _k.fwd_o(
            q_c,
            k_c,
            v_new,
            h,
            g2_real,
            cu_dev,
            chunk_indices_real,
            chunk_offsets_real,
            scale_f,
            H,
            K,
            V,
            n,
            out=out_target,
        )
        if copy_back:
            output.copy_(out_target)
            out = output

        # ---- final state ----------------------------------------------------
        final_state = None
        if output_final_state:
            if pool_mode:
                if num_seqs > 0:
                    _k.scatter_state(ht, output_state, state_indices, H, K, V)
                final_state = output_state
            elif output_state is None:
                final_state = ht.transpose(2, 3).contiguous()
            else:
                if num_seqs > 0:
                    output_state.copy_(ht.transpose(2, 3).to(output_state.dtype))
                final_state = output_state

        result = (out, final_state) if output_final_state else out
    return result
