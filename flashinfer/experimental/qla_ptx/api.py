# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""FlashInfer-compatible public entry point of the cuda GDN prefill kernels.

Same calling contract as ``flashinfer.gdn_prefill.chunk_gated_delta_rule``
for packed varlen prefill (the official ``bench_gdn_prefill.py`` call):
FP16 or BF16 Q/K/V ``[T, H, 128]``, FP32 gates in the linear (default) or log
domain, activated FP32 beta, int32 or int64 offsets, ``scale=None`` for
``1 / sqrt(128)``, FP32 V-first ``[N, Hv, V, K]`` initial / final states,
optional ``output`` / ``output_state`` buffers. No CPU metadata is needed.

Every representation conversion the kernels need runs inside this call and
therefore inside the caller's timing: the FP16 kernels read linear gates and
int64 offsets directly (log taken in-kernel), the BF16 kernels take log gates
and int32 offsets (converted here when given otherwise); missing gate / beta /
state defaults are materialized here. The GDN arithmetic itself is the
precompiled GPU kernels (FP16 inputs use the FP16 operand kernels;
no FP16 -> BF16 conversion of Q/K/V happens).
"""

import torch

D = 128


def _unsupported(name):
    raise NotImplementedError(f"chunk_gated_delta_rule (cuda): {name} is not supported")


def _byte_span(tensor):
    if tensor is None or tensor.numel() == 0:
        return None
    elements = 1 + sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    start = tensor.data_ptr()
    return start, start + elements * tensor.element_size()


def _reject_overlap(inputs, outputs):
    for index, target in enumerate(outputs):
        destination = _byte_span(target)
        if destination is None:
            continue
        for source in (*inputs, *outputs[:index]):
            if source is None or source.device != target.device:
                continue
            span = _byte_span(source)
            if (
                span is not None
                and destination[0] < span[1]
                and span[0] < destination[1]
            ):
                raise ValueError("Output buffers must not overlap inputs or each other")


def chunk_gated_delta_rule(
    q,
    k,
    v,
    g=None,
    beta=None,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=False,
    output=None,
    output_state=None,
    state_checkpoints=None,
    checkpoint_cu_starts=None,
    checkpoint_every_n_tokens=0,
    use_cp="auto",
    state_indices=None,
    _cp_chunk_len=None,
    backend="auto",
    max_seqlen=None,
    *,
    gate_domain="linear",
    use_gate_in_kernel=False,
    A_log=None,
    dt_bias=None,
    beta_is_logit=False,
    cu_seqlens_cpu=None,
    output_state_indices=None,
    checkpoint_state_indices=None,
    prefix_lens=None,
    use_affine_split=False,
):
    """See module docstring. ``backend`` / ``max_seqlen`` / ``cu_seqlens_cpu``
    are accepted for signature parity and not needed; ``use_cp`` must be
    "auto" (the candidate chooses its own context parallelism)."""
    for name, value in (
        ("use_qk_l2norm_in_kernel", use_qk_l2norm_in_kernel),
        ("state_checkpoints", state_checkpoints is not None),
        ("checkpoint_cu_starts", checkpoint_cu_starts is not None),
        ("checkpoint_every_n_tokens", checkpoint_every_n_tokens != 0),
        ("state_indices", state_indices is not None),
        ("_cp_chunk_len", _cp_chunk_len is not None),
        ("use_gate_in_kernel", use_gate_in_kernel),
        ("A_log", A_log is not None),
        ("dt_bias", dt_bias is not None),
        ("beta_is_logit", beta_is_logit),
        ("output_state_indices", output_state_indices is not None),
        ("checkpoint_state_indices", checkpoint_state_indices is not None),
        ("prefix_lens", prefix_lens is not None),
        ("use_affine_split", use_affine_split),
        ("use_cp other than 'auto'", use_cp != "auto"),
    ):
        if value:
            _unsupported(name)
    if gate_domain not in ("linear", "log"):
        raise ValueError(f"gate_domain must be 'linear' or 'log', got {gate_domain!r}")
    if cu_seqlens is None:
        _unsupported("cu_seqlens=None (dense batch layout)")
    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3:
        raise ValueError("Requires packed [T, H, D] Q/K/V with Q and K sharing a shape")
    t, hq, dk = q.shape
    hv = v.shape[1]
    if dk != D or v.shape[2] != D or v.shape[0] != t:
        _unsupported("head size other than 128")
    if hv % hq:
        _unsupported("value heads not a multiple of the Q/K heads")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype:
        _unsupported(f"Q/K dtype {q.dtype}")
    if v.dtype != q.dtype:
        _unsupported("V dtype different from Q/K")
    if not q.is_cuda:
        raise ValueError("Requires CUDA tensors")
    props = torch.cuda.get_device_properties(q.device)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        _unsupported("devices other than B300 (SM103, 148 SMs)")
    n = cu_seqlens.numel() - 1
    if n < 1:
        raise ValueError("cu_seqlens must contain at least two entries")
    _reject_overlap(
        (q, k, v, g, beta, initial_state, cu_seqlens), (output, output_state)
    )
    dev = q.device
    q, k, v = (x if x.is_contiguous() else x.contiguous() for x in (q, k, v))
    # Representation conversions (inside the measured call). The FP16 kernel
    # set reads FlashInfer's linear gates and
    # int64 offsets directly (no conversion launch on the official call); the
    # BF16 set takes log gates and int32 offsets.
    fp16 = q.dtype == torch.float16
    want = torch.int64 if fp16 else torch.int32
    cu = cu_seqlens if cu_seqlens.dtype == want else cu_seqlens.to(want)
    if not cu.is_contiguous():
        cu = cu.contiguous()
    if g is None:
        gl = (torch.ones if fp16 else torch.zeros)(
            (t, hv), device=dev, dtype=torch.float32
        )
    else:
        if g.shape != (t, hv):
            raise ValueError(f"g must have shape {(t, hv)}, got {tuple(g.shape)}")
        gf = g if g.dtype == torch.float32 else g.float()
        if fp16:
            gl = (gf if gate_domain == "linear" else torch.exp(gf)).clamp_min(
                torch.finfo(torch.float32).tiny
            )
        else:
            gl = torch.log(gf) if gate_domain == "linear" else gf
        if not gl.is_contiguous():
            gl = gl.contiguous()
    if beta is None:
        bt = torch.ones((t, hv), device=dev, dtype=torch.float32)
    else:
        if beta.shape != (t, hv):
            raise ValueError(f"beta must have shape {(t, hv)}, got {tuple(beta.shape)}")
        bt = beta if beta.dtype == torch.float32 else beta.float()
        if not bt.is_contiguous():
            bt = bt.contiguous()
    if initial_state is None:
        h0 = torch.zeros((n, hv, D, D), device=dev, dtype=torch.float32)
    else:
        if initial_state.shape != (n, hv, D, D):
            raise ValueError("initial_state must be [num_seqs, Hv, 128, 128]")
        if initial_state.dtype != torch.float32:
            _unsupported(f"initial_state dtype {initial_state.dtype}")
        h0 = (
            initial_state
            if initial_state.is_contiguous()
            else initial_state.contiguous()
        )
    if scale is None or scale == 0.0:
        scale = D**-0.5
    if output is not None and (
        output.shape != (t, hv, D)
        or output.dtype != q.dtype
        or output.device != dev
        or not output.is_contiguous()
        or output.data_ptr() % 16
    ):
        raise ValueError("Unsupported output buffer")
    if output_state is not None and (
        output_state.shape != (n, hv, D, D)
        or output_state.dtype != torch.float32
        or output_state.device != dev
        or not output_state.is_contiguous()
        or output_state.data_ptr() % 16
    ):
        raise ValueError("Unsupported output_state buffer")
    from .kernel import run as kernel

    with torch.cuda.device(dev):
        result, final = kernel(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            gl.unsqueeze(0),
            bt.unsqueeze(0),
            float(scale),
            h0,
            cu,
            output=None if output is None else output.unsqueeze(0),
            final=output_state,
            max_seqlen=max_seqlen,
        )
    result = output if output is not None else result.squeeze(0)
    if output_final_state:
        return result, final
    return result
