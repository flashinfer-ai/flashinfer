# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""FlashInfer-compatible public entry of the explicit B300 GDN prefill backend."""

import torch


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
    *,
    use_cp="auto",
    max_seqlen=None,
    gate_domain="linear",
    cu_seqlens_cpu=None,
):
    """Same calling contract as flashinfer.gdn_prefill.chunk_gated_delta_rule for
    packed FP16/BF16 Q/K/V (head size 128), FP32 gates (linear alpha by default,
    natural-log with gate_domain="log") and beta, int32/int64 offsets and FP32
    V-first states.  max_seqlen / cu_seqlens_cpu are optional hints (unused)."""
    del max_seqlen, cu_seqlens_cpu
    if gate_domain not in ("linear", "log") or use_cp != "auto":
        raise ValueError('Requires gate_domain "linear" or "log" and use_cp="auto"')
    if use_qk_l2norm_in_kernel:
        raise ValueError("In-kernel Q/K L2 normalization is not supported")
    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3:
        raise ValueError(
            "Requires packed rank-three Q/K/V with Q and K sharing a shape"
        )
    t, hq, dk = q.shape
    hv = v.shape[1]
    if v.shape[0] != t or dk != 128 or v.shape[2] != 128 or hv % hq != 0:
        raise ValueError(
            "Requires head dimension 128, matching tokens and Hv % Hq == 0"
        )
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Q/K/V must be float16 or bfloat16")
    if any(x is None for x in (g, beta, cu_seqlens)):
        raise ValueError("Gates, beta and packed offsets are required")
    if cu_seqlens.dtype not in (torch.int32, torch.int64) or cu_seqlens.ndim != 1:
        raise ValueError("cu_seqlens must be a 1-D int32 or int64 tensor")
    n = cu_seqlens.numel() - 1
    specs = [
        (q, q.shape, q.dtype),
        (k, q.shape, q.dtype),
        (v, v.shape, q.dtype),
        (g, (t, hv), torch.float32),
        (beta, (t, hv), torch.float32),
        (cu_seqlens, cu_seqlens.shape, cu_seqlens.dtype),
    ]
    if initial_state is not None:
        specs.append((initial_state, (n, hv, 128, 128), torch.float32))
    for tensor, shape, dtype in specs:
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError("Unsupported tensor shape, dtype or stride")
        if not tensor.is_cuda or tensor.device != q.device or tensor.requires_grad:
            raise ValueError("Requires inference tensors on one CUDA device")
    for name, target, shape, dtype in (
        ("output", output, v.shape, q.dtype),
        ("output_state", output_state, (n, hv, 128, 128), torch.float32),
    ):
        if target is not None and (
            target.shape != shape
            or target.dtype != dtype
            or target.device != q.device
            or not target.is_contiguous()
            or target.data_ptr() % 16 != 0
            or target.requires_grad
        ):
            raise ValueError(f"Unsupported {name} buffer")
    props = torch.cuda.get_device_properties(q.device)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        raise ValueError("This backend is qualified only on B300 SM103 with 148 SMs")
    from .kernel import run as kernel

    # The kernels read the V-first initial state and write the V-first final
    # state (into output_state when given) directly; no layout conversions.
    with torch.cuda.device(q.device):
        result, final = kernel(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            g.unsqueeze(0),
            beta.unsqueeze(0),
            128**-0.5 if scale is None or scale == 0.0 else float(scale),
            initial_state,
            cu_seqlens,
            output=None if output is None else output.unsqueeze(0),
            final=output_state,
            lin=gate_domain == "linear",
        )
        result = result.squeeze(0) if output is None else output
        if output_final_state:
            return result, final
        return result


run = chunk_gated_delta_rule
