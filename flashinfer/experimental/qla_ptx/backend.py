# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Adapt the stable API dispatch to the explicit backend."""


def run(q, k, v, **options):
    import torch

    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3:
        raise ValueError("Requires packed rank-three Q/K/V with matching Q/K")
    tokens, heads, dim = q.shape
    value_heads = v.shape[1]
    if not (1 <= tokens <= 262144 and 1 <= heads <= 32 and 1 <= value_heads <= 64):
        raise NotImplementedError("Outside the qualified token/head geometry")
    if dim != 128 or v.shape != (tokens, value_heads, 128) or value_heads % heads:
        raise NotImplementedError("Requires dimension 128 and grouped value heads")
    if tokens * value_heads * 128 > 2**31:
        raise NotImplementedError("Tensor indexing exceeds the qualified range")
    tensors = [q, k, v] + [
        options[key]
        for key in (
            "g",
            "beta",
            "initial_state",
            "cu_seqlens",
            "output",
            "output_state",
        )
        if options.get(key) is not None
    ]
    for tensor in tensors:
        if not tensor.is_cuda or tensor.device != q.device or tensor.requires_grad:
            raise ValueError("Requires inference CUDA tensors on one device")
        if tensor.data_ptr() % 16:
            raise ValueError("Requires 16-byte-aligned tensor storage")
    offsets = options.get("cu_seqlens")
    if offsets is not None and (
        offsets.ndim != 1
        or offsets.dtype not in (torch.int32, torch.int64)
        or not 2 <= offsets.numel() <= 33
    ):
        raise ValueError("Requires 1..32 packed sequences and int32/int64 offsets")

    from .api import chunk_gated_delta_rule

    supported = {
        "output",
        "cu_seqlens_cpu",
        "state_checkpoints",
        "gate_domain",
        "checkpoint_every_n_tokens",
        "initial_state",
        "scale",
        "output_final_state",
        "use_qk_l2norm_in_kernel",
        "_cp_chunk_len",
        "checkpoint_state_indices",
        "beta_is_logit",
        "prefix_lens",
        "g",
        "max_seqlen",
        "cu_seqlens",
        "A_log",
        "beta",
        "output_state_indices",
        "checkpoint_cu_starts",
        "use_cp",
        "state_indices",
        "use_affine_split",
        "use_gate_in_kernel",
        "dt_bias",
        "output_state",
    }
    for key in tuple(options):
        if key not in supported:
            value = options.pop(key)
            if (
                value is not None
                and value is not False
                and not (type(value) is int and value == 0)
            ):
                raise NotImplementedError(f"Unsupported option: {key}")
    return chunk_gated_delta_rule(q, k, v, **options)
