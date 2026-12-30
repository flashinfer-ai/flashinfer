# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer adapter for cuDNN Frontend's batch-invariant GDN forward."""

from __future__ import annotations

import functools
from typing import Dict, Optional, Sequence, Tuple, Union

import torch

from ..support import (
    BatchInvariantUnsupportedError,
    check_device,
    check_no_overlap,
    unsupported,
)
from .spec import CLASS, GDN_ARCHS


@functools.cache
def _cudnn_ops():
    from cudnn import ops

    return ops


def _pool_metadata(tensor, name, pool, output):
    if not isinstance(tensor, torch.Tensor) or tensor.is_contiguous():
        return tensor
    # cuDNN can only check the copy. Validate the original strided buffer
    # before a pool or output write can overwrite its contents.
    writes = [
        (n, t)
        for n, t in (("initial_state", pool), ("output", output))
        if isinstance(t, torch.Tensor) and t.device == tensor.device
    ]
    try:
        check_no_overlap(writes, [(name, tensor)])
    except ValueError as exc:
        raise BatchInvariantUnsupportedError(str(exc)) from exc
    return tensor.contiguous()


def chunk_gated_delta_rule_batch_invariant(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    *,
    scale: Optional[float],
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    cu_seqlens: Optional[torch.Tensor],
    cu_seqlens_cpu: Optional[Union[Sequence[int], torch.Tensor]],
    use_qk_l2norm_in_kernel: bool,
    output: Optional[torch.Tensor],
    output_state: Optional[torch.Tensor],
    state_indices: Optional[torch.Tensor],
    prefix_lens: Optional[torch.Tensor],
    train_states: Optional[torch.Tensor],
    gate_domain: str,
    backend: str,
    use_cp,
    refused: Dict[str, object],
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    if backend != "auto":
        raise unsupported(
            CLASS,
            f'backend="{backend}" with batch_invariant=True',
            'backend="auto" (the class is the kernel)',
        )
    if use_cp != "auto":
        raise unsupported(
            CLASS,
            f"use_cp={use_cp!r}",
            'use_cp="auto" (the class runs without context parallelism)',
        )
    for name, value in refused.items():
        if value is None or value is False or (isinstance(value, int) and value == 0):
            continue
        raise unsupported(CLASS, f"{name}={value!r}", "the class's own inputs")
    if gate_domain != "log" or not use_qk_l2norm_in_kernel:
        raise unsupported(
            CLASS,
            'gate_domain="linear" or use_qk_l2norm_in_kernel=False',
            'log-domain gates (gate_domain="log") and the in-kernel Q / K l2-norm',
        )
    check_device(q.device, CLASS, GDN_ARCHS)
    if int((torch.version.cuda or "0").split(".")[0]) < 13:
        raise unsupported(
            CLASS, f"a torch build for CUDA {torch.version.cuda}", "CUDA 13"
        )

    # The row kernels consume contiguous indices. FlashInfer also accepts
    # strided slot ids and host prefix lengths on the pool path.
    if initial_state is not None:
        state_indices = _pool_metadata(
            state_indices, "state_indices", initial_state, output
        )
        if isinstance(prefix_lens, torch.Tensor) and prefix_lens.device.type == "cpu":
            prefix_lens = prefix_lens.to(q.device)
        prefix_lens = _pool_metadata(prefix_lens, "prefix_lens", initial_state, output)
        cu_seqlens = _pool_metadata(cu_seqlens, "cu_seqlens", initial_state, output)

    try:
        forward = _cudnn_ops().gated_delta_net_forward
    except (AttributeError, ImportError, NotImplementedError) as exc:
        raise unsupported(
            CLASS,
            f"the installed cuDNN Frontend ({exc})",
            "nvidia-cudnn-frontend>=1.36.0 with gated_delta_net_forward",
        ) from exc

    # FlashInfer permits inference tensors as writable buffers on pool calls.
    # Mutate them only in inference mode. Allocate any implicit output in the
    # caller's mode and keep stateless / training calls under their own rules.
    if (
        isinstance(initial_state, torch.Tensor)
        and not torch.is_inference_mode_enabled()
        and (
            initial_state.is_inference()
            or (isinstance(output, torch.Tensor) and output.is_inference())
        )
    ):
        if output is None:
            output = torch.empty_like(v)
        forward = torch.inference_mode()(forward)

    try:
        result = forward(
            q,
            k,
            v,
            g,
            beta,
            batch_invariant=True,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            output=output,
            output_state=output_state,
            state_indices=state_indices,
            prefix_lens=prefix_lens,
            train_states=train_states,
            gate_domain=gate_domain,
        )
    except (ImportError, NotImplementedError) as exc:
        raise unsupported(
            CLASS,
            f"the installed cuDNN Frontend ({exc})",
            "nvidia-cudnn-frontend>=1.36.0 with a compatible CuTe DSL compiler",
        ) from exc
    except (TypeError, ValueError) as exc:
        # cuDNN's GDN input errors derive from ValueError. Keep graph and
        # execution failures as RuntimeErrors so callers can distinguish them.
        raise BatchInvariantUnsupportedError(
            f"batch_invariant=True ({CLASS}): {exc}"
        ) from exc
    if output_final_state:
        return result["output"], result["final_state"]
    return result["output"]
