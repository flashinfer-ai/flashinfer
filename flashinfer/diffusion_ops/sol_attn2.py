"""Inference utilities for Sol-Attn2 saved attention state."""

from typing import Optional

import torch

from ..api_logging import flashinfer_experimental_api


@flashinfer_experimental_api
def sol_attn2_apply_sinks(
    output: torch.Tensor,
    basis: torch.Tensor,
    denominator: torch.Tensor,
    sinks: torch.Tensor,
    *,
    prefix: int = 0,
    padded_tokens: Optional[int] = None,
) -> torch.Tensor:
    """Apply per-head learned sinks and restore token order in a single pass.

    Calling this experimental inference API opts in to a JIT-only Triton kernel.
    Supply a normalized, pre-sink output from Sol-Attn2 and its saved FP32
    normalizer. The sink contributes softmax mass and a zero value. Use this
    operation once, after attention over all keys. It has no backward pass.

    Parameters
    ----------
    output : torch.Tensor
        Contiguous BF16 CUDA tensor of shape [tokens, heads, 128].
    basis, denominator : torch.Tensor
        Contiguous FP32 [heads, tokens] tensors on the same device. The
        natural log mass is log(denominator) + log(2) * basis.
    sinks : torch.Tensor
        Contiguous FP32 [heads] logits in natural log units.
    prefix : int
        Number of trailing tokens moved to the front before attention,
        between 0 and tokens inclusive. Pass 0 for unpermuted dense input.
    padded_tokens : int, optional
        Output length including zero padding. Defaults to tokens.

    Returns
    -------
    torch.Tensor
        Contiguous BF16 [padded_tokens, heads, 128] in original token order.
    """
    if output.ndim != 3 or output.shape[2] != 128 or output.numel() == 0:
        raise ValueError("Expected nonempty output with shape [tokens, heads, 128]")
    tokens, heads, _ = output.shape
    if (
        not output.is_cuda
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
    ):
        raise ValueError("Expected contiguous BF16 CUDA output")
    for name, state, shape in (
        ("basis", basis, (heads, tokens)),
        ("denominator", denominator, (heads, tokens)),
        ("sinks", sinks, (heads,)),
    ):
        if (
            state.device != output.device
            or state.dtype != torch.float32
            or state.shape != shape
            or not state.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous FP32 {name} with shape {shape} on {output.device}"
            )
    if type(prefix) is not int or not 0 <= prefix <= tokens:
        raise ValueError("prefix must be an integer between 0 and tokens")
    if padded_tokens is None:
        padded_tokens = tokens
    if type(padded_tokens) is not int or padded_tokens < tokens:
        raise ValueError("padded_tokens must be an integer at least as large as tokens")
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (output, basis, denominator, sinks)
    ):
        raise ValueError("Sol-Attn2 sink correction is inference-only")

    from ..experimental.sol_attn2 import apply_sinks

    return apply_sinks(output, basis, denominator, sinks, prefix, padded_tokens)
