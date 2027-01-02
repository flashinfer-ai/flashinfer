"""Inference utilities for Sol-Attn2 saved attention state."""

from typing import NamedTuple, Optional, Tuple, Union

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

    Calling this experimental inference API opts in to a JIT-only CuTe DSL kernel.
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

    from ..experimental.sol_attn2.cute_kernels import apply_sinks

    return apply_sinks(output, basis, denominator, sinks, prefix, padded_tokens)


class SolAttn2State(NamedTuple):
    """Pre-sink state in rotated order. All three views share one allocation."""

    words: torch.Tensor
    basis: torch.Tensor
    denominator: torch.Tensor


@flashinfer_experimental_api
def sol_attn2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    prefix: int = 0,
    beta: float = 0.85,
    sinks: Optional[torch.Tensor] = None,
    padded_tokens: Optional[int] = None,
    return_state: bool = False,
    fp4_format: str = "int4",
) -> Union[torch.Tensor, Tuple[torch.Tensor, SolAttn2State]]:
    """Run experimental Sol-Attn2 on one MAGI-2 GQA shard, after RoPE.

    Pass BF16 CUDA Q [T,8,128] and K/V [T,1,128], without padding. Inputs
    may be contiguous or split views of a contiguous [T,10,128] tensor.
    The last prefix rows are rotated to the front for routing. Forced
    blocks round up to 64 rows. Use prefix=T for Dense4, which still uses
    four-bit arithmetic. beta controls selection of exact blocks.

    Optional contiguous FP32 sinks [8] are natural-log logits. The kernel
    applies them once, restores the original order and writes BF16 [P,8,128]
    with zeros from T to P = padded_tokens (default T). Do not apply a second
    sink correction. return_state=True also returns the pre-sink routing
    words [8,ceil(T/128),ceil(T/2048)] and FP32 basis and denominator [8,T]
    in rotated order. The denominator includes the probability grid unit
    correction. Log mass is log(denominator) + log(2) * basis.

    This explicit inference-only call JIT-compiles on first use. Warm up
    before graph capture. SM103 uses int4. SM107 requires explicit "e2m1",
    a different Q/K/V codebook with different numerical results.
    """
    if q.ndim != 3 or q.shape[1:] != (8, 128) or not 0 < q.shape[0] <= 2**31 - 256:
        raise ValueError("expected nonempty q of shape [T,8,128]")
    tokens = q.shape[0]
    if k.shape != (tokens, 1, 128) or v.shape != k.shape:
        raise ValueError("expected k and v of shape [T,1,128]")
    for name, x in (("q", q), ("k", k), ("v", v)):
        if (
            not x.is_cuda
            or x.device != q.device
            or x.dtype != torch.bfloat16
            or x.stride() not in ((1280, 128, 1), (x.shape[1] * 128, 128, 1))
            or x.data_ptr() % 16
        ):
            raise ValueError(
                f"{name} must be 16-byte aligned BF16 CUDA, contiguous or packed QKV, on {q.device}"
            )
    if sinks is not None and (
        sinks.shape != (8,)
        or sinks.device != q.device
        or sinks.dtype != torch.float32
        or not sinks.is_contiguous()
    ):
        raise ValueError("sinks must be contiguous FP32 [8] on the QKV device")
    if type(prefix) is not int or not 0 <= prefix <= tokens:
        raise ValueError("prefix must be an integer in [0,T]")
    if type(beta) not in (float, int) or not abs(beta) <= 1e10:
        raise ValueError("beta must be finite with absolute value <= 1e10")
    if padded_tokens is None:
        padded_tokens = tokens
    if type(padded_tokens) is not int or not tokens <= padded_tokens < 2**31:
        raise ValueError("padded_tokens must be an integer in [T,2**31)")
    if type(return_state) is not bool:
        raise ValueError("return_state must be a bool")
    if torch.is_grad_enabled() and any(
        x is not None and x.requires_grad for x in (q, k, v, sinks)
    ):
        raise ValueError("sol_attn2 is inference-only")

    from ..experimental.sol_attn2.forward import run

    out, state = run(q, k, v, prefix, float(beta), sinks, padded_tokens, fp4_format)
    return (out, SolAttn2State(*state)) if return_state else out
