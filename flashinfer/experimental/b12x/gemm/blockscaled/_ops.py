"""Opaque prepared packed calls with exact caller-buffer mutation effects."""

from __future__ import annotations

import torch

from b12x.preparation import Plan
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x._lib.utils import cuda_stream_to_int


def _execute(
    source,
    values,
    scales,
    global_scale,
    activation_scale,
    workspace,
    out,
    global_scale_kind,
    stream,
    plan_handle,
    required_mode,
    expected_m=None,
):
    declaration = plan_from_handle(plan_handle) if plan_handle else None
    if declaration is None:
        from ._preparation import heuristic_plan
        from ._tuning import BlockscaledQuery

        declaration = heuristic_plan(
            BlockscaledQuery(
                recipe="mxfp8" if values.dtype == torch.float8_e4m3fn else "nvfp4",
                num_tokens=source.numel() // source.shape[-1],
                in_features=source.shape[-1],
                padded_in_features=values.shape[-1]
                * (2 if values.dtype == torch.uint8 else 1),
                out_features=values.shape[0],
                global_scale_kind=global_scale_kind,
                expected_m=expected_m,
                activation_mode="a16" if required_mode == "a16" else "auto",
                activation_scale_available=activation_scale is not None,
                source_contiguous=source.is_contiguous(),
                source_aligned=source.data_ptr() % 16 == 0,
                output_mode="functional" if out is None else "provided",
                workspace_form="owned" if workspace is None else "provided",
                workspace_nbytes=None if workspace is None else workspace.numel(),
            ),
            source.device,
        )
    state = require_prepared(declaration, "gemm.blockscaled_precision", source.device)
    resolve = getattr(state, "resolve", None)
    if resolve is not None:
        state = resolve(source)
    if required_mode != "any" and state.config.mode != required_mode:
        raise ValueError("this entry point requires an A16 prepared plan")
    if global_scale_kind != state.query.global_scale_kind and not (
        # The explicit A16 entry passes no global; A16 ignores the W2-s alpha.
        state.config.mode == "a16"
        and state.query.global_scale_kind == "w2s"
        and global_scale_kind == "none"
    ):
        raise ValueError("weight scale semantics differ from prepared invocation")
    if state.query.recipe == "mxfp8" and scales.dtype == torch.uint8:
        scales = scales.view(torch.float8_e8m0fnu)
    return state.run(
        source,
        values,
        scales,
        global_scale,
        activation_scale=activation_scale,
        workspace=workspace,
        out=out,
        stream=stream,
    )


def _metadata(source, values):
    return source.new_empty((*source.shape[:-1], values.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("b12x::blockscaled_bf16", mutates_args=())
def _functional(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        None,
        None,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


@_functional.register_fake
def _functional_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _metadata(source, values)


@torch.library.custom_op(
    "b12x::blockscaled_bf16_workspace", mutates_args=("workspace",)
)
def _functional_workspace(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    workspace: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        workspace,
        None,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


@_functional_workspace.register_fake
def _functional_workspace_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    workspace: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _metadata(source, values)


@torch.library.custom_op("b12x::blockscaled_bf16_out", mutates_args=("out",))
def _out(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        None,
        out,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


@_out.register_fake
def _out_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    del (
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        out,
        global_scale_kind,
        stream,
        plan_handle,
    )


@torch.library.custom_op(
    "b12x::blockscaled_bf16_out_workspace", mutates_args=("out", "workspace")
)
def _out_workspace(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    workspace: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        workspace,
        out,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


@_out_workspace.register_fake
def _out_workspace_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    workspace: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    del (
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        out,
        workspace,
        global_scale_kind,
        stream,
        plan_handle,
    )


def _execute_nvfp4_input(
    values,
    scales,
    weight_values,
    weight_scales,
    workspace,
    stream,
    plan_handle,
    out=None,
    weight_global=None,
):
    declaration = plan_from_handle(plan_handle) if plan_handle else None
    if declaration is None:
        raise ValueError("NVFP4-input packed execution requires a prepared plan")
    state = require_prepared(declaration, "gemm.blockscaled_precision", values.device)
    if hasattr(state, "resolve_rows"):
        # The activation is already NVFP4, so only an A4 state can run it. A
        # hybrid plan resolves M <= a16_max_tokens (and M == 0) to A16: use the
        # exact A4 child of M if there is one, else the A4 capacity state.
        # run_prequantized validates every input and returns at M == 0.
        exact = state.exact.get(values.shape[0] if values.ndim else None)
        quantized = exact is not None and exact.config.mode == "quantized"
        state = exact if quantized else state.capacity
    if not hasattr(state, "run_prequantized"):
        raise ValueError("this plan does not accept a prequantized activation")
    return state.run_prequantized(
        values,
        scales,
        weight_values,
        weight_scales,
        out=out,
        workspace=workspace,
        stream=stream,
        weight_global=weight_global,
    )


def _nvfp4_input_metadata(values, weight_values):
    return values.new_empty(
        (values.shape[0], weight_values.shape[0]), dtype=torch.bfloat16
    )


@torch.library.custom_op("b12x::blockscaled_bf16_nvfp4_input", mutates_args=())
def _nvfp4_input(
    values: torch.Tensor,
    scales: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    stream: int | None,
    plan_handle: int,
    weight_global: torch.Tensor | None = None,
) -> torch.Tensor:
    return _execute_nvfp4_input(
        values,
        scales,
        weight_values,
        weight_scales,
        None,
        stream,
        plan_handle,
        weight_global=weight_global,
    )


@_nvfp4_input.register_fake
def _nvfp4_input_fake(
    values: torch.Tensor,
    scales: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    stream: int | None,
    plan_handle: int,
    weight_global: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_input_metadata(values, weight_values)


@torch.library.custom_op(
    "b12x::blockscaled_bf16_nvfp4_input_workspace", mutates_args=("workspace",)
)
def _nvfp4_input_workspace(
    values: torch.Tensor,
    scales: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    workspace: torch.Tensor,
    stream: int | None,
    plan_handle: int,
    weight_global: torch.Tensor | None = None,
) -> torch.Tensor:
    return _execute_nvfp4_input(
        values,
        scales,
        weight_values,
        weight_scales,
        workspace,
        stream,
        plan_handle,
        weight_global=weight_global,
    )


@_nvfp4_input_workspace.register_fake
def _nvfp4_input_workspace_fake(
    values: torch.Tensor,
    scales: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    workspace: torch.Tensor,
    stream: int | None,
    plan_handle: int,
    weight_global: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_input_metadata(values, weight_values)


@torch.library.custom_op(
    "b12x::blockscaled_bf16_nvfp4_input_out", mutates_args=("out",)
)
def _nvfp4_input_out(
    values: torch.Tensor,
    scales: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    out: torch.Tensor,
    stream: int | None,
    plan_handle: int,
    weight_global: torch.Tensor | None = None,
) -> None:
    _execute_nvfp4_input(
        values,
        scales,
        weight_values,
        weight_scales,
        None,
        stream,
        plan_handle,
        out,
        weight_global=weight_global,
    )


@_nvfp4_input_out.register_fake
def _nvfp4_input_out_fake(
    values: torch.Tensor,
    scales: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    out: torch.Tensor,
    stream: int | None,
    plan_handle: int,
    weight_global: torch.Tensor | None = None,
) -> None:
    del (
        values,
        scales,
        weight_values,
        weight_scales,
        out,
        stream,
        plan_handle,
        weight_global,
    )


@torch.library.custom_op(
    "b12x::blockscaled_bf16_nvfp4_input_out_workspace",
    mutates_args=("out", "workspace"),
)
def _nvfp4_input_out_workspace(
    values: torch.Tensor,
    scales: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    stream: int | None,
    plan_handle: int,
    weight_global: torch.Tensor | None = None,
) -> None:
    _execute_nvfp4_input(
        values,
        scales,
        weight_values,
        weight_scales,
        workspace,
        stream,
        plan_handle,
        out,
        weight_global=weight_global,
    )


@_nvfp4_input_out_workspace.register_fake
def _nvfp4_input_out_workspace_fake(
    values: torch.Tensor,
    scales: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    stream: int | None,
    plan_handle: int,
    weight_global: torch.Tensor | None = None,
) -> None:
    del values, scales, weight_values, weight_scales, out, workspace
    del stream, plan_handle, weight_global


def linear_nvfp4_input(
    values,
    scales,
    weight_values,
    weight_scales,
    *,
    plan,
    out=None,
    workspace=None,
    stream=None,
    weight_global=None,
):
    """Packed PRQ A4 GEMM on a producer-quantized NVFP4 activation (see run_prequantized).
    ``weight_global``: the W2-s alpha [G, G, T_G] or the scale_2 [1] of the weight.

    With ``out`` the result is written in place and ``out`` is returned; the plan
    must be prepared with a provided output, as for ``linear``.
    """
    if plan is None:
        raise ValueError("NVFP4-input packed execution requires a prepared plan")
    stream_int = cuda_stream_to_int(stream)
    if out is not None:
        args = (values, scales, weight_values, weight_scales, out)
        if workspace is None:
            torch.ops.b12x.blockscaled_bf16_nvfp4_input_out(
                *args, stream_int, plan.handle, weight_global
            )
        else:
            torch.ops.b12x.blockscaled_bf16_nvfp4_input_out_workspace(
                *args, workspace, stream_int, plan.handle, weight_global
            )
        return out
    if workspace is None:
        return torch.ops.b12x.blockscaled_bf16_nvfp4_input(
            values,
            scales,
            weight_values,
            weight_scales,
            stream_int,
            plan.handle,
            weight_global,
        )
    return torch.ops.b12x.blockscaled_bf16_nvfp4_input_workspace(
        values,
        scales,
        weight_values,
        weight_scales,
        workspace,
        stream_int,
        plan.handle,
        weight_global,
    )


def linear(
    source,
    values,
    scales,
    global_scale,
    *,
    plan: Plan,
    global_scale_kind: str,
    activation_global_scale=None,
    out=None,
    workspace=None,
    stream=None,
    required_mode="any",
    expected_m=None,
):
    if scales.dtype == torch.float8_e8m0fnu:
        scales = scales.view(torch.uint8)
    args = (source, values, scales, global_scale, activation_global_scale)
    stream_int = cuda_stream_to_int(stream)
    handle = 0 if plan is None else plan.handle
    if out is None:
        if workspace is None:
            return torch.ops.b12x.blockscaled_bf16(
                *args, global_scale_kind, stream_int, handle, required_mode, expected_m
            )
        return torch.ops.b12x.blockscaled_bf16_workspace(
            *args,
            workspace,
            global_scale_kind,
            stream_int,
            handle,
            required_mode,
            expected_m,
        )
    if workspace is None:
        torch.ops.b12x.blockscaled_bf16_out(
            *args, out, global_scale_kind, stream_int, handle, required_mode, expected_m
        )
    else:
        torch.ops.b12x.blockscaled_bf16_out_workspace(
            *args,
            out,
            workspace,
            global_scale_kind,
            stream_int,
            handle,
            required_mode,
            expected_m,
        )
    return out
