from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
import functools
import math
from typing import Optional, Tuple, Union

import torch

from ...autotuner import AutoTuner
from ...utils import is_sm12x_supported
from . import _calibration as calibration
from . import _policy as policy
from ._execution import (
    AttentionMetadata,
    ExecutionPlan,
    dsv4_nvfp4_format_info,
    format_info,
    get_sparse_mla_sm120_module,
    metadata_candidates,
    normalize_kv_scale_format,
    resolve_attention,
    resolve_model_type,
)


def _workspace_tensor_view(
    workspace_buffer: torch.Tensor,
    *,
    byte_offset: int,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    alignment: int = 16,
) -> Tuple[Optional[torch.Tensor], int]:
    if not workspace_buffer.is_contiguous():
        return None, byte_offset
    # dtype.itemsize avoids creating a tensor on the process-wide default
    # device while partitioning caller-owned storage during graph capture.
    elem_size = dtype.itemsize
    alignment = math.lcm(alignment, elem_size)
    address = workspace_buffer.data_ptr() + byte_offset
    byte_offset += (-address) % alignment
    numel = math.prod(shape)
    byte_end = byte_offset + numel * elem_size
    workspace_bytes = workspace_buffer.numel() * workspace_buffer.element_size()
    if byte_end > workspace_bytes:
        return None, byte_offset
    flat = workspace_buffer.view(-1).view(torch.uint8)
    view = flat[byte_offset:byte_end].view(dtype).view(shape)
    return view, byte_end


@functools.cache
def device_caps(device: torch.device) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device)
    return props.multi_processor_count, props.shared_memory_per_block_optin


def tuning_enabled(is_dsv4_nvfp4: bool) -> bool:
    tuner = AutoTuner.get()
    stack = tuner._get_skip_ops_stack()
    name = "sparse_mla_sm120_nvfp4" if is_dsv4_nvfp4 else "sparse_mla_sm120"
    return tuner.is_tuning_mode and not (stack and name in stack[-1])


def tensor_signature(tensor: torch.Tensor | None) -> tuple | None:
    if tensor is None:
        return None
    return tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device


def validate_metadata(
    *tensors, model: int, is_dsv4_nvfp4: bool, extra_fp4: bool, value_dim: int = 0
) -> AttentionMetadata:
    from ._execution import query

    try:
        values = query(
            "inspect_metadata",
            *tensors,
            model,
            extra_fp4,
            value_dim,
            is_dsv4_nvfp4=is_dsv4_nvfp4,
        )
    except RuntimeError as error:
        raise ValueError(str(error)) from error
    return AttentionMetadata(*values)


def resolve_execution(
    metadata: AttentionMetadata,
    device: torch.device,
    precision: str,
    is_dsv4_nvfp4: bool,
    preference: int,
    decode_only: bool = False,
    impl: str = "auto",
    use_decode_policy: bool = True,
    read_only: bool = False,
) -> ExecutionPlan:
    m = metadata
    selected = (
        policy.profile_selection(m, device, precision)
        if not is_dsv4_nvfp4 and preference == 0
        else None
    )
    eligible = (
        not is_dsv4_nvfp4
        and m.model in policy._DSV4_1_MODEL_TYPES
        and not m.extra_fp4
        and precision in ("default", "fp8")
        and m.heads in (8, 16, 32, 64)
        and (
            m.model == policy._MODEL_TYPE_DSV4_1
            or m.page_stride_bytes % m.row_stride_bytes == 0
        )
        and m.indices_stride == m.topk
        and (
            not m.extra_topk
            or (
                (
                    m.model == policy._MODEL_TYPE_DSV4_1
                    or m.extra_page_stride_bytes % m.extra_row_stride_bytes == 0
                )
                and m.extra_indices_stride == m.extra_topk
            )
        )
    )
    if impl != "auto" and not eligible:
        raise ValueError(
            "impl requires DSv4.1 FP8 KV, FP8 compute, contiguous indices and H=8/16/32/64"
        )
    if (
        use_decode_policy
        and eligible
        and preference == 0
        and not decode_only
        and (impl != "auto" or selected is None)
    ):
        sm, shared = device_caps(device)
        return get_sparse_mla_sm120_module().resolve_decode_attention(
            m, {"auto": 0, "decode-splitkv": 1, "decode": 2}[impl], sm, shared
        )
    if is_dsv4_nvfp4:
        from ._dsv4_nvfp4_policy import (
            plan_nvfp4_sparse_mla_sm120,
            NVFP4KernelVariant,
        )

        nvfp4_selected = plan_nvfp4_sparse_mla_sm120(
            m.tokens,
            m.heads,
            m.topk,
            m.page_size,
            device,
            extra_topk=m.extra_topk,
            extra_page_size=m.extra_page_size,
            has_topk_length=m.has_lengths,
            has_extra_topk_length=m.has_extra_lengths,
            has_attn_sink=m.has_sink,
            page_stride_bytes=m.page_stride_bytes,
            extra_page_stride_bytes=m.extra_page_stride_bytes,
            read_only=read_only,
        )
        if nvfp4_selected is None:
            raise ValueError("no NVFP4 attention route serves this metadata")
        sm, shared = device_caps(device)
        return get_sparse_mla_sm120_module().dsv4_nvfp4_resolve_attention(
            m._replace(
                variant=int(
                    nvfp4_selected.variant is NVFP4KernelVariant.PREFILL_STREAMING
                )
            ),
            3,
            max(0, nvfp4_selected.cpb),
            sm,
            shared,
            False,
        )
    if decode_only:
        cpb = (
            selected.cpb
            if selected is not None and m.tokens <= policy._DECODE_MAX_TOKENS
            else policy._resolve_cpb(
                device,
                policy._MODEL_TYPE_TO_FAMILY[m.model],
                m.tokens,
                m.heads,
                m.topk,
                m.extra_topk,
                read_only=read_only,
            )
        )
        sm, shared = device_caps(device)
        return resolve_attention(
            **m._replace(variant=0)._asdict(),
            precision=precision,
            cpb=max(0, cpb),
            sm_count=sm,
            max_shared_bytes=shared,
        )
    selected = selected or policy.plan(
        m.tokens,
        m.heads,
        m.topk,
        m.model,
        m.page_size,
        m.extra_topk > 0,
        preference,
        device,
        extra_topk=m.extra_topk,
        extra_fp4=m.extra_fp4,
        compute_precision=precision,
        extra_page_block_size=m.extra_page_size,
        read_only=read_only,
    )
    sm, shared = device_caps(device)
    selected = policy.filter_metadata_selection(
        selected, m, precision, sm, shared, preference
    )
    if selected is None:
        from ._api import _decode_dispatch_error_message
        from ._execution import format_info

        raise ValueError(
            _decode_dispatch_error_message(
                num_tokens=m.tokens,
                num_heads=m.heads,
                topk=m.topk,
                d_qk=format_info(m.model)["query_dim"],
                page_block_size=m.page_size,
                model_type=m.model,
                extra_topk=m.extra_topk,
            )
        )
    return resolve_attention(
        **m._replace(variant=int(selected.variant))._asdict(),
        precision=precision,
        cpb=max(0, selected.cpb),
        sm_count=sm,
        max_shared_bytes=shared,
    )


@dataclass(frozen=True)
class PreparedCall:
    plan: ExecutionPlan
    execute_fn: object
    epoch: int
    workspace: tuple
    mid: torch.Tensor | None = None
    mlse: torch.Tensor | None = None
    lse: torch.Tensor | None = None
    scratch_shape: tuple = ()

    def execute(
        self,
        q,
        cache,
        indices,
        output,
        scale,
        lengths,
        sink,
        extra,
        extra_indices,
        extra_lengths,
        mid=None,
        mlse=None,
        lse=None,
        lse_scale=1.0,
    ):
        self.execute_fn(
            self.plan,
            q,
            cache,
            indices,
            self.mid if mid is None else mid,
            self.mlse if mlse is None else mlse,
            output,
            self.lse if lse is None else lse,
            scale,
            lengths,
            sink,
            extra,
            extra_indices,
            extra_lengths,
            lse_scale,
        )


def _execute_fn(is_dsv4_nvfp4: bool):
    module = get_sparse_mla_sm120_module()
    return (
        module.dsv4_nvfp4_execute_attention
        if is_dsv4_nvfp4
        else module.execute_attention
    )


def prepare(
    metadata,
    device,
    precision,
    is_dsv4_nvfp4,
    preference,
    *,
    owned,
    caller_mid=False,
    caller_mlse=False,
    caller_lse=False,
    current=None,
    decode_only=False,
    impl="auto",
    use_decode_policy=True,
):
    plan = resolve_execution(
        metadata,
        device,
        precision,
        is_dsv4_nvfp4,
        preference,
        decode_only,
        impl,
        use_decode_policy,
    )
    workspace = tuple(
        (tuple(shape), getattr(torch, str(dtype)), int(size), int(alignment))
        for shape, dtype, size, alignment in plan.workspace()
    )
    scratch_shape = ()
    if workspace[0][2] and not owned and not is_dsv4_nvfp4:
        facts = plan.inspect()
        scratch_shape = (
            metadata.tokens,
            int(facts["scratch_heads"]),
            int(facts["scratch_split_stride"]),
            workspace[0][2]
            // (
                metadata.tokens
                * int(facts["scratch_heads"])
                * int(facts["scratch_split_stride"])
                * 2
            ),
        )
    execute_fn = _execute_fn(is_dsv4_nvfp4)
    if current is not None and current.workspace == workspace:
        return replace(
            current,
            plan=plan,
            execute_fn=execute_fn,
            epoch=calibration._constants_version,
            scratch_shape=scratch_shape,
        )
    mid = mlse = lse = None
    if owned:
        if not caller_mid and workspace[0][2] == 0:
            mid = torch.empty(workspace[0][0], dtype=workspace[0][1], device=device)
        if not caller_mlse and workspace[1][2] == 0:
            mlse = torch.empty(workspace[1][0], dtype=workspace[1][1], device=device)
        if not caller_lse:
            lse = torch.empty(workspace[2][0], dtype=workspace[2][1], device=device)
    return PreparedCall(
        plan,
        execute_fn,
        calibration._constants_version,
        workspace,
        mid,
        mlse,
        lse,
        scratch_shape,
    )


def prefix_scratch(prepared, mid, mlse):
    for tensor, (_, _, need, _) in zip((mid, mlse), prepared.workspace, strict=False):
        if tensor is not None and tensor.numel() * tensor.element_size() < need:
            raise ValueError(f"scratch capacity is too small: need {need} bytes")
    return mid, mlse


def _wrapper_scratch(wrapper, prepared, mid, mlse, device, capturing):
    buffers = [mid, mlse]
    pinned = [prepared.mid, prepared.mlse]
    for i, (shape, dtype, size, alignment) in enumerate(prepared.workspace[:2]):
        if buffers[i] is not None:
            continue
        if pinned[i] is not None:
            buffers[i] = pinned[i]
        elif capturing:
            pinned[i] = buffers[i] = torch.empty(shape, dtype=dtype, device=device)
        else:
            arena = wrapper._scratch_arenas[i]
            capacity = size + math.lcm(alignment, dtype.itemsize) - 1
            if arena is None or arena.numel() < capacity:
                arena = torch.empty(capacity, dtype=torch.uint8, device=device)
                wrapper._scratch_arenas[i] = arena
            buffers[i], _ = _workspace_tensor_view(
                arena, byte_offset=0, shape=shape, dtype=dtype, alignment=alignment
            )
    if pinned[0] is not prepared.mid or pinned[1] is not prepared.mlse:
        prepared = replace(prepared, mid=pinned[0], mlse=pinned[1])
    return prepared, buffers[0], buffers[1]


def wrapper_run(
    wrapper,
    q,
    cache,
    indices,
    output,
    scale,
    *,
    topk_length=None,
    attn_sink=None,
    extra_kv_cache=None,
    extra_indices=None,
    extra_topk_length=None,
    out_lse=None,
    mid_out=None,
    mid_lse=None,
    prefill_impl=None,
    return_lse=False,
    lse_scale=1.0,
    mega=None,
    impl="auto",
):
    from ._execution import check_inline_scale_caches
    from ._execution import resolve_model_type as _resolve_model_type

    if impl not in ("auto", "decode-splitkv", "decode"):
        raise ValueError("impl must be auto, decode-splitkv, or decode")
    if impl != "auto" and prefill_impl not in (None, "auto"):
        raise ValueError("impl and prefill_impl cannot both override scheduling")
    is_dsv4_nvfp4 = wrapper._kv_cache_format == "nvfp4"
    if not is_dsv4_nvfp4:
        check_inline_scale_caches(
            wrapper._kv_scale_format, cache, extra_kv_cache, wrapper._extra_kv_fp4
        )
    q = q.squeeze(1) if q.ndim == 4 and q.shape[1] == 1 else q
    output = output.squeeze(1) if output.ndim == 4 and output.shape[1] == 1 else output
    indices = (
        indices.squeeze(1) if indices.ndim == 3 and indices.shape[1] == 1 else indices
    )
    if (
        extra_indices is not None
        and extra_indices.ndim == 3
        and extra_indices.shape[1] == 1
    ):
        extra_indices = extra_indices.squeeze(1)
    if q.ndim != 3:
        raise ValueError("q must be [T,H,D] or [T,1,H,D]")
    t, h, _ = q.shape
    if q.device != wrapper._device:
        raise ValueError("tensors must be on the Wrapper device")
    if (wrapper._max_num_tokens is not None and t > wrapper._max_num_tokens) or (
        wrapper._max_num_heads is not None and h > wrapper._max_num_heads
    ):
        raise ValueError("query exceeds max_num_tokens/max_num_heads")
    if is_dsv4_nvfp4 and prefill_impl not in (None, "auto", "mg"):
        raise ValueError("NVFP4 prefill_impl must be None, auto, or mg")
    pref = 0 if is_dsv4_nvfp4 else policy._normalize_prefill_impl(prefill_impl)
    model = (
        1
        if is_dsv4_nvfp4
        else _resolve_model_type(q.shape[-1], wrapper._kv_scale_format)
    )
    tensors = (
        q,
        cache,
        indices,
        output,
        topk_length,
        attn_sink,
        extra_kv_cache,
        extra_indices,
        extra_topk_length,
        out_lse,
        mid_out,
        mid_lse,
    )
    key = (pref, impl, tuple(tensor_signature(x) for x in tensors))
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        calibration.refresh_store()
    current = wrapper._prepared_calls.get(key)
    if t == 0:
        if out_lse is not None:
            return out_lse[:0, :h] if return_lse else None
        return (
            torch.empty((0, h), device=q.device, dtype=torch.float32)
            if return_lse
            else None
        )
    if capturing:
        if current is None:
            raise ValueError("warm up this attention shape before CUDA graph capture")
    elif (
        current is None
        or current.epoch != calibration._constants_version
        or tuning_enabled(is_dsv4_nvfp4)
    ):
        m = validate_metadata(
            *tensors,
            model=model,
            is_dsv4_nvfp4=is_dsv4_nvfp4,
            extra_fp4=wrapper._extra_kv_fp4,
            value_dim=wrapper._d_v,
        )
        updated = prepare(
            m,
            q.device,
            wrapper._compute_precision,
            is_dsv4_nvfp4,
            pref,
            owned=True,
            caller_mid=mid_out is not None,
            caller_mlse=mid_lse is not None,
            caller_lse=out_lse is not None,
            current=current,
            impl=impl,
        )
        wrapper._prepared_calls[key] = current = updated
    mid_out, mid_lse = prefix_scratch(current, mid_out, mid_lse)
    current, mid_out, mid_lse = _wrapper_scratch(
        wrapper, current, mid_out, mid_lse, q.device, capturing
    )
    wrapper._prepared_calls[key] = current
    result_lse = out_lse[:t, :h] if out_lse is not None else current.lse
    if mega is not None:
        module = get_sparse_mla_sm120_module()
        execute = (
            module.dsv4_nvfp4_execute_attention_rope_fp8
            if is_dsv4_nvfp4
            else module.execute_attention_rope_fp8
        )
        execute(
            current.plan,
            q,
            cache,
            indices,
            mid_out,
            mid_lse,
            output,
            result_lse,
            scale,
            topk_length,
            attn_sink,
            extra_kv_cache,
            extra_indices,
            extra_topk_length,
            lse_scale,
            *mega,
        )
        return result_lse if return_lse else None
    current.execute(
        q,
        cache,
        indices,
        output,
        scale,
        topk_length,
        attn_sink,
        extra_kv_cache,
        extra_indices,
        extra_topk_length,
        mid_out,
        mid_lse,
        result_lse,
        lse_scale,
    )
    return result_lse if return_lse else None


_functional_plans: dict[tuple, PreparedCall] = {}


def _functional_plan(
    tensors,
    model,
    is_dsv4_nvfp4,
    extra_fp4,
    preference=0,
    value_dim=0,
    decode_only=False,
    *,
    use_decode_policy=True,
):
    q = tensors[0]
    key = (
        model,
        is_dsv4_nvfp4,
        extra_fp4,
        preference,
        value_dim,
        decode_only,
        use_decode_policy,
        tuple(tensor_signature(x) for x in tensors),
    )
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        calibration.refresh_store()
    current = _functional_plans.get(key)
    if capturing:
        if current is None:
            raise ValueError(
                "warm up functional attention metadata before CUDA graph capture"
            )
    elif (
        current is None
        or current.epoch != calibration._constants_version
        or tuning_enabled(is_dsv4_nvfp4)
    ):
        m = validate_metadata(
            *tensors,
            model=model,
            is_dsv4_nvfp4=is_dsv4_nvfp4,
            extra_fp4=extra_fp4,
            value_dim=value_dim,
        )
        current = prepare(
            m,
            q.device,
            "default",
            is_dsv4_nvfp4,
            preference,
            owned=False,
            caller_mid=True,
            caller_mlse=True,
            caller_lse=True,
            current=current,
            decode_only=decode_only,
            use_decode_policy=use_decode_policy,
        )
        _functional_plans[key] = current
    return current


def caller_run(
    q,
    cache,
    indices,
    output,
    lse,
    scale,
    model,
    preference,
    value_dim,
    lengths,
    sink,
    extra,
    extra_indices,
    extra_lengths,
    mid,
    mlse,
    extra_fp4,
    decode_only=False,
    lse_scale=1.0,
):
    indices = (
        indices.squeeze(1) if indices.ndim == 3 and indices.shape[1] == 1 else indices
    )
    if (
        extra_indices is not None
        and extra_indices.ndim == 3
        and extra_indices.shape[1] == 1
    ):
        extra_indices = extra_indices.squeeze(1)
    tensors = (
        q,
        cache,
        indices,
        output,
        lengths,
        sink,
        extra,
        extra_indices,
        extra_lengths,
        lse,
        None,
        None,
    )
    current = _functional_plan(
        tensors,
        model,
        False,
        extra_fp4,
        preference,
        value_dim,
        decode_only,
        # This API's caller sizes scratch from the legacy decode/prefill plan.
        # Preserve that contract; the wrapper owns buffers for the new policy.
        use_decode_policy=False,
    )
    if current.workspace[0][2]:
        from ._api import _decode_scratch_views

        mid, mlse = _decode_scratch_views(
            mid, mlse, *current.scratch_shape, scratch_heads=current.scratch_shape[1]
        )
    else:
        # The executor ABI requires tensors even when prefill has no scratch.
        # These aliases are never accessed by a zero-workspace plan.
        mid, mlse = output, output.view(torch.float32)
    # inspect accepts a capacity LSE view but execute requires the exact
    # [T, H] shape; slice caller buffers like the wrapper does.
    current.execute(
        q,
        cache,
        indices,
        output,
        scale,
        lengths,
        sink,
        extra,
        extra_indices,
        extra_lengths,
        mid,
        mlse,
        lse[: q.shape[0], : q.shape[1]],
        lse_scale,
    )


def functional_run(
    q,
    cache,
    indices,
    output,
    workspace,
    scale,
    *,
    lengths=None,
    sink=None,
    extra=None,
    extra_indices=None,
    extra_lengths=None,
    lse=None,
    kv_scale_format="auto",
    is_dsv4_nvfp4=False,
    extra_fp4=False,
    lse_scale=1.0,
):
    from ._execution import check_inline_scale_caches
    from ._execution import resolve_model_type as _resolve_model_type

    if not is_dsv4_nvfp4:
        check_inline_scale_caches(kv_scale_format, cache, extra, extra_fp4)
    model = 1 if is_dsv4_nvfp4 else _resolve_model_type(q.shape[-1], kv_scale_format)
    tensors = (
        q,
        cache,
        indices,
        output,
        lengths,
        sink,
        extra,
        extra_indices,
        extra_lengths,
        lse,
        None,
        None,
    )
    current = _functional_plan(tensors, model, is_dsv4_nvfp4, extra_fp4)
    capturing = torch.cuda.is_current_stream_capturing()
    requirements = current.workspace[:2] if lse is not None else current.workspace
    views, offset = [], 0
    for shape, dtype, _, alignment in requirements:
        view, offset = _workspace_tensor_view(
            workspace, byte_offset=offset, shape=shape, dtype=dtype, alignment=alignment
        )
        views.append(view)
    if any(view is None for view in views):
        if capturing or is_dsv4_nvfp4:
            raise ValueError("attention workspace insufficient for resolved plan")
        views = [
            torch.empty(shape, dtype=dtype, device=q.device)
            for shape, dtype, _, _ in requirements
        ]
    mid, mlse = views[:2]
    # inspect accepts a capacity LSE view but execute requires the exact
    # [T, H] shape; slice caller buffers like the wrapper does.
    result = lse[: q.shape[0], : q.shape[1]] if lse is not None else views[2]
    current.execute(
        q,
        cache,
        indices,
        output,
        scale,
        lengths,
        sink,
        extra,
        extra_indices,
        extra_lengths,
        mid,
        mlse,
        result,
        lse_scale,
    )
    return result


_SM120_SKIP_OPS = frozenset({"sparse_mla_sm120", "sparse_mla_sm120_nvfp4"})
_DSV41_INLINE_FORMATS = frozenset({"fp8_dsv41_inline", "fp8_dsv41_inline_fp4_ca"})
_DSV41_FP4_CA_FORMATS = frozenset({"fp8_dsv41_fp4_ca", "fp8_dsv41_inline_fp4_ca"})
_DSV41_FORMATS = frozenset({"fp8_dsv41", "fp8_dsv41_fp4_ca"}) | _DSV41_INLINE_FORMATS
_SUPPORTED_WORKSPACE_KV_CACHE_FORMATS = frozenset({"fp8", "nvfp4"}) | _DSV41_FORMATS


@contextlib.contextmanager
def _suppress_lazy_calibration():
    tuner = AutoTuner.get()
    stack = tuner._get_skip_ops_stack()
    current = stack[-1] if stack else frozenset()
    stack.append(current | _SM120_SKIP_OPS)
    try:
        yield
    finally:
        stack.pop()


def _check_int(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        bound = "positive" if minimum == 1 else f">= {minimum}"
        raise ValueError(f"{name} must be a {bound} integer, got {value!r}")
    return value


def _check_bool(value: bool, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _resolve_cuda_device(
    device: Optional[Union[torch.device, str, int]],
) -> torch.device:
    if isinstance(device, bool):
        raise ValueError(f"device must be a CUDA device, got {device!r}")
    if device is None:
        if not torch.cuda.is_available():
            raise ValueError("SM120 sparse MLA workspace sizing requires a CUDA device")
        resolved = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        if device < 0:
            raise ValueError(f"CUDA device index must be non-negative, got {device}")
        if not torch.cuda.is_available():
            raise ValueError("SM120 sparse MLA workspace sizing requires a CUDA device")
        # Check before torch.device(...) so 8-bit DeviceIndex narrowing cannot wrap >= 256.
        if device >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index out of range: cuda:{device}")
        resolved = torch.device("cuda", device)
    else:
        if isinstance(device, str):
            dev_type, sep, idx_str = device.partition(":")
            if sep and dev_type == "cuda":
                try:
                    raw_idx: Optional[int] = int(idx_str)
                except ValueError:
                    raw_idx = None
                if raw_idx is not None:
                    if raw_idx < 0:
                        raise ValueError(
                            f"CUDA device index must be non-negative, got {raw_idx}"
                        )
                    if not torch.cuda.is_available():
                        raise ValueError(
                            "SM120 sparse MLA workspace sizing requires a CUDA device"
                        )
                    if raw_idx >= torch.cuda.device_count():
                        raise ValueError(f"CUDA device index out of range: {device}")
        resolved = torch.device(device)
        if resolved.type != "cuda":
            raise ValueError(
                f"SM120 sparse MLA workspace sizing requires a CUDA device, got {resolved}"
            )
        if not torch.cuda.is_available():
            raise ValueError("SM120 sparse MLA workspace sizing requires a CUDA device")
        if resolved.index is None:
            resolved = torch.device("cuda", torch.cuda.current_device())
    if resolved.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index out of range: {resolved}")
    if not is_sm12x_supported(resolved):
        raise ValueError(
            "SM120 sparse MLA requires SM120a (CUDA >= 12.8) or SM121a (CUDA >= 12.9)"
        )
    return resolved


def pack_workspace_requirements(
    requirements: Tuple[Tuple[Tuple[int, ...], torch.dtype, int, int], ...],
) -> Tuple[int, int]:
    """Return ``(size_bytes, alignment)`` matching :func:`_workspace_tensor_view`.

    The returned ``size_bytes`` is exact for any contiguous ``uint8`` buffer
    whose base pointer is aligned to ``alignment`` bytes.
    """
    offset = 0
    max_alignment = 1
    for shape, dtype, _, alignment in requirements:
        elem_size = dtype.itemsize
        req_alignment = math.lcm(alignment, elem_size)
        max_alignment = math.lcm(max_alignment, req_alignment)
        offset = ((offset + req_alignment - 1) // req_alignment) * req_alignment
        offset += math.prod(shape) * elem_size
    return offset, max_alignment


def plan_workspace_requirement(
    plan: ExecutionPlan, *, caller_lse: bool = False
) -> Tuple[int, int]:
    """Return ``(size_bytes, alignment)`` required by one resolved plan."""
    workspace = tuple(
        (tuple(shape), getattr(torch, str(dtype)), int(size), int(alignment))
        for shape, dtype, size, alignment in plan.workspace()
    )
    requirements = workspace[:2] if caller_lse else workspace
    return pack_workspace_requirements(requirements)


def query_functional_workspace(
    num_tokens: int,
    num_heads: int,
    topk: int,
    *,
    d_qk: int = 512,
    extra_topk: int = 0,
    page_size: int = 64,
    extra_page_size: Optional[int] = None,
    kv_cache_format: str = "fp8",
    kv_scale_format: str = "auto",
    caller_lse: bool = False,
    capture_range: bool = True,
    has_topk_length: bool = True,
    has_extra_topk_length: Optional[bool] = None,
    has_attn_sink: bool = False,
    device: Optional[Union[torch.device, str, int]] = None,
) -> Tuple[int, int]:
    """Query required ``(size_bytes, alignment)`` for the functional SM120 route."""
    tokens = _check_int(num_tokens, "num_tokens", minimum=1)
    heads = _check_int(num_heads, "num_heads", minimum=1)
    primary_topk = _check_int(topk, "topk", minimum=1)
    secondary_topk = _check_int(extra_topk, "extra_topk", minimum=0)
    qk_dim = _check_int(d_qk, "d_qk", minimum=1)
    primary_page_size = _check_int(page_size, "page_size", minimum=1)
    caller_lse = _check_bool(caller_lse, "caller_lse")
    capture_range = _check_bool(capture_range, "capture_range")
    has_lengths = _check_bool(has_topk_length, "has_topk_length")
    has_sink = _check_bool(has_attn_sink, "has_attn_sink")
    if has_extra_topk_length is None:
        has_extra_lengths = secondary_topk > 0
    else:
        has_extra_lengths = _check_bool(has_extra_topk_length, "has_extra_topk_length")
        if has_extra_lengths and secondary_topk == 0:
            raise ValueError("has_extra_topk_length requires extra_topk > 0")

    if secondary_topk > 0:
        secondary_page_size = (
            primary_page_size
            if extra_page_size is None
            else _check_int(extra_page_size, "extra_page_size", minimum=1)
        )
    else:
        if extra_page_size is not None:
            _check_int(extra_page_size, "extra_page_size", minimum=0)
        secondary_page_size = 0

    if kv_cache_format not in _SUPPORTED_WORKSPACE_KV_CACHE_FORMATS:
        raise ValueError(
            "kv_cache_format must be one of "
            f"{sorted(_SUPPORTED_WORKSPACE_KV_CACHE_FORMATS)}, got {kv_cache_format!r}"
        )
    norm_scale = normalize_kv_scale_format(kv_scale_format)
    is_dsv4_nvfp4 = kv_cache_format == "nvfp4"
    extra_fp4 = kv_cache_format in _DSV41_FP4_CA_FORMATS
    if extra_fp4 and secondary_topk == 0:
        raise ValueError(f"kv_cache_format={kv_cache_format!r} requires extra_topk > 0")

    if is_dsv4_nvfp4:
        if qk_dim != 512:
            raise ValueError(f"kv_cache_format='nvfp4' requires d_qk=512, got {qk_dim}")
        if norm_scale != "auto":
            raise ValueError(
                "kv_cache_format='nvfp4' requires kv_scale_format='auto', "
                f"got {kv_scale_format!r}"
            )
    elif kv_cache_format in _DSV41_FORMATS:
        if qk_dim != 512:
            raise ValueError(
                f"kv_cache_format={kv_cache_format!r} requires d_qk=512, got {qk_dim}"
            )
        expected_scale = (
            "ue8m0_g32_inline"
            if kv_cache_format in _DSV41_INLINE_FORMATS
            else "ue8m0_g32"
        )
        if norm_scale not in ("auto", expected_scale):
            raise ValueError(
                f"kv_cache_format={kv_cache_format!r} conflicts with "
                f"kv_scale_format={kv_scale_format!r}"
            )
        norm_scale = expected_scale

    # Validate the target CUDA/SM12x device before loading the JIT module.
    target_device = _resolve_cuda_device(device)

    # Enter target_device so scalar-only AOT/JIT dispatchers resolve the
    # provider matching target_device even in heterogeneous multi-GPU processes.
    with torch.cuda.device(target_device):
        if is_dsv4_nvfp4:
            model = policy._MODEL_TYPE_DSV4
            facts = dsv4_nvfp4_format_info()
            row_stride_bytes = int(facts["bytes_per_token"])
            extra_row_stride_bytes = row_stride_bytes if secondary_topk > 0 else 0
        else:
            try:
                model = resolve_model_type(qk_dim, norm_scale)
            except RuntimeError as error:
                raise ValueError(str(error)) from error
            facts = format_info(model)
            row_stride_bytes = int(facts["bytes_per_token"])
            if secondary_topk > 0:
                extra_row_stride_bytes = (
                    int(facts["fp4_bytes_per_token"]) if extra_fp4 else row_stride_bytes
                )
            else:
                extra_row_stride_bytes = 0

        page_stride_bytes = calibration._profile_page_pitch(
            primary_page_size, row_stride_bytes
        )
        extra_page_stride_bytes = (
            calibration._profile_page_pitch(secondary_page_size, extra_row_stride_bytes)
            if secondary_topk > 0
            else 0
        )
        metadata = AttentionMetadata(
            model=model,
            tokens=tokens,
            heads=heads,
            topk=primary_topk,
            extra_topk=secondary_topk,
            page_size=primary_page_size,
            extra_page_size=secondary_page_size,
            page_stride_bytes=page_stride_bytes,
            extra_page_stride_bytes=extra_page_stride_bytes,
            row_stride_bytes=row_stride_bytes,
            indices_stride=primary_topk,
            extra_indices_stride=secondary_topk,
            lse_stride=heads,
            has_lengths=has_lengths,
            has_extra_lengths=has_extra_lengths,
            has_sink=has_sink,
            extra_fp4=extra_fp4,
            variant=0,
            extra_row_stride_bytes=extra_row_stride_bytes,
        )

        if not capture_range:
            if not calibration._target_capturing(target_device):
                calibration.refresh_store()
            with _suppress_lazy_calibration():
                try:
                    plan = resolve_execution(
                        metadata,
                        target_device,
                        "default",
                        is_dsv4_nvfp4,
                        preference=0,
                        read_only=True,
                    )
                except RuntimeError as error:
                    raise ValueError(str(error)) from error
            return plan_workspace_requirement(plan, caller_lse=caller_lse)

        sm, shared = device_caps(target_device)
        reqs: list[Tuple[int, int]] = []

        if is_dsv4_nvfp4:
            from ._dsv4_nvfp4_policy import _eligible as nvfp4_eligible

            decode_ok, prefill_ok = nvfp4_eligible(
                tokens,
                heads,
                primary_topk,
                primary_page_size,
                secondary_topk,
                secondary_page_size,
            )
            if not decode_ok and not prefill_ok:
                raise ValueError("no NVFP4 attention route serves this metadata")
            module = get_sparse_mla_sm120_module()
            t_decode = min(tokens, policy._DECODE_MAX_TOKENS)
            try:
                # cpb=1 yields the maximum active split count (chunks) across all
                # calibrated and heuristic plans, and tokens=min(T, 64) maximizes
                # slots over 1..min(T, 64).
                plan = module.dsv4_nvfp4_resolve_attention(
                    metadata._replace(tokens=t_decode, variant=0),
                    3,
                    1,
                    sm,
                    shared,
                    False,
                )
                reqs.append(plan_workspace_requirement(plan, caller_lse=caller_lse))
                if tokens > policy._DECODE_MAX_TOKENS:
                    prefill_plan = module.dsv4_nvfp4_resolve_attention(
                        metadata._replace(variant=1),
                        3,
                        0,
                        sm,
                        shared,
                        False,
                    )
                    reqs.append(
                        plan_workspace_requirement(prefill_plan, caller_lse=caller_lse)
                    )
            except RuntimeError as error:
                raise ValueError(str(error)) from error
        else:
            with _suppress_lazy_calibration():
                try:
                    current_plan = resolve_execution(
                        metadata,
                        target_device,
                        "default",
                        False,
                        preference=0,
                        read_only=True,
                    )
                except RuntimeError as error:
                    raise ValueError(str(error)) from error
            reqs.append(plan_workspace_requirement(current_plan, caller_lse=caller_lse))

            t_decode = min(tokens, policy._DECODE_MAX_TOKENS)
            m_decode = metadata._replace(tokens=t_decode, variant=0)
            try:
                candidates = metadata_candidates(m_decode, "default", sm, shared)
            except RuntimeError as error:
                raise ValueError(str(error)) from error
            if int(policy.KernelVariant.DECODE_SPLITK) in candidates:
                try:
                    decode_plan = resolve_attention(
                        **m_decode._asdict(),
                        precision="default",
                        cpb=1,
                        sm_count=sm,
                        max_shared_bytes=shared,
                    )
                except RuntimeError as error:
                    raise ValueError(str(error)) from error
                reqs.append(
                    plan_workspace_requirement(decode_plan, caller_lse=caller_lse)
                )

            if (
                model in policy._DSV4_1_MODEL_TYPES
                and not extra_fp4
                and heads in (8, 16, 32, 64)
            ):
                # Mirror csrc/sparse_mla_sm120/decode_dispatch.cu (resolve_descriptor):
                # resolve_decode_attention picks power-of-two splits in {1, 2, 4, 8}
                # from sm_count vs tasks, which is non-monotonic in tokens. Evaluate
                # the largest token count at each split threshold plus endpoints.
                groups = 1 if heads <= 8 else 2
                head_blocks = (heads + groups * 8 - 1) // (groups * 8)
                capacity = sm * (1 if groups == 2 else 2)
                boundary_tokens = {1, tokens}
                for splits in (2, 4, 8):
                    t_split = capacity // (head_blocks * splits)
                    if t_split >= 1:
                        boundary_tokens.add(min(tokens, t_split))
                module = get_sparse_mla_sm120_module()
                for t in sorted(boundary_tokens):
                    try:
                        splitkv_plan = module.resolve_decode_attention(
                            metadata._replace(tokens=t, variant=0),
                            1,
                            sm,
                            shared,
                        )
                    except RuntimeError as error:
                        raise ValueError(str(error)) from error
                    reqs.append(
                        plan_workspace_requirement(splitkv_plan, caller_lse=caller_lse)
                    )

    max_bytes = max(size for size, _ in reqs)
    req_alignment = math.lcm(*(align for _, align in reqs))
    return max_bytes, req_alignment
