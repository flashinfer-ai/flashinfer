# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Trace schemas for the native multi-head latent MoE weight layouts."""

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


class _MultiHeadLatentMoETrace(TraceTemplate):
    def canonical_inputs(self, namespace):
        """Expose the prepared tensors in definition order for tracing and Apply."""
        weights = namespace["weights"]
        if isinstance(weights, tuple):
            return namespace
        return {**namespace, "weights": (weights.router3, *weights.experts)}

    def build_fi_trace_fn(self, fi_api):
        trace = super().build_fi_trace_fn(fi_api)

        def generate(**kwargs):
            return trace(**self.canonical_inputs(kwargs))

        return generate


def _make_trace(backend, return_routing):
    axes = {
        "num_tokens": Var(),
        "num_heads": Const(abbrev="h"),
        "num_experts": Const(abbrev="e"),
        "head_dim": Const(abbrev="d"),
        "top_k": Const(abbrev="k"),
        "router_parts": Const(value=3, abbrev=""),
        "expert_groups": Const(abbrev=""),
    }
    inputs = {
        "x": Tensor(["num_tokens", "num_heads", "head_dim"], dtype="bfloat16"),
        "expert_bias": Tensor(["num_heads", "num_experts"], dtype="float32"),
        "top_k": Scalar("int32"),
        "route_scale": Scalar(optional=True),
        "norm_eps": Scalar(optional=True),
        "swiglu_alpha": Scalar(optional=True),
        "swiglu_limit": Scalar(optional=True),
        "router3": Tensor(
            ["router_parts", "num_heads", "num_experts", "head_dim"],
            param="weights",
            tuple_idx=0,
            dtype="bfloat16",
        ),
    }
    constraints = [
        "expert_groups == num_heads * num_experts",
        "1 <= top_k <= num_experts",
    ]
    if backend.endswith(("_nvfp4", "_mxfp8")) or "_fp8" in backend:
        # Packed D512 banks always have two heads of 256 experts.
        axes["expert_groups"] = Const(value=512, abbrev="")
        if backend.endswith("_mxfp8"):
            layout = [
                ("gate_up_codes", (2097152, 512), "float8_e4m3fn"),
                ("gate_up_scales", (16384, 4, 32, 4, 4), "uint8"),
                ("down_codes", (262144, 2048), "float8_e4m3fn"),
                ("down_scales", (2048, 16, 32, 4, 4), "uint8"),
            ]
        elif backend.endswith("_nvfp4"):
            layout = [
                ("gate_up_codes", (2097152, 256), "uint8"),
                ("gate_up_scales", (16384, 8, 32, 4, 4), "float8_e4m3fn"),
                ("down_codes", (262144, 1024), "uint8"),
                ("down_scales", (2048, 32, 32, 4, 4), "float8_e4m3fn"),
                ("gate_bound", (1,), "float32"),
            ]
        else:
            scalar = backend == "sm100_fp8"
            layout = [
                ("gate_up", (512, 4096, 512), "float8_e4m3fn"),
                ("down", (512, 512, 2048), "float8_e4m3fn"),
                ("gate_up_scales", (512,) if scalar else (512, 4096), "float32"),
                ("down_scales", (512,) if scalar else (512, 512), "float32"),
            ]
            if backend == "sm120_fp8_bound":
                layout.append(("gate_bound", (512,), "float32"))
        for index, (name, shape, dtype) in enumerate(layout, 1):
            dims = []
            for size in shape:
                key = f"packed_{size}"
                axes[key] = Const(value=size, abbrev="")
                dims.append(key)
            inputs[name] = Tensor(dims, param="weights", tuple_idx=index, dtype=dtype)
    elif backend == "sm120":
        axes["expert_chunks"] = Const(abbrev="c")
        axes["packed_width"] = Const(value=12288, abbrev="")
        inputs["packed_experts"] = Tensor(
            ["expert_groups", "expert_chunks", "packed_width"],
            param="weights",
            tuple_idx=1,
            dtype="bfloat16",
            description="Native SM120/SM121 layout with 16 intermediate units per chunk.",
        )
    else:
        axes["intermediate_size"] = Const(abbrev="i")
        axes["gate_up_width"] = Const(abbrev="")
        inputs["w13"] = Tensor(
            ["expert_groups", "gate_up_width", "head_dim"],
            param="weights",
            tuple_idx=1,
            dtype="bfloat16",
        )
        inputs["w2"] = Tensor(
            ["expert_groups", "head_dim", "intermediate_size"],
            param="weights",
            tuple_idx=2,
            dtype="bfloat16",
        )
        constraints.append("gate_up_width == 2 * intermediate_size")

    outputs = {"out": Tensor(["num_tokens", "num_heads", "head_dim"], dtype_from="x")}
    if return_routing:
        outputs["idx"] = Tensor(["num_tokens", "num_heads", "top_k"], dtype="int32")
        outputs["probs"] = Tensor(["num_tokens", "num_heads", "top_k"], dtype="float32")
    suffix = "_routing" if return_routing else ""
    return _MultiHeadLatentMoETrace(
        op_type="multi_head_latent_moe",
        name_prefix=f"multi_head_latent_moe_{backend}{suffix}",
        axes=axes,
        inputs=inputs,
        outputs=outputs,
        constraints=constraints,
        description=f"BF16 multi-head latent MoE with native {backend} prepared weights.",
    )


_TRACES = {
    (backend, return_routing): _make_trace(backend, return_routing)
    for backend in (
        "sm90",
        "sm100",
        "sm120",
        "sm120_d512",
        "sm90_fp8",
        "sm100_fp8",
        "sm120_fp8",
        "sm120_fp8_bound",
        "sm100_mxfp8",
        "sm100_nvfp4",
        "sm120_nvfp4",
    )
    for return_routing in (False, True)
}


def multi_head_latent_moe_trace(*, weights, return_routing=False, **kwargs):
    backend = weights.backend
    precision = getattr(weights, "quantization", "bf16")
    if precision != "bf16":
        backend = f"{backend}_{precision}"
        if backend == "sm120_fp8" and len(weights.experts) == 5:
            backend += "_bound"
    elif backend == "sm120" and weights.router3.shape[-1] == 512:
        backend = "sm120_d512"
    return _TRACES.get((backend, bool(return_routing)))


multi_head_latent_moe_trace.templates = tuple(_TRACES.values())  # type: ignore[attr-defined]
