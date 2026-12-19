"""Restore argument names and READY defaults for loaded MegaMoE functions."""

from inspect import signature


def make_megamoe_aot_callable(function, kernel, *, scalar_defaults=None):
    """Use TVM-FFI's native adapter without attaching scheduler metadata."""
    from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper

    argument_names = list(signature(kernel.__call__).parameters)
    # Optional transport resources default to None, as in a JIT call.
    # Scalar defaults retain the kernel's behavior when a caller omits those operands.
    ready_index = argument_names.index("hot_expert_weight_ready_generation")
    assert all(i > ready_index for i, name in enumerate(argument_names) if name.startswith("gin_")), argument_names
    # Home-only entries can omit the unused READY pair, as with direct JIT
    # calls. Helper-enabled entries require both READY operands explicitly.
    ready = 2 if kernel.helper_expert_count == 0 else 0
    scalar_defaults = scalar_defaults or {}
    defaults = tuple(scalar_defaults.get(name) for name in argument_names[ready_index + 1 - ready :])
    wrapper = make_kwargs_wrapper(function, argument_names, arg_defaults=defaults)
    # A bias (or the RMSNorm weight and eps) is an operand of the compiled entry when the problem has it: there,
    # omitted is an error, not None.
    bias_positions = {
        name: argument_names.index(name) for name in ("fc1_bias", "fc2_bias") if getattr(kernel, name, False)
    }
    if getattr(kernel, "rms_norm", False) and "rms_weight" in argument_names:
        bias_positions.update({name: argument_names.index(name) for name in ("rms_weight", "rms_eps")})
    if not bias_positions:
        return wrapper

    def call_with_bias_operands(*args, **kwargs):
        for name, position in bias_positions.items():
            if (args[position] if position < len(args) else kwargs.get(name)) is None:
                flag = "rms_norm" if name.startswith("rms_") else name
                raise ValueError(f"{name} is an operand of this kernel (the problem has {flag}=True): pass it.")
        return wrapper(*args, **kwargs)

    return call_with_bias_operands
