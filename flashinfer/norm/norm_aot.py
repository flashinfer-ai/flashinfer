"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""jit-cache provider operations for the CuTe-DSL norm kernels.

The kernels bake the row width, so only common widths ship: what the default
``rmsnorm`` / ``fused_add_rmsnorm`` / ``gemma_*`` calls reach in BF16 with the
per-arch default PDL. Other widths JIT once and then load from the disk cache.
"""

import contextlib
import functools
import os

from ..jit.cute_dsl_aot import CuteDslAOTOperation

# arch -> (sm_version, enable_pdl, (shared_memory_per_block_optin, max cluster))
# The limits are what flashinfer.norm.utils.norm_device_limits() reports on the
# arch's datacenter parts; a device reporting other limits misses and JITs.
_TARGETS = {
    "sm80": (80, False, (166912, 1)),
    "sm89": (89, False, (101376, 1)),
    "sm90a": (90, True, (232448, 16)),
    "sm100a": (100, True, (232448, 16)),
    "sm103a": (103, True, (232448, 16)),
}

# Model hidden sizes: rmsnorm and fused_add_rmsnorm.
_HIDDEN = (1024, 1536, 2048, 2304, 2560, 2688, 2880, 3072, 4096, 5120, 6144, 7168, 8192)
# Hidden sizes of models with (1 + w) norms: gemma_rmsnorm and
# gemma_fused_add_rmsnorm.
_GEMMA_HIDDEN = (1024, 2048, 2560, 2816, 3072, 3840, 4096, 5120, 5376)
# MLA q_a / kv_a layernorm widths; their inputs are slices of the fused
# q_a + kv_a projection, so the strided kernel ships too.
_MLA_LORA = (512, 1024, 1280, 1536, 2048)
# Per-head q/k norms, called on 2-D (tokens * heads, head_dim) or 3-D inputs.
_HEAD_DIMS = (64, 128, 256)
_GEMMA_HEAD_DIMS = (128, 256)


def _forms():
    """(function, args after (dtype, width)) of every shipped kernel."""
    forms = []
    for h in _HIDDEN:
        forms.append(("rmsnorm", h, 0.0, True))
        forms.append(("fused_add_rmsnorm", h, 0.0, True))
    for h in _GEMMA_HIDDEN:
        forms.append(("rmsnorm", h, 1.0, True))
        forms.append(("fused_add_rmsnorm", h, 1.0, True))
    for h in _MLA_LORA:
        forms.append(("rmsnorm", h, 0.0, True))
        forms.append(("rmsnorm", h, 0.0, False))
    for d in _HEAD_DIMS:
        forms.append(("rmsnorm", d, 0.0, True))
        forms.append(("qk_rmsnorm", d, 0.0, None))
    for d in _GEMMA_HEAD_DIMS:
        forms.append(("rmsnorm", d, 1.0, True))
        forms.append(("qk_rmsnorm", d, 1.0, None))
    return list(dict.fromkeys(forms))


@contextlib.contextmanager
def _export_target(arch):
    from .utils import set_norm_export_device_limits

    variables = ("CUTE_DSL_ARCH", "CUTE_EXPERIMENTAL_DSL_ARCH")
    previous = {v: os.environ.get(v) for v in variables}
    for v in variables:
        os.environ[v] = arch.replace("sm", "sm_", 1)
    set_norm_export_device_limits(_TARGETS[arch][2])
    try:
        yield
    finally:
        set_norm_export_device_limits(None)
        for v, value in previous.items():
            if value is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = value


def make_norm_spec(config):
    """The runtime's JitSpecCuteDsl for one shipped kernel (no compile)."""
    arch, module_name, (fn, width, weight_bias, contiguous) = config
    sm_version, pdl, _ = _TARGETS[arch]
    with _export_target(arch):
        if fn == "fused_add_rmsnorm":
            from .kernels.fused_add_rmsnorm import (
                _get_compiled_fused_add_rmsnorm_kernel as compiled,
            )
        else:
            from .kernels import rmsnorm

            compiled = getattr(rmsnorm, f"_get_compiled_{fn}_kernel")
        args = ("bfloat16", width, weight_bias, pdl, sm_version)
        if contiguous is not None:
            args += (contiguous,)
        spec = compiled.__wrapped__(*args)
    if spec.module_name != module_name:
        raise RuntimeError(f"{fn} builds module {spec.module_name}, not {module_name}")
    return spec


def _configs(module_name, fns, arch):
    configs = {}
    for form in _forms():
        if form[0] in fns:
            config = (arch, module_name, form)
            configs[make_norm_spec(config).kernel_name] = config
    return configs


NORM_AOT_OPERATIONS = (
    CuteDslAOTOperation(
        "cute_rmsnorm",
        frozenset(_TARGETS),
        functools.partial(_configs, "cute_rmsnorm", ("rmsnorm", "qk_rmsnorm")),
        make_norm_spec,
    ),
    CuteDslAOTOperation(
        "cute_fused_add_rmsnorm",
        frozenset(_TARGETS),
        functools.partial(_configs, "cute_fused_add_rmsnorm", ("fused_add_rmsnorm",)),
        make_norm_spec,
    ),
)
