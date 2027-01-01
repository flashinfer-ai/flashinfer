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

"""jit-cache provider operations for the dense BF16 CuTe-DSL GEMMs."""

import functools

from ..jit.cute_dsl_aot import CuteDslAOTOperation

_ARCHS = frozenset({"sm100a", "sm103a", "sm120a"})
_SPLITK_ARCHS = frozenset({"sm100a", "sm103a"})
_MODULES = {
    "direct": "bf16_gemm_direct",
    "warp_splitk": "bf16_gemm_warp_splitk",
    "splitk": "bf16_gemm_splitk",
}


def _request(family: str, form) -> dict:
    """``params`` of a precompile request, as the runners name them."""
    common = dict(dtype="torch.bfloat16", use_pdl=True)
    if family == "direct":
        k, tactic = form
        return dict(common, k=k, tactic=tactic)
    if family == "warp_splitk":
        k, tactic = form
        return dict(common, k=k, tactic=tactic, has_bias=False)
    tactic, leading_dims, arch = form
    return dict(
        common, tactic=tactic, has_bias=False, leading_dims=leading_dims, arch=arch
    )


@functools.cache
def _source_sha256(family: str) -> str:
    from ..jit._cute_dsl_source import _hash_source_files
    from .gemm_bf16_cute_dsl_precompile import _module_args

    module, _ = _module_args(family, _request(family, _any_form(family)))
    return _hash_source_files(module._cache_key_files())


def _any_form(family: str):
    from .gemm_bf16_cute_dsl_aot_forms import BF16_CUTE_DSL_AOT_FORMS

    return next(
        forms[family][0] for forms in BF16_CUTE_DSL_AOT_FORMS.values() if forms[family]
    )


def _kernel_name(family: str, params: dict) -> str:
    from .gemm_bf16_cute_dsl_precompile import _module_args

    module, args = _module_args(family, params)
    return module._disk_kernel_name(**args)


def _configs(family: str, arch: str) -> dict:
    from ..jit.cute_dsl_core import sanitize_symbol_name
    from .gemm_bf16_cute_dsl_aot_forms import BF16_CUTE_DSL_AOT_FORMS

    configs = {}
    for form in BF16_CUTE_DSL_AOT_FORMS.get(arch, {}).get(family, ()):
        params = _request(family, form)
        configs[sanitize_symbol_name(_kernel_name(family, params))] = (family, params)
    return configs


def make_bf16_spec(config):
    from ..jit.cute_dsl_core import JitSpecCuteDsl
    from .gemm_bf16_cute_dsl_precompile import _module_args

    family, params = config
    module, args = _module_args(family, params)
    return JitSpecCuteDsl(
        module._DISK_MODULE,
        module._disk_kernel_name(**args),
        module._make_compile_fn(**args),
        _source_sha256(family),
        enable_tvm_ffi=False,
    )


def _direct_configs(arch):
    return _configs("direct", arch)


def _warp_splitk_configs(arch):
    return _configs("warp_splitk", arch)


def _splitk_configs(arch):
    return _configs("splitk", arch)


BF16_CUTE_DSL_AOT_OPERATIONS = (
    CuteDslAOTOperation(_MODULES["direct"], _ARCHS, _direct_configs, make_bf16_spec),
    CuteDslAOTOperation(
        _MODULES["warp_splitk"], _ARCHS, _warp_splitk_configs, make_bf16_spec
    ),
    CuteDslAOTOperation(
        _MODULES["splitk"], _SPLITK_ARCHS, _splitk_configs, make_bf16_spec
    ),
)
