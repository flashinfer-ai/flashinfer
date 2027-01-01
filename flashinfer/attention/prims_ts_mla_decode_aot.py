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

"""jit-cache provider operation for the PrimTS sparse MLA decode kernels.

Kept outside ``prims_ts/``: every source there keys those kernels.

``plan()`` specializes on the GPU (SM count, compute capability, occupancy),
the head count, top-k and the row schedule, so the kernels are registered per
SKU and model: each entry is planned here, GPU-less, under that SKU's device
properties, then exported. We cover B200/B300 and GB200/GB300. Unlike BF16
tactic pruning, sparse MLA needs verified cluster occupancy as well as SM
count, so 160-SM parts fall back to JIT for any unlisted specializations.
"""

import contextlib
import functools
import types

from ..jit.cute_dsl_aot import CuteDslAOTOperation

#: arch -> (SM count, compute capability, max active 1-CTA clusters) per SKU.
SKUS = {
    "sm100a": ((148, (10, 0), 148), (152, (10, 0), 152)),  # B200, GB200
    "sm103a": ((148, (10, 3), 148), (152, (10, 3), 152)),  # B300, GB300
}

#: (heads per rank, max rows) planned per model. moonshotai/Kimi-K3 and
#: Kimi-K3.1-Pro (96 heads): 12 per rank at TP8, all 96 with sharded queries;
#: rows up to a 16384-token chunk.
CASES = ((12, 16384), (96, 16384))

#: Rows are exact up to this many; larger plans use packed power-of-two
#: capacities (as SGLang's PrimTSSparseMLA.prepare plans them).
_EXACT_ROWS = 1024


def _plan_kwargs():
    import torch

    return dict(
        max_topk=2048,
        q_dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=64,
        kv_cache_format="native",
        return_lse=True,
        # All target SKUs support PDL. Inferring it would read or populate
        # the build process's device caches while the simulated GPU is active.
        enable_pdl=True,
    )


def _row_plans(max_rows: int):
    """(batch size, max_q_len, packed_query) for every row count up to max_rows."""
    last = max_rows if max_rows <= _EXACT_ROWS else 1 << (max_rows - 1).bit_length()
    rows = 1
    while rows <= last:
        if rows <= _EXACT_ROWS:
            yield rows, 1, False
        else:
            yield 1, rows, True  # rows is a power of two here
        rows = rows + 1 if rows < _EXACT_ROWS else 2 * rows


@contextlib.contextmanager
def _planning_device(sm_count: int, capability: tuple, max_active_clusters: int):
    """Present one GPU of the given SKU to ``plan()`` without touching a driver."""
    import torch

    from .prims_ts.common import hardware
    from .prims_ts.variants.mla_decode import sparse_plan

    props = types.SimpleNamespace(
        multi_processor_count=sm_count, major=capability[0], minor=capability[1]
    )
    cuda = torch.cuda
    patches = [
        (cuda, "get_device_properties", lambda *a, **k: props),
        (cuda, "get_device_capability", lambda *a, **k: capability),
        (cuda, "device", lambda *a, **k: contextlib.nullcontext()),
        (cuda, "current_device", lambda: 0),
        (cuda, "is_available", lambda: True),
        (cuda, "device_count", lambda: 1),
        (hardware, "get_max_active_clusters", lambda n: max_active_clusters // n),
        (sparse_plan, "validate_runtime_device", lambda device: None),
        (sparse_plan, "resolve_cuda_device", lambda device: (cuda_device(), 0)),
    ]

    def cuda_device():
        return torch.device("cuda", 0)

    saved = [(obj, name, getattr(obj, name)) for obj, name, _ in patches]
    try:
        for obj, name, value in patches:
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, value in saved:
            setattr(obj, name, value)


@functools.cache
def _configs_cached(arch: str) -> tuple:
    import torch

    from .prims_ts import BatchSparseMLADecodePagedTSWrapper
    from .prims_ts.compile_cache import attention_kernel_identity
    from .prims_ts.variants.mla_decode.launch import COMPILE_OPTIONS

    configs: dict[str, tuple] = {}
    for sku in SKUS.get(arch, ()):
        with _planning_device(*sku):
            for heads, max_rows in CASES:
                for batch, max_q_len, packed in _row_plans(max_rows):
                    wrapper = BatchSparseMLADecodePagedTSWrapper()
                    wrapper.plan(
                        torch.device("cuda", 0),
                        batch,
                        heads,
                        compile=False,
                        max_q_len=max_q_len,
                        packed_query=packed,
                        **_plan_kwargs(),
                    )
                    spec = wrapper.state["compile_spec"]
                    identity = attention_kernel_identity(
                        "main", spec, COMPILE_OPTIONS, ()
                    )
                    if identity is None:
                        raise RuntimeError(f"sparse MLA spec is not cacheable: {spec}")
                    name, source_hash = identity
                    configs.setdefault(name, (name, source_hash, spec))
    return tuple(configs.items())


def _configs(arch: str) -> dict:
    return dict(_configs_cached(arch))


def make_sparse_mla_spec(config):
    from ..jit.cute_dsl_core import JitSpecCuteDsl
    from .prims_ts.variants.mla_decode.launch import mla_decode_compile_fn

    name, source_hash, spec = config
    return JitSpecCuteDsl(
        "prims_ts_mla_decode", name, mla_decode_compile_fn(spec), source_hash
    )


SPARSE_MLA_DECODE_AOT_OPERATION = CuteDslAOTOperation(
    "prims_ts_mla_decode", frozenset(SKUS), _configs, make_sparse_mla_spec
)
