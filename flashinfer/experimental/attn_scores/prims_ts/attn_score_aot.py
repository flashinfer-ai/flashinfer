# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build PrimsTS kernels without a GPU from representative launches.

``cell_inventory`` resolves one legal representative launch for every offer
of the packaged shortlist table on each static architecture. The tune tool
writes that inventory and compiles it from a CPU process.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import itertools
import json
from typing import NamedTuple

import torch

from .attn_score_config import (
    TacticRejected,
    AttnScoreArchitectures,
    score_config_dict,
)
from .attn_score_plans import (
    decode_shape,
    pool_pages,
    resolve_decode_offer,
    resolve_decode_plan,
)
from .attn_score_prefill_binding import raster_capacity
from .attn_score_shortlists import (
    ShortlistKey,
    _shortlists,
    serving_key,
    shortlist,
    shortlist_key_dict,
)


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))),
]
# DLPack consumers call the deleter once done; the stand-in owns the buffers.
_DLPACK_NOOP_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))(
    lambda managed: None
)
_KDL_CUDA = 2
# DLPack (type code, bits): 0 int, 1 uint, 2 float, 4 bfloat.
_DL_CODES = {
    torch.int8: (0, 8),
    torch.int16: (0, 16),
    torch.int32: (0, 32),
    torch.int64: (0, 64),
    torch.uint8: (1, 8),
    torch.float16: (2, 16),
    torch.float32: (2, 32),
    torch.bfloat16: (4, 16),
}


class _DeviceView:
    """A CPU stand-in presented over DLPack as a CUDA tensor.

    CuTe takes a tensor's address space from its DLPack device: CPU memory is
    "generic", while candidate TMA descriptors require global pointers.
    A compile only reads the metadata, so the CPU buffer is never
    dereferenced.
    """

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor
        self._keep: list = []

    def __dlpack_device__(self):
        return (_KDL_CUDA, 0)

    def __dlpack__(self, *args, **kwargs):
        t = self.tensor
        shape = (ctypes.c_int64 * t.dim())(*t.shape)
        strides = (ctypes.c_int64 * t.dim())(*t.stride())
        code, bits = _DL_CODES[t.dtype]
        managed = _DLManagedTensor()
        managed.dl_tensor = _DLTensor(
            t.data_ptr(),
            _DLDevice(_KDL_CUDA, 0),
            t.dim(),
            _DLDataType(code, bits, 1),
            shape,
            strides,
            0,
        )
        managed.deleter = _DLPACK_NOOP_DELETER
        self._keep += [shape, strides, managed]
        capsule_new = ctypes.pythonapi.PyCapsule_New
        capsule_new.restype = ctypes.py_object
        capsule_new.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)
        return capsule_new(ctypes.addressof(managed), b"dltensor", None)


def regenerate_inventory():
    """Resolve a legal compile fixture for every packaged shortlist offer."""
    return dict(cell_specs=cell_inventory())


def format_inventory(document):
    """Place the complete payload of each fixture on one line."""

    fixtures = ",\n".join(
        f"    {json.dumps(spec, sort_keys=True)}" for spec in document["cell_specs"]
    )
    return '{\n  "cell_specs": [\n' + fixtures + "\n  ]\n}\n"


class FixtureWorkload(NamedTuple):
    phase: str
    heads: int
    batch: int
    query_rows: int
    keys: int
    page_size: int
    top_k: int
    math_mode: str
    compression_ratio: int
    uniform_query_weight: bool = False

    def score_options(self):
        return dict(
            top_k=self.top_k,
            math_mode=self.math_mode,
            compression_ratio=self.compression_ratio,
            uniform_query_weight=self.uniform_query_weight,
        )


def _arch(target):
    # B200's production resolver uses the family entry. The compiler still
    # targets the physical architecture named in the fixture.
    return AttnScoreArchitectures.targets["sm_100f" if target == "sm_100a" else target]


def _cell_key(target, workload):
    return serving_key(
        target,
        workload.heads,
        128,
        workload.keys,
        rows=workload.batch * workload.query_rows,
        sms=_arch(target).num_sms,
        next_n=workload.query_rows if workload.phase == "decode" else None,
        top_k=workload.top_k,
        math_mode=workload.math_mode,
        uniform_query_weight=workload.uniform_query_weight,
    )


def _sampler_config(cfg):
    fields = score_config_dict(cfg)
    if fields.get("scorer_register_cap") is None:
        fields.pop("scorer_register_cap", None)
    return fields


def _decode(target, workload, index):
    shape = decode_shape(
        _arch(target),
        rows=workload.batch * workload.query_rows,
        keys=workload.keys,
        heads=workload.heads,
        next_n=workload.query_rows,
        page_size=workload.page_size,
        **workload.score_options(),
    )
    pages = pool_pages(shape)
    baseline = resolve_decode_offer(shape, num_pages=pages)
    record = shortlist(_cell_key(target, workload))[index]
    bound = resolve_decode_plan(shape, record, baseline, num_pages=pages)
    plan, k2, sampler = bound.plan, bound.k2, bound.sampler
    resolved = dict(
        k2=score_config_dict(k2),
        sampler=None if sampler is None else dataclasses.asdict(sampler[2]),
        sampler_config=None if sampler is None else _sampler_config(sampler[0].cfg),
        sampler_grid=None if sampler is None else sampler[1],
        metadata=plan.metadata_mode,
        raster=plan.dispatch.l2_raster,
        capacity=plan.capacity,
        query_tiles=plan.query_tiles,
    )
    layer_sampler = bound.layer_sampler(_arch(target))
    layer_k1 = None
    if layer_sampler is not sampler and layer_sampler is not None:
        resolved["layer_sampler_config"] = _sampler_config(layer_sampler[0].cfg)
        layer_k1 = layer_sampler[0].cfg.variant_name
    return resolved, (plan, pages, shape.l2_cache_bytes, layer_k1)


def _prefill(target, workload, index):
    from .attn_score_plans import prefill_binding_for, resolve_prefill_plan

    binding = prefill_binding_for(
        _arch(target),
        heads=workload.heads,
        rows=workload.query_rows,
        keys=workload.keys,
        **workload.score_options(),
    )
    resolved = resolve_prefill_plan(binding, index=index)
    plan, cfg, capacity = resolved.plan, resolved.k2, binding.capacity
    if cfg.banked_raster:
        capacity = raster_capacity(cfg, workload.top_k)
    static_plan = dataclasses.replace(
        plan,
        kv_per_work_item=None,
        tactic=dataclasses.replace(plan.tactic, kv_per_work_item=None),
    )
    return dict(
        k2=score_config_dict(cfg),
        plan=dataclasses.asdict(static_plan),
        capacity=capacity,
    ), (
        plan,
        cfg,
        capacity,
    )


def _bindings(key, sms):
    phase, heads = key.phase, key.num_heads
    context = (
        int(key.max_keys[2:-1]) * 1024 if key.max_keys.startswith("<=") else 262144
    )
    lengths = (context, context // 2, context * 3 // 4)
    if phase == "decode":
        queries = (1,) if key.next_n == "1" else (5, 2, 3, 4, 6, 7, 8)
        page_sizes = (64, 32, 128)
        shapes = (
            (batch, q)
            for q in queries
            for batch in dict.fromkeys(
                (1, 8, 32, 64, 128, 256, sms // q, sms // q + 1, 2 * sms // q + 1)
            )
            if 1 <= batch <= 256
        )
    else:
        row_bands = {
            "1": (1,),
            "<=SMs": (128, 64, 32, sms),
            "<=2xSMs": (256, 192, 2 * sms),
            "more": (8192, 512, 2048, 2 * sms + 1),
        }
        page_sizes = (0,)
        shapes = ((1, rows) for rows in row_bands[key.max_chunk_size])
    for (batch, queries), keys, page, ratio, top_k in itertools.product(
        shapes, lengths, page_sizes, (4, 1), (512, 1024, 2048)
    ):
        if phase == "prefill" and queries > keys * ratio:
            continue
        yield FixtureWorkload(
            phase,
            heads,
            batch,
            queries,
            keys,
            page,
            top_k,
            key.math_mode,
            ratio,
            key.uniform_query_weight,
        )


def representative_binding(target, workload, index):
    resolver = _decode if workload.phase == "decode" else _prefill
    resolved, launch = resolver(target, workload, index)
    sampler = (
        resolved["sampler"]
        if workload.phase == "decode"
        else resolved["plan"]["sampler"]
    )
    if sampler is not None:
        # Keep the reserved null slot in existing AOT fingerprints.
        sampler["gather_depth"] = None
    digest = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()
    return digest, launch


def cell_inventory():
    """Choose a deterministic legal witness for every target, cell, and tactic index.

    Stored tactics must bind somewhere in their cell; a K1 x K2 pairing that no
    workload binds has no fixture.
    """
    fixtures = {}
    for target, (key, tactics) in itertools.product(
        ("sm_100a", "sm_103a"), _shortlists().items()
    ):
        missing = set(range(len(shortlist(key))))
        errors = {}
        for workload in _bindings(key, _arch(target).num_sms):
            if _cell_key(target, workload) != key:
                continue
            for index in sorted(missing):
                try:
                    digest, launch = representative_binding(target, workload, index)
                except TacticRejected as error:
                    errors[index] = str(error)
                    continue
                identity = target, workload, digest
                if identity not in fixtures:
                    fields = workload._asdict()
                    if not workload.uniform_query_weight:
                        del fields["uniform_query_weight"]
                    fixtures[identity] = dict(
                        target=target,
                        cell=shortlist_key_dict(key),
                        tactics=[],
                        workload=fields,
                        resolved_sha256=digest,
                    )
                fixture = fixtures[identity]
                fixture["tactics"].append(index)
                if workload.phase == "decode":
                    fixture["metadata"] = launch[0].metadata_mode
                    if launch[3] is not None:
                        fixture["layer_k1"] = launch[3]
                missing.remove(index)
            if not missing:
                break
        if missing := {index for index in missing if index < len(tactics)}:
            raise ValueError(
                f"{target} {key} has no witness for {[(r, errors.get(r)) for r in missing]}"
            )
    return sorted(
        fixtures.values(),
        key=lambda f: (f["target"], ShortlistKey(**f["cell"]), f["tactics"][0]),
    )
