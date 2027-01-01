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

"""Reuse DeCo's Q/K preparation with specialized E4M3 V encoding."""

import threading
from collections.abc import Callable

import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from ...cute_dsl.attention.deco_attention import inputs, runtime
from ...cute_dsl.attention.deco_attention.tcgen05 import fp8pv
from ...cute_dsl.attention.deco_attention.tcgen05.fp8pv import prep

_hosts: dict[tuple[torch.device, bool], Callable] = {}
_local = threading.local()


def _v_stream(device):
    # Separate host threads may capture graphs or launch work concurrently.
    if not hasattr(_local, "streams"):
        _local.streams = {}
    if device not in _local.streams:
        _local.streams[device] = torch.cuda.Stream(device=device)
    return _local.streams[device]


def prepare_v(q, k, v, workspace, module, skip_mean):
    b, s, h, _ = q.shape
    device = q.device
    nsm = runtime.num_sms(device)
    buf = runtime.carve(workspace, fp8pv.layout(b, s, h, 32, nsm))
    rows = inputs.sample_rows(s, device, rank=32)
    m = rows.numel()
    tiles = b * h * (s // 128)
    # Overlap the independent V scan with Q/K preparation. Below this
    # range the extra launches dominate. Larger inputs saturate bandwidth.
    overlap = h == 1 and not skip_mean and 131072 <= b * s <= 2097152
    # The Q/K host writes a scale even for zero V work units. Give it a
    # private scalar so only encode_v writes the actual V scale.
    host_scale = torch.empty_like(buf["v8_scale"]) if overlap else buf["v8_scale"]
    tensors = (
        q,
        k,
        v,
        rows,
        inputs.hadamard(device),
        *(
            host_scale if name == "v8_scale" else buf[name]
            for name in prep._HOST_BUFFERS
        ),
    )
    # Preserve the preparation chain's launch dependencies. One CTA with zero
    # work units participates in PDL without reading V or writing any means.
    sizes = (
        s,
        h,
        *runtime.token_pitches(q, k, v),
        m,
        (m + 255) // 256,
        b * h,
        s // 128,
        0,
        1,
        min(nsm, 2 * tiles),
        min(prep.ENCODE_CTAS_PER_SM * nsm, tiles),
    )
    pdl = runtime.pdl_enabled()
    key = (device, pdl)
    fn = _hosts.get(key)
    if fn is None:
        args = [prep._ffi_tensor(x) for x in tensors] + [Int32(x) for x in sizes]
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = _hosts[key] = cute.compile(
            prep._make_host(32, pdl=pdl),
            *args,
            Int64(0),
            stream,
            options="--enable-tvm-ffi",
        )

    def encode():
        module.encode_v(
            v, buf["v8"].view(torch.uint8), buf["v_mean"], buf["v8_scale"], skip_mean
        )

    if overlap:
        current = torch.cuda.current_stream(device)
        other = _v_stream(device)
        other.wait_stream(current)
        try:
            fn(*tensors, *sizes, 0)
            with torch.cuda.stream(other):
                encode()
        finally:
            # Return workspace and input ownership to the caller stream.
            current.wait_stream(other)
    else:
        fn(*tensors, *sizes, 0)
        encode()
    return buf
