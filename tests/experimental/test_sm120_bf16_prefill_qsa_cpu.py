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

"""Argument checks and isolation of the experimental SM120 BF16 prefill QSA backend.

None of these tests needs a GPU.
"""

import subprocess
import sys

import pytest
import torch

from flashinfer.experimental.sm120_bf16_prefill_qsa import support

ROWS, BLOCKS = 4, 3


def _arguments():
    q = torch.zeros(ROWS, 16, 256, dtype=torch.bfloat16)
    kv = torch.zeros(BLOCKS, 1088, 2, 2, 256, dtype=torch.bfloat16)
    return dict(
        q=q,
        k_cache=kv[:, :, :, 0],
        v_cache=kv[:, :, :, 1],
        logical_indices=torch.zeros(ROWS, 2052, dtype=torch.int32),
        block_table=torch.zeros(2, 5, dtype=torch.int32),
        token_to_req=torch.zeros(ROWS, dtype=torch.int32),
        out=torch.zeros_like(q),
        output_gate=torch.zeros_like(q),
    )


def test_accepts_the_supported_shape():
    support.check_arguments(**_arguments())


@pytest.mark.parametrize(
    "name,change,message",
    [
        ("q", lambda t: t[:, :8], "q must be"),
        ("q", lambda t: t.float(), "q must be"),
        ("out", lambda t: t[:2], "out must be"),
        (
            "output_gate",
            lambda t: t.transpose(0, 1).reshape(16, ROWS, 256),
            "output_gate",
        ),
        ("k_cache", lambda t: t[:, :64], "k_cache must be"),
        ("k_cache", lambda t: t.float(), "k_cache must be"),
        ("k_cache", lambda t: t.clone(), "interleaved buffer"),
        ("v_cache", lambda t: t.clone(), "interleaved buffer"),
        ("logical_indices", lambda t: t.long(), "logical_indices must be"),
        ("logical_indices", lambda t: t[:, :1], "selection width"),
        ("logical_indices", lambda t: t.repeat(1, 2), "selection width"),
        ("logical_indices", lambda t: t[:, :100], "contiguous"),
        ("block_table", lambda t: t[:, :0], "non-empty"),
        ("block_table", lambda t: t.long(), "block_table must be"),
        ("token_to_req", lambda t: t[:2], "token_to_req must be"),
    ],
)
def test_rejects_other_arguments(name, change, message):
    arguments = _arguments()
    arguments[name] = change(arguments[name])
    with pytest.raises(ValueError, match=message):
        support.check_arguments(**arguments)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"output_gate": None}, "output_gate is required"),
        ({"k_sf": torch.zeros(1)}, "k_sf and v_sf are not supported"),
        ({"v_sf": torch.zeros(1)}, "k_sf and v_sf are not supported"),
        ({"sm_scale": 0.0625}, "sm_scale is not supported"),
        ({"kv_row_scales": torch.zeros(1)}, "kv_row_scales is not supported"),
    ],
)
def test_rejects_unsupported_options(change, message):
    with pytest.raises(ValueError, match=message):
        support.check_arguments(**{**_arguments(), **change})


def _place(buffer, start, like):
    """A tensor like ``like`` on the bytes of ``buffer`` from ``start`` on."""
    return buffer[start : start + like.nbytes].view(like.dtype).view(like.shape)


@pytest.mark.parametrize("out_first", [True, False])
@pytest.mark.parametrize(
    "name",
    ["q", "output_gate", "kv", "logical_indices", "block_table", "token_to_req"],
)
def test_rejects_out_that_overlaps_an_input(name, out_first):
    arguments = _arguments()
    out = arguments["out"]
    if name == "kv":
        t = torch.zeros(BLOCKS, 1088, 2, 2, 256, dtype=torch.bfloat16)
    else:
        t = arguments[name]
    # The second tensor starts within the last 16 bytes of the first.
    start = ((out if out_first else t).nbytes - 1) // 16 * 16
    buffer = torch.zeros(start + max(out.nbytes, t.nbytes), dtype=torch.uint8)
    arguments["out"] = _place(buffer, 0 if out_first else start, out)
    t = _place(buffer, start if out_first else 0, t)
    if name == "kv":
        arguments.update(k_cache=t[:, :, :, 0], v_cache=t[:, :, :, 1])
    else:
        arguments[name] = t
    with pytest.raises(ValueError, match="out must not overlap"):
        support.check_arguments(**arguments)


def test_accepts_neighbours_in_one_buffer():
    arguments = _arguments()
    size = arguments["q"].nbytes
    buffer = torch.zeros(3 * size, dtype=torch.uint8)
    for i, name in enumerate(("q", "out", "output_gate")):
        arguments[name] = _place(buffer, i * size, arguments[name])
    support.check_arguments(**arguments)


def test_check_selection():
    selection = torch.full((16, 2052), -1, dtype=torch.int32)
    requests = torch.zeros(16, dtype=torch.int32)
    table = torch.zeros((1, 200), dtype=torch.int32)
    selection[:, :3] = torch.tensor([9, 4, 7])
    selection[:, -1] = 3
    support.check_selection(selection, requests, table)
    # Repeats that the kernels skip: past the table's end, and in a row without a request.
    selection[1, :2] = 2**31 - 1
    selection[2, 2], requests[2] = 9, -1
    support.check_selection(selection, requests, table)
    selection[5, 2] = 9
    with pytest.raises(ValueError, match="row 5 repeats a token"):
        support.check_selection(selection, requests, table)
    # Every token of every row in a block of its own.
    requests[2] = 0
    selection[:, :2051] = 4 * torch.arange(16 * 2051, dtype=torch.int32).view(16, -1)
    selection[:, -1] = 2051
    with pytest.raises(ValueError, match="at most 8208"):
        support.check_selection(selection, requests, table)


def test_flashinfer_import_does_not_load_the_backend():
    code = (
        "import sys, flashinfer, flashinfer.sparse; "
        "assert not [m for m in sys.modules if 'sm120_bf16_prefill_qsa' in m]"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
