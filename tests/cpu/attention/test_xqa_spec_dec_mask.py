# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU contract tests for XQA speculative-decoding mask validation."""

import importlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import flashinfer.decode as fd
import flashinfer.utils as fu

# flashinfer.__init__ re-exports the function `xqa`, shadowing the submodule attribute.
fx = importlib.import_module("flashinfer.xqa")


class ModuleBuildReached(Exception):
    pass


class _FakeCudaFlagTensor(torch.Tensor):
    """CPU tensor subclass reporting is_cuda=True to test ragged Q validation without a GPU."""

    @property
    def is_cuda(self) -> bool:
        return True


def _make_fake_cuda_int32(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32).as_subclass(_FakeCudaFlagTensor)


def _row_len(q_seq_len: int) -> int:
    return ((q_seq_len + 31) // 32) * 2


def _make_q(
    batch_size: int,
    q_seq_len: int,
    *,
    device: str,
    use_ragged_q: bool = False,
    total_q_tokens: int | None = None,
) -> torch.Tensor:
    num_q_heads = 8
    head_dim = 128
    if use_ragged_q:
        rows = batch_size * q_seq_len if total_q_tokens is None else total_q_tokens
        return torch.empty(
            (rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
        )
    return torch.empty(
        (batch_size, 1, q_seq_len, num_q_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )


def _make_xqa_inputs(
    *,
    batch_size: int = 4,
    q_seq_len: int = 4,
    num_kv_heads: int = 2,
    head_grp_size: int = 4,
    head_dim: int = 128,
    page_size: int = 16,
    use_ragged_q: bool = False,
    q_lens: list[int] | None = None,
):
    num_q_heads = num_kv_heads * head_grp_size
    if use_ragged_q:
        assert q_lens is not None
        total_q = sum(q_lens)
        q_3d = torch.empty(
            (total_q, num_q_heads, head_dim), dtype=torch.bfloat16, device="cpu"
        )
        q_xqa = q_3d
        out_3d = torch.empty_like(q_3d)
        out_xqa = out_3d
        cumsum = [0]
        for length in q_lens:
            cumsum.append(cumsum[-1] + length)
        q_cu_seq_lens = _make_fake_cuda_int32(cumsum)
    else:
        q_3d = torch.empty(
            (batch_size * q_seq_len, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device="cpu",
        )
        if q_seq_len > 1:
            q_xqa = q_3d.view(batch_size, q_seq_len, num_q_heads, head_dim).unsqueeze(1)
        else:
            q_xqa = q_3d.unsqueeze(1)
        out_3d = torch.empty_like(q_3d)
        out_xqa = out_3d.unsqueeze(1)
        q_cu_seq_lens = None

    k_cache = torch.empty(
        (batch_size, page_size, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device="cpu",
    )
    v_cache = torch.empty_like(k_cache)
    page_table = torch.zeros((batch_size, 1), dtype=torch.int32, device="cpu")
    seq_lens = torch.full((batch_size,), q_seq_len, dtype=torch.uint32, device="cpu")
    workspace = torch.zeros(8 * 1024 * 1024 + 1024, dtype=torch.uint8, device="cpu")
    semaphore = workspace[: 8 * 1024 * 1024]
    scratch = workspace[8 * 1024 * 1024 :]
    return SimpleNamespace(
        q_xqa=q_xqa,
        q_decode=q_3d,
        out_xqa=out_xqa,
        out_decode=out_3d,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        seq_lens=seq_lens,
        workspace=workspace,
        semaphore=semaphore,
        scratch=scratch,
        num_kv_heads=num_kv_heads,
        page_size=page_size,
        q_cu_seq_lens=q_cu_seq_lens,
    )


def _run_clean_subprocess(script: str) -> subprocess.CompletedProcess[str]:
    repo_root = str(Path(__file__).resolve().parents[3])
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"Subprocess failed with exit code {result.returncode}\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    return result


def _patch_fail_on_hw_or_jit(monkeypatch):
    def _fail(name: str):
        def _inner(*_args, **_kwargs):
            raise AssertionError(f"Unexpected call to {name} before mask validation")

        return _inner

    monkeypatch.setattr(fx, "get_device_sm_count", _fail("fx.get_device_sm_count"))
    monkeypatch.setattr(fx, "device_support_pdl", _fail("fx.device_support_pdl"))
    monkeypatch.setattr(fd, "get_device_sm_count", _fail("fd.get_device_sm_count"))
    monkeypatch.setattr(fd, "device_support_pdl", _fail("fd.device_support_pdl"))
    monkeypatch.setattr(
        fx, "get_compute_capability", _fail("fx.get_compute_capability")
    )
    monkeypatch.setattr(
        fd, "get_compute_capability", _fail("fd.get_compute_capability")
    )
    monkeypatch.setattr(
        fu, "get_compute_capability", _fail("fu.get_compute_capability")
    )
    monkeypatch.setattr(fx, "get_xqa_module", _fail("fx.get_xqa_module"))


def _patch_no_cuda_jit_sentinel(monkeypatch, compute_capability=(12, 0)):
    build_calls = {"count": 0}
    monkeypatch.setattr(fx, "get_device_sm_count", lambda _dev: 132)
    monkeypatch.setattr(fx, "device_support_pdl", lambda _dev: False)

    def _fail_decode_hw(*_args, **_kwargs):
        raise AssertionError("decode.py must delegate hardware lookups to xqa()")

    monkeypatch.setattr(fd, "get_device_sm_count", _fail_decode_hw)
    monkeypatch.setattr(fd, "device_support_pdl", _fail_decode_hw)
    monkeypatch.setattr(fx, "get_compute_capability", lambda _dev: compute_capability)

    def _fail_on_jit(*_args, **_kwargs):
        build_calls["count"] += 1
        raise ModuleBuildReached()

    monkeypatch.setattr(fx, "get_xqa_module", _fail_on_jit)
    return build_calls


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_validate_spec_dec_mask_rejects_none_and_non_tensor(device):
    q = _make_q(4, 4, device=device)
    with pytest.raises(ValueError, match="mask is required"):
        fx._validate_spec_dec_mask(
            None, q=q, batch_size=4, q_seq_len=4, use_ragged_q=False
        )
    with pytest.raises(TypeError, match="torch.Tensor"):
        fx._validate_spec_dec_mask(
            [[1, 0]],  # type: ignore[arg-type]
            q=q,
            batch_size=4,
            q_seq_len=4,
            use_ragged_q=False,
        )


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("bad_dtype", [torch.int32, torch.bool, torch.uint8])
def test_validate_spec_dec_mask_rejects_wrong_dtype(device, bad_dtype):
    q = _make_q(4, 4, device=device)
    mask = torch.zeros((4, 4, _row_len(4)), dtype=bad_dtype, device=device)
    with pytest.raises(ValueError, match="Invalid speculative decoding mask"):
        fx._validate_spec_dec_mask(
            mask, q=q, batch_size=4, q_seq_len=4, use_ragged_q=False
        )


@pytest.mark.parametrize(
    "q_device,mask_device",
    [("cpu", "meta"), ("meta", "cpu")],
)
def test_validate_spec_dec_mask_rejects_wrong_device(q_device, mask_device):
    q = _make_q(4, 4, device=q_device)
    mask = torch.zeros((4, 4, _row_len(4)), dtype=torch.uint16, device=mask_device)
    with pytest.raises(ValueError, match="Invalid speculative decoding mask"):
        fx._validate_spec_dec_mask(
            mask, q=q, batch_size=4, q_seq_len=4, use_ragged_q=False
        )


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize(
    "kind",
    [
        "0d",
        "1d",
        "4d",
        "shared_block",
        "expanded",
        "sliced_noncontig",
        "transposed",
        "q_len_too_large",
        "q_len_too_small",
        "wrong_row_len",
        "misaligned_slice",
    ],
)
def test_validate_spec_dec_mask_rejects_invalid_uniform_shapes_and_layouts(
    device, kind
):
    batch_size = 4
    q_seq_len = 33 if kind == "wrong_row_len" else 4
    row_len = _row_len(q_seq_len)
    q = _make_q(batch_size, q_seq_len, device=device)

    if kind == "0d":
        mask = torch.zeros((), dtype=torch.uint16, device=device)
    elif kind == "1d":
        mask = torch.zeros(
            (batch_size * q_seq_len * row_len,), dtype=torch.uint16, device=device
        )
    elif kind == "4d":
        mask = torch.zeros(
            (1, batch_size, q_seq_len, row_len), dtype=torch.uint16, device=device
        )
    elif kind == "shared_block":
        mask = torch.zeros((q_seq_len, row_len), dtype=torch.uint16, device=device)
    elif kind == "expanded":
        block = torch.zeros((1, q_seq_len, row_len), dtype=torch.uint16, device=device)
        mask = block.expand(batch_size, -1, -1)
    elif kind == "sliced_noncontig":
        big = torch.zeros(
            (batch_size, q_seq_len + 2, row_len), dtype=torch.uint16, device=device
        )
        mask = big[:, :q_seq_len, :]
    elif kind == "transposed":
        mask = torch.zeros(
            (q_seq_len, batch_size, row_len), dtype=torch.uint16, device=device
        ).transpose(0, 1)
    elif kind == "q_len_too_large":
        mask = torch.zeros(
            (batch_size, q_seq_len + 2, row_len), dtype=torch.uint16, device=device
        )
    elif kind == "q_len_too_small":
        mask = torch.zeros(
            (batch_size, q_seq_len - 1, row_len), dtype=torch.uint16, device=device
        )
    elif kind == "wrong_row_len":
        mask = torch.zeros(
            (batch_size, q_seq_len, 2), dtype=torch.uint16, device=device
        )
    elif kind == "misaligned_slice":
        backing = torch.zeros(
            (batch_size * q_seq_len * row_len + 1,), dtype=torch.uint16, device=device
        )
        mask = backing[1:].view(batch_size, q_seq_len, row_len)
    else:
        raise AssertionError(f"Unexpected kind: {kind}")

    with pytest.raises(ValueError, match="Invalid speculative decoding mask") as exc:
        fx._validate_spec_dec_mask(
            mask, q=q, batch_size=batch_size, q_seq_len=q_seq_len, use_ragged_q=False
        )
    if kind == "misaligned_slice":
        msg = str(exc.value)
        if device == "meta":
            assert "storage_offset=1" in msg
            assert "data_ptr_mod_4=" not in msg
        else:
            assert "data_ptr_mod_4=2" in msg
            assert "storage_offset=" not in msg


def test_validate_spec_dec_mask_rejects_misaligned_data_ptr_with_zero_offset(
    monkeypatch,
):
    q = _make_q(4, 4, device="cpu")
    mask = torch.zeros((4, 4, _row_len(4)), dtype=torch.uint16, device="cpu")
    assert mask.storage_offset() == 0
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda _self: 2)
    with pytest.raises(ValueError, match="data_ptr_mod_4=2") as exc:
        fx._validate_spec_dec_mask(
            mask, q=q, batch_size=4, q_seq_len=4, use_ragged_q=False
        )
    assert "storage_offset=" not in str(exc.value)


def test_validate_spec_dec_mask_dlpack_effective_alignment():
    q = _make_q(4, 4, device="cpu")
    backing = torch.zeros(34, dtype=torch.uint16)
    dlpack_view = torch.from_dlpack(backing[1:])

    m_bad = dlpack_view[:32].view(4, 4, 2)
    assert m_bad.storage_offset() == 0
    assert m_bad.data_ptr() % 4 == 2
    with pytest.raises(ValueError, match="data_ptr_mod_4=2") as exc1:
        fx._validate_spec_dec_mask(
            m_bad, q=q, batch_size=4, q_seq_len=4, use_ragged_q=False
        )
    assert "storage_offset=" not in str(exc1.value)
    with pytest.raises(ValueError, match="data_ptr_mod_4=2") as exc2:
        fx._validate_spec_dec_mask_alignment(m_bad)
    assert "storage_offset=" not in str(exc2.value)

    m_good = dlpack_view[1:].view(4, 4, 2)
    assert m_good.storage_offset() == 1
    assert m_good.data_ptr() % 4 == 0
    fx._validate_spec_dec_mask(
        m_good, q=q, batch_size=4, q_seq_len=4, use_ragged_q=False
    )
    fx._validate_spec_dec_mask_alignment(m_good)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_validate_spec_dec_mask_accepts_empty_odd_offset_ragged(device):
    q = _make_q(4, 4, device=device, use_ragged_q=True, total_q_tokens=0)
    empty_odd = torch.empty(1, dtype=torch.uint16, device=device)[1:1].view(0, 2)
    assert empty_odd.numel() == 0
    assert empty_odd.storage_offset() == 1
    fx._validate_spec_dec_mask(
        empty_odd, q=q, batch_size=4, q_seq_len=4, use_ragged_q=True
    )
    fx._validate_spec_dec_mask_alignment(empty_odd)


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize(
    "kind", ["undersized", "unpacked_3d", "expanded", "misaligned"]
)
def test_validate_spec_dec_mask_rejects_invalid_ragged_masks(device, kind):
    batch_size = 4
    max_q_len = 4
    total_q_tokens = 10
    row_len = _row_len(max_q_len)
    q = _make_q(
        batch_size,
        max_q_len,
        device=device,
        use_ragged_q=True,
        total_q_tokens=total_q_tokens,
    )

    if kind == "undersized":
        mask = torch.zeros(
            (total_q_tokens - 1, row_len), dtype=torch.uint16, device=device
        )
    elif kind == "unpacked_3d":
        mask = torch.zeros(
            (batch_size, max_q_len, row_len), dtype=torch.uint16, device=device
        )
    elif kind == "expanded":
        mask = torch.zeros((1, row_len), dtype=torch.uint16, device=device).expand(
            total_q_tokens, -1
        )
    elif kind == "misaligned":
        backing = torch.zeros(
            (total_q_tokens * row_len + 1,), dtype=torch.uint16, device=device
        )
        mask = backing[1:].view(total_q_tokens, row_len)
    else:
        raise AssertionError(f"Unexpected kind: {kind}")

    with pytest.raises(ValueError, match="Invalid speculative decoding mask"):
        fx._validate_spec_dec_mask(
            mask, q=q, batch_size=batch_size, q_seq_len=max_q_len, use_ragged_q=True
        )


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize(
    "batch_size,q_seq_len,use_ragged_q,total_q_tokens,mask_shape,storage_offset",
    [
        (4, 4, False, None, (4, 4, 2), 0),
        (4, 4, False, None, (6, 4, 2), 0),
        (4, 4, False, None, (16, 2), 0),
        (4, 4, False, None, (20, 2), 0),
        (4, 4, False, None, (4, 4, 2), 2),
        (1, 4, False, None, (1, 4, 2), 0),
        (4, 33, False, None, (4, 33, 4), 0),
        (4, 65, False, None, (4, 65, 6), 0),
        (4, 4, True, 10, (10, 2), 0),
        (4, 4, True, 15, (15, 2), 0),
        (4, 4, True, 0, (0, 2), 0),
    ],
)
def test_validate_spec_dec_mask_accepts_valid_shapes(
    device,
    batch_size,
    q_seq_len,
    use_ragged_q,
    total_q_tokens,
    mask_shape,
    storage_offset,
):
    q = _make_q(
        batch_size,
        q_seq_len,
        device=device,
        use_ragged_q=use_ragged_q,
        total_q_tokens=total_q_tokens,
    )
    numel = 1
    for dim in mask_shape:
        numel *= dim
    backing = torch.zeros((numel + storage_offset,), dtype=torch.uint16, device=device)
    mask = backing[storage_offset : storage_offset + numel].view(mask_shape)
    fx._validate_spec_dec_mask(
        mask, q=q, batch_size=batch_size, q_seq_len=q_seq_len, use_ragged_q=use_ragged_q
    )


def _call_entrypoint(entrypoint: str, inp: SimpleNamespace, *, q_len: int, mask):
    if entrypoint == "xqa":
        fx.xqa(
            inp.q_xqa,
            inp.k_cache,
            inp.v_cache,
            inp.page_table,
            inp.seq_lens,
            inp.out_xqa,
            inp.scratch,
            inp.semaphore,
            inp.num_kv_heads,
            inp.page_size,
            q_seq_len=q_len,
            q_cu_seq_lens=inp.q_cu_seq_lens,
            mask=mask,
        )
    elif entrypoint == "decode":
        fd.xqa_batch_decode_with_kv_cache(
            inp.q_decode,
            (inp.k_cache, inp.v_cache),
            inp.workspace,
            inp.page_table,
            inp.seq_lens,
            inp.page_size,
            out=inp.out_decode,
            q_len_per_req=q_len,
            q_cu_seq_lens=inp.q_cu_seq_lens,
            mask=mask,
        )
    else:
        raise AssertionError(f"Unexpected entrypoint: {entrypoint}")


@pytest.mark.parametrize("entrypoint", ["xqa", "decode"])
@pytest.mark.parametrize(
    "bad_kind",
    ["none", "shared_block", "expanded", "int32", "misaligned", "wrong_q_len_dim"],
)
def test_entrypoints_reject_invalid_uniform_mask_before_jit(
    monkeypatch, entrypoint, bad_kind
):
    _patch_fail_on_hw_or_jit(monkeypatch)
    batch_size, q_len = 4, 4
    row_len = _row_len(q_len)
    inp = _make_xqa_inputs(batch_size=batch_size, q_seq_len=q_len)

    if bad_kind == "none":
        mask = None
    elif bad_kind == "shared_block":
        mask = torch.zeros((q_len, row_len), dtype=torch.uint16)
    elif bad_kind == "expanded":
        mask = torch.zeros((1, q_len, row_len), dtype=torch.uint16).expand(
            batch_size, -1, -1
        )
    elif bad_kind == "int32":
        mask = torch.zeros((batch_size, q_len, row_len), dtype=torch.int32)
    elif bad_kind == "misaligned":
        backing = torch.zeros((batch_size * q_len * row_len + 1,), dtype=torch.uint16)
        mask = backing[1:].view(batch_size, q_len, row_len)
    elif bad_kind == "wrong_q_len_dim":
        mask = torch.zeros((batch_size, q_len + 2, row_len), dtype=torch.uint16)
    else:
        raise AssertionError(f"Unexpected bad_kind: {bad_kind}")

    with pytest.raises(ValueError, match="mask"):
        _call_entrypoint(entrypoint, inp, q_len=q_len, mask=mask)


@pytest.mark.parametrize("entrypoint", ["xqa", "decode"])
@pytest.mark.parametrize("cc", [(9, 0), (12, 0)])
@pytest.mark.parametrize("mask_shape", [(4, 4, 2), (6, 4, 2), (16, 2)])
def test_entrypoints_accept_valid_uniform_mask_and_reach_jit(
    monkeypatch, entrypoint, cc, mask_shape
):
    build_calls = _patch_no_cuda_jit_sentinel(monkeypatch, compute_capability=cc)
    inp = _make_xqa_inputs(batch_size=4, q_seq_len=4)
    mask = torch.zeros(mask_shape, dtype=torch.uint16)
    with pytest.raises(ModuleBuildReached):
        _call_entrypoint(entrypoint, inp, q_len=4, mask=mask)
    assert build_calls["count"] == 1


@pytest.mark.parametrize("entrypoint", ["xqa", "decode"])
@pytest.mark.parametrize("cc", [(9, 0), (12, 0)])
def test_entrypoints_allow_none_mask_for_q_len_one(monkeypatch, entrypoint, cc):
    build_calls = _patch_no_cuda_jit_sentinel(monkeypatch, compute_capability=cc)
    inp = _make_xqa_inputs(batch_size=4, q_seq_len=1)
    with pytest.raises(ModuleBuildReached):
        _call_entrypoint(entrypoint, inp, q_len=1, mask=None)
    assert build_calls["count"] == 1


@pytest.mark.parametrize("entrypoint", ["xqa", "decode"])
@pytest.mark.parametrize(
    "bad_kind", ["undersized", "unpacked_3d", "expanded", "misaligned"]
)
def test_entrypoints_reject_invalid_ragged_mask_before_jit(
    monkeypatch, entrypoint, bad_kind
):
    _patch_fail_on_hw_or_jit(monkeypatch)
    q_lens = [1, 3, 2, 4]
    max_q_len = max(q_lens)
    total_q = sum(q_lens)
    row_len = _row_len(max_q_len)
    inp = _make_xqa_inputs(
        batch_size=len(q_lens), q_seq_len=max_q_len, use_ragged_q=True, q_lens=q_lens
    )

    if bad_kind == "undersized":
        mask = torch.zeros((total_q - 1, row_len), dtype=torch.uint16)
    elif bad_kind == "unpacked_3d":
        mask = torch.zeros((len(q_lens), max_q_len, row_len), dtype=torch.uint16)
    elif bad_kind == "expanded":
        mask = torch.zeros((1, row_len), dtype=torch.uint16).expand(total_q, -1)
    elif bad_kind == "misaligned":
        backing = torch.zeros((total_q * row_len + 1,), dtype=torch.uint16)
        mask = backing[1:].view(total_q, row_len)
    else:
        raise AssertionError(f"Unexpected bad_kind: {bad_kind}")

    with pytest.raises(ValueError, match="mask"):
        _call_entrypoint(entrypoint, inp, q_len=max_q_len, mask=mask)


@pytest.mark.parametrize("entrypoint", ["xqa", "decode"])
@pytest.mark.parametrize("rows", [10, 15])
def test_entrypoints_accept_valid_ragged_mask_and_reach_jit(
    monkeypatch, entrypoint, rows
):
    build_calls = _patch_no_cuda_jit_sentinel(monkeypatch)
    q_lens = [1, 3, 2, 4]
    max_q_len = max(q_lens)
    row_len = _row_len(max_q_len)
    inp = _make_xqa_inputs(
        batch_size=len(q_lens), q_seq_len=max_q_len, use_ragged_q=True, q_lens=q_lens
    )
    mask = torch.zeros((rows, row_len), dtype=torch.uint16)
    with pytest.raises(ModuleBuildReached):
        _call_entrypoint(entrypoint, inp, q_len=max_q_len, mask=mask)
    assert build_calls["count"] == 1


def test_validate_spec_dec_mask_skips_storage_offset_and_data_ptr_while_compiling(
    monkeypatch,
):
    q = _make_q(4, 4, device="cpu")
    backing = torch.zeros((4 * 4 * _row_len(4) + 1,), dtype=torch.uint16)
    valid_mask = backing[:-1].view(4, 4, _row_len(4))
    odd_mask = backing[1:].view(4, 4, _row_len(4))
    bad_dtype_mask = torch.zeros((4, 4, _row_len(4)), dtype=torch.int32)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    def _forbid(_self):
        raise AssertionError(
            "must not inspect storage_offset or data_ptr while compiling"
        )

    monkeypatch.setattr(torch.Tensor, "storage_offset", _forbid)
    monkeypatch.setattr(torch.Tensor, "data_ptr", _forbid)

    fx._validate_spec_dec_mask(
        valid_mask, q=q, batch_size=4, q_seq_len=4, use_ragged_q=False
    )
    fx._validate_spec_dec_mask_alignment(odd_mask)
    with pytest.raises(ValueError, match="Invalid speculative decoding mask") as exc:
        fx._validate_spec_dec_mask(
            bad_dtype_mask, q=q, batch_size=4, q_seq_len=4, use_ragged_q=False
        )
    assert "storage_offset=" not in str(exc.value)
    assert "data_ptr_mod_4=" not in str(exc.value)


def test_validate_spec_dec_mask_alignment_direct(monkeypatch):
    backing = torch.zeros((4 * 4 * _row_len(4) + 2,), dtype=torch.uint16)
    even_slice = backing[2:].view(4, 4, _row_len(4))
    odd_slice = backing[1:-1].view(4, 4, _row_len(4))

    fx._validate_spec_dec_mask_alignment(even_slice)
    with pytest.raises(ValueError, match="data_ptr_mod_4=2") as exc:
        fx._validate_spec_dec_mask_alignment(odd_slice)
    assert "storage_offset=" not in str(exc.value)

    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda _self: 2)
    with pytest.raises(ValueError, match="data_ptr_mod_4=2"):
        fx._validate_spec_dec_mask_alignment(even_slice)


def test_validate_spec_dec_mask_torch_compile_fullgraph_direct(monkeypatch):
    inp = _make_xqa_inputs(batch_size=4, q_seq_len=4)
    row_len = _row_len(4)
    mask = torch.zeros((4, 4, row_len), dtype=torch.uint16)

    def check_and_return(q_t: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
        fx._validate_spec_dec_mask(
            mask_t, q=q_t, batch_size=4, q_seq_len=4, use_ragged_q=False
        )
        return q_t

    compiled_validate = torch.compile(check_and_return, backend="eager", fullgraph=True)
    out = compiled_validate(inp.q_xqa, mask)
    assert out.shape == inp.q_xqa.shape

    # Bypass functools.cache via __wrapped__ so no cache entry or custom op is created.
    wrapper_calls = {"count": 0}
    fake_module = SimpleNamespace(
        xqa_wrapper=lambda *_args, **_kwargs: wrapper_calls.__setitem__(
            "count", wrapper_calls["count"] + 1
        )
    )
    fake_spec = SimpleNamespace(
        name="unused_noop_op",
        build_and_load=lambda: fake_module,
    )
    monkeypatch.setattr(fx, "gen_xqa_module", lambda *_args, **_kwargs: fake_spec)
    closure_ns = fx._get_xqa_module_cached.__wrapped__(
        inp.q_xqa.dtype,
        inp.k_cache.dtype,
        inp.page_size,
        inp.q_xqa.shape[-1],
        inp.q_xqa.shape[-2] // inp.num_kv_heads,
        False,
        inp.out_xqa.dtype,
        4,
        False,
    )

    def call_inner_closure(
        q,
        k_cache,
        v_cache,
        page_table,
        seq_lens,
        output,
        scratch,
        semaphore,
        mask_t,
    ):
        fx._validate_spec_dec_mask(
            mask_t, q=q, batch_size=4, q_seq_len=4, use_ragged_q=False
        )
        closure_ns.xqa(
            False,
            132,
            inp.num_kv_heads,
            0,
            1.0,
            output,
            1.0,
            q,
            None,
            k_cache,
            v_cache,
            None,
            None,
            page_table,
            inp.page_size,
            seq_lens,
            4,
            1.0,
            semaphore,
            scratch,
            False,
            4,
            None,
            mask_t,
        )
        return output

    compiled_closure = torch.compile(
        call_inner_closure, backend="eager", fullgraph=True
    )
    out2 = compiled_closure(
        inp.q_xqa,
        inp.k_cache,
        inp.v_cache,
        inp.page_table,
        inp.seq_lens,
        inp.out_xqa,
        inp.scratch,
        inp.semaphore,
        mask,
    )
    assert out2.shape == inp.out_xqa.shape
    assert wrapper_calls["count"] == 1
    assert not [
        name
        for name in torch._C._dispatch_get_all_op_names()
        if name.startswith("flashinfer_test::")
    ]


def test_xqa_torch_compile_fullgraph_custom_op_replay_in_subprocess():
    script = r"""
import importlib
from types import SimpleNamespace
from typing import Optional
import torch

fx = importlib.import_module("flashinfer.xqa")

compile_calls = {"count": 0}
wrapper_calls = {"count": 0}

def counting_backend(gm, _example_inputs):
    compile_calls["count"] += 1
    return gm

fake_module = SimpleNamespace(
    xqa_wrapper=lambda *_args, **_kwargs: wrapper_calls.__setitem__(
        "count", wrapper_calls["count"] + 1
    )
)
fake_spec = SimpleNamespace(
    name="xqa_subprocess_spec",
    build_and_load=lambda: fake_module,
)

fx.get_device_sm_count = lambda _dev: 132
fx.device_support_pdl = lambda _dev: False
fx.get_compute_capability = lambda _dev: (12, 0)
fx.gen_xqa_module = lambda *_args, **_kwargs: fake_spec

num_kv_heads = 2
head_grp_size = 4
num_q_heads = num_kv_heads * head_grp_size
head_dim = 128
page_size = 16
batch_size = 4
q_seq_len = 4
row_len = ((q_seq_len + 31) // 32) * 2

q = torch.empty((batch_size, 1, q_seq_len, num_q_heads, head_dim), dtype=torch.bfloat16)
k_cache = torch.empty((batch_size, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16)
v_cache = torch.empty_like(k_cache)
page_table = torch.zeros((batch_size, 1), dtype=torch.int32)
seq_lens = torch.full((batch_size,), q_seq_len, dtype=torch.uint32)
out = torch.empty_like(q)
workspace = torch.zeros(8 * 1024 * 1024 + 1024, dtype=torch.uint8)
semaphore = workspace[: 8 * 1024 * 1024]
scratch = workspace[8 * 1024 * 1024 :]

prebuilt = fx._get_xqa_module_cached.__wrapped__(
    q.dtype,
    k_cache.dtype,
    page_size,
    head_dim,
    head_grp_size,
    False,
    out.dtype,
    q_seq_len,
    False,
)

@torch.library.custom_op(
    "flashinfer_test::xqa_subprocess",
    mutates_args=("output", "workspace_buffer"),
)
def compiled_op(
    run_sm90_fp8_mha: bool,
    sm_count: int,
    num_kv_heads: int,
    sliding_win_size: int,
    q_scale: float,
    output: torch.Tensor,
    rcp_out_scale: float,
    q: torch.Tensor,
    sinks: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_sf_cache: Optional[torch.Tensor],
    v_sf_cache: Optional[torch.Tensor],
    page_table: torch.Tensor,
    max_seq_len: int,
    seq_lens: torch.Tensor,
    batch_size: int,
    kv_scale: float,
    semaphores: torch.Tensor,
    workspace_buffer: torch.Tensor,
    enable_pdl: bool,
    q_seq_len: int,
    q_cu_seq_lens: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
) -> None:
    prebuilt.xqa(
        run_sm90_fp8_mha,
        sm_count,
        num_kv_heads,
        sliding_win_size,
        q_scale,
        output,
        rcp_out_scale,
        q,
        sinks,
        k_cache,
        v_cache,
        k_sf_cache,
        v_sf_cache,
        page_table,
        max_seq_len,
        seq_lens,
        batch_size,
        kv_scale,
        semaphores,
        workspace_buffer,
        enable_pdl,
        q_seq_len,
        q_cu_seq_lens,
        mask,
    )

@compiled_op.register_fake
def _fake_compiled_op(
    run_sm90_fp8_mha: bool,
    sm_count: int,
    num_kv_heads: int,
    sliding_win_size: int,
    q_scale: float,
    output: torch.Tensor,
    rcp_out_scale: float,
    q: torch.Tensor,
    sinks: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_sf_cache: Optional[torch.Tensor],
    v_sf_cache: Optional[torch.Tensor],
    page_table: torch.Tensor,
    max_seq_len: int,
    seq_lens: torch.Tensor,
    batch_size: int,
    kv_scale: float,
    semaphores: torch.Tensor,
    workspace_buffer: torch.Tensor,
    enable_pdl: bool,
    q_seq_len: int,
    q_cu_seq_lens: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
) -> None:
    pass

prebuilt_ns = SimpleNamespace(xqa=compiled_op)
fx.get_xqa_module = lambda *_args, **_kwargs: prebuilt_ns

backing = torch.zeros((batch_size * q_seq_len * row_len + 2,), dtype=torch.uint16)
even_mask = backing[: batch_size * q_seq_len * row_len].view(batch_size, q_seq_len, row_len)
odd_mask = backing[1 : 1 + batch_size * q_seq_len * row_len].view(batch_size, q_seq_len, row_len)
dlpack_backing = torch.zeros(34, dtype=torch.uint16)
dlpack_bad = torch.from_dlpack(dlpack_backing[1:])[:32].view(batch_size, q_seq_len, row_len)
assert dlpack_bad.storage_offset() == 0 and dlpack_bad.data_ptr() % 4 == 2

def call_xqa(q_t, k_t, v_t, pt_t, sl_t, out_t, sc_t, sem_t, mask_t):
    fx.xqa(
        q_t, k_t, v_t, pt_t, sl_t, out_t, sc_t, sem_t,
        num_kv_heads, page_size, q_seq_len=q_seq_len, mask=mask_t,
    )
    return out_t

compiled = torch.compile(call_xqa, backend=counting_backend, fullgraph=True)
compiled(q, k_cache, v_cache, page_table, seq_lens, out, scratch, semaphore, even_mask)
assert compile_calls["count"] == 1, compile_calls
assert wrapper_calls["count"] == 1, wrapper_calls

try:
    compiled(q, k_cache, v_cache, page_table, seq_lens, out, scratch, semaphore, odd_mask)
    raise AssertionError("Expected ValueError on odd-offset replay")
except ValueError as e:
    assert "4-byte aligned" in str(e), str(e)
assert compile_calls["count"] == 1, compile_calls
assert wrapper_calls["count"] == 1, wrapper_calls

try:
    compiled(q, k_cache, v_cache, page_table, seq_lens, out, scratch, semaphore, dlpack_bad)
    raise AssertionError("Expected ValueError on DLPack misaligned replay")
except ValueError as e:
    assert "data_ptr_mod_4=2" in str(e), str(e)
assert compile_calls["count"] == 1, compile_calls
assert wrapper_calls["count"] == 1, wrapper_calls

torch._dynamo.reset()
compiled_fresh = torch.compile(call_xqa, backend=counting_backend, fullgraph=True)
try:
    compiled_fresh(q, k_cache, v_cache, page_table, seq_lens, out, scratch, semaphore, odd_mask)
    raise AssertionError("Expected ValueError on fresh odd-offset compile")
except ValueError as e:
    assert "4-byte aligned" in str(e), str(e)
assert wrapper_calls["count"] == 1, wrapper_calls
print("SUBPROCESS_FULLGRAPH_OK")
"""
    res = _run_clean_subprocess(script)
    assert "SUBPROCESS_FULLGRAPH_OK" in res.stdout
    assert not [
        name
        for name in torch._C._dispatch_get_all_op_names()
        if name.startswith("flashinfer_test::")
    ]


def test_clean_subprocess_import_and_validation_no_cuda_init():
    script = r"""
import importlib
import torch

assert not torch.cuda.is_initialized(), "CUDA initialized before flashinfer import"
import flashinfer.decode as fd  # noqa: F401
fx = importlib.import_module("flashinfer.xqa")
assert not torch.cuda.is_initialized(), "CUDA initialized after flashinfer import"

q = torch.empty((4, 1, 4, 8, 128), dtype=torch.bfloat16)
q_ragged_empty = torch.empty((0, 8, 128), dtype=torch.bfloat16)
fx._validate_spec_dec_mask(
    torch.zeros((4, 4, 2), dtype=torch.uint16),
    q=q, batch_size=4, q_seq_len=4, use_ragged_q=False,
)
backing = torch.zeros(34, dtype=torch.uint16)
dl = torch.from_dlpack(backing[1:])
fx._validate_spec_dec_mask(
    dl[1:].view(4, 4, 2), q=q, batch_size=4, q_seq_len=4, use_ragged_q=False,
)
try:
    fx._validate_spec_dec_mask(
        dl[:32].view(4, 4, 2), q=q, batch_size=4, q_seq_len=4, use_ragged_q=False,
    )
    raise AssertionError("Expected ValueError on misaligned DLPack mask")
except ValueError:
    pass
empty_odd = torch.empty(1, dtype=torch.uint16)[1:1].view(0, 2)
fx._validate_spec_dec_mask(
    empty_odd, q=q_ragged_empty, batch_size=4, q_seq_len=4, use_ragged_q=True,
)
fx._validate_spec_dec_mask_alignment(empty_odd)
q_meta = torch.empty((4, 1, 4, 8, 128), dtype=torch.bfloat16, device="meta")
fx._validate_spec_dec_mask(
    torch.zeros((4, 4, 2), dtype=torch.uint16, device="meta"),
    q=q_meta, batch_size=4, q_seq_len=4, use_ragged_q=False,
)
assert not torch.cuda.is_initialized(), "CUDA initialized during mask validation"
print("SUBPROCESS_NO_CUDA_INIT_OK")
"""
    res = _run_clean_subprocess(script)
    assert "SUBPROCESS_NO_CUDA_INIT_OK" in res.stdout


def _make_trtllm_decode_inputs(
    *,
    batch_size: int = 2,
    q_len: int = 1,
    num_kv_heads: int = 2,
    head_grp_size: int = 4,
    head_dim: int = 128,
    page_size: int = 16,
    kv_layout: str = "HND",
):
    num_qo_heads = num_kv_heads * head_grp_size
    query = torch.empty(
        (batch_size * q_len, num_qo_heads, head_dim),
        dtype=torch.bfloat16,
        device="cpu",
    )
    if kv_layout == "HND":
        k_cache = torch.empty(
            (batch_size, num_kv_heads, page_size, head_dim),
            dtype=torch.bfloat16,
            device="cpu",
        )
    else:
        k_cache = torch.empty(
            (batch_size, page_size, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device="cpu",
        )
    v_cache = torch.empty_like(k_cache)
    workspace_buffer = torch.zeros(
        8 * 1024 * 1024 + 1024, dtype=torch.uint8, device="cpu"
    )
    block_tables = torch.zeros((batch_size, 1), dtype=torch.int32, device="cpu")
    seq_lens = torch.full((batch_size,), q_len, dtype=torch.uint32, device="cpu")
    return SimpleNamespace(
        query=query,
        kv_cache=(k_cache, v_cache),
        workspace_buffer=workspace_buffer,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=page_size,
        batch_size=batch_size,
        q_len=q_len,
    )


@pytest.mark.parametrize("backend", ["auto", "trtllm-gen"])
@pytest.mark.parametrize("enable_pdl", [None, False, True])
def test_trtllm_batch_decode_resolves_enable_pdl_for_trtllm_gen(
    monkeypatch, backend, enable_pdl
):
    captured: dict[str, tuple[object, ...]] = {}
    inp = _make_trtllm_decode_inputs(batch_size=2, q_len=1, kv_layout="HND")

    monkeypatch.setattr(fd, "get_compute_capability", lambda _dev: (10, 0))
    monkeypatch.setattr(fd, "device_support_pdl", lambda _dev: True)
    monkeypatch.setattr(fd, "get_device_sm_count", lambda _dev: 132)
    monkeypatch.setattr(
        fd,
        "_get_trtllm_gen_workspace_counter_buffer",
        lambda *_args, **_kwargs: torch.zeros(1024, dtype=torch.uint8),
    )

    def _record_run(*args):
        captured["args"] = args

    monkeypatch.setattr(
        fd,
        "get_trtllm_gen_fmha_module",
        lambda: SimpleNamespace(trtllm_paged_attention_decode=_record_run),
    )

    fd.trtllm_batch_decode_with_kv_cache(
        inp.query,
        inp.kv_cache,
        inp.workspace_buffer,
        inp.block_tables,
        inp.seq_lens,
        inp.max_seq_len,
        backend=backend,
        kv_layout="HND",
        q_len_per_req=1,
        enable_pdl=enable_pdl,
    )

    pdl_arg = captured["args"][20]
    expected = True if enable_pdl is None else enable_pdl
    assert type(pdl_arg) is bool
    assert pdl_arg is expected


def test_trtllm_batch_decode_resolves_enable_pdl_for_cake(monkeypatch):
    import flashinfer.cake_fmha as cake_fmha

    class CakePlanReached(Exception):
        pass

    class CakeRouteReached(Exception):
        pass

    inp = _make_trtllm_decode_inputs(batch_size=2, q_len=1, kv_layout="HND")
    monkeypatch.setattr(fd, "device_support_pdl", lambda _dev: True)
    monkeypatch.setattr(fd, "get_device_sm_count", lambda _dev: 132)

    def _fail_at_plan(**_kwargs):
        raise CakePlanReached()

    monkeypatch.setattr(
        cake_fmha, "_fallback_cake_fmha_request_ordered_plan", _fail_at_plan
    )
    request_order = torch.arange(inp.batch_size, dtype=torch.int32)
    bmm1_scale_log2 = torch.ones(1, dtype=torch.float32)
    bmm2_scale = torch.ones(1, dtype=torch.float32)

    with pytest.raises(CakePlanReached):
        fd.trtllm_batch_decode_with_kv_cache(
            inp.query,
            inp.kv_cache,
            inp.workspace_buffer,
            inp.block_tables,
            inp.seq_lens,
            inp.max_seq_len,
            backend="cake",
            kv_layout="HND",
            q_len_per_req=1,
            request_order=request_order,
            bmm1_scale_log2=bmm1_scale_log2,
            bmm2_scale=bmm2_scale,
            o_scale=1.0,
            enable_pdl=None,
        )

    with pytest.raises(
        ValueError, match="request-ordered Cake FMHA requires enable_pdl=True"
    ):
        fd.trtllm_batch_decode_with_kv_cache(
            inp.query,
            inp.kv_cache,
            inp.workspace_buffer,
            inp.block_tables,
            inp.seq_lens,
            inp.max_seq_len,
            backend="cake",
            kv_layout="HND",
            q_len_per_req=1,
            request_order=request_order,
            bmm1_scale_log2=bmm1_scale_log2,
            bmm2_scale=bmm2_scale,
            o_scale=1.0,
            enable_pdl=False,
        )

    seen: dict[str, object] = {}

    def _capture_route(*_args, **kwargs):
        seen["enable_pdl"] = kwargs["enable_pdl"]
        raise CakeRouteReached()

    monkeypatch.setattr(cake_fmha, "select_cake_fmha_decode_route", _capture_route)

    with pytest.raises(CakeRouteReached):
        fd.trtllm_batch_decode_with_kv_cache(
            inp.query,
            inp.kv_cache,
            inp.workspace_buffer,
            inp.block_tables,
            inp.seq_lens,
            inp.max_seq_len,
            backend="cake",
            kv_layout="HND",
            q_len_per_req=1,
            enable_pdl=None,
        )
    assert type(seen["enable_pdl"]) is bool
    assert seen["enable_pdl"] is True

    with pytest.raises(CakeRouteReached):
        fd.trtllm_batch_decode_with_kv_cache(
            inp.query,
            inp.kv_cache,
            inp.workspace_buffer,
            inp.block_tables,
            inp.seq_lens,
            inp.max_seq_len,
            backend="cake",
            kv_layout="HND",
            q_len_per_req=1,
            enable_pdl=False,
        )
    assert type(seen["enable_pdl"]) is bool
    assert seen["enable_pdl"] is False


@pytest.mark.parametrize("bad_kind", ["none", "shared_block", "misaligned"])
def test_trtllm_batch_decode_xqa_invalid_mask_fails_before_hw_and_jit(
    monkeypatch, bad_kind
):
    _patch_fail_on_hw_or_jit(monkeypatch)
    batch_size, q_len = 4, 4
    row_len = _row_len(q_len)
    inp = _make_trtllm_decode_inputs(
        batch_size=batch_size, q_len=q_len, kv_layout="NHD"
    )
    if bad_kind == "none":
        mask = None
    elif bad_kind == "shared_block":
        mask = torch.zeros((q_len, row_len), dtype=torch.uint16)
    elif bad_kind == "misaligned":
        backing = torch.zeros((batch_size * q_len * row_len + 1,), dtype=torch.uint16)
        mask = backing[1:].view(batch_size, q_len, row_len)
    else:
        raise AssertionError(f"Unexpected bad_kind: {bad_kind}")

    with pytest.raises(ValueError, match="mask"):
        fd.trtllm_batch_decode_with_kv_cache(
            inp.query,
            inp.kv_cache,
            inp.workspace_buffer,
            inp.block_tables,
            inp.seq_lens,
            inp.max_seq_len,
            backend="xqa",
            kv_layout="NHD",
            q_len_per_req=q_len,
            enable_pdl=None,
            mask=mask,
        )


def _make_sparse_uint16_mask(empty: bool) -> torch.Tensor:
    # uint16 has no CPU nonzero_count kernel for .to_sparse(), so build sparse COO directly.
    with torch.sparse.check_sparse_tensor_invariants(False):
        if empty:
            return torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long),
                torch.zeros((0,), dtype=torch.uint16),
                size=(0, 2),
                dtype=torch.uint16,
            )
        return torch.sparse_coo_tensor(
            torch.tensor([[0], [0], [0]], dtype=torch.long),
            torch.tensor([1], dtype=torch.uint16),
            size=(4, 2, 2),
            dtype=torch.uint16,
        )


@pytest.mark.parametrize("empty", [False, True])
def test_validate_and_alignment_reject_sparse_uint16_mask(empty):
    mask = _make_sparse_uint16_mask(empty)
    assert mask.layout == torch.sparse_coo
    q = _make_q(
        4,
        2,
        device="cpu",
        use_ragged_q=empty,
        total_q_tokens=0 if empty else None,
    )
    with pytest.raises(ValueError, match="strided"):
        fx._validate_spec_dec_mask(
            mask, q=q, batch_size=4, q_seq_len=2, use_ragged_q=empty
        )
    with pytest.raises(ValueError, match="strided"):
        fx._validate_spec_dec_mask_alignment(mask)


@pytest.mark.parametrize("entrypoint", ["xqa", "decode"])
@pytest.mark.parametrize("empty", [False, True])
def test_entrypoints_reject_sparse_uint16_mask_before_hw_and_jit(
    monkeypatch, entrypoint, empty
):
    _patch_fail_on_hw_or_jit(monkeypatch)
    mask = _make_sparse_uint16_mask(empty)
    inp = _make_xqa_inputs(
        batch_size=4,
        q_seq_len=2,
        use_ragged_q=empty,
        q_lens=[0, 0, 0, 0] if empty else None,
    )
    with pytest.raises(ValueError, match="strided"):
        _call_entrypoint(entrypoint, inp, q_len=2, mask=mask)


def test_no_leaked_test_custom_ops():
    assert not [
        name
        for name in torch._C._dispatch_get_all_op_names()
        if name.startswith("flashinfer_test::")
    ]
