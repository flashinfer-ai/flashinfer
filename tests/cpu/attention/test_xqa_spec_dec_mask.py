# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
import sys
from functools import partial
from itertools import product
from pathlib import Path
from subprocess import check_call
from unittest.mock import Mock, patch

import pytest
import torch
from torch._dynamo.testing import CompileCounter
from torch.library import custom_op

from flashinfer import cake_fmha as cake, decode as fd, utils as fu

fx = sys.modules["flashinfer.xqa"]
align, validate = fx._validate_spec_dec_mask_alignment, fx._validate_spec_dec_mask
trt, decode = fd.trtllm_batch_decode_with_kv_cache, fd.xqa_batch_decode_with_kv_cache
u16, bf = partial(torch.empty, dtype=torch.uint16), torch.bfloat16
param, raises = pytest.mark.parametrize, pytest.raises
fail = Mock(side_effect=AssertionError)
poison = dict(data_ptr=fail, storage_offset=fail)
ptr, offset = "data_ptr_mod_4=2", "storage_offset=1"
uniform, packed = [(4, 4, 2), (6, 4, 2), (16, 2)], [(10, 2), (15, 2)]
valid_calls = product(["xqa", "decode"], [(9, 0), (12, 0)], uniform + packed + [None])
even, odd = u16(4, 4, 2), u16(33)[1:].view(4, 4, 2)
dl = torch.from_dlpack(u16(34)[1:])
bad, good = dl[:32].view_as(even), dl[1:].view_as(even)
FakeCuda = type("FakeCuda", (torch.Tensor,), {"is_cuda": True})
cu = torch.IntTensor([0, 1, 4, 6, 10]).as_subclass(FakeCuda)


class TestXQA:
    def _runner(self, ep="cpu", total_q=None, n=4, b=4):
        ragged = total_q is not None
        q = torch.empty(total_q if ragged else b * n, 8, 128, dtype=bf)
        if ep in ("cpu", "meta"):
            opts = dict(batch_size=b, q_seq_len=n, use_ragged_q=ragged)
            return partial(validate, q=q.to(ep), **opts)
        kv = q.new_empty(2, 4, *((2, 16) if ep == "pdl" else (16, 2)), 128).unbind()
        pt, seq = torch.IntTensor(4, 1).zero_(), torch.IntTensor(4).fill_(n)
        w = torch.zeros(9 * 1024**2, dtype=torch.uint8)
        args = q, kv, w, pt, seq, 16
        lens = cu if ragged else None
        if ep == "xqa":
            x = q if ragged else q.view(4, 1, n, 8, 128).squeeze(2)
            raw = x, *kv, pt, seq, torch.empty_like(x), w[-1024:], w[:-1024], 2, 16
            return partial(fx.xqa, *raw, q_seq_len=n, q_cu_seq_lens=lens)
        if ep == "decode":
            return partial(decode, *args, q_len_per_req=n, q_cu_seq_lens=lens)
        if ep == "trt":
            return partial(trt, *args, q_len_per_req=n, backend="xqa", kv_layout="NHD")
        return args

    def test_valid_masks(self):
        shapes = uniform + [(20, 2), (1, 4, 2), (4, 33, 4), (4, 65, 6)]
        for dev in ("cpu", "meta"):
            new = partial(u16, device=dev)
            masks = [new(s) for s in shapes + packed + [(0, 2)]]
            masks += [new(1)[1:].view(0, 2), new(34)[2:].view_as(even)]
            for m in masks:
                total_q = 10 if m.shape in packed else 0 if not m.numel() else None
                n = m.shape[1] if m.ndim == 3 else 4
                self._runner(dev, total_q, n, 1 if len(m) == 1 else 4)(m)
                align(m)

    @param("ep", ["cpu", "meta", "xqa", "decode", "trt"])
    def test_invalid_before_jit(self, monkeypatch, ep):
        self._patch(monkeypatch)
        m = even.to("meta") if ep == "meta" else even
        new, flat = m.new_empty, m.flatten()
        run = self._runner(ep)
        raises(ValueError, run, mask=None).match("mask is required")
        raises(TypeError, run, mask=[]).match("torch.Tensor")
        masks = [m[0], flat[:1].expand_as(m), m.int(), new(4, 6, 2), new(4, 3, 2)]
        masks += [m.to(torch.uint32), m.bool(), m.byte(), flat[0], flat, m[None], m[:3]]
        masks += [new(4, 4, 4)[:, :, ::2], m.transpose(0, 1), new(33)[1:].view_as(m)]
        masks.append(u16(m.shape, device="cpu" if m.is_meta else "meta"))
        for mask in masks:
            raises(ValueError, run, mask=mask).match("Invalid speculative")
        for size in [(4, 2, 2), (0, 2)]:
            sparse = torch.ones(size).to_sparse().to(torch.uint16)
            with patch.multiple(torch.Tensor, is_contiguous=fail, **poison):
                raises(ValueError, align, sparse).match("strided")
                raises(ValueError, run, mask=sparse).match("strided")
        if ep != "trt":
            for mask in (m, flat[:1].expand(10, 2), new(9, 2), flat[1:21].view(10, 2)):
                raises(ValueError, self._runner(ep, 10), mask=mask).match("Invalid")
        for t, shape in [(None, (4, 33, 2)), (10, (10, 2))]:
            raises(ValueError, self._runner(m.device.type, t, 33), new(shape))

    def test_dlpack_and_alignment(self):
        assert (bad.storage_offset(), good.storage_offset()) == (0, 1)
        meta = u16(33, device="meta")[1:].view_as(even)
        for mask, want, omit in [(bad, ptr, offset), (meta, offset, ptr)]:
            for check in (self._runner(mask.device.type), align):
                exc = raises(ValueError, check, mask)
                assert exc.match(want) and omit[:-1] not in str(exc.value)
        for check in (self._runner(), align):
            check(good)
            with patch.object(torch.Tensor, "data_ptr", lambda self: 2):
                raises(ValueError, check, even).match(ptr)

    def _patch(self, mp, cc=None, pdl=False):
        hw = "get_compute_capability", "get_device_sm_count", "device_support_pdl"
        for name, value in zip(hw, (cc, 132, pdl), strict=True):
            mp.setattr(fd, name, Mock(return_value=value) if pdl else fail)
            mp.setattr(fx, name, (lambda d, v=value: v) if cc else fail)
        mp.setattr(fu, hw[0], fail)
        mp.setattr(fx, "get_xqa_module", Mock() if cc else fail)

    @param("ep,cc,shape", list(valid_calls), ids=str)
    def test_valid_entrypoints_reach_jit(self, monkeypatch, ep, cc, shape):
        self._patch(monkeypatch, cc)
        run = self._runner(ep, 10 if shape in packed else None, 4 if shape else 1)
        run(mask=u16(shape) if shape else None)
        fx.get_xqa_module.return_value.xqa.assert_called_once()

    def test_wrapper_causal_mask(self, monkeypatch):
        self._patch(monkeypatch, (12, 0))
        q, kv, work, table, seq, page = self._runner("wrapper")
        with patch.object(torch, "empty", return_value=work):
            w = fd.BatchDecodeWithPagedKVCacheWrapper(work, use_tensor_cores=True)
        w._cached_q_data_type = w._cached_kv_data_type = w._cached_o_data_type = bf
        w._paged_kv_last_page_len_buf, w._q_len_per_req, w._max_kv_len = seq, 4, page
        w._pos_encoding_mode, w._window_left = "NONE", -1
        w._logits_soft_cap = w._sm_scale = w._rope_scale = w._rope_theta = None
        w._use_xqa_mtp_decode, w._block_tables, w._kv_lens_buffer = True, table, seq
        w.run(q, kv, enable_pdl=False)
        fx.get_xqa_module.return_value.xqa.assert_called_once()

    def test_trtllm_and_cake_pdl(self, monkeypatch):
        setfn, mod = monkeypatch.setattr, Mock()
        run = partial(trt, *self._runner("pdl", n=1))
        self._patch(monkeypatch, (10, 0), pdl=True)
        setfn(fd, "_get_trtllm_gen_workspace_counter_buffer", lambda *a: torch.zeros(1))
        setfn(fd, "get_trtllm_gen_fmha_module", mod)
        for backend, pdl in product(("auto", "trtllm-gen"), (None, False, True)):
            run(backend=backend, enable_pdl=pdl)
            arg = mod.return_value.trtllm_paged_attention_decode.call_args.args[20]
            assert arg is (pdl is not False)
        plan, route = (Mock(side_effect=StopIteration) for _ in range(2))
        setfn(cake, "_fallback_cake_fmha_request_ordered_plan", plan)
        setfn(cake, "select_cake_fmha_decode_route", route)
        order, scale = torch.arange(4, dtype=torch.int32), torch.ones(1)
        opts = dict(request_order=order, bmm1_scale_log2=scale, bmm2_scale=scale)
        raises(StopIteration, run, backend="cake", **opts)
        plan.assert_called_once()
        err = raises(ValueError, run, backend="cake", enable_pdl=False, **opts)
        err.match("request-ordered Cake FMHA requires enable_pdl=True")
        for pdl in (None, False):
            raises(StopIteration, run, backend="cake", enable_pdl=pdl)
            assert route.call_args.kwargs["enable_pdl"] is (pdl is None)

    def test_compile_guard(self):
        compiling = patch.object(torch.compiler, "is_compiling", lambda: True)
        with compiling, patch.multiple(torch.Tensor, **poison):
            self._runner()(even)
            align(odd)
            msg = str(raises(ValueError, self._runner(), even.int()).value)
            assert "storage_offset=" not in msg and "data_ptr_mod_4=" not in msg

    def _fullgraph(self):
        self._patch(pytest.MonkeyPatch(), (12, 0))
        calls, count = [], CompileCounter()
        module = Mock(xqa_wrapper=lambda *args: calls.append(1))
        fx.gen_xqa_module = Mock(return_value=Mock(build_and_load=lambda: module))
        entry = fx._get_xqa_module_cached(bf, bf, 16, 128, 4, False, bf, 4, False)
        fx.get_xqa_module = lambda *a: entry
        run = self._runner("xqa")
        torch.compile(run, backend="eager", fullgraph=True)(mask=even)
        assert calls == [1]
        entry.xqa.__annotations__.update(q_scale=float, kv_scale=float)
        writes = ("output", "workspace_buffer")
        entry.xqa = custom_op("flashinfer_test::xqa", entry.xqa, mutates_args=writes)
        entry.xqa.register_fake(lambda *args: None)
        compiled = torch.compile(run, backend=count, fullgraph=True)
        compiled(mask=even)
        assert count.frame_count == 1 and len(calls) == 2
        for mask, graphs in [(odd, 1), (bad, 1), (odd, 2)]:
            if graphs == 2:
                torch._dynamo.reset()
            raises(ValueError, compiled, mask=mask).match(ptr)
            assert count.frame_count == graphs and len(calls) == 2

    def test_isolated_cuda_state_and_fullgraph_replay(self):
        script = """import torch
assert not torch.cuda.is_initialized()
from tests.cpu.attention.test_xqa_spec_dec_mask import TestXQA
assert not torch.cuda.is_initialized()
TestXQA().test_valid_masks()
TestXQA().test_dlpack_and_alignment()
assert not torch.cuda.is_initialized()
TestXQA()._fullgraph()"""
        check_call([sys.executable, "-c", script], cwd=Path(__file__).parents[3])
        assert "flashinfer_test::" not in str(torch._C._dispatch_get_all_op_names())
