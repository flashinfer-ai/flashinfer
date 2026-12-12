# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GB300 numerical, poisoned-slot and changed-route graph regression checks."""

import unittest

import torch


def quantized_values(x):
    """Independent per-32 E4M3/E8M0 reference, returning dequantized FP32."""
    blocks = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(-1, keepdim=True)
    exponent = torch.ceil(torch.log2(amax.clamp_min(1e-30) / 448)).clamp(-127, 127)
    scale = torch.pow(2.0, exponent)
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape(x.shape)


@unittest.skipUnless(torch.cuda.is_available(), "requires GB300 / SM103")
class NativeNemotronTest(unittest.TestCase):
    def setUp(self):
        self.original_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    def tearDown(self):
        torch.backends.cuda.matmul.allow_tf32 = self.original_tf32

    def test_nano_reference_poison_and_changed_route_graph(self):
        self.check_reference_poison_and_changed_route_graph(768, 4096)

    def test_super_reference_poison_and_changed_route_graph(self):
        self.check_reference_poison_and_changed_route_graph(1536, 7168)

    def test_nano_wide_ep(self):
        for count in (16, 64):
            with self.subTest(local_experts=count):
                self.check_reference_poison_and_changed_route_graph(768, 4096, count)

    def test_super_wide_ep(self):
        for count in (16, 64):
            with self.subTest(local_experts=count):
                self.check_reference_poison_and_changed_route_graph(1536, 7168, count)

    def check_reference_poison_and_changed_route_graph(
        self, hidden, intermediate, count=128
    ):
        if torch.cuda.get_device_capability() != (10, 3):
            self.skipTest("requires GB300 / SM103")
        from flashinfer.fused_moe.nemotron_mxfp8 import (
            pack_nemotron_mxfp8_weights,
            prepare_nemotron_mxfp8_local_experts,
            refit_nemotron_mxfp8_weights,
        )

        torch.manual_seed(17)
        # Two live experts; all local slots retain the production weight layout.
        w1 = torch.zeros(
            (count, intermediate, hidden), dtype=torch.float8_e4m3fn, device="cuda"
        )
        w2 = torch.zeros(
            (count, hidden, intermediate), dtype=torch.float8_e4m3fn, device="cuda"
        )
        w1[:2].copy_(
            (torch.randn((2, intermediate, hidden), device="cuda") / 32).to(w1.dtype)
        )
        w2[:2].copy_(
            (torch.randn((2, hidden, intermediate), device="cuda") / 64).to(w2.dtype)
        )
        s1 = torch.full(
            (count, intermediate, hidden // 32), 127, dtype=torch.uint8, device="cuda"
        )
        s2 = torch.full(
            (count, hidden, intermediate // 32), 127, dtype=torch.uint8, device="cuda"
        )
        # Exercise blocked-scale packing with nonuniform scales and expert gaps.
        w1[-1].copy_(w1[1])
        w1[1].zero_()
        w2[-1].copy_(w2[1])
        w2[1].zero_()
        experts = torch.arange(count, device="cuda")[:, None, None]
        for scale in (s1, s2):
            rows = torch.arange(scale.shape[1], device="cuda")[None, :, None]
            columns = torch.arange(scale.shape[2], device="cuda")[None, None, :]
            scale.copy_((126 + (experts + rows + columns) % 3).to(torch.uint8))
        with torch.inference_mode():
            weights = pack_nemotron_mxfp8_weights(w1, s1, w2, s2)
        x = torch.randn((9, hidden), device="cuda", dtype=torch.bfloat16)
        ids = torch.full((9, 10), -1, device="cuda", dtype=torch.int64)
        ids[:, 0], ids[:, 1] = 256, 256 + count - 1
        probs = torch.rand((9, 10), device="cuda")
        out = torch.empty((9, hidden), device="cuda")
        plan = prepare_nemotron_mxfp8_local_experts(
            weights, max_tokens=9, local_expert_offset=256
        )
        expected = torch.zeros_like(out)
        reference_terms = []

        def reference(x, expert):
            a = w1[expert].float() * torch.pow(
                2.0, s1[expert].float() - 127
            ).repeat_interleave(32, -1)
            b = w2[expert].float() * torch.pow(
                2.0, s2[expert].float() - 127
            ).repeat_interleave(32, -1)
            z = quantized_values(x) @ a.T
            activation = (16 * torch.tanh(z.clamp_min(0) / 16)).square()
            return (quantized_values(activation) @ b.T).bfloat16().float()

        for slot, expert in enumerate((0, count - 1)):
            terms = reference(x, expert)
            reference_terms.append(terms)
            expected = expected + terms * probs[:, slot, None]
        if count < 128:
            # Replay all logical ranks on one GPU with the same gathered inputs.
            # Hit the first and last local expert of every shard, plus padding.
            index = torch.arange(ids.numel(), device="cuda").reshape_as(ids)
            shard = (index // 2) % (512 // count)
            global_ids = shard * count + (index % 2) * (count - 1)
            global_ids[-1].fill_(-1)
            summed, oracle = torch.zeros_like(out), torch.zeros_like(out)
            for offset in range(0, 512, count):
                rank_plan = prepare_nemotron_mxfp8_local_experts(
                    weights, max_tokens=x.shape[0], local_expert_offset=offset
                )
                partial = rank_plan.run(x, global_ids, probs)
                target = torch.zeros_like(out)
                for slot in range(ids.shape[1]):
                    for local_id, term in zip(
                        (0, count - 1), reference_terms, strict=True
                    ):
                        prob = torch.where(
                            global_ids[:, slot] == offset + local_id, probs[:, slot], 0
                        )
                        target.add_(term * prob[:, None])
                self.assertLessEqual(
                    ((partial - target).norm() / target.norm()).item(), 0.015
                )
                summed.add_(partial)
                oracle.add_(target)
                torch.cuda.synchronize()
                rank_plan.close()
            self.assertLessEqual(
                ((summed - oracle).norm() / oracle.norm()).item(), 0.015
            )
        plan.run(x, ids, probs, out=out)
        error = (out - expected).norm() / expected.norm()
        row_error = (out - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(
            1e-6
        )
        self.assertLessEqual(error.item(), 0.015)
        self.assertLessEqual(row_error.max().item(), 0.015)
        for slot, terms in enumerate(reference_terms):
            local_error = (
                plan.contribution_view()[:, slot].float() - terms
            ).norm() / terms.norm()
            self.assertLessEqual(local_error.item(), 0.01)
        torch.testing.assert_close(plan.run(x, ids, probs), out, rtol=0, atol=0)
        eager = out.clone()
        # Rebinding the same tensor must invalidate its cached CuTe pointer.
        original = x.detach()
        replacement = x.clone().mul_(0.5)
        rebound = sum(
            reference(replacement, expert) * probs[:, slot, None]
            for slot, expert in enumerate((0, count - 1))
        )
        x.set_(replacement)
        plan.run(x, ids, probs, out=out)
        self.assertLessEqual(((out - rebound).norm() / rebound.norm()).item(), 0.015)
        x.set_(original)
        setup_stream = torch.cuda.current_stream()
        execution_stream = torch.cuda.Stream()
        execution_stream.wait_stream(setup_stream)
        with torch.cuda.stream(execution_stream):
            plan.run(x, ids, probs, out=out)
        setup_stream.wait_stream(execution_stream)
        torch.testing.assert_close(out, eager, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan.run(x, ids, probs, out=out)
        graph.replay()
        torch.testing.assert_close(out, eager, rtol=0, atol=0)
        other = prepare_nemotron_mxfp8_local_experts(
            weights, max_tokens=1, local_expert_offset=256
        )
        other.run(
            x[:1], ids[:1], probs[:1], out=torch.empty((1, hidden), device="cuda")
        )
        graph.replay()
        torch.testing.assert_close(out, eager, rtol=0, atol=0)
        plan.contribution_view().fill_(float("nan"))
        ids.fill_(-1)
        probs.fill_(float("nan"))
        plan._x.view(torch.uint8).fill_(127)
        plan._sf.view(torch.uint8).fill_(255)
        graph.replay()
        if hidden == 1536 and count == 16:
            self.assertTrue((plan._x.view(torch.uint8) == 127).all().item())
            self.assertTrue((plan._sf.view(torch.uint8) == 255).all().item())
        torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
        probs.uniform_()
        ids[:, 0], ids[:, 1] = 256 + count - 1, 256
        x.mul_(0.5)
        plan.run(x, ids, probs, out=out)
        changed = out.clone()
        for _ in range(5):
            graph.replay()
            torch.testing.assert_close(out, changed, rtol=0, atol=0)
        # Multiple lookup groups, >128 tokens in one expert, all local experts,
        # and remote routes. Poisoning catches missing contribution writes.
        dense = prepare_nemotron_mxfp8_local_experts(
            weights, max_tokens=129, local_expert_offset=256
        )
        dx = torch.randn((129, hidden), device="cuda", dtype=torch.bfloat16)
        di = torch.arange(1290, device="cuda").reshape(129, 10) % count + 256
        di[:, 0] = 256
        di[:, -1] = 511  # Remote expert must not contribute.
        dp = torch.rand((129, 10), device="cuda")
        do = torch.empty((129, hidden), device="cuda")
        ref = torch.zeros_like(do)
        live = {expert: reference(dx, expert) for expert in (0, count - 1)}
        for slot in range(10):
            for expert, terms in live.items():
                ref += (
                    terms
                    * torch.where(di[:, slot] == 256 + expert, dp[:, slot], 0)[:, None]
                )
        dense.contribution_view().fill_(float("nan"))
        dense.run(dx, di, dp, out=do)
        self.assertTrue(torch.isfinite(do).all().item())
        self.assertLessEqual(((do - ref).norm() / ref.norm()).item(), 0.015)
        # Largest admitted hint, with expert zero empty: grouping must advance.
        limit = prepare_nemotron_mxfp8_local_experts(
            weights, max_tokens=9, local_expert_offset=256, group_hint=2**31 - 1
        )
        ids.fill_(-1)
        ids[:, 0] = 256 + count - 1
        plan.run(x, ids, probs, out=out)
        torch.testing.assert_close(limit.run(x, ids, probs), out, rtol=0, atol=0)
        torch.cuda.synchronize()
        # Refit all four buffers while the captured graph still owns their pointers.
        graph.replay()
        before = out.clone()
        w1[-1].copy_(w1[0])
        w2[-1].copy_(w2[0])
        s1[-1, ::2].add_(1)
        s2[-1, 1::2].sub_(1)
        expected = reference(x, count - 1) * probs[:, :1]
        refit_nemotron_mxfp8_weights(weights, w1, s1, w2, s2)
        graph.replay()
        self.assertFalse(torch.equal(out, before))
        self.assertLessEqual(((out - expected).norm() / expected.norm()).item(), 0.015)
        torch.cuda.synchronize()
        limit.close()
        dense.close()
        graph.reset()
        plan.close()
        other.close()

        if count == 16 and hidden == 1536:
            # The last Super EP32 contribution is more than 2 GiB from the base.
            capacity = 4096 * 32
            wide = prepare_nemotron_mxfp8_local_experts(
                weights, max_tokens=capacity, local_expert_offset=256
            )
            wx = x.new_zeros((capacity, hidden))
            wx[-1].copy_(x[-1])
            wi = ids.new_full((capacity, 10), -1)
            wp = probs.new_ones((capacity, 10))
            wo = wide.run(wx, wi, wp)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                wide.run(wx, wi, wp, out=wo)
            wi[-1, -1] = 256 + count - 1
            graph.replay()
            target = reference(x[-1:], count - 1)
            self.assertLessEqual(
                ((wo[-1:] - target).norm() / target.norm()).item(), 0.015
            )
            self.assertEqual(torch.count_nonzero(wo[:-1]).item(), 0)
            graph.reset()
            wide.close()


if __name__ == "__main__":
    unittest.main()
