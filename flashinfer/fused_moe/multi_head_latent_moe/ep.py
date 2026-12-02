# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Single-node head expert parallelism for the multi-head latent MoE."""

import torch
import torch.distributed as dist

from . import api


def _check_cuda(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA peer exchange failed: {result[0]}")


class MultiHeadLatentMoEEP:
    """Copy-engine dispatch and fused peer combine for sharded tokens and expert heads.

    Construct and close collectively on a single-node NCCL group, with each process's
    current CUDA device set to its GPU. For group size P, rank r owns heads
    [r * (heads // P), (r + 1) * (heads // P)). The total head count must be
    divisible by P. Each member supplies its own token count, fixed for the workspace
    lifetime. Shards may be empty if at least one rank has tokens. All ranks use the
    same chunk count, between one and the largest local token count.
    Each rank supplies BF16 input [tokens_per_rank, heads, head_dim] and weights
    for its contiguous group-rank slice of heads. CUDA peer access and PyTorch symmetric
    memory are required. Initialization and close synchronize; run enqueues on the caller's
    stream. Order successive calls on the same stream or with caller-owned events.
    Use one workspace per concurrent collective. The returned tensor aliases the
    workspace until the next call. Order readers on other streams before reuse or close.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        *,
        tokens_per_rank: int,
        heads: int,
        head_dim: int,
        chunks: int = 1,
    ):
        from cuda.bindings import driver, runtime
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        geometry = (tokens_per_rank, heads, head_dim, chunks)
        configs = [geometry] * self.size
        dist.all_gather_object(configs, geometry, group=group)
        if any(config[1:] != geometry[1:] for config in configs):
            raise ValueError("all EP ranks must agree on heads, head_dim and chunks")
        token_counts = [config[0] for config in configs]
        capacity = max(token_counts)
        if min(token_counts) < 0:
            raise ValueError("local token counts must be nonnegative")
        if heads <= 0 or heads % self.size or head_dim <= 0 or head_dim % 8:
            raise ValueError(
                "heads must divide evenly across ranks and head_dim must be a positive multiple of 8"
            )
        if not 1 <= chunks <= capacity:
            raise ValueError(
                "chunks must be between 1 and the largest local token count"
            )
        self.shape = (tokens_per_rank, heads, head_dim)
        self.local_heads = heads // self.size
        self.width = self.local_heads * head_dim * 2
        self.pitch = heads * head_dim * 2
        output_bytes = capacity * self.pitch
        # Input, output, then one aligned 32-bit word per writer for ready, inputs, done.
        self.flags = 2 * output_bytes
        storage_bytes = self.flags + 4 * self.size * (chunks + 2)
        self.storage = symm_mem.empty(
            storage_bytes, dtype=torch.uint8, device=self.device
        )
        self.handle = symm_mem.rendezvous(self.storage, group=group.group_name)
        if (
            self.handle.buffer_size < storage_bytes
            or self.handle.world_size != self.size
        ):
            raise RuntimeError("symmetric memory did not map the complete EP workspace")
        self.addresses = [int(ptr) for ptr in self.handle.buffer_ptrs]
        self.output = (
            self.storage[output_bytes : self.flags]
            .view(torch.bfloat16)
            .view(capacity, heads, head_dim)[:tokens_per_rank]
        )
        # Dispatch only overwrites valid source rows. Zero the input padding once.
        if min(token_counts) != capacity:
            self.storage[:output_bytes].zero_()
        self.storage[self.flags :].zero_()
        self.peers = [p for p in range(self.size) if p != self.rank]
        self.streams = {p: torch.cuda.Stream(device=self.device) for p in self.peers}
        self.ready = torch.cuda.Event()
        self.sent = {p: torch.cuda.Event() for p in self.peers}
        self.driver, self.runtime = driver, runtime
        self.parts = []
        start = 0
        for c in range(chunks):
            count = capacity // chunks + int(c < capacity % chunks)
            valid = max(0, min(count, tokens_per_rank - start))
            offset = start * self.pitch
            buf = self.storage[offset : offset + count * self.pitch].view(
                torch.bfloat16
            )
            target = api.EPCombineTarget(
                torch.tensor(
                    [p + output_bytes + offset for p in self.addresses],
                    dtype=torch.int64,
                    device=self.device,
                ),
                count,
                heads,
                self.rank * self.local_heads,
            )
            self.parts.append(
                (
                    start,
                    count,
                    valid,
                    buf.view(self.size * count, self.local_heads, head_dim),
                    target,
                )
            )
            start += count
        torch.cuda.current_stream(self.device).synchronize()
        dist.barrier(group=group)

    def _signal(self, stream, peer, slot):
        dst = self.addresses[peer] + self.flags + 4 * (slot * self.size + self.rank)
        # Default write flags order earlier peer stores before the signal.
        _check_cuda(self.driver.cuStreamWriteValue32(stream.cuda_stream, dst, 1, 0))

    def _consume(self, stream, peer, slot):
        word = self.addresses[self.rank] + self.flags + 4 * (slot * self.size + peer)
        _check_cuda(self.driver.cuStreamWaitValue32(stream.cuda_stream, word, 1, 0))
        # Reset before publishing this rank's next ready signal. Binary handshakes also
        # work on replay, where captured host-side epoch counters would stay constant.
        _check_cuda(self.driver.cuStreamWriteValue32(stream.cuda_stream, word, 0, 0))

    def run(
        self,
        x,
        weights,
        expert_bias,
        *,
        top_k,
        route_scale=1.0,
        norm_eps=1e-12,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
    ):
        """Collectively return this rank's combined [tokens_per_rank, heads, head_dim] rows."""
        if self.handle is None:
            raise RuntimeError("EP workspace is closed")
        if (
            x.device != self.device
            or x.dtype != torch.bfloat16
            or tuple(x.shape) != self.shape
            or not x.is_contiguous()
        ):
            raise ValueError(
                f"x must be a contiguous BF16 tensor of shape {self.shape} on {self.device}"
            )
        api._validate_moe_args(
            weights,
            expert_bias,
            self.local_heads,
            self.shape[2],
            self.device,
            top_k,
            route_scale,
            norm_eps,
            swiglu_alpha,
            swiglu_limit,
        )
        compute = torch.cuda.current_stream(self.device)
        for peer in self.peers:
            self._signal(compute, peer, 0)
        for peer in self.peers:
            self._consume(compute, peer, 0)
        self.ready.record(compute)
        for peer, stream in self.streams.items():
            stream.wait_event(self.ready)
            for c, (start, count, valid, _, _) in enumerate(self.parts):
                dst = (
                    self.addresses[peer]
                    + start * self.pitch
                    + self.rank * count * self.width
                )
                if valid:
                    src = x.data_ptr() + start * self.pitch + peer * self.width
                    _check_cuda(
                        self.runtime.cudaMemcpy2DAsync(
                            dst,
                            self.width,
                            src,
                            self.pitch,
                            self.width,
                            valid,
                            self.runtime.cudaMemcpyKind.cudaMemcpyDefault,
                            stream.cuda_stream,
                        )
                    )
                self._signal(stream, peer, c + 1)
            self.sent[peer].record(stream)
        first = self.rank * self.local_heads
        for c, (start, count, valid, dispatched, target) in enumerate(self.parts):
            if valid:
                dispatched.narrow(0, self.rank * count, valid).copy_(
                    x[start : start + valid, first : first + self.local_heads]
                )
            for peer in self.peers:
                self._consume(compute, peer, c + 1)
            api.multi_head_latent_moe(
                dispatched,
                weights,
                expert_bias,
                top_k=top_k,
                route_scale=route_scale,
                norm_eps=norm_eps,
                swiglu_alpha=swiglu_alpha,
                swiglu_limit=swiglu_limit,
                ep_combine=target,
            )
        done_slot = len(self.parts) + 1
        for peer in self.peers:
            self._signal(compute, peer, done_slot)
        for peer in self.peers:
            compute.wait_event(self.sent[peer])
            self._consume(compute, peer, done_slot)
        x.record_stream(compute)
        return self.output

    def close(self):
        """Collectively release symmetric memory after all uses of the result."""
        if self.handle is not None:
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self.parts.clear()
            self.output = self.storage = self.handle = None
            self.streams.clear()
            self.sent.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
