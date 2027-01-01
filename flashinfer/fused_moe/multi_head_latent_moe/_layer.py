# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Complete Blackwell (SM100/SM103) distributed Multi-Head Latent MoE Layer with
fused outer projections, native hardware-TANH shared/modality dense experts,
zero-SM NVLink P2P / NCCL dual exchanges, and CUDA-Graph-safe dual-stream overlap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal, Sequence, overload

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ...api_logging import flashinfer_api
from ...trace.templates.multi_head_latent_moe import multi_head_latent_moe_layer_trace
from .api import MultiHeadLatentMoEWeights, _check_weights

if TYPE_CHECKING:
    from ._blackwell_fused._p2p_exchange import P2PExchange

_HIDDEN_SIZE = 6144
_SPLIT_DIM = 8192
_HEAD_DIM = 512
_TOTAL_HEADS = 16
_DENSE_INTER = 2048
_EXPERTS_PER_HEAD = 256
_NUM_MODALITIES = 3


def compute_modality_runs(modality_ids: torch.Tensor) -> list[tuple[int, int, int]]:
    """Compute contiguous ``(start, count, modality_id)`` runs on host (call outside graph capture)."""
    if modality_ids.ndim != 1 or modality_ids.dtype != torch.int64:
        raise ValueError(
            f"Expected 1D int64 modality_ids, got {tuple(modality_ids.shape)} {modality_ids.dtype}"
        )
    n = int(modality_ids.numel())
    if n == 0:
        return []
    vals = modality_ids.detach().cpu().tolist()
    runs: list[tuple[int, int, int]] = []
    start = 0
    cur = int(vals[0])
    for i in range(1, n):
        v = int(vals[i])
        if v != cur:
            runs.append((start, i - start, cur))
            start = i
            cur = v
    runs.append((start, n - start, cur))
    return runs


def _validate_modality_runs(
    modality_runs: Sequence[tuple[int, int, int]], rows: int
) -> list[tuple[int, int, int]]:
    """Validate host-side modality runs without any GPU synchronization."""
    runs: list[tuple[int, int, int]] = []
    cursor = 0
    for item in modality_runs:
        if (
            isinstance(item, torch.Tensor)
            or not isinstance(item, Sequence)
            or len(item) != 3
        ):
            raise ValueError(
                "Each modality run must be a 3-tuple (start, count, modality_id), "
                f"got {type(item).__name__}"
            )
        s, c, m = item
        if (
            isinstance(s, bool)
            or isinstance(c, bool)
            or isinstance(m, bool)
            or not isinstance(s, int)
            or not isinstance(c, int)
            or not isinstance(m, int)
        ):
            raise TypeError(
                f"modality_runs entries must be ints, got {(type(s).__name__, type(c).__name__, type(m).__name__)}"
            )
        if s != cursor or c <= 0 or not (0 <= m < _NUM_MODALITIES):
            raise ValueError(
                f"Invalid modality run {(s, c, m)!r}: expected contiguous non-empty runs "
                f"covering [0, {rows}) with modality_id in 0..{_NUM_MODALITIES - 1}"
            )
        runs.append((s, c, m))
        cursor += c
    if cursor != rows:
        raise ValueError(
            f"modality_runs cover {cursor} rows, expected exact partition of {rows} rows"
        )
    return runs


@dataclass(frozen=True)
class MultiHeadLatentMoELayerWeights:
    """Complete layer weights for :class:`MultiHeadLatentMoELayer`.

    Routed expert weights must be prepared ahead of time with
    :func:`~flashinfer.fused_moe.multi_head_latent_moe.prepare_multi_head_latent_moe_weights`
    using ``quantization="nvfp4"`` or ``quantization="mxfp8"``.
    """

    pre_norm_weight: torch.Tensor
    split_weight: torch.Tensor
    merge_weight: torch.Tensor
    shared_gate_up_weight: torch.Tensor
    shared_down_weight: torch.Tensor
    specific_gate_up_weight: torch.Tensor
    specific_down_weight: torch.Tensor
    routed_weights: MultiHeadLatentMoEWeights
    expert_bias: torch.Tensor


class MultiHeadLatentMoELayer:
    """Complete distributed HP4/HP8 Blackwell Multi-Head Latent MoE layer.

    Covers modality RMSNorm, split/pack projection, first BF16 sequence/head All-to-All
    overlapped with the native hardware-TANH shared expert (deferred + co-resident
    ``shared_down`` with late join after routed experts), NVFP4/MXFP8 routed experts
    (preserving a single dynamic NVFP4 activation gain across all local heads and tokens
    per destination GPU), second BF16 All-to-All overlapped with modality-specific dense
    experts, and fused unpack + merge + 3-way residual sum.

    Supports both ``overlap=True`` (production dual-stream schedule) and ``overlap=False``
    (serial reference schedule with identical per-kernel arithmetic for deterministic
    ``serial == overlap`` verification), as well as zero-SM NVLink Copy Engine P2P
    (``transport="p2p"`` / ``"auto"``) and NCCL fallback (``transport="nccl"``).

    Preconditions (call :meth:`validate_inputs` outside CUDA Graph capture when inputs change):
    - Every rank in ``group`` must supply the exact same local row count ``rows``
      (``0 < rows <= max_local_rows``) for both P2P and NCCL ``all_to_all_single`` exchanges.
    - ``modality_runs`` must equal ``compute_modality_runs(modality_ids)`` for the tensor
      contents used at capture and at every replay.
    """

    def __init__(
        self,
        weights: MultiHeadLatentMoELayerWeights,
        group: dist.ProcessGroup,
        max_global_tokens: int,
        *,
        transport: Literal["auto", "p2p", "nccl"] = "auto",
        overlap: bool = True,
        fuse_norm_split_pack: bool = True,
        fuse_unpack_merge: bool = True,
        co_shared: bool = True,
        fc2_output_format: Literal["bf16", "int8_b64"] = "bf16",
        deterministic: bool = True,
        emu_tanh: bool = False,
        route_scale: float = 1.0,
        norm_eps: float = 1e-12,
        swiglu_alpha: float = 1.702,
        swiglu_limit: float = 7.0,
    ):
        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a bool")
        if not isinstance(overlap, bool):
            raise TypeError("overlap must be a bool")
        if not isinstance(fuse_norm_split_pack, bool):
            raise TypeError("fuse_norm_split_pack must be a bool")
        if not isinstance(fuse_unpack_merge, bool):
            raise TypeError("fuse_unpack_merge must be a bool")
        if not isinstance(co_shared, bool):
            raise TypeError("co_shared must be a bool")
        if not isinstance(emu_tanh, bool):
            raise TypeError("emu_tanh must be a bool")
        if transport not in ("auto", "p2p", "nccl"):
            raise ValueError(
                f"transport must be 'auto', 'p2p', or 'nccl', got {transport!r}"
            )
        if fc2_output_format not in ("bf16", "int8_b64"):
            raise ValueError(
                f"fc2_output_format must be 'bf16' or 'int8_b64', got {fc2_output_format!r}"
            )
        if dist.get_backend(group) != "nccl":
            raise ValueError("MultiHeadLatentMoELayer requires an NCCL process group")
        world_size = dist.get_world_size(group)
        if world_size not in (4, 8):
            raise ValueError(
                f"Expected world_size in (4, 8) for HP4/HP8, got {world_size}"
            )
        if (
            isinstance(max_global_tokens, bool)
            or not isinstance(max_global_tokens, int)
            or max_global_tokens <= 0
            or max_global_tokens % world_size != 0
        ):
            raise ValueError(
                f"Expected positive int max_global_tokens divisible by {world_size}, "
                f"got {max_global_tokens!r}"
            )

        local_heads = _TOTAL_HEADS // world_size
        rw = weights.routed_weights
        if rw.quantization not in ("nvfp4", "mxfp8"):
            raise ValueError(
                f"Expected routed_weights quantization 'nvfp4' or 'mxfp8', got {rw.quantization!r}"
            )
        if rw.router3.shape != (3, local_heads, _EXPERTS_PER_HEAD, _HEAD_DIM):
            raise ValueError(
                f"Expected router3 shape {(3, local_heads, _EXPERTS_PER_HEAD, _HEAD_DIM)}, "
                f"got {tuple(rw.router3.shape)}"
            )
        if rw.inter != _DENSE_INTER:
            raise ValueError(f"Expected routed inter={_DENSE_INTER}, got {rw.inter}")

        device = torch.device("cuda", torch.cuda.current_device())
        arch = torch.cuda.get_device_capability(device)
        if arch not in ((10, 0), (10, 3)):
            raise ValueError(
                f"MultiHeadLatentMoELayer requires SM100 or SM103, got {arch}"
            )
        if emu_tanh and (rw.quantization != "nvfp4" or arch != (10, 3)):
            raise ValueError("emu_tanh=True is only supported for NVFP4 on SM103")

        if not (math.isfinite(route_scale) and route_scale > 0):
            raise ValueError(f"route_scale must be finite and > 0, got {route_scale}")
        if (norm_eps, swiglu_alpha, swiglu_limit) != (1e-12, 1.702, 7.0):
            raise ValueError(
                "Quantized MultiHeadLatentMoELayer requires default "
                "(norm_eps=1e-12, swiglu_alpha=1.702, swiglu_limit=7.0), got "
                f"({norm_eps!r}, {swiglu_alpha!r}, {swiglu_limit!r})"
            )

        self._validate_weights(weights, device, local_heads)

        # Lazy import CuTe DSL Blackwell backends only when constructing a live layer.
        from ._blackwell_fused import (
            _COMBINE_OVERLAP_MAX_STAGES,
            _dense_mlp,
            _fused_outer,
            _norm_split_pack,
            _p2p_exchange,
            mxfp8_backend,
            nvfp4_backend,
        )

        self._dense_mlp = _dense_mlp
        self._fused_outer = _fused_outer
        self._norm_split_pack = _norm_split_pack
        self._p2p_exchange = _p2p_exchange
        self._nvfp4_backend = nvfp4_backend
        self._mxfp8_backend = mxfp8_backend

        self.weights = weights
        self.group = group
        self.world_size = world_size
        self.local_heads = local_heads
        self.width = _SPLIT_DIM // world_size
        self.max_global_tokens = max_global_tokens
        self.max_local_rows = max_global_tokens // world_size
        self.device = device
        self.arch = arch
        self.quantization = rw.quantization
        self.overlap = overlap
        self.fuse_norm_split_pack = fuse_norm_split_pack
        self.fuse_unpack_merge = fuse_unpack_merge
        self.co_shared = co_shared
        self.fc2_output_format: Literal["bf16", "int8_b64"] = fc2_output_format
        self.deterministic = deterministic
        self.emu_tanh = emu_tanh
        self.route_scale = float(route_scale)
        self.norm_eps = float(norm_eps)
        self.swiglu_alpha = float(swiglu_alpha)
        self.swiglu_limit = float(swiglu_limit)

        self._dense_stream = torch.cuda.Stream() if overlap else None
        self._aux_stream = torch.cuda.Stream()

        # Private per-instance self-resetting counters/state for concurrent CUDA Graph isolation.
        self._norm_split_state = (
            _norm_split_pack.make_norm_split_state(self.max_local_rows, device)
            if fuse_norm_split_pack
            else None
        )
        self._split_counter = (
            _fused_outer.make_counter(device) if not fuse_norm_split_pack else None
        )
        self._merge_counter = (
            _fused_outer.make_counter(device) if fuse_unpack_merge else None
        )
        self._cnt_sh_up = _dense_mlp.make_counter(device)
        self._cnt_sh_dn = _dense_mlp.make_counter(device)
        self._cnt_sp_up = _dense_mlp.make_counter(device)
        self._cnt_sp_dn = _dense_mlp.make_counter(device)
        self._cnt_aux_up = _dense_mlp.make_counter(device)
        self._cnt_aux_dn = _dense_mlp.make_counter(device)
        self._routed_counts = torch.zeros(
            local_heads * _EXPERTS_PER_HEAD, dtype=torch.int32, device=device
        )
        n_routed_counters = (
            _COMBINE_OVERLAP_MAX_STAGES
            if (
                self.quantization == "nvfp4"
                and self.arch == (10, 3)
                and self.fc2_output_format == "bf16"
                and not self.emu_tanh
                and self.local_heads >= 2
            )
            else 1
        )
        self._routed_counter = torch.zeros(
            n_routed_counters, dtype=torch.int32, device=device
        )
        self._nvfp4_peak_done: torch.Tensor | None = (
            torch.zeros(2, dtype=torch.int32, device=device)
            if self.quantization == "nvfp4"
            else None
        )

        self.p2p: P2PExchange | None = None
        if transport in ("auto", "p2p"):
            try:
                self.p2p = _p2p_exchange.P2PExchange(
                    group,
                    max_global_tokens,
                    ce_streams=1,
                )
            except _p2p_exchange.SymmMemUnavailableError:
                if transport == "p2p":
                    raise
                self.p2p = None
        self.transport = "p2p" if self.p2p is not None else "nccl"

        counter_bytes = sum(
            c.nbytes
            for c in (
                self._norm_split_state,
                self._split_counter,
                self._merge_counter,
                self._cnt_sh_up,
                self._cnt_sh_dn,
                self._cnt_sp_up,
                self._cnt_sp_dn,
                self._cnt_aux_up,
                self._cnt_aux_dn,
                self._routed_counts,
                self._routed_counter,
                self._nvfp4_peak_done,
            )
            if c is not None
        )
        self.extra_bound_bytes = (
            self.p2p.untracked_bytes if self.p2p is not None else 0
        ) + counter_bytes

    @staticmethod
    def _validate_weights(
        w: MultiHeadLatentMoELayerWeights,
        device: torch.device,
        local_heads: int,
    ) -> None:
        checks = (
            (
                "pre_norm_weight",
                w.pre_norm_weight,
                (_NUM_MODALITIES, _HIDDEN_SIZE),
                torch.float32,
                16,
            ),
            (
                "split_weight",
                w.split_weight,
                (_SPLIT_DIM, _HIDDEN_SIZE),
                torch.bfloat16,
                16,
            ),
            (
                "merge_weight",
                w.merge_weight,
                (_HIDDEN_SIZE, _SPLIT_DIM),
                torch.bfloat16,
                16,
            ),
            (
                "shared_gate_up_weight",
                w.shared_gate_up_weight,
                (2 * _DENSE_INTER, _HIDDEN_SIZE),
                torch.bfloat16,
                32,
            ),
            (
                "shared_down_weight",
                w.shared_down_weight,
                (_HIDDEN_SIZE, _DENSE_INTER),
                torch.bfloat16,
                32,
            ),
            (
                "specific_gate_up_weight",
                w.specific_gate_up_weight,
                (_NUM_MODALITIES, 2 * _DENSE_INTER, _HIDDEN_SIZE),
                torch.bfloat16,
                32,
            ),
            (
                "specific_down_weight",
                w.specific_down_weight,
                (_NUM_MODALITIES, _HIDDEN_SIZE, _DENSE_INTER),
                torch.bfloat16,
                32,
            ),
            (
                "expert_bias",
                w.expert_bias,
                (local_heads, _EXPERTS_PER_HEAD),
                torch.float32,
                4,
            ),
        )
        for name, t, shape, dtype, align in checks:
            if (
                not t.is_cuda
                or t.device != device
                or t.dtype != dtype
                or tuple(t.shape) != shape
                or not t.is_contiguous()
                or t.data_ptr() % align != 0
            ):
                raise ValueError(
                    f"Invalid {name}: expected {align}B-aligned contiguous {dtype} {shape} "
                    f"on {device}, got {t.dtype} {tuple(t.shape)} on {t.device}"
                )
        _check_weights(w.routed_weights, local_heads, _HEAD_DIM, device)

    def _run_shared(self, normed: torch.Tensor) -> torch.Tensor:
        w = self.weights
        dm = self._dense_mlp
        if normed.shape[0] >= dm._MIN_FUSED_ROWS:
            act = dm.fused_gate_up_swiglu7(
                normed,
                w.shared_gate_up_weight,
                counter=self._cnt_sh_up,
                alpha=self.swiglu_alpha,
                limit=self.swiglu_limit,
            )
            if self.co_shared:
                # Use the exact same stages=6 kernel in both overlap and serial so
                # serial == overlap is bitwise identical on every SM100/SM103 shape.
                out = dm.fused_down_proj(
                    act,
                    w.shared_down_weight,
                    counter=self._cnt_sh_dn,
                    stages=6,
                    epi_wgs=1,
                    group_n=24,
                    a_evict_first=False,
                )
                del act
                return out
            out = F.linear(act, w.shared_down_weight)
            del act
            return out
        up = F.linear(normed, w.shared_gate_up_weight)
        act = dm.fast_swiglu7(up, alpha=self.swiglu_alpha, limit=self.swiglu_limit)
        del up
        return F.linear(act, w.shared_down_weight)

    def _run_specific(
        self,
        normed: torch.Tensor,
        runs: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        w = self.weights
        return self._dense_mlp.fast_specific_mlp(
            w.specific_gate_up_weight,
            w.specific_down_weight,
            normed,
            runs,
            cnt_up=self._cnt_sp_up,
            cnt_dn=self._cnt_sp_dn,
            cnt_aux_up=self._cnt_aux_up,
            cnt_aux_dn=self._cnt_aux_dn,
            aux_stream=self._aux_stream,
            alpha=self.swiglu_alpha,
            limit=self.swiglu_limit,
        )

    def _prezero_routed(self) -> None:
        self._routed_counts.zero_()
        self._routed_counter.zero_()

    def _run_routed(
        self,
        local_heads_x: torch.Tensor,
        *,
        prezeroed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rw = self.weights.routed_weights
        bias = self.weights.expert_bias
        if self.quantization == "nvfp4":
            return self._nvfp4_backend.run_full(
                local_heads_x,
                rw.router3,
                bias,
                rw.experts,
                route_scale=self.route_scale,
                norm_eps=self.norm_eps,
                emu_tanh=self.emu_tanh,
                fc2_output_format=self.fc2_output_format,
                deterministic=self.deterministic,
                counts=self._routed_counts,
                counter=self._routed_counter,
                peak_done=self._nvfp4_peak_done,
                prezeroed=prezeroed,
            )
        return self._mxfp8_backend.run_full(
            local_heads_x,
            rw.router3,
            bias,
            rw.experts,
            route_scale=self.route_scale,
            norm_eps=self.norm_eps,
            fc2_output_format=self.fc2_output_format,
            deterministic=self.deterministic,
            co_resident=self.overlap,
            counts=self._routed_counts,
            counter=self._routed_counter,
            prezeroed=prezeroed,
        )

    def _exchange_in(
        self,
        send: torch.Tensor,
        normed: torch.Tensor,
        main: torch.cuda.Stream,
        *,
        pre_wait_fn: Callable[[], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.overlap:
            if self.p2p is not None:
                local = self.p2p.exchange_1d(send)
            else:
                local = torch.empty_like(send)
                dist.all_to_all_single(local, send, group=self.group)
            shared = self._run_shared(normed)
            return local, shared

        ds = self._dense_stream
        assert ds is not None
        if self.p2p is not None:
            comm = self.p2p.comm_stream
            comm.wait_stream(main)
            with torch.cuda.stream(comm):
                local = self.p2p.exchange_1d(send)
            ds.wait_stream(main)
            normed.record_stream(ds)
            with torch.cuda.stream(ds):
                shared = self._run_shared(normed)
            if pre_wait_fn is not None:
                pre_wait_fn()
            main.wait_stream(comm)
            local.record_stream(main)
            return local, shared

        local = torch.empty_like(send)
        work = dist.all_to_all_single(local, send, group=self.group, async_op=True)
        ds.wait_stream(main)
        normed.record_stream(ds)
        with torch.cuda.stream(ds):
            shared = self._run_shared(normed)
        work.wait()
        return local, shared

    def _exchange_out(
        self,
        send_out: torch.Tensor,
        normed: torch.Tensor,
        runs: list[tuple[int, int, int]],
        main: torch.cuda.Stream,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.overlap:
            if self.p2p is not None:
                recv = self.p2p.exchange_1d(send_out)
            else:
                recv = torch.empty_like(send_out)
                dist.all_to_all_single(recv, send_out, group=self.group)
            specific = self._run_specific(normed, runs)
            return recv, specific

        if self.p2p is not None:
            comm = self.p2p.comm_stream
            comm.wait_stream(main)
            with torch.cuda.stream(comm):
                recv = self.p2p.exchange_1d(send_out)
            specific = self._run_specific(normed, runs)
            main.wait_stream(comm)
            recv.record_stream(main)
            return recv, specific

        recv = torch.empty_like(send_out)
        work = dist.all_to_all_single(recv, send_out, group=self.group, async_op=True)
        specific = self._run_specific(normed, runs)
        work.wait()
        return recv, specific

    def validate_inputs(
        self,
        x: torch.Tensor,
        modality_ids: torch.Tensor,
        modality_runs: Sequence[tuple[int, int, int]],
    ) -> None:
        """Collectively validate inputs outside CUDA Graph capture.

        Checks local tensor contracts, exact ``compute_modality_runs(modality_ids) == modality_runs``
        agreement, and equal local row counts across all ranks in ``self.group``. Do not call
        inside CUDA Graph capture (performs host inspection and a collective ``all_gather``).
        """
        local_rows = -1
        local_err: Exception | None = None
        try:
            rows = self._check_forward_args(x, modality_ids, modality_runs)[0]
            expected_runs = compute_modality_runs(modality_ids)
            runs = _validate_modality_runs(modality_runs, rows)
            if runs != expected_runs:
                raise ValueError(
                    f"modality_runs {runs!r} does not match compute_modality_runs(modality_ids) "
                    f"{expected_runs!r}"
                )
            local_rows = rows
        except (AttributeError, TypeError, ValueError) as exc:
            local_err = exc

        header = torch.tensor([local_rows], dtype=torch.int64, device=self.device)
        gathered = header.new_empty((self.world_size,))
        dist.all_gather_into_tensor(gathered, header, group=self.group)
        if local_err is not None:
            raise local_err
        vals = gathered.cpu().tolist()
        if any(v <= 0 for v in vals):
            raise ValueError(
                f"One or more ranks supplied invalid MultiHeadLatentMoELayer inputs (rows={vals})"
            )
        if len(set(vals)) != 1:
            raise ValueError(
                f"All ranks must supply equal local row counts for P2P/NCCL exchange, got {vals}"
            )

    def _check_forward_args(
        self,
        x: torch.Tensor,
        modality_ids: torch.Tensor,
        modality_runs: Sequence[tuple[int, int, int]],
    ) -> tuple[int, list[tuple[int, int, int]]]:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for x, got {type(x).__name__}")
        if (
            not x.is_cuda
            or x.device != self.device
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != _HIDDEN_SIZE
            or not x.is_contiguous()
            or x.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"Expected 16B-aligned contiguous BF16 x [rows, {_HIDDEN_SIZE}] on {self.device}, "
                f"got {x.dtype} {tuple(x.shape)} on {x.device}"
            )
        rows = x.shape[0]
        if not (0 < rows <= self.max_local_rows):
            raise ValueError(f"Expected 0 < rows <= {self.max_local_rows}, got {rows}")
        if not isinstance(modality_ids, torch.Tensor):
            raise TypeError(
                f"Expected torch.Tensor for modality_ids, got {type(modality_ids).__name__}"
            )
        if (
            not modality_ids.is_cuda
            or modality_ids.device != self.device
            or modality_ids.dtype != torch.int64
            or modality_ids.shape != (rows,)
            or not modality_ids.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous int64 modality_ids [{rows}] on {self.device}"
            )
        runs = _validate_modality_runs(modality_runs, rows)
        return rows, runs

    @overload
    def forward(
        self,
        x: torch.Tensor,
        modality_ids: torch.Tensor,
        modality_runs: Sequence[tuple[int, int, int]],
        *,
        return_routing: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        x: torch.Tensor,
        modality_ids: torch.Tensor,
        modality_runs: Sequence[tuple[int, int, int]],
        *,
        return_routing: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @flashinfer_api(trace=multi_head_latent_moe_layer_trace)
    def forward(
        self,
        x: torch.Tensor,
        modality_ids: torch.Tensor,
        modality_runs: Sequence[tuple[int, int, int]],
        *,
        return_routing: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one complete distributed MoELayer forward pass (CUDA Graph capture safe).

        Preconditions (not synchronized on GPU inside ``forward``; call :meth:`validate_inputs`
        outside graph capture whenever batch size or modality layout changes):
        - Every rank in ``self.group`` must pass the exact same ``x.shape[0]`` (both P2P and NCCL).
        - ``modality_runs`` must equal ``compute_modality_runs(modality_ids)`` for the tensor
          contents used at capture and at every replay. After CUDA Graph capture, ``modality_ids``
          contents must continue matching the captured ``modality_runs``; changing modality
          assignments requires recapturing the graph with matching ``modality_runs``.
        """
        rows, runs = self._check_forward_args(x, modality_ids, modality_runs)
        main = torch.cuda.current_stream()
        w = self.weights

        if self.fuse_norm_split_pack:
            assert self._norm_split_state is not None
            normed, send = self._norm_split_pack.fused_norm_split_pack(
                x,
                modality_ids,
                w.pre_norm_weight,
                w.split_weight,
                self.world_size,
                state=self._norm_split_state,
            )
        else:
            normed = self._norm_split_pack.modality_rmsnorm(x, w.pre_norm_weight, runs)
            send = self._fused_outer.fused_split_pack(
                normed,
                w.split_weight,
                self.world_size,
                counter=self._split_counter,
            )

        routed_prezeroed = bool(self.overlap and self.p2p is not None)
        pre_zero_fn = self._prezero_routed if routed_prezeroed else None
        local, shared = self._exchange_in(send, normed, main, pre_wait_fn=pre_zero_fn)
        del send

        global_tokens = rows * self.world_size
        routed_out, idx, probs = self._run_routed(
            local.view(global_tokens, self.local_heads, _HEAD_DIM),
            prezeroed=routed_prezeroed,
        )
        del local

        # Post-a2a_out shared join: neither a2a_out nor dense.specific reads shared, so
        # enqueue a2a_out immediately after routed and join dense_stream before freeing
        # normed and consuming shared in unpack_merge / add_three (0 B workspace delta).
        recv, specific = self._exchange_out(
            routed_out.view(self.world_size, rows, self.width),
            normed,
            runs,
            main,
        )
        if self.overlap:
            assert self._dense_stream is not None
            main.wait_stream(self._dense_stream)
            shared.record_stream(main)
        del normed, routed_out

        if self.fuse_unpack_merge:
            out = self._fused_outer.fused_unpack_merge(
                recv,
                w.merge_weight,
                shared,
                specific,
                counter=self._merge_counter,
            )
        else:
            unpacked = self._p2p_exchange.transpose_heads(recv, inverse=True).view(
                rows, _SPLIT_DIM
            )
            merged = F.linear(unpacked, w.merge_weight)
            del unpacked
            out = self._p2p_exchange.add_three(merged, shared, specific)
            del merged
        del recv, shared, specific

        if return_routing:
            return (
                out,
                idx.view(global_tokens, self.local_heads, 8),
                probs.view(global_tokens, self.local_heads, 8),
            )
        return out

    def __call__(
        self,
        x: torch.Tensor,
        modality_ids: torch.Tensor,
        modality_runs: Sequence[tuple[int, int, int]],
        *,
        return_routing: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if return_routing:
            return self.forward(x, modality_ids, modality_runs, return_routing=True)
        return self.forward(x, modality_ids, modality_runs, return_routing=False)
