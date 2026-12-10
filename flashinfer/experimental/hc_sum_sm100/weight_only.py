# SPDX-License-Identifier: Apache-2.0
"""FP8 weight-only HC with BF16 activations and caller-owned workspaces."""

import functools
import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import torch

from flashinfer.api_logging import flashinfer_api

from .api import HCWorkspace, _contract, _overlap, _target_device, _tensor, apply_sum
from .weights import _pack_native
from .weight_only_packing import quantize_pack_rows


def _require_sources():
    source = Path(__file__).parent / "csrc"
    if not all(
        (source / name).is_file()
        for name in (
            "weight_only.cuh",
            "weight_only_down_nt.cuh",
            "weight_only_up.cuh",
            "weight_only_binding.cu",
        )
    ):
        raise RuntimeError(
            "HC W8A16 CUDA sources are absent; install a source-complete FlashInfer build"
        )
    return source


@functools.cache
def _module(hidden_size):
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    source = _require_sources()
    flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10]
    )
    digest = hashlib.sha256()
    for name in (
        "weight_only.cuh",
        "weight_only_down_nt.cuh",
        "weight_only_up.cuh",
        "weight_only_binding.cu",
    ):
        digest.update((source / name).read_bytes())
    return gen_jit_spec(
        f"hc_sum_sm100_fp8_mmasync_h{hidden_size}_{digest.hexdigest()[:12]}",
        [source / "weight_only_binding.cu"],
        extra_cuda_cflags=[*flags, f"-DHC_HIDDEN={hidden_size}"],
        extra_include_paths=[source],
        use_fast_math=False,
    ).build_and_load()


@dataclass(frozen=True, eq=False)
class HCSumW8A16Plan:
    """FP8 E4M3FN weights stored as raw bytes, prepared before capture.

    Down/Inject scales are per branch and output; Up scales are per output.
    Normalization remains BF16. No BF16 matrix or full dequantized matrix is
    retained. Payload bytes encode E4M3FN in natural order; padding is positive zero.
    Weight contents must remain unchanged while the plan is live.
    """

    packed_down: torch.Tensor
    down_scale: torch.Tensor
    up: torch.Tensor
    up_scale: torch.Tensor
    norm: torch.Tensor
    hidden_size: int
    lowrank: int
    rms_eps: float
    sm_count: int
    _small_rows_limit: int | None = None

    @property
    def kpad(self):
        return self.lowrank

    @property
    def _weights(self):
        return self.packed_down, self.down_scale, self.up, self.up_scale, self.norm

    def _small_rows(self):
        # Token cap of the fused small-T kernels: the Down kernel's register and
        # shared-memory budget per H (csrc down_nt::small_rows_cap); beyond 24
        # tokens the Up kernel must be the staged one (odd K64 steps, L <= 448).
        h, steps = self.hidden_size, self.lowrank // 64
        cap = 80 if h <= 2560 else 64 if h <= 4096 else 48 if h <= 6144 else 24
        if self.lowrank % 64 or steps % 2 == 0 or steps > 7:
            cap = 24
        if self._small_rows_limit is not None:
            cap = min(cap, self._small_rows_limit)
        return cap

    def _down_tactic(self, rows):
        width = min(128, max(32, 1 << (max(1, rows) - 1).bit_length()))
        channel_tiles = 4 * ((self.packed_down.shape[1] + 127) // 128)
        # Narrow the token tile only when four K partitions still fit in one wave.
        while width > 32:
            narrower = width // 2
            narrow_tiles = channel_tiles * ((rows + narrower - 1) // narrower)
            if narrow_tiles * 4 > self.sm_count:
                break
            width = narrower
        tiles = channel_tiles * ((rows + width - 1) // width)
        # Avoid creating a second wave solely to shorten the K loop.
        splits = (
            4 if tiles * 4 <= self.sm_count else 2 if tiles * 2 <= self.sm_count else 1
        )
        return (128, width, 128), splits

    def _up_tactic(self, rows):
        if rows <= 64 and self.lowrank <= 512:
            return (128, 32 if rows <= 32 else 64, 64)
        wide_tiles = ((4 * self.hidden_size + 255) // 256) * ((rows + 191) // 192)
        # A wider 2-CTA tile is useful once at least two cluster waves are exposed.
        wide = rows >= 192 and wide_tiles >= self.sm_count
        tile_k = 64 if self.lowrank % 128 else 128
        return (256, 192, tile_k) if wide else (128, 128, tile_k)

    def _residual(self, residual):
        if not isinstance(residual, torch.Tensor) or residual.ndim != 2:
            raise ValueError("residual must have shape [T,4*H]")
        rows = residual.shape[0]
        if rows >= 2**31:
            raise ValueError("HC requires T < 2**31")
        _tensor(
            residual,
            (rows, 4 * self.hidden_size),
            torch.bfloat16,
            self.norm.device,
            "residual",
            32,
        )
        return rows

    def allocate_workspace(self, rows, *, deterministic=False):
        if type(rows) is not int or not 0 <= rows < 2**31:
            raise ValueError("rows must be an integer in [0,2**31)")
        if type(deterministic) is not bool:
            raise ValueError("deterministic must be bool")
        with torch.cuda.device(self.norm.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("allocate HC workspaces outside CUDA Graph capture")
        return self._allocate_workspace(rows, deterministic=deterministic)

    def _allocate_workspace(self, rows, *, deterministic, small_down=None):
        h, device = self.hidden_size, self.norm.device

        def new(shape, dtype=torch.bfloat16, zero=False):
            return (torch.zeros if zero else torch.empty)(
                shape, device=device, dtype=dtype
            )

        return HCWorkspace(
            self,
            rows,
            deterministic,
            new((rows, h)),
            new((rows, 4), torch.float32),
            new((rows, 4 * h)),
            new((rows, 4), torch.float32),
            small_down
            if small_down is not None
            else new((rows, self.kpad), zero=rows <= self._small_rows()),
            new(
                (4 * self._down_tactic(rows)[1], rows, self.packed_down.shape[1]),
                torch.float32,
            )
            if rows > self._small_rows()
            else None,
            new((rows, 4 * h)) if rows > self._small_rows() else None,
            new((rows, 4, 10), torch.float32) if deterministic else None,
        )

    @flashinfer_api
    def bootstrap(self, residual, *, out_sum=None):
        """Compute initial FP32 square sums from stored BF16 residuals.

        Subsequent blocks can consume the sums returned by :meth:`apply`
        directly, without bootstrapping again.

        Parameters
        ----------
        residual : torch.Tensor
            Contiguous, 32-byte aligned BF16 residual ``[T,4*H]`` on this
            plan's CUDA device.
        out_sum : torch.Tensor, optional
            Contiguous, 16-byte aligned FP32 ``[T,4]`` destination on the
            same device, disjoint from residual and all prepared weights.
            Omit to allocate a destination.

        Returns
        -------
        torch.Tensor
            Initial FP32 square sums ``[T,4]`` in the supplied or allocated
            destination.
        """
        rows = self._residual(residual)
        if out_sum is None:
            out_sum = torch.empty(
                (rows, 4), dtype=torch.float32, device=self.norm.device
            )
        _tensor(out_sum, (rows, 4), torch.float32, self.norm.device, "out_sum")
        if any(_overlap(out_sum, x) for x in (residual, *self._weights)):
            raise ValueError("bootstrap destination aliases inputs or weights")
        if rows:
            from .jit import module

            module(self.hidden_size, torch.bfloat16).bootstrap(residual, out_sum)
        return out_sum

    def _workspace(self, ws, residual, sums):
        rows = self._residual(residual)
        if not isinstance(ws, HCWorkspace) or ws.plan is not self or ws.rows != rows:
            raise ValueError("workspace belongs to another plan or token count")
        if type(ws.deterministic) is not bool:
            raise ValueError("workspace mode must be bool")
        _tensor(sums, (rows, 4), torch.float32, self.norm.device, "sum_sq")
        specs = [
            (ws.mixed, (rows, self.hidden_size), torch.bfloat16),
            (ws.alpha, (rows, 4), torch.float32),
            (ws.residual, (rows, 4 * self.hidden_size), torch.bfloat16),
            (ws.sum_sq, (rows, 4), torch.float32),
            (
                ws.down,
                (rows, self.kpad),
                torch.bfloat16,
            ),
        ]
        if rows > self._small_rows():
            specs += [
                (
                    ws.partial,
                    (4 * self._down_tactic(rows)[1], rows, self.packed_down.shape[1]),
                    torch.float32,
                ),
                (ws.logits, (rows, 4 * self.hidden_size), torch.bfloat16),
            ]
        if ws.deterministic:
            specs.append((ws.partial_sums, (rows, 4, 10), torch.float32))
        elif ws.partial_sums is not None:
            raise ValueError("unexpected deterministic partials")
        inputs = (residual, sums, *self._weights)
        for i, (tensor, shape, dtype) in enumerate(specs):
            _tensor(tensor, shape, dtype, self.norm.device, "workspace", 32)
            if any(
                _overlap(tensor, other)
                for other in (*inputs, *(x[0] for x in specs[:i]))
            ):
                raise ValueError("workspace aliases an input, weight or output")
        return rows

    @flashinfer_api
    def mix(self, residual, sum_sq, workspace):
        """Produce mixed block input and final alpha, and reset next sums.

        Call this before the corresponding :meth:`apply`, including on each
        graph replay. Returned tensors alias workspace buffers and remain
        valid until the workspace is reused.

        Parameters
        ----------
        residual : torch.Tensor
            Contiguous, 32-byte aligned BF16 residual ``[T,4*H]`` on this
            plan's CUDA device.
        sum_sq : torch.Tensor
            Read-only, contiguous, 16-byte aligned FP32 sums ``[T,4]`` on
            the same device, from :meth:`bootstrap` or the preceding apply.
        workspace : HCWorkspace
            This plan's workspace for T, disjoint from inputs, prepared
            weights and other live invocations.

        Returns
        -------
        tuple of torch.Tensor
            BF16 mixed input ``[T,H]`` and final FP32 alpha ``[T,4]``, stored
            in ``workspace.mixed`` and ``workspace.alpha``.
        """
        rows = self._workspace(workspace, residual, sum_sq)
        if rows:
            with torch.cuda.device(self.norm.device):
                if rows <= self._small_rows():
                    mod = _module(self.hidden_size)
                    mod.down(
                        residual,
                        sum_sq,
                        self.packed_down,
                        self.down_scale,
                        workspace.down,
                        workspace.alpha,
                        self.lowrank,
                        self.rms_eps,
                    )
                    mod.up(
                        workspace.down,
                        self.up,
                        self.up_scale,
                        residual,
                        self.norm,
                        sum_sq,
                        workspace.mixed,
                        workspace.sum_sq,
                        self.lowrank,
                        self.rms_eps,
                    )
                else:
                    from .weight_only_large import run_large

                    run_large(residual, sum_sq, self, workspace)
        return workspace.mixed, workspace.alpha

    @flashinfer_api
    def apply(self, block_output, residual, workspace):
        """Apply final alpha and produce the next residual and FP32 sums.

        Square sums use the FP32 fused update before BF16 storage rounding.
        Atomic mode accumulates into sums reset by the corresponding mix.
        Returned tensors alias workspace buffers and remain valid until the
        workspace is reused.

        Parameters
        ----------
        block_output : torch.Tensor
            Caller-computed, contiguous, 32-byte aligned BF16 block output
            ``[T,H]`` on this plan's CUDA device.
        residual : torch.Tensor
            Current BF16 residual ``[T,4*H]`` supplied to the corresponding
            mix, contiguous and 32-byte aligned on the same device.
        workspace : HCWorkspace
            This plan's live workspace for T from the corresponding mix,
            carrying alpha and output buffers disjoint from inputs and weights.

        Returns
        -------
        tuple of torch.Tensor
            Next BF16 residual ``[T,4*H]`` and pre-storage-rounding FP32 sums
            ``[T,4]``, stored in ``workspace.residual`` and ``workspace.sum_sq``.
        """
        rows = self._residual(residual)
        if (
            not isinstance(workspace, HCWorkspace)
            or workspace.plan is not self
            or workspace.rows != rows
        ):
            raise ValueError("workspace belongs to another plan or token count")
        if workspace.deterministic != (workspace.partial_sums is not None):
            raise ValueError("partial statistics must match the workspace mode")
        for dest in (workspace.residual, workspace.sum_sq, workspace.partial_sums):
            if dest is not None and any(_overlap(dest, w) for w in self._weights):
                raise ValueError("Apply destination aliases weights")
        return apply_sum(
            block_output,
            residual,
            workspace.alpha,
            out=workspace.residual,
            sum_sq=workspace.sum_sq,
            partial_sums=workspace.partial_sums,
        )


@torch.no_grad()
def prepare(down, up, inject, norm, *, rms_eps, device):
    if not isinstance(norm, torch.Tensor) or norm.ndim != 2 or norm.shape[0] != 4:
        raise ValueError("norm must have shape [4,H]")
    if not isinstance(down, torch.Tensor) or down.ndim != 2:
        raise ValueError("down must have shape [L,4H]")
    h, lowrank = norm.shape[1], down.shape[0]
    _contract(h, lowrank, rms_eps)
    try:
        eps32 = struct.unpack("f", struct.pack("f", rms_eps))[0]
    except OverflowError as exc:
        raise ValueError("rms_eps must be finite and positive in FP32") from exc
    if not math.isfinite(eps32) or eps32 < 2**-126:
        raise ValueError("rms_eps must be finite and positive normal FP32")
    if lowrank >= 2**31:
        raise ValueError("L must be less than 2**31")
    for tensor, shape, name in [
        (down, (lowrank, 4 * h), "down"),
        (up, (4 * h, lowrank), "up"),
        (inject, (4, 4 * h), "inject"),
        (norm, (4, h), "norm"),
    ]:
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or tensor.requires_grad
        ):
            raise ValueError(
                f"{name}: expected a BF16 inference tensor of shape {shape}"
            )
    device = down.device if device is None else torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    _target_device(device, torch.bfloat16)
    _require_sources()
    properties = torch.cuda.get_device_properties(device)
    raw = [x.detach().to(device="cpu") for x in (down, up, inject, norm)]
    packed, interleaved = _pack_native(raw[0], raw[2], raw[3])
    qdown, sdown = quantize_pack_rows(packed)
    qup, sup = quantize_pack_rows(raw[1].reshape(4, h, lowrank), pad_k_to=64)
    return HCSumW8A16Plan(
        *(x.to(device) for x in (qdown, sdown, qup, sup, interleaved)),
        hidden_size=h,
        lowrank=lowrank,
        rms_eps=eps32,
        sm_count=properties.multi_processor_count,
    )
