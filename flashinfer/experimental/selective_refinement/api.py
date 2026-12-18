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

The selective refinement vocabulary head. See README.md.
"""

from typing import NamedTuple, Optional, Union

import torch

from .bank import build_bank

SUPPORTED_COMPUTE_CAPABILITY = (10, 0)
MAX_K = 64
MAX_BATCH_SIZE = 128


class TopKHeadResult(NamedTuple):
    values: torch.Tensor  # [rows, k] float32, descending
    ids: torch.Tensor  # [rows, k] int64
    fell_back: torch.Tensor  # 0-dim bool on the GPU


class SelectiveTopKHead:
    """Ordered top-k of ``hidden @ weight.T`` without scoring every token.

    Built by :func:`flashinfer.gemm.selective_topk_head`. The head owns the
    INT8 codes of ``weight``, the compiled kernels and every buffer a call
    writes, so ``run`` allocates nothing and can be captured in a CUDA graph.
    It keeps a reference to ``weight``; the caller must not modify it.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        k: int,
        max_batch_size: int,
        max_candidates: Optional[int] = None,
    ):
        import triton

        from . import kernels
        from .screen import ScreenGemm

        device = weight.device
        capability = torch.cuda.get_device_capability(device)
        if capability != SUPPORTED_COMPUTE_CAPABILITY:
            raise RuntimeError(
                "selective_refinement supports SM100 only, "
                f"got compute capability {capability}"
            )
        vocab, depth = weight.shape
        if depth % kernels.DEPTH_TILE:
            raise ValueError(
                f"hidden size must be a multiple of {kernels.DEPTH_TILE}, got {depth}"
            )
        if vocab < kernels.VOCAB_TILE * k:
            raise ValueError(
                f"vocabulary of {vocab} rows is too small for k={k}: "
                f"need at least {kernels.VOCAB_TILE * k}"
            )
        if max_candidates is None:
            max_candidates = vocab
        if not k <= max_candidates <= vocab:
            raise ValueError(f"max_candidates must be in [{k}, {vocab}]")

        self._triton = triton
        self._kernels = kernels
        self.weight = weight
        self.k = k
        self.max_batch_size = max_batch_size
        self.max_candidates = max_candidates
        self.vocab_size, self.hidden_size = vocab, depth

        # The screen GEMM needs a batch that is a multiple of 8 rows and a
        # vocabulary that fills whole interval tiles.
        self._m = m = -(-max_batch_size // 8) * 8
        self._bank = build_bank(weight, row_multiple=kernels.VOCAB_TILE)
        self._vp = self._bank.codes.shape[0]
        self._groups = triton.cdiv(m, kernels.QUERY_TILE)
        self._interval_tiles = triton.cdiv(vocab, kernels.VOCAB_TILE)
        self._rescore_tiles = triton.cdiv(vocab, kernels.RESCORE_ROWS)
        self._slots = triton.next_power_of_2(k)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._programs = max(1, sms // self._groups) * self._groups

        def buffer(*shape, dtype=torch.float32):
            return torch.zeros(shape, dtype=dtype, device=device)

        self._hidden = buffer(m, depth, dtype=torch.bfloat16)
        self._norm = buffer(m)
        self._screen_out = buffer(m, self._vp, dtype=torch.bfloat16)
        self._upper = buffer(vocab, m, dtype=torch.bfloat16)
        self._witness = buffer(m, self._interval_tiles)
        self._tile_max = buffer(m, self._rescore_tiles)
        self._cutoff = buffer(m)
        self._work = buffer(self._groups * max_candidates, dtype=torch.int32)
        self._count = buffer(self._groups, dtype=torch.int32)
        self._scores = buffer(m, vocab)
        self._survivor_values = buffer(m * kernels.SURVIVOR_CAPACITY)
        self._survivor_ids = buffer(m * kernels.SURVIVOR_CAPACITY, dtype=torch.int32)
        self._values = buffer(m, k)
        self._ids = buffer(m, k, dtype=torch.int64)
        self._live = buffer(dtype=torch.int32)
        self._err = buffer(dtype=torch.int32)
        self._fell_back = buffer(dtype=torch.bool)
        self._all_rows = False

        # Triton builds the TMA descriptor of ``rescore`` in memory it requests
        # per launch. Under CUDA graph capture the request is served from the
        # graph's private pool and stays valid for replays.
        self._allocator = lambda size, alignment, stream: torch.empty(
            size, dtype=torch.int8, device=device
        )
        self._screen = ScreenGemm(self._bank.codes, self._hidden, self._screen_out)
        # Compile the kernels of ``run`` now, because a first call inside CUDA
        # graph capture must not compile.
        self._live.fill_(max_batch_size)
        no_penalty = buffer(1, vocab).expand(max_batch_size, vocab)
        for penalty in (None, no_penalty):
            self._launch(penalty)
        torch.cuda.synchronize(device)

    @property
    def memory_bytes(self) -> int:
        """Bytes of the INT8 codes and per-row constants kept next to ``weight``."""
        return self._bank.memory_bytes

    @property
    def workspace_bytes(self) -> int:
        """Bytes of the per-call buffers, which scale with the batch width."""
        return sum(
            t.numel() * t.element_size()
            for t in vars(self).values()
            if isinstance(t, torch.Tensor) and t is not self.weight
        )

    def run(
        self,
        hidden: torch.Tensor,
        penalty: Optional[torch.Tensor] = None,
        *,
        live_rows: Optional[Union[int, torch.Tensor]] = None,
    ) -> TopKHeadResult:
        """Return the ordered top-k scores and token ids of each live row.

        Parameters
        ----------
        hidden : torch.Tensor
            ``[max_batch_size, D]`` BF16, contiguous, on the head's device.
        penalty : Optional[torch.Tensor]
            ``[max_batch_size, V]`` FP32 added to the scores. No entry of a
            live row may be positive.
        live_rows : Optional[Union[int, torch.Tensor]]
            Number of leading rows of ``hidden`` that hold real requests.
            Defaults to all rows. Pass a 0-dim int32 CUDA tensor to change the
            count between replays of a captured graph.

        Returns
        -------
        TopKHeadResult
            ``values`` and ``ids`` are views of buffers the head owns and the
            next call overwrites. They have ``live_rows`` rows when it is an
            integer and ``max_batch_size`` rows otherwise. Ties are ordered by
            ascending token id. When ``fell_back`` is true the values and ids
            are not valid and the caller reruns on the dense head
            (:func:`flashinfer.gemm.dense_topk_head`).
        """
        return self._run(hidden, penalty, live_rows, all_rows=False)

    def _run_all_rows(
        self,
        hidden: torch.Tensor,
        penalty: Optional[torch.Tensor] = None,
        *,
        live_rows: Optional[Union[int, torch.Tensor]] = None,
    ) -> TopKHeadResult:
        """The reference the tests compare ``run`` with. It rescores every
        vocabulary row, costs several times the dense head and compiles on
        first use."""
        return self._run(hidden, penalty, live_rows, all_rows=True)

    def _run(
        self,
        hidden: torch.Tensor,
        penalty: Optional[torch.Tensor],
        live_rows: Optional[Union[int, torch.Tensor]],
        all_rows: bool,
    ) -> TopKHeadResult:
        rows, depth = self.max_batch_size, self.hidden_size
        if (
            hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != (rows, depth)
            or hidden.device != self.weight.device
        ):
            raise ValueError(
                f"hidden must be a BF16 [{rows}, {depth}] tensor on {self.weight.device}"
            )
        if penalty is not None and (
            penalty.dtype != torch.float32
            or tuple(penalty.shape) != (rows, self.vocab_size)
            or penalty.device != self.weight.device
            or penalty.stride(1) != 1
        ):
            raise ValueError(
                f"penalty must be an FP32 [{rows}, {self.vocab_size}] tensor "
                f"on {self.weight.device} with contiguous rows"
            )
        shown = rows
        if live_rows is None:
            self._live.fill_(rows)
        elif isinstance(live_rows, torch.Tensor):
            if live_rows.dtype != torch.int32 or live_rows.numel() != 1:
                raise ValueError("live_rows tensor must hold one int32")
            self._live.copy_(live_rows.reshape(()))
        else:
            if not 1 <= live_rows <= rows:
                raise ValueError(f"live_rows must be in [1, {rows}], got {live_rows}")
            self._live.fill_(live_rows)
            shown = live_rows
        self._hidden[:rows].copy_(hidden)
        self._launch(penalty, all_rows)
        return TopKHeadResult(self._values[:shown], self._ids[:shown], self._fell_back)

    def _launch(self, penalty: Optional[torch.Tensor], all_rows: bool = False) -> None:
        kn, tr = self._kernels, self._triton
        m, v, d, k = self._m, self.vocab_size, self.hidden_size, self.k
        has_penalty = penalty is not None
        pen = penalty if has_penalty else self._cutoff
        pen_stride = penalty.stride(0) if has_penalty else 0
        full = all_rows
        groups, capw = self._groups, self.max_candidates
        if not full:
            kn.hidden_norm[(m,)](
                self._hidden,
                self._norm,
                self._err,
                d,
                tr.next_power_of_2(d),
                num_warps=4,
                enable_fp_fusion=False,
            )
            self._screen()
            kn.score_intervals[(self._interval_tiles, tr.cdiv(m, kn.QUERY_TILE))](
                self._screen_out,
                self._bank.scale,
                self._bank.row_factor,
                self._norm,
                self._upper,
                self._live,
                pen,
                pen_stride,
                self._witness,
                self._err,
                v,
                self._vp,
                m,
                self.max_batch_size,
                kn.VOCAB_TILE,
                kn.QUERY_TILE,
                self._interval_tiles,
                has_penalty,
                num_warps=4,
                enable_fp_fusion=False,
            )
            self._kth_cutoff(self._witness, self._interval_tiles, reset=True)
            kn.select_tiles[(tr.cdiv(v, kn.SELECT_ROWS),)](
                self._upper,
                self._cutoff,
                self._work,
                self._count,
                self._live,
                v,
                m,
                kn.SELECT_ROWS,
                kn.QUERY_TILE,
                groups,
                capw,
                num_warps=4,
            )
        tr.set_allocator(self._allocator)
        kn.rescore[(self._programs,)](
            self.weight,
            self._hidden,
            self._work,
            self._count,
            pen,
            pen_stride,
            self._scores,
            self._tile_max,
            self._err,
            v,
            d,
            m,
            self.max_batch_size,
            capw,
            kn.RESCORE_ROWS,
            kn.DEPTH_TILE,
            kn.QUERY_TILE,
            self._programs,
            groups,
            tr.next_power_of_2(groups),
            self._rescore_tiles,
            has_penalty,
            full,
            num_warps=4,
            num_stages=6,
        )
        if full:
            self._kth_cutoff(self._tile_max, self._rescore_tiles, reset=False)
        kn.select_topk[(m,)](
            self._scores,
            self._count,
            self._cutoff,
            self._live,
            self._work,
            self._survivor_values,
            self._survivor_ids,
            self._values,
            self._ids,
            self._err,
            v,
            capw,
            kn.QUERY_TILE,
            k,
            self._slots,
            kn.SURVIVOR_CAPACITY,
            kn.SCAN_BLOCK,
            full,
            num_warps=4,
        )
        torch.ne(self._err, 0, out=self._fell_back)
        self._all_rows = all_rows

    def _kth_cutoff(self, source: torch.Tensor, tiles: int, reset: bool) -> None:
        kn, tr = self._kernels, self._triton
        kn.kth_cutoff[(self._m,)](
            source,
            self._cutoff,
            self._count,
            self._err,
            self._live,
            self.max_batch_size,
            tiles,
            tr.next_power_of_2(tiles),
            self.k,
            self._groups,
            tr.next_power_of_2(self._groups),
            reset,
            num_warps=4,
        )

    def stats(self) -> dict:
        """Counters of the last call. Reads the GPU, so it synchronizes.

        ``rows_kept`` counts the (group, vocabulary row) pairs that were
        rescored, where a group is 32 hidden states. ``tiles`` is the number
        of 64-row rescoring tasks and ``waves`` the number of rounds the
        rescoring programs need for them.
        """
        kn = self._kernels
        error = int(self._err)
        if self._all_rows:
            counts = [self.vocab_size] * self._groups
        else:
            counts = [
                c if 0 <= c <= self.max_candidates else 0 for c in self._count.tolist()
            ]
        tiles = sum(-(-c // kn.RESCORE_ROWS) for c in counts)
        return {
            "rows_kept": sum(counts),
            "tiles": tiles,
            "waves": -(-tiles // self._programs),
            "fell_back": error != 0,
            "error_bits": error,
        }
