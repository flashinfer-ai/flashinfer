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

"""VC-Attention operand quantization and V-Smooth permutation scheduling.

VC-Attention (arXiv 2609.15810) groups similar value rows into 128-token K/V
tiles and stores E4M3 residuals around each tile's mean; the kernel restores
the means inside online softmax with ExpCast E4M3 probabilities.

* ``vc_token_permutation`` runs online k-means over value rows per batch and
  head and returns the token permutation and centroids.
* ``vc_quantize`` is the single preparation entry point for every recipe:
  QK16 (``qk_dtype=None`` / bf16/fp16), QK8 (``qk_dtype=torch.int8`` or
  ``torch.float8_e4m3fn``), tile means (``demean=True``), plain E4M3 V
  (``demean=False``), and V repair (``repair_tokens`` or ``repair_budget``).
* ``VCAttentionPreprocessor`` tracks the paper's V-Smooth schedule and cached
  k-means permutations across denoising steps (``step()`` returns
  ``(demean, perm)`` for ``BatchPrefillTSWrapper.prepare_vc``).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Optional

import torch

from . import (
    VCAttentionParams,
    blocks,
    vc_repair_tokens,
)
from .constants import (
    VC_HEAD_DIM,
    VC_KMEANS_CLUSTERS,
    VC_KMEANS_ITERS,
    VC_KMEANS_SEED,
    VC_K_BLOCK_SIZE,
    VC_PERM_REFRESH_EVERY,
    VC_QK8_DTYPES,
    VC_SMOOTH_STEP_FRACTION,
)


@dataclass(frozen=True)
class VCAttentionOperands:
    """Everything one VC-Attention forward needs, in kernel layout.

    ``q`` is always populated: the caller's bf16/fp16 tensor under QK16, or the
    rotated E4M3/INT8 tensor under QK8. ``k`` is permuted (QK16) or rotated and
    quantized (QK8); ``v`` holds E4M3 residuals ``(V[perm] - mean) / v_scale``.
    With ``repair_tokens > 0`` the token order is the input order, ``mean``,
    ``mu`` and ``perm`` are ``None`` and K/V hold whole 128-token tiles, repair
    tiles, then the zero-padded partial last tile.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    v_scale: (
        torch.Tensor
    )  # [B, H, D] fp32 per-channel E4M3 residual scale (feeds output_scale)
    mean: (
        torch.Tensor | None
    )  # [B, H, num_kv_tiles, D] fp32 tile means (permuted order)
    mu: (
        torch.Tensor | None
    )  # [B, H, ceil(num_kv_tiles / 16), 16, 256] bf16 packed kernel operands
    perm: torch.Tensor | None  # [B, H, S_k] int32/int64 token permutation
    demean: bool = True  # whether the means were subtracted (else zero)
    repair_tokens: int = 0
    seq_len_kv: int | None = None  # K/V tokens before the repair tiles and padding
    q_scale: torch.Tensor | None = None  # [H, B, ceil(S_q / 128)] fp32
    k_scale: torch.Tensor | None = None  # [H, B, ceil(S_k / 128)] fp32

    @property
    def repair_tiles(self) -> int:
        """Number of 128-row repair tiles holding ``repair_tokens``."""
        return blocks(self.repair_tokens, VC_K_BLOCK_SIZE)

    @property
    def params(self) -> "VCAttentionParams":
        """The per-run operands ``BatchPrefillTSWrapper.run`` takes as ``vc``."""
        return VCAttentionParams(
            q_scale=self.q_scale,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            tile_means=self.mu,
        )


class VCAttentionPreprocessor:
    """Caller-owned preparation of bf16 K/V with the paper's V-Smooth schedule.

    Value grouping and demeaning run on the first ``smooth_step_fraction`` of
    the denoising steps. Inside that window the token permutation is
    recomputed every ``perm_refresh_every`` steps (k-means warm-started from
    the previous centroids) and kept afterwards, when the plain per-channel
    E4M3 V runs with zero tile means. ``kmeans_clusters`` (``None`` = 64) and
    ``kmeans_iters`` parametrize the online k-means. Step 0 or a step behind
    the last one seen starts a generation cold from the fixed seed rows of
    ``VC_KMEANS_SEED``. No centroids carry over and the caller's global
    generator is untouched. Without a denoise step the grouping is computed
    once per K/V geometry and kept. With ``q`` the preparation is the
    VC-Attention-QK8 one (one E4M3 Q scale per 128 tokens).
    """

    def __init__(
        self,
        *,
        smooth_step_fraction: float = VC_SMOOTH_STEP_FRACTION,
        perm_refresh_every: int = VC_PERM_REFRESH_EVERY,
        kmeans_clusters: int | None = None,
        kmeans_iters: int = VC_KMEANS_ITERS,
    ) -> None:
        if not (0.0 <= smooth_step_fraction <= 1.0):
            raise ValueError("smooth_step_fraction must be in [0, 1]")
        if perm_refresh_every < 1:
            raise ValueError("perm_refresh_every must be at least 1")
        if kmeans_clusters is not None and kmeans_clusters < 1:
            raise ValueError("kmeans_clusters must be at least 1")
        if kmeans_iters < 1:
            raise ValueError("kmeans_iters must be at least 1")
        self.smooth_step_fraction = smooth_step_fraction
        self.perm_refresh_every = perm_refresh_every
        self.kmeans_clusters = kmeans_clusters
        self.kmeans_iters = kmeans_iters
        # A rewind of the denoise step starts a new generation for every grouping.
        self.generation = 0
        self.last_step: int | None = None
        # Per (batch, seq_len_k, num_kv_heads, grouped token range): perm,
        # centroids, last refresh step, generation.
        self.groupings: dict[
            tuple[int, int, int, tuple[int, int] | None], dict[str, Any]
        ] = {}

    @torch.no_grad()
    @torch.compiler.disable
    def step(
        self,
        v: torch.Tensor,
        *,
        denoise_step: tuple[int, int] | None = None,
        grouped_tokens: tuple[int, int] | None = None,
        mode: str | None = None,
    ) -> tuple[bool, torch.Tensor]:
        """Advance the V-Smooth schedule and return ``(demean, perm)`` for ``v``.

        ``denoise_step`` is the sampler's ``(step_index, num_steps)``. Kept
        out of torch.compile so the step index and the k-means refresh do not
        recompile the caller per step. ``grouped_tokens=(start, stop)`` groups
        only that token range. In a joint sequence the range holds the video
        tokens. The other tokens follow in input order. ``None`` groups the
        whole sequence. Outside the smooth window ``demean`` is ``False``.
        ``mode`` names the step kind outright for a CUDA graph runner that
        replays one graph per kind: ``cold`` regroups from the seed rows,
        ``warm`` refreshes from the current centroids, ``keep`` demeans on the
        current grouping and ``plain`` runs without tile means.
        """
        if grouped_tokens is not None:
            start, stop = grouped_tokens
            if not 0 <= start < stop <= v.shape[1]:
                raise ValueError(
                    "grouped_tokens must be a non-empty range within the sequence"
                )
            grouped_tokens = (int(start), int(stop))
        key = (v.shape[0], v.shape[1], v.shape[2], grouped_tokens)
        entry = self.groupings.get(key)
        smooth = True
        cold = refresh = entry is None
        if mode is not None:
            if mode not in ("cold", "warm", "keep", "plain"):
                raise ValueError("mode must be cold, warm, keep or plain")
            smooth = mode != "plain"
            cold = entry is None or mode == "cold"
            refresh = smooth and (cold or mode == "warm")
        elif denoise_step is not None:
            step_idx, num_steps = denoise_step
            smooth = step_idx < math.ceil(self.smooth_step_fraction * num_steps)
            # Step 0 starts cold, as does a grouping from before the last step
            # rewind of a sampler that begins after step 0. Later refreshes
            # warm-start from this generation's centroids.
            if self.last_step is not None and step_idx < self.last_step:
                self.generation += 1
            self.last_step = step_idx
            cold = (
                entry is None or step_idx == 0 or entry["generation"] != self.generation
            )
            refresh = smooth and (
                cold
                or (
                    step_idx % self.perm_refresh_every == 0
                    and entry["step"] != step_idx
                )
            )
        if smooth:
            if refresh:
                perm, centroids = vc_token_permutation(
                    v,
                    num_clusters=self.kmeans_clusters,
                    iters=self.kmeans_iters,
                    init_centroids=None if cold else entry["centroids"],
                    grouped_tokens=grouped_tokens,
                )
                step = (
                    None
                    if mode is not None or denoise_step is None
                    else denoise_step[0]
                )
                if entry is None:
                    entry = {
                        "perm": perm.to(torch.int32),
                        "centroids": centroids,
                        "step": step,
                        "generation": self.generation,
                    }
                    self.groupings[key] = entry
                else:
                    # The buffers keep their addresses, so a CUDA graph captured around one call
                    # reads the grouping that later calls or replays write into them.
                    entry["perm"].copy_(perm.to(torch.int32))
                    entry["centroids"].copy_(centroids)
                    entry["step"] = step
                    entry["generation"] = self.generation
            perm = entry["perm"]
        elif entry is not None and entry["generation"] == self.generation:
            # V-Smooth off (paper Section 3.4). The plain kernel runs on the last
            # permutation of this generation with zero tile means.
            perm = entry["perm"]
        else:
            perm = torch.arange(v.shape[1], device=v.device, dtype=torch.int32)
            perm = perm.view(1, 1, -1).expand(v.shape[0], v.shape[2], -1).contiguous()
        return smooth, perm

    @torch.no_grad()
    @torch.compiler.disable
    def prepare(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        qk_dtype: torch.dtype | None = None,
        denoise_step: tuple[int, int] | None = None,
        grouped_tokens: tuple[int, int] | None = None,
        mode: str | None = None,
        enable_pdl: Optional[bool] = None,
    ) -> VCAttentionOperands:
        """Advance the V-Smooth schedule and quantize ``(q, k, v)`` via ``vc_quantize``."""
        demean, perm = self.step(
            v,
            denoise_step=denoise_step,
            grouped_tokens=grouped_tokens,
            mode=mode,
        )
        return vc_quantize(
            q,
            k,
            v,
            qk_dtype=qk_dtype,
            perm=perm,
            demean=demean,
            enable_pdl=enable_pdl,
        )


def hadamard_matrix(d: int, device: torch.device) -> torch.Tensor:
    """Normalised Sylvester Hadamard matrix ``[d, d]`` (``d`` a power of two)."""
    if d & (d - 1):
        raise ValueError("head_dim must be a power of two for the Hadamard rotation")
    return hadamard_matrix_cached(d, str(device))


@functools.lru_cache(maxsize=None)
def hadamard_matrix_cached(d: int, device: str) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(d)).to(device)


@functools.lru_cache(maxsize=None)
def make_seed_rows(
    seq_len: int, num_clusters: int, device: torch.device
) -> torch.Tensor:
    """Rows a cold k-means start takes the centroids from. One host draw from
    ``VC_KMEANS_SEED`` per sequence length is kept per device. A CUDA graph of
    the cold start therefore captures no random draw."""
    generator = torch.Generator().manual_seed(VC_KMEANS_SEED)
    return torch.randperm(seq_len, generator=generator)[:num_clusters].to(device)


@torch.no_grad()
def vc_quantize(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    qk_dtype: torch.dtype | None = None,
    perm: torch.Tensor | None = None,
    demean: bool | None = None,
    repair_tokens: int = 0,
    repair_budget: float | None = None,
    kmeans_iters: int = VC_KMEANS_ITERS,
    generator: torch.Generator | None = None,
    enable_pdl: Optional[bool] = None,
) -> VCAttentionOperands:
    """Turn ``[B, S, H, D]`` bf16/fp16 Q, K, V into VC-Attention kernel operands.

    * ``qk_dtype`` selects the Q/K representation: ``None`` (or ``q.dtype``)
      keeps Q and K in bf16/fp16 (QK16), while ``torch.float8_e4m3fn`` or
      ``torch.int8`` centres K, applies the 128-point Hadamard rotation, and
      quantizes Q and K with per-128-token block scales (QK8).
    * ``repair_tokens`` or ``repair_budget`` (mutually exclusive) selects V
      repair in input order instead of tile means; ``demean`` defaults to
      ``False`` under repair (explicit ``demean=True`` raises) and ``True``
      otherwise.
    * ``enable_pdl`` (``None``: where supported) launches the preparation passes
      with programmatic dependent launch.
    """
    if (
        q.dim() != 4
        or k.shape != v.shape
        or q.shape[0] != k.shape[0]
        or q.shape[2:] != k.shape[2:]
        or q.dtype != k.dtype
        or k.dtype != v.dtype
    ):
        raise ValueError(
            "q, k, v must be [B, S, H, D] with matching batch, heads, head_dim and dtype"
        )
    validate_prepare_inputs(q)
    if repair_budget is not None:
        if repair_tokens:
            raise ValueError("pass either repair_tokens or repair_budget, not both")
        repair_tokens = vc_repair_tokens(k.shape[1], repair_budget)
    if isinstance(repair_tokens, bool) or not isinstance(repair_tokens, int):
        raise TypeError("repair_tokens must be an integer")
    if repair_tokens < 0 or repair_tokens > k.shape[1]:
        raise ValueError(
            f"repair_tokens must be in [0, {k.shape[1]}], got {repair_tokens}"
        )
    repair = repair_tokens > 0
    resolved_demean = (not repair) if demean is None else bool(demean)
    if repair and resolved_demean:
        raise ValueError("repair_tokens requires demean=False")
    resolved_qk_dtype = q.dtype if qk_dtype is None else qk_dtype
    if resolved_qk_dtype not in (q.dtype, *VC_QK8_DTYPES):
        raise ValueError(
            f"qk_dtype must be {q.dtype}, torch.float8_e4m3fn, or torch.int8; "
            f"got {resolved_qk_dtype}"
        )
    from .kernel.prepare import vc_prepare

    if repair:
        perm = None
    elif perm is None:
        perm = vc_token_permutation(v, iters=kmeans_iters, generator=generator)[0]
    q_in = q.contiguous() if resolved_qk_dtype in VC_QK8_DTYPES else q
    q_out, k_out, v8, q_scale, k_scale, v_scale, mean, mu = vc_prepare(
        q_in,
        k.contiguous(),
        v.contiguous(),
        qk_dtype=resolved_qk_dtype,
        perm=perm,
        demean=resolved_demean,
        repair_tokens=repair_tokens,
        enable_pdl=enable_pdl,
    )
    return VCAttentionOperands(
        q=q_out,
        k=k_out,
        v=v8,
        v_scale=v_scale,
        mean=mean,
        mu=mu if resolved_demean else None,
        perm=perm,
        demean=resolved_demean,
        repair_tokens=repair_tokens,
        seq_len_kv=k.shape[1] if repair else None,
        q_scale=q_scale,
        k_scale=k_scale,
    )


def validate_prepare_inputs(x: torch.Tensor) -> None:
    if (
        x.shape[-1] != VC_HEAD_DIM
        or x.dtype not in (torch.bfloat16, torch.float16)
        or not x.is_cuda
    ):
        raise ValueError(
            f"VC-Attention preparation needs CUDA bf16/fp16 inputs with head_dim {VC_HEAD_DIM}, "
            f"got {x.dtype} {tuple(x.shape)} on {x.device}"
        )


@torch.no_grad()
def vc_token_permutation(
    v: torch.Tensor,
    *,
    num_clusters: int | None = None,
    iters: int = VC_KMEANS_ITERS,
    generator: torch.Generator | None = None,
    init_centroids: torch.Tensor | None = None,
    grouped_tokens: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group similar value rows by k-means per batch and head, then argsort the labels.

    Returns the int64 permutation ``[B, H, S]`` and the ``[B*H, k, D]`` centroids.
    ``V[b, perm[b, h], h]`` lists the tokens cluster by cluster, so 128-token K/V
    tiles hold similar values and their tile means remove most of the value
    energy. The whole tiles are then spread over the sequence with a fixed
    stride. ``init_centroids`` from a previous call warm-starts the clustering,
    as the paper does when the grouping is refreshed a few denoising steps later.
    A cold start uses one set of seed rows for every batch element and head.
    The rows come from ``generator`` or without one from the fixed rows of
    ``VC_KMEANS_SEED``. No element's grouping depends on the others. The same
    input gives the same grouping on every run.
    ``grouped_tokens=(start, stop)`` groups only that token range. In a joint
    sequence the range holds the video tokens. The other tokens follow in input
    order. A text or audio key grouped with the video keys would precede the
    long video tail in the rows attending to it. That tail would round to zero
    against the row maximum.
    """
    b, s, h, d = v.shape
    if grouped_tokens is not None:
        start, stop = grouped_tokens
        if not 0 <= start < stop <= s:
            raise ValueError(
                "grouped_tokens must be a non-empty range within the sequence"
            )
        perm, centroids = vc_token_permutation(
            v[:, start:stop],
            num_clusters=num_clusters,
            iters=iters,
            generator=generator,
            init_centroids=init_centroids,
        )
        rest = torch.cat(
            [
                torch.arange(start, device=v.device),
                torch.arange(stop, s, device=v.device),
            ]
        )
        perm = torch.cat([perm + start, rest.expand(b, h, -1)], dim=-1)
        return perm, centroids
    if num_clusters is None:
        num_clusters = VC_KMEANS_CLUSTERS
    # Seeding draws distinct value rows, so a short sequence caps the clusters.
    num_clusters = min(num_clusters, s)
    n_groups = b * h
    # Work on a few heads at a time so the fp32 copy of V and the distance
    # matrix each stay under 0.75 GB.
    per_group = 4 * s * max(d, num_clusters)
    chunk_h = max(1, min(h, int(0.75e9 // per_group)))
    perm_out = torch.empty((b, h, s), dtype=torch.int64, device=v.device)
    cent_out = torch.empty(
        (n_groups, num_clusters, d), dtype=torch.float32, device=v.device
    )
    warm = init_centroids is not None and tuple(init_centroids.shape) == (
        n_groups,
        num_clusters,
        d,
    )
    if not warm:
        if generator is None:
            seed_rows = make_seed_rows(s, num_clusters, v.device)
        else:
            seed_rows = torch.randperm(s, device=v.device, generator=generator)[
                :num_clusters
            ]
    # In label order the tiles of one cluster follow each other. Their means
    # then add up in the kernel to a running sum far above the output before
    # the other clusters cancel it. Every tensor-core add truncates at the
    # scale of that sum. A fixed stride spreads the tiles of each cluster over
    # the sequence. A tile keeps its tokens.
    tiles = s // VC_K_BLOCK_SIZE
    spread = None
    if tiles > 1:
        stride = next(
            g for g in range(round(0.618 * tiles), tiles) if math.gcd(g, tiles) == 1
        )
        spread = (torch.arange(tiles, device=v.device) * stride) % tiles
    for bi in range(b):
        for h0 in range(0, h, chunk_h):
            h1 = min(h, h0 + chunk_h)
            gsz = h1 - h0
            g0 = bi * h + h0
            x = v[bi, :, h0:h1, :].permute(1, 0, 2).float()  # [G, S, D]
            if warm:
                centroids = init_centroids[g0 : g0 + gsz].to(x.dtype)
            else:
                centroids = x[:, seed_rows]  # [G, k, D]
            x_sq = (x * x).sum(-1, keepdim=True)  # [G, S, 1]
            labels = None
            for _ in range(iters):
                c_sq = (centroids * centroids).sum(-1).unsqueeze(1)  # [G, 1, k]
                dist = x_sq + c_sq - 2.0 * torch.bmm(x, centroids.transpose(1, 2))
                labels = dist.argmin(dim=-1)  # [G, S]
                del dist
                counts = torch.zeros(
                    gsz, num_clusters, device=v.device, dtype=torch.float32
                )
                counts.scatter_add_(
                    1, labels, torch.ones_like(labels, dtype=torch.float32)
                )
                # A scatter-add sums the rows of a cluster in an order that
                # varies between runs. The product with the one-hot assignment
                # repeats bit for bit. It stays in fp32 under autocast, where
                # an fp16 cluster sum overflows.
                assign = torch.zeros(
                    gsz, num_clusters, s, device=v.device, dtype=torch.float32
                )
                assign.scatter_(1, labels.unsqueeze(1), 1.0)
                with torch.autocast(v.device.type, enabled=False):
                    sums = torch.bmm(assign, x)
                del assign
                nonempty = counts > 0
                centroids = torch.where(
                    nonempty.unsqueeze(-1),
                    sums / counts.clamp_min(1.0).unsqueeze(-1),
                    centroids,
                )
            assert labels is not None
            order = torch.argsort(labels, dim=-1, stable=True)
            if spread is not None:
                whole = tiles * VC_K_BLOCK_SIZE
                order[:, :whole] = (
                    order[:, :whole].view(gsz, tiles, VC_K_BLOCK_SIZE)[:, spread]
                ).flatten(1)
            perm_out[bi, h0:h1] = order
            cent_out[g0 : g0 + gsz] = centroids
            del x, x_sq
    return perm_out, cent_out


__all__ = [
    "VC_KMEANS_CLUSTERS",
    "VC_KMEANS_ITERS",
    "VC_KMEANS_SEED",
    "VC_PERM_REFRESH_EVERY",
    "VC_SMOOTH_STEP_FRACTION",
    "VCAttentionOperands",
    "VCAttentionPreprocessor",
    "hadamard_matrix",
    "vc_quantize",
    "vc_token_permutation",
]
