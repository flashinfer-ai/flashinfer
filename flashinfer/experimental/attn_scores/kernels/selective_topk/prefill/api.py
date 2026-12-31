# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare allocation-free CuTe DSL prefill stages.

Stratified sampling proposes thresholds; exact recovery handles failed rows."""

import torch
import functools
from cutlass import testing
from ...._selective_math_policy import (
    acc_math_mode_resolved,
    base_relu_math_mode,
    is_h64_short_route,
    resolve_acc_math_mode,
    resolve_prefill_backend,
    validate_acc_dtype,
)
from ..api import DTYPES, _prefill_weights
from .candidate_publication import candidate_records_per_row
from ..mqa_logits_util import KernelLaunch
from .upper_compile import compile_sampler, sampler_config
from .safe_filter_compile import compile_filter
from .crossing_precounted import (
    compile_selector as compile_precounted_selector,
)
from .queue_recovery_compile import _compile_gemm
from .crossing_precounted_mxfp4 import compile_selector as compile_mxfp4_selector


def _ds41_sampling(window_rows, publish_blocks, native_bf16):
    if window_rows <= 65536:
        count = 512
    elif window_rows <= 131072 or not native_bf16:
        count = 2048
    else:
        count = 4096
    sigma = 5.0 if publish_blocks and window_rows >= 1048576 else 4.5
    return count, sigma


def _row_sampling_policy(
    window_rows,
    query_rows,
    top_k,
    heads,
    encoding,
    logits_dtype,
    strict_interleave,
    dsv4,
):
    fp8 = encoding == "fp8"
    h32 = heads == 32
    count = 0
    sigma = 0.0
    if query_rows >= 8192 and h32 and fp8 and logits_dtype == torch.float32:
        if top_k == 2048:
            if strict_interleave and 65536 < window_rows <= 131072:
                count = 1024
            if 4 * top_k < window_rows <= 8 * top_k:
                sigma = 5.0
        elif top_k == 512:
            if 256 * top_k <= window_rows < 512 * top_k:
                count, sigma = 512, 6.0
            elif 64 * top_k <= window_rows < 256 * top_k:
                count = 256

    fixed = 0
    if heads == 4 and window_rows <= 32 * top_k:
        fixed = 256
    elif dsv4 and fp8 and top_k == 512 and 16 * top_k < window_rows < 32 * top_k:
        fixed = 256
    elif top_k == 512 and (h32 or dsv4) and window_rows <= 64 * top_k:
        fixed = 128
    elif dsv4 and top_k == 1024 and window_rows < 32 * top_k:
        fixed = 256

    return dict(
        count_override=count,
        rank_sigma=sigma,
        fixed_samples=fixed,
        short_domain=(h32 and window_rows <= 64 * top_k)
        or (dsv4 and 32 * top_k <= window_rows <= 128 * top_k),
        glm_short_quantile=h32
        and top_k == 2048
        and logits_dtype != torch.float32
        and window_rows <= 8 * top_k,
        glm_short_margin=h32 and top_k == 512 and not fp8 and window_rows < 32 * top_k,
        pro_common_domain=dsv4
        and top_k == 1024
        and 16 * top_k <= window_rows <= 128 * top_k,
    )


class ThrowawayTopK:
    """Prepare prefill stages over device bounds supplied by the caller.

    Every run requires 0 <= starts <= ends <= N and score ends in [0, N].
    Bounds are not read back or validated here; FP8 scales must cover N keys.

    For FP8, Q is [M, H, 128], K is [N, 128], key scales are FP32 [N],
    and weight tensors are [M, H]. FP16 accumulation requires FP16 weight
    tensors and selects native_fp16, while uniform weights stay scalar.
    FP32 accumulation defaults to relu_strict.

    K1 owns the FP32 thresholds, retained samples,
    row-count reset and recovery-queue reset. K2 publishes packed scores and
    request-local indices into four banks per KV part of the int64 candidate
    arena. Each row begins with eight header words (sixteen for the balanced
    raster). K2 writes the headers for nonempty tiles, including skipped KV parts,
    after K1 has finished using the overlaid candidate arena. Empty-row headers
    may remain stale; selection and recovery ignore them.
    K3 consumes those banks and row counts, and K4 uses the shared arena for
    recovery before writing int32 [M, top_k] indices. The engine owns these
    buffers and their stage ordering; callers keep bound inputs alive during
    graph capture and replay.
    """

    def __init__(
        self,
        q,
        k,
        weights,
        starts,
        ends,
        *,
        k_scale=None,
        q_scale=None,
        top_k=2048,
        logits_dtype=torch.float32,
        phase="prefill",
        capacity=None,
        _filter_config=None,
        chunk_rows=256,
        pdl=True,
        math_mode=None,
        acc_dtype=torch.float32,
        uniform_query_weight=False,
        unit_scale=False,
        out=None,
        _score_ends=None,
        _token_score_buffers=None,
        _validate_numerics=True,
        compression_ratio=1,
        candidate_k_block_ids=None,
        candidate_valid_lens=None,
        _candidate_error=None,
        _kv_base_pointers=None,
        _local_ends=None,
        _request_kv=None,
        deterministic=False,
        sort=False,
        backend="cutedsl",
        max_partitions=None,
        spec=None,
        _capacity_staged=False,
    ):
        self.deterministic = deterministic
        self.emits_scores = False
        self.scores_complete = False
        self.sort = sort
        self.pdl = bool(pdl)
        self._capacity_staged = _capacity_staged
        if backend not in ("cutedsl", "primsts"):
            raise ValueError("unsupported prefill backend")
        if phase != "prefill":
            raise ValueError("this backend implements prefill")
        if top_k not in (512, 1024, 2048):
            raise ValueError("top_k must be 512, 1024, or 2048")
        if logits_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("unsupported logits dtype")
        self.qkv_dtype = (
            ("mxfp8" if q_scale is not None else "fp8")
            if q.dtype == torch.float8_e4m3fn
            else "mxfp4"
        )
        width = 64 if self.qkv_dtype == "mxfp4" else 128
        if q.dtype not in (torch.float8_e4m3fn, torch.uint8, torch.int8):
            raise ValueError("Q must contain FP8 or packed MXFP4")
        if q.ndim != 3 or q.shape[2] != width or k.ndim != 2 or k.shape[1] != width:
            raise ValueError("requires D128 inputs")
        if (self.qkv_dtype in ("fp8", "mxfp8") and k.dtype != q.dtype) or (
            self.qkv_dtype == "mxfp4" and k.dtype not in (torch.uint8, torch.int8)
        ):
            raise ValueError("Q and K encodings must match")
        m, n = q.shape[0], k.shape[0]
        heads = q.shape[1]
        resolved_weights_dtype = (
            acc_dtype if uniform_query_weight else getattr(weights, "dtype", None)
        )
        if not acc_math_mode_resolved(
            acc_dtype, math_mode, resolved_weights_dtype, backend=backend
        ):
            math_mode = resolve_acc_math_mode(
                acc_dtype,
                math_mode,
                resolved_weights_dtype,
                default="relu_strict",
                backend=backend,
            )
        weights, weights_dtype = _prefill_weights(
            q, weights, uniform_query_weight, math_mode, acc_dtype, backend=backend
        )
        acc_dtype = validate_acc_dtype(
            acc_dtype,
            math_mode,
            qkv_dtype=self.qkv_dtype,
            num_heads=heads,
            logits_dtype=logits_dtype,
            weights_dtype=weights_dtype,
            top_k=top_k,
            backend=backend,
        )
        native_bf16 = math_mode == "native_bf16"
        native_fp16 = math_mode == "native_fp16"
        max_keys = (
            2**31 - 1 if (_filter_config or {}).get("packed_windows") else 1048576
        )
        if candidate_k_block_ids is not None:
            max_keys += (_filter_config or {}).get("candidate_chunk_size", m)
            if _request_kv is not None:
                max_keys = 2**31 - 1
        if m == 0 or not 0 < n <= max_keys:
            raise ValueError(f"requires nonempty Q and 1..{max_keys} keys")
        self._uniform_query_weight = weights if uniform_query_weight else None
        if backend == "primsts" and acc_dtype == torch.float16:
            if (_filter_config or {}).get("publish_blocks"):
                raise ValueError(
                    "backend='primsts' with acc_dtype=torch.float16 does not support "
                    "publish_blocks: PrimsTS has no candidate-block publication kernel"
                )
            if candidate_k_block_ids is not None:
                raise ValueError(
                    "backend='primsts' with acc_dtype=torch.float16 does not support "
                    "candidate_k_block_ids: PrimsTS has no sparse candidate-block consumption kernel"
                )
        backend = resolve_prefill_backend(
            backend,
            num_heads=heads,
            head_dim=128,
            qkv_dtype=self.qkv_dtype,
            weights_dtype=weights_dtype,
            logits_dtype=logits_dtype,
            math_mode=math_mode,
            acc_dtype=acc_dtype,
            fp16_filter=True,
        )
        self.resolved_backend = backend
        if uniform_query_weight and backend != "primsts":
            raise ValueError("uniform_query_weight requires PrimsTS FP8 scoring")
        use_banked = self._prims_banked_candidates = backend == "primsts"
        packed_acc = use_banked and acc_dtype == torch.float16
        fp16_rescale = (not unit_scale) if packed_acc else None
        # Reuse the base FP8 ReLU mode for PrimsTS shortlists/helpers while K1/K2/K4 use FP16 math.
        relu_mode = base_relu_math_mode(math_mode) if packed_acc else math_mode
        if packed_acc:
            self._unit_scale = unit_scale
        sample_dtype = torch.float32 if packed_acc else logits_dtype
        if use_banked and (_filter_config or {}).get("publish_blocks"):
            raise ValueError("PrimsTS does not support candidate block publication")
        if use_banked and candidate_k_block_ids is not None:
            raise ValueError(
                "PrimsTS does not support sparse candidate block consumption"
            )
        # The CuTe DSL backend stores every key for short domains. Native
        # H32/K2048 block-scaled inputs use sampling to limit FP32 candidate
        # reads. PrimsTS always samples.
        exhaustive = (
            backend != "primsts"
            and not (
                (native_bf16 or native_fp16)
                and self.qkv_dtype in ("mxfp4", "mxfp8")
                and heads == 32
                and top_k == 2048
                and logits_dtype == torch.float32
            )
            and (
                (n <= 8 * top_k and n * compression_ratio <= m)
                or n <= min(4 * top_k, max(2 * top_k, 2048))
            )
        )
        if any(t.shape != (m,) or t.dtype != torch.int32 for t in (starts, ends)):
            raise ValueError("bounds must be INT32 [M]")
        if _score_ends is not None and (
            _score_ends.shape != (m,) or _score_ends.dtype != torch.int32
        ):
            raise ValueError("score ends must be INT32 [M]")
        if self.qkv_dtype == "fp8" and k_scale is None:
            k_scale = torch.ones(n, dtype=torch.float32, device=q.device)
        if k_scale is None or (
            self.qkv_dtype in ("mxfp4", "mxfp8") and q_scale is None
        ):
            raise ValueError("missing quantization scales")
        if self.qkv_dtype == "fp8" and (
            k_scale.shape != (k.shape[0],) or k_scale.dtype != torch.float32
        ):
            raise ValueError("FP8 key scales must be FP32 [N]")
        tensors = [q, k, starts, ends, k_scale]
        if not uniform_query_weight:
            tensors.append(weights)
        tensors.extend(t for t in (q_scale, _score_ends) if t is not None)
        if any(
            not t.is_cuda or t.device != q.device or not t.is_contiguous()
            for t in tensors
        ):
            raise ValueError("inputs must be contiguous CUDA tensors on one device")
        if out is not None and (
            out.shape != (m, top_k)
            or out.dtype != torch.int32
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "out must be contiguous INT32 [M,top_k] on the input device"
            )
        self.output = (
            torch.empty((m, top_k), device=q.device, dtype=torch.int32)
            if out is None
            else out
        )
        # Zero: a step that supplies fewer rows than m launches K1-K3 for those rows only, and the rest must read as empty.
        self.counts = torch.zeros((m,), device=q.device, dtype=torch.int32)
        if (
            candidate_k_block_ids is not None
            or (_filter_config or {}).get("publish_blocks")
        ) and relu_mode == "relu_fast":
            raise ValueError(
                "candidate publication and consumption require strict or native head reduction"
            )
        self.candidate_k_block_ids = candidate_k_block_ids
        self.candidate_valid_lens = candidate_valid_lens
        if candidate_k_block_ids is not None:
            if (
                self.qkv_dtype != "mxfp4"
                or heads != 32
                or top_k != 512
                or compression_ratio not in (None, 1)
                or (_filter_config or {}).get("publish_blocks")
            ):
                raise ValueError(
                    "candidate blocks require MXFP4 H32/K512, ratio 1, without publication"
                )
            if (
                candidate_k_block_ids.shape != (m, 2048)
                or candidate_k_block_ids.dtype != torch.int32
                or candidate_valid_lens is None
                or candidate_valid_lens.shape != (m,)
                or candidate_valid_lens.dtype != torch.int32
            ):
                raise ValueError(
                    "candidate blocks require INT32 [M,2048] IDs and [M] valid token counts"
                )
            if k.data_ptr() % 16:
                raise ValueError("candidate scoring requires 16-byte aligned K storage")
            for tensor in (candidate_k_block_ids, candidate_valid_lens):
                if (
                    tensor.device != q.device
                    or not tensor.is_contiguous()
                    or tensor.data_ptr() % 16
                ):
                    raise ValueError(
                        "candidate metadata must be aligned contiguous storage on the input device"
                    )
            if (
                q_scale.dtype not in (torch.int32, torch.uint8)
                or q_scale.shape
                != ((m, heads) if q_scale.dtype == torch.int32 else (m, heads, 4))
                or k_scale.dtype != torch.uint8
                or k_scale.shape != (n, 4)
                or n % 256
                or m % 8
            ):
                raise ValueError(
                    "candidate scoring requires aligned MXFP4 Q/K scales, M divisible by 8 and N by 256"
                )
            from .sparse.prepare import prepare_stages

            prepare_stages(
                self,
                dict(
                    q=q.view(torch.uint8) if q.dtype == torch.int8 else q,
                    k=k.view(torch.uint8) if k.dtype == torch.int8 else k,
                    weights=weights,
                    starts=starts,
                    ends=ends,
                    q_scale=q_scale.view(torch.int32).reshape(m, heads),
                    k_scale=k_scale,
                    candidate_blocks=candidate_k_block_ids,
                    token_scores=(
                        _token_score_buffers[0]
                        if _token_score_buffers is not None and not deterministic
                        else None
                    ),
                    packed_kv_addresses=_kv_base_pointers,
                    request_kv=_request_kv,
                    candidate_valid_lens=candidate_valid_lens,
                    error=_candidate_error
                    if _candidate_error is not None
                    else torch.zeros(1, device=q.device, dtype=torch.int32),
                ),
                math_mode,
                logits_dtype,
            )
            if sort and not deterministic:
                self._append_output_sort(n, _token_score_buffers)
            return
        if candidate_valid_lens is not None:
            raise ValueError("candidate_valid_lens requires candidate_k_block_ids")
        policy = _filter_config or {}
        window_rows = min(n, policy.get("window_capacity", n))
        if policy.get("publish_blocks") and self.qkv_dtype == "mxfp8":
            raise ValueError("candidate publication does not support MXFP8")
        if (
            policy.get("publish_blocks")
            and m > 65528
            and not policy.get("packed_windows")
        ):
            raise ValueError("candidate publication supports at most 65528 query rows")
        if "query_tile" in policy or "selection_cache_twelve" in policy:
            raise ValueError("unsupported private filter configuration")
        short_publisher = bool(
            policy.get("ds41")
            and policy.get("publish_blocks")
            and not policy.get("packed_windows")
            and native_bf16
            and logits_dtype == torch.bfloat16
            and self.qkv_dtype == "mxfp4"
            and heads == 32
            and top_k == 512
            and compression_ratio == 1
            and m >= 8192
            and m % 4 == 0
            and 65536 < n <= 131072
            and policy.get("kv_pairing", True)
            and not policy.get("shared_kv_queries", False)
        )
        self.bank_local_candidates = short_publisher

        dsv4 = policy.get("dsv4", False)
        if dsv4 and (heads != 64 or top_k not in (512, 1024)):
            raise ValueError("DS-V4 policy requires H64/K512 or K1024")
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        from flashinfer.utils import get_compute_capability

        sm100 = get_compute_capability(q.device) == (10, 0)
        shared_block_fp8 = (
            self.qkv_dtype == "mxfp8"
            and not deterministic
            and not sort
            and n % 128 == 0
            and m >= 4 * sms
            and not policy.get("publish_blocks")
            and sm100
        )
        shared_native_h32 = (
            shared_block_fp8
            and heads == 32
            and top_k == 512
            and m % 8 == 0
            and (native_bf16 or native_fp16)
            and policy.get("shared_kv_queries", True)
            and policy.get("kv_pairing", True)
            and policy.get("prepare_kv_scales", True)
        )
        # K1 refreshes UTCCP scales per run; K2 reuses them to avoid
        # repeated shared-memory transposes within these shape ranges.
        glm_prepare_sf = (
            heads == 32
            and self.qkv_dtype in ("mxfp4", "mxfp8")
            and (
                (top_k == 512 and 32 * top_k <= n < 256 * top_k)
                or (top_k == 2048 and 32 * top_k <= n <= 128 * top_k)
            )
        )
        glm_prepare_sf = policy.get(
            "prepare_kv_scales", glm_prepare_sf or shared_native_h32
        )
        dsv32_prepare_sf = (
            heads == 64
            and top_k == 2048
            and self.qkv_dtype in ("mxfp4", "mxfp8")
            and n >= 32 * top_k
        )
        prepare_kv_sf = glm_prepare_sf or dsv32_prepare_sf
        qsa_weights = policy.get("qsa_weights", 0)
        qsa_unit_scale = policy.get("qsa_unit_scale", False)
        if qsa_weights and _validate_numerics and not uniform_query_weight:
            if heads != 4:
                raise ValueError("QSA specialization requires H4")
            if qsa_weights == 1:
                valid = (weights == weights[:, :1]).all()
            else:
                valid = (
                    weights
                    == torch.tensor(128**-0.5, device=q.device, dtype=weights.dtype)
                ).all()
            if not valid.item():
                raise ValueError("QSA weight contract violated")
        if (
            _validate_numerics
            and qsa_unit_scale
            and (self.qkv_dtype != "fp8" or not (k_scale == 1).all().item())
        ):
            raise ValueError("QSA unit scale contract violated")

        if weights_dtype == torch.bfloat16 and not (native_bf16 or native_fp16):
            # FP32 head math must read the BF16-rounded constant. Native modes
            # already round to 181/2048 (45.25 after the FP8/FP16 rebalance).
            qsa_weights = 0
        self.phase, self.top_k = phase, top_k
        self.capacity = capacity or 24 * top_k
        self.packed, self.sample_size, self.recovery_qtile = False, 512, 128 // heads
        qtile = self.recovery_qtile
        rows, cols = (m + qtile - 1) // qtile * qtile, (n + 255) // 256 * 256

        def empty(shape, dtype):
            return torch.empty(shape, device=q.device, dtype=dtype)

        weight_offset = (m + 31) // 32 * 32
        filter_rows = (m + 7) // 8 * 8 if heads == 32 and self.qkv_dtype == "fp8" else m
        padded_weights = heads in (4, 32) and self.qkv_dtype in ("mxfp4", "mxfp8")
        metadata_words = weight_offset
        if not uniform_query_weight:
            metadata_words += (rows if padded_weights else filter_rows) * heads
        if (dsv4 or dsv32_prepare_sf) and self.qkv_dtype in ("mxfp4", "mxfp8"):
            metadata_words = max(metadata_words, weight_offset + cols)
        weights_end = metadata_words
        if glm_prepare_sf:
            metadata_words += cols
        self._threshold_storage = empty((metadata_words,), torch.float32)
        self.thresholds = self._threshold_storage[:m]
        prepared_weights = self._threshold_storage[weight_offset:weights_end]
        if padded_weights or (not uniform_query_weight and filter_rows > m):
            prepared_weights.zero_()
        # K2 candidates die after K3. K4 reuses the same per-row arena,
        # with dense scores and recovery candidates disjoint during recovery.
        score_bytes = torch.empty((), dtype=logits_dtype).element_size()
        # Size candidates by template and physical K extent. Large-query
        # block-scaled K512 calls trade extra workspace for fewer overflow rows.
        candidate_budget = (
            cols // 4
            if m >= 8192
            and heads in (32, 64)
            and top_k == 512
            and self.qkv_dtype in ("mxfp4", "mxfp8")
            else 3 * cols // 16
        )
        candidate_cols = candidate_records_per_row(
            cols, heads, top_k, candidate_budget, policy.get("candidate_max_factor")
        )
        if heads == 32 and top_k != 2048 and 32 * top_k <= cols <= 64 * top_k:
            candidate_cols = max(candidate_cols, min(cols, 10 * top_k))
        if dsv4 and 32 * top_k <= n <= 128 * top_k:
            candidate_cols = max(
                candidate_cols, min(cols, (8 if top_k == 1024 else 10) * top_k)
            )
        if dsv4 and top_k == 512 and 8 * top_k < n < 32 * top_k:
            candidate_cols = max(candidate_cols, min(cols, 6 * top_k))
        if dsv4 and top_k == 1024:
            if n <= 8 * top_k:
                candidate_cols = max(candidate_cols, min(cols, 4 * top_k))
            elif 16 * top_k <= n < 32 * top_k:
                candidate_cols = max(candidate_cols, min(cols, 9 * top_k // 2))
        if heads in (32, 64) and top_k == 2048 and n <= 8 * top_k:
            candidate_cols = max(candidate_cols, min(cols, 3 * top_k))
        # Limit the FP8 candidate arena for long K2048 rows. K4 recovers rows that overflow.
        if (
            self.qkv_dtype == "fp8"
            and top_k == 2048
            and heads in (32, 64)
            and not dsv4
            and n > 64 * top_k
        ):
            candidate_cols = min(candidate_cols, 10 * top_k)
        # A short physical domain fits in the candidate arena in full. Avoid
        # overflowing conservative thresholds when K is a large fraction of N.
        if n <= 4 * top_k or exhaustive:
            candidate_cols = cols
        if policy.get("wide_bf16_candidates"):
            candidate_cols = min(candidate_cols, 4 * top_k)
        recovery_words = 32 * top_k + 8
        words_per_recovery_row = cols * score_bytes // 8 + recovery_words
        ds41_sample_count, ds41_sample_sigma = _ds41_sampling(
            window_rows, policy.get("publish_blocks"), native_bf16
        )
        if (
            policy.get("ds41")
            and native_bf16
            and logits_dtype == torch.bfloat16
            and m >= 8192
            and policy.get("shared_kv_queries")
            and not policy.get("publish_blocks")
        ):
            if window_rows > 131072:
                ds41_sample_count, ds41_sample_sigma = 2048, 6.0
            elif window_rows > 65536:
                ds41_sample_count, ds41_sample_sigma = 768, 5.0
        if (
            policy.get("ds41")
            and policy.get("publish_blocks")
            and not policy.get("packed_windows")
            and native_bf16
            and logits_dtype == torch.bfloat16
            and self.qkv_dtype == "mxfp4"
            and heads == 32
            and top_k == 512
            and compression_ratio == 1
            and m >= 8192
            and 256 * top_k < n <= 512 * top_k
        ):
            ds41_sample_count = 2048
        if short_publisher:
            ds41_sample_count, ds41_sample_sigma = 1024, 5.0
        separate_span_loops = short_publisher or bool(
            policy.get("ds41")
            and policy.get("shared_kv_queries")
            and native_bf16
            and logits_dtype == torch.bfloat16
            and heads == 32
            and top_k == 512
            and self.qkv_dtype == "mxfp4"
            and compression_ratio == 2
            and m >= 8192
            and m % 4 == 0
            and 32768 < window_rows <= 65536
            and not policy.get("publish_blocks")
        )
        short_native_ordinary = separate_span_loops and not short_publisher
        if short_native_ordinary:
            ds41_sample_sigma = 4.75
        sampling = _row_sampling_policy(
            window_rows,
            m,
            top_k,
            heads,
            self.qkv_dtype,
            sample_dtype,
            policy.get("strict_interleave") and relu_mode == "relu_strict",
            dsv4,
        )
        if policy.get("ds41") and self.qkv_dtype == "mxfp4":
            sampling.update(
                count_override=ds41_sample_count, rank_sigma=ds41_sample_sigma
            )
        # A zero-based common domain would sample other requests in a packed pool.
        if policy.get("packed_windows"):
            sampling["pro_common_domain"] = False
        sample_limit = spec._sample_limit if spec is not None else None
        self._max_candidates = spec.max_candidates if spec is not None else None
        max_num_banks = spec.max_num_banks if spec is not None else None
        if sample_limit is not None:
            # Preserve short-window reductions as ceilings. A replay may
            # have fewer visible keys than the prepared window.
            reduced = sampling["count_override"] or sampling["fixed_samples"]
            if reduced:
                sample_limit = min(sample_limit, reduced)
            sampling["count_override"] = sampling["fixed_samples"] = 0
        if spec is not None and spec.sample_rank_sigma is not None:
            sampling["rank_sigma"] = float(spec.sample_rank_sigma)
        fixed_count = sampling["count_override"] or sampling["fixed_samples"]
        sample_domain = n if sampling["pro_common_domain"] else window_rows
        target = (sample_domain * 4 + top_k - 1) // top_k
        sample_target = max(256, min((sample_limit or 4096) // 2, target))
        if (
            m >= 8192
            and heads == 4
            and self.qkv_dtype in ("mxfp4", "mxfp8")
            and n >= 256 * top_k
        ):
            candidate_cols = max(candidate_cols, min(cols, 24 * top_k))
        if (
            m >= 8192
            and dsv4
            and top_k == 512
            and self.qkv_dtype == "fp8"
            and logits_dtype == torch.float32
            and 32 * top_k <= n < 64 * top_k
        ):
            candidate_cols = min(candidate_cols, 19 * top_k // 2)
        sample_extent = max(fixed_count, (1 << (sample_target - 1).bit_length()) * 2)
        if sample_limit is not None:
            sample_extent = min(sample_extent, sample_limit)
        if self._max_candidates is not None:
            candidate_cols = self._max_candidates
        # Public indices remain int32. Only compact K2/K3 payloads use index16.
        self.packed = (
            (
                heads == 32
                or (heads == 4 and self.qkv_dtype == "fp8" and n <= 32 * top_k)
                or (
                    dsv4
                    and (
                        top_k == 1024
                        or (self.qkv_dtype in ("mxfp4", "mxfp8") and n > 8 * top_k)
                    )
                )
                or (heads == 64 and top_k == 2048)
            )
            and logits_dtype in (torch.float16, torch.bfloat16)
            and cols <= 65536
        )
        if use_banked or (
            heads == 4 and self.qkv_dtype == "fp8" and (native_bf16 or native_fp16)
        ):
            self.packed = False
        raster_cfg = None
        offered_raster = None
        # Plans the raster table of a balanced config's tiles for this workload.
        self._raster_planner = None
        exchange_cluster = False
        header_slots = 8
        if use_banked:
            from flashinfer.experimental.attn_scores.prims_ts import attn_score_prefill_binding as prefill_binding
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
                TacticRejected,
                attn_score_arch,
            )
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
                active_tactic,
                validate_max_partitions,
            )

            self.max_partitions = validate_max_partitions(max_partitions)
            explicit_candidate_tactic = active_tactic()
            candidate_arch = attn_score_arch(torch.cuda.get_device_capability(q.device))
            supports_raster = (
                not policy.get("packed_windows")
                and self.qkv_dtype == "fp8"
                and (logits_dtype == torch.float32 or packed_acc)
            )
            if (
                explicit_candidate_tactic is not None
                and explicit_candidate_tactic.sched_mode == "balanced"
            ):
                if not supports_raster:
                    raise TacticRejected(
                        "banked raster requires single-request FP8 prefill with "
                        "FP32 logits or native FP16 accumulation"
                    )
                raster_cfg = prefill_binding.banked_raster_config(
                    candidate_arch, heads, relu_mode, self.pdl, uniform_query_weight,
                    tactic=explicit_candidate_tactic,
                )
                table = prefill_binding._banked_raster(
                    raster_cfg, m, n, sms, compression_ratio,
                    max_partitions=max_partitions, max_num_banks=max_num_banks,
                )
                self.max_partitions = max_partitions or raster_cfg.num_count_segments
            elif explicit_candidate_tactic is None and supports_raster:
                offered_raster, table, exchange_cluster = prefill_binding.raster_offer(
                    candidate_arch, heads, m, n, top_k, relu_mode, sms, compression_ratio,
                    self.pdl, uniform_query_weight, max_partitions,
                    max_num_banks=max_num_banks,
                    rescale_q=packed_acc and not unit_scale,
                )
                if (offered_raster is not None and self._max_candidates is not None
                        and candidate_cols % offered_raster.capacity_multiple):
                    offered_raster = None
            if raster_cfg is not None or offered_raster is not None:
                cfg = raster_cfg or offered_raster
                # K2 writers and K3 must use the same row extent as the arena.
                raster_cols = prefill_binding.raster_capacity(cfg, top_k, self._max_candidates)
                if raster_cfg is not None:
                    candidate_cols, header_slots = raster_cols, cfg.candidate_header_words
                # Live bounds can change on replay without another table upload.
                self._candidate_raster = starts.new_tensor(table)
                self._candidate_offsets = starts.new_tensor(
                    prefill_binding.raster_offsets(cfg, table, raster_cols)
                )
                # Balanced offers with other tiles get their own table and
                # offsets, planned when their offer binds.
                self._raster_planner = functools.partial(
                    prefill_binding._banked_raster,
                    rows=m,
                    keys=n,
                    ctas=sms,
                    compression_ratio=compression_ratio,
                    max_partitions=max_partitions,
                    max_num_banks=max_num_banks,
                )
                self._raster_plans = {
                    prefill_binding.raster_geometry(cfg): (
                        self._candidate_raster,
                        self._candidate_offsets,
                    )
                }
        candidate_width = candidate_cols + header_slots
        candidate_words = rows * candidate_width // (2 if self.packed else 1)
        arena_words = max(
            candidate_words,
            qtile * words_per_recovery_row,
            rows * (sample_extent + 32) * sample_dtype.itemsize // 8,
        )
        # K2/K3 variants never run concurrently. Keep the incumbent row stride
        # and K4 recovery geometry independent of any raster view, allocating a
        # larger raster arena only if a raster offer actually binds.
        self._candidate_arena = empty((arena_words,), torch.int64)
        self.candidates = (
            self._candidate_arena[:candidate_words]
            .view(torch.int32 if self.packed else torch.int64)
            .view(rows, candidate_width)
        )
        if offered_raster is not None:
            self._default_candidates = self.candidates
        if short_publisher:
            # Preserve arena capacity for K4; compact only the K2/K3 view.
            self.candidates = self._candidate_arena.view(torch.int32)[
                : rows * candidate_width
            ].view(rows, candidate_width)
        self.recovery_rows = min(
            rows, arena_words // words_per_recovery_row // qtile * qtile
        )
        dense_words = self.recovery_rows * cols * score_bytes // 8
        dense = (
            self._candidate_arena[:dense_words]
            .view(logits_dtype)
            .view(self.recovery_rows, cols)
        )
        self.recovery_candidates = self._candidate_arena[
            dense_words : dense_words + self.recovery_rows * recovery_words
        ].view(self.recovery_rows, recovery_words)
        sample_logits = self._candidate_arena.view(sample_dtype)[
            : rows * (sample_extent + 32)
        ].view(rows, sample_extent + 32)
        self.upper_samples = empty((rows, 288), sample_dtype)
        self.workspace = {
            "arena": self._candidate_arena,
            "samples": self.upper_samples,
            "threshold_storage": self._threshold_storage,
        }
        self.recovery_counters = torch.zeros(
            (rows // qtile,), device=q.device, dtype=torch.int32
        )
        self.recovery_queue = torch.zeros(
            (rows // qtile + 2,), device=q.device, dtype=torch.int32
        )
        kb, qb = k.view(torch.uint8), q.view(torch.uint8)
        safe = relu_mode == "relu_fast" and self.qkv_dtype != "mxfp8"
        # Block-scaled MXFP8 uses strict ReLU. Unscaled D128 E4M3 dots can double safely,
        # and BF16 weights, including subnormals, halve exactly in FP32.
        prepare_filter_weights = (
            sm100
            and self.qkv_dtype == "fp8"
            and relu_mode == "relu_strict"
            and weights_dtype == torch.bfloat16
            and heads in (32, 64)
        )
        if self.qkv_dtype == "fp8":
            flat_weights = weights if uniform_query_weight else weights.reshape(-1)
            gemm_inputs = (kb, k_scale, qb.reshape(-1, 128), flat_weights)
            filter_inputs = gemm_inputs
            if not use_banked:
                filter_q = gemm_inputs[2]
                pad_rows = max(filter_rows - m, m % 2)
                if pad_rows:
                    filter_q = torch.cat((filter_q, filter_q.new_zeros((pad_rows * heads, 128))))
                filter_inputs = (
                    kb,
                    k_scale,
                    filter_q,
                    prepared_weights if safe or prepare_filter_weights else flat_weights,
                )
        else:
            # The public adapter validates live fast-path scale bounds per replay.
            sfk = k_scale.view(torch.uint8).reshape(n, 4)
            if n != cols:
                kb = torch.cat(
                    (
                        kb,
                        torch.zeros(
                            (cols - n, width), dtype=torch.uint8, device=q.device
                        ),
                    )
                )
                sfk = torch.cat(
                    (
                        sfk,
                        torch.zeros((cols - n, 4), dtype=torch.uint8, device=q.device),
                    )
                )
            sfq, wp = q_scale.view(torch.int32).reshape(m, heads), weights
            if m != rows:
                qb = torch.cat(
                    (
                        qb,
                        torch.zeros(
                            (rows - m, heads, width), dtype=qb.dtype, device=qb.device
                        ),
                    )
                )
                sfq = torch.cat(
                    (
                        sfq,
                        torch.zeros(
                            (rows - m, heads), dtype=sfq.dtype, device=sfq.device
                        ),
                    )
                )
                wp = torch.cat(
                    (
                        wp,
                        torch.zeros(
                            (rows - m, heads), dtype=wp.dtype, device=wp.device
                        ),
                    )
                )
            gemm_inputs = (
                kb,
                sfk.view(torch.int32).reshape(-1),
                qb.reshape(-1, 128, width).permute(1, 2, 0),
                sfq.reshape(-1, 128).t(),
                wp.reshape(-1, 128).t(),
            )
            filter_inputs = gemm_inputs
            if dsv4 or dsv32_prepare_sf:
                prepared_sf = self._threshold_storage[
                    weight_offset : weight_offset + cols
                ].view(torch.int32)
                filter_inputs = (gemm_inputs[0], prepared_sf, *gemm_inputs[2:])
            if heads in (4, 32) and safe:
                filter_inputs = (
                    *gemm_inputs[:4],
                    prepared_weights.reshape(-1, 128).t(),
                )
            if glm_prepare_sf:
                prepared_sf = self._threshold_storage[
                    weights_end : weights_end + cols
                ].view(torch.int32)
                filter_inputs = (filter_inputs[0], prepared_sf, *filter_inputs[2:])
            if heads == 4:
                filter_inputs = (
                    *gemm_inputs[:2],
                    qb.reshape(-1, 64, width).permute(1, 2, 0),
                    sfq.reshape(-1, 64).t(),
                    (prepared_weights if safe else wp).reshape(-1, 64).t(),
                )

        dtype = DTYPES[logits_dtype]
        tail = (starts, ends, self._threshold_storage, self.counts)
        scoring_tail = (
            starts,
            ends
            if _score_ends is None or policy.get("publish_blocks")
            else _score_ends,
            self._threshold_storage,
            self.counts,
        )
        sample_inputs = gemm_inputs
        if self.qkv_dtype in ("mxfp4", "mxfp8"):
            sample_n = 64 if heads == 4 else 256
            sample_qtile = sample_n // heads
            extra = max(
                0, ((m + sample_qtile - 1) // sample_qtile) * sample_qtile - rows
            )
            sq, ssf, sw = qb, sfq, wp
            if extra:
                sq = torch.cat(
                    (
                        qb,
                        torch.zeros(
                            (extra, *qb.shape[1:]), dtype=qb.dtype, device=qb.device
                        ),
                    )
                )
                ssf = torch.cat(
                    (
                        sfq,
                        torch.zeros((extra, heads), dtype=sfq.dtype, device=sfq.device),
                    )
                )
                sw = torch.cat(
                    (wp, torch.zeros((extra, heads), dtype=wp.dtype, device=wp.device))
                )
            sample_inputs = (
                *gemm_inputs[:2],
                sq.reshape(-1, sample_n, width).permute(1, 2, 0),
                ssf.reshape(-1, sample_n).t(),
                sw.reshape(-1, sample_n).t(),
            )
        sample_args = (
            *sample_inputs,
            sample_logits,
            *scoring_tail,
            # K1 publishes retained samples directly through the unused candidate argument.
            self.upper_samples,
            self.output,
            self.recovery_queue,
            m,
            kb.shape[0],
        )
        block_columns = cols // 8
        if policy.get("packed_windows") and policy.get("publish_blocks"):
            block_columns = (window_rows + 255) // 256 * 32
        self.block_scores = (
            empty((m, block_columns), logits_dtype)
            if policy.get("publish_blocks")
            else None
        )
        select_args = (
            self.candidates,
            self.counts,
            starts,
            ends,
            self.output,
            self.thresholds,
            self.upper_samples,
            self.recovery_queue,
        )
        batch_tasks = self.recovery_rows // qtile
        self.single_row_recovery = short_publisher or (
            policy.get("ds41")
            and native_bf16
            and logits_dtype == torch.bfloat16
            and heads == 32
            and top_k == 512
            and self.qkv_dtype == "mxfp4"
            and compression_ratio == 2
            and m >= 8192
            and m % 4 == 0
            and (window_rows <= 65536 or window_rows >= 524288)
            and not policy.get("publish_blocks")
        )
        recovery_inputs = gemm_inputs
        if self.single_row_recovery:
            rq = gemm_inputs[2].permute(2, 0, 1).reshape(-1, 32, width).permute(1, 2, 0)
            rsf = gemm_inputs[3].t().reshape(-1, 32).t()
            rw = gemm_inputs[4].t().reshape(-1, 32).t()
            recovery_inputs = (*gemm_inputs[:2], rq, rsf, rw)
        recovery_args = (
            *recovery_inputs,
            dense,
            *tail,
            self.recovery_candidates,
            self.output,
            self.recovery_counters,
            self.recovery_queue,
            self.upper_samples,
            m,
            kb.shape[0],
        )

        def signature(args, dynamic):
            result = []
            for i, t in enumerate(args[:-2]):
                if isinstance(t, float):
                    result.append("f32")
                    continue
                shape = (-1, *t.shape[1:])
                if self.qkv_dtype in ("mxfp4", "mxfp8") and i in (2, 3, 4):
                    shape = (*t.shape[:-1], -1)
                if i in dynamic:
                    shape = (-1, -1)
                result.append((t.dtype, shape))
            return tuple(result)

        async_sample = bool(
            policy.get("ds41")
            and policy.get("shared_kv_queries")
            and not policy.get("publish_blocks")
            and native_bf16
            and self.qkv_dtype == "mxfp4"
            and heads == 32
            and top_k == 512
            and compression_ratio == 2
            and m >= 8192
            and window_rows >= 32768
        )
        # Shape-only specialization: amortize the extra CTA and eight-bank
        # selector for sufficiently long H32 domains. Fixed during graph capture.
        q8192_glm_dual_kv = (
            m >= 8192
            and heads == 32
            and top_k == 512
            and self.qkv_dtype in ("mxfp4", "mxfp8")
            and 32 * top_k <= n < 64 * top_k
        )
        glm_dual_kv = (
            heads == 32 and top_k == 512 and n >= 64 * top_k
        ) or q8192_glm_dual_kv
        glm_dual_kv = policy.get("kv_pairing", glm_dual_kv or shared_native_h32)
        glm_kv_parts = (
            2 if heads == 32 and self.qkv_dtype == "fp8" and n >= 32 * top_k else 1
        )
        if max_partitions is not None and not use_banked:
            raise ValueError("max_partitions requires backend='primsts'")
        if use_banked:
            from dataclasses import replace
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
                candidate_shortlist_key,
            )
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
                AttnScoreTactic,
            )

            self._candidate_key = candidate_shortlist_key(
                num_heads=heads,
                head_dim=128,
                math_mode=math_mode,
                arch=candidate_arch.name,
                top_k=top_k,
            )
            default_split = prefill_binding.default_split(
                heads, m, sms, relu_mode, candidate_arch.name
            )
            # The incumbent must itself bind before we can build the shortlist.
            if self._max_candidates is not None and candidate_cols % (8 * default_split):
                default_split = 1
            self.max_partitions = self.max_partitions or 4 * default_split
            offline_plan = None
            if explicit_candidate_tactic is None:
                offline_plan = prefill_binding.default_plan(
                    default_split, self.max_partitions
                )
                if max_num_banks is not None and offline_plan.raw_segments > max_num_banks:
                    # Use the smallest banked seed. Only a pooled offer may
                    # fit a tighter cap, so check the fallback after filtering.
                    offline_plan = prefill_binding.default_plan(1, self.max_partitions)
                candidate_tactic = replace(
                    offline_plan.tactic,
                    epi_wg_kv=offline_plan.epi_wg_kv
                    if offline_plan.epi_wg_kv > 1
                    else None,
                )
            else:
                candidate_tactic = explicit_candidate_tactic
            pooled_override = (
                candidate_tactic if candidate_tactic.store_warpgroup is True else None
            )
            if pooled_override is not None:
                candidate_tactic = AttnScoreTactic()
            candidate_tile = (
                raster_cfg.tile_q
                if raster_cfg is not None
                else prefill_binding.candidate_tile(
                    heads,
                    m,
                    sms,
                    math_mode=relu_mode,
                    arch=candidate_arch.name,
                    tactic=candidate_tactic,
                )
            )
            if raster_cfg is not None:
                glm_kv_parts = raster_cfg.selector_kv_parts
            elif offline_plan is not None:
                glm_kv_parts = offline_plan.split_kv
            elif candidate_tactic.cluster_q not in (None, 1):
                glm_kv_parts = 1
            elif candidate_tactic.sched_mode == "clc":
                if max_partitions is None:
                    self.max_partitions = max(self.max_partitions, 8)
                glm_kv_parts = 2
            else:
                glm_kv_parts = min(
                    prefill_binding.kv_parts(m, candidate_tile, sms), self.max_partitions // 4
                )
            candidate_split_kv = (
                raster_cfg.split_kv if raster_cfg is not None else glm_kv_parts
            )
            if candidate_tactic.epi_wg_kv not in (None, 1):
                # Independent direct streams each own four selector banks.
                if (
                    candidate_tactic.epi_wg_kv != 2
                    or candidate_tactic.store_warpgroup is not False
                ):
                    raise TacticRejected(
                        "prefill KV stream tactics require two direct streams"
                    )
                candidate_split_kv = 1
                glm_kv_parts = candidate_tactic.epi_wg_kv
                if max_partitions is None and explicit_candidate_tactic is not None:
                    self.max_partitions = max(self.max_partitions, 4 * glm_kv_parts)
            if glm_kv_parts * 4 > self.max_partitions:
                raise TacticRejected("forced tactic exceeds max_partitions")
            self.candidate_split_kv = candidate_split_kv
        self.glm_kv_parts = glm_kv_parts
        self.sampler_tactic = None
        prepared_sampler = None
        self._sampler_args = sample_args
        self._sampler_kind = "prefill_fp8"
        self._sampler_build = functools.partial(compile_sampler,
            self.qkv_dtype,
            top_k,
            self.capacity,
            DTYPES[sample_dtype],
            sms,
            6 if heads in (4, 32) or dsv4 else 4,
            signature(sample_args, ()),
            safe,
            2,
            **sampling,
            glm_prepare_sf=prepare_kv_sf,
            heads=heads,
            qsa_weights=qsa_weights,
            qsa_unit_scale=qsa_unit_scale,
            dsv4=dsv4,
            pdl=self.pdl,
            exhaustive=exhaustive,
            prepare_filter_weights=prepare_filter_weights,
            native_bf16=native_bf16,
            native_fp16=native_fp16 and not packed_acc,
            cache_native_weights=short_publisher,
            separate_span_loops=separate_span_loops,
            pair_native_queries=(
                short_native_ordinary or (async_sample and window_rows > 65536)
            ),
            async_gather=async_sample,
            inline_extrema=bool(
                policy.get("ds41")
                and native_bf16
                and self.qkv_dtype == "mxfp4"
                and heads == 32
                and top_k == 512
                and m >= 8192
                and ds41_sample_count >= 256
            ),
            sampler_tactic=(),
        )
        if use_banked:
            from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_kernel import prepare_prefill_sampler
            prepared_sampler = prepare_prefill_sampler(
                sample_args,
                *self._sampler_build.args,
                uniform_query_weight=uniform_query_weight,
                uniform_weight=self._uniform_query_weight,
                sample_limit=sample_limit,
                fp16_rescale=fp16_rescale,
                **self._sampler_build.keywords,
            )
            self.sampler_tactic = prepared_sampler.tactic
            self._sampler_build = prepared_sampler.build
            self._sampler_args = sample_args = prepared_sampler.arguments
            self.sampler_config = prepared_sampler.config
            self._sampler_variant = prepared_sampler.variant_name
        else:
            self.sampler_config = sampler_config(*self._sampler_build.args, **self._sampler_build.keywords)
        sampler = self._sampler_build()
        native_shared = (
            (native_bf16 or native_fp16) and self.qkv_dtype == "mxfp4" and n >= 65536
        )
        strict_shared = (
            shared_block_fp8 and dsv4 and math_mode == "relu_strict" and m % 4 == 0
        )
        native_block_fp8 = (
            shared_block_fp8
            and (native_bf16 or native_fp16)
            and weights_dtype == torch.float32
            and m % 4 == 0
        )
        shared_kv_queries = shared_native_h32 or (
            (native_shared or strict_shared or native_block_fp8)
            and heads == 64
            and (dsv4 or prepare_kv_sf)
            and m >= 4 * sms
            and sm100
        )
        shared_kv_queries = policy.get("shared_kv_queries", shared_kv_queries)
        self.shared_kv_queries = shared_kv_queries
        row_readiness = bool(
            self.pdl
            and policy.get("ds41")
            and native_bf16
            and logits_dtype == torch.bfloat16
            and shared_kv_queries
            and heads == 32
            and top_k == 512
            and m >= 8192
            and n <= 1048576
            and not policy.get("publish_blocks")
        )
        # Constant SF avoids the FP16 QK rescaling epilogue for FP8. Complete
        # four-query and 128-key tiles keep this TMA view within live storage.
        shared_fp8_queries = (
            native_fp16
            and logits_dtype == torch.float16
            and heads == 64
            and self.qkv_dtype == "fp8"
            and m >= 4 * sms
            and m % 4 == 0
            and n >= 128 * 128
            and n % 128 == 0
            and sm100
        )
        # The FP16 accumulator uses the safe filter, not the shared-FP8 one.
        # On CuTeDSL the dense H64/Top2048 short route keeps the FP32 accumulator;
        # PrimsTS serves FP16 accumulation across all H64 context lengths.
        dsv32_short = not use_banked and is_h64_short_route(heads, top_k, n)
        fp16_acc = acc_dtype == torch.float16 and not dsv32_short
        if fp16_acc:
            shared_fp8_queries = False
        self.shared_fp8_queries = shared_fp8_queries
        self.fp16_acc = fp16_acc
        # Work around a ptxas sm_103a instruction-scheduling regression on the H64
        # 2-accumulator HMNMX2/HFMA2 epilogue (sm_103a emits 59/64 st=1 no-yield insts,
        # spiking dispatch_stall and dropping tensor_active from ~97% to ~87% on B300).
        # This FP8 filter uses only sm_100f family instructions, so compiling it with
        # sm_100f on SM103 restores the SM100 epilogue schedule (~97% tensor_active)
        # while keeping identical 4-chain FP16 summation order across SM100 and SM103.
        self.filter_gpu_arch = (
            "sm_100f"
            if fp16_acc
            and heads == 64
            and get_compute_capability(q.device) == (10, 3)
            else None
        )
        # Validated ends fit N; aligned N contains every complete 128-key tile.
        # The pair-query epilogue clamps K-scale indices for a partial final tile.
        glm_pair = (
            m >= 8192
            and heads == 32
            and top_k == 2048
            and self.qkv_dtype == "fp8"
            and logits_dtype == torch.float32
            and n > 4 * top_k
        )
        strict_fp8_fp32 = (
            self.qkv_dtype == "fp8"
            and math_mode == "relu_strict"
            and logits_dtype == torch.float32
            and weights_dtype == torch.float32
        )
        h32_interleave = (
            strict_fp8_fp32
            and heads == 32
            and top_k == 512
            and m % 8 == 0
            and 32 * top_k <= window_rows <= 128 * top_k
        )
        if use_banked:
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_prefill import (
                build_prefill_candidate,
            )

            resident = not deterministic
            filt, filter_args = build_prefill_candidate(
                self,
                q,
                k,
                weights,
                starts,
                ends,
                k_scale,
                _score_ends,
                relu_mode,
                sms,
                split_kv=candidate_split_kv,
                tile_q=candidate_tile,
                tactic=candidate_tactic,
                resolved_config=raster_cfg,
                packed_kv_origin=bool(policy.get("packed_windows")),
                uniform_query_weight=uniform_query_weight,
                use_family_defaults=(
                    offline_plan is not None and offline_plan.publication == "banked"
                ),
                resident=resident,
            )
        else:
            filter_args = (
                *filter_inputs,
                self.block_scores if self.block_scores is not None else dense,
                *scoring_tail,
                self.candidates,
                self.output,
                m,
                kb.shape[0],
            )
            filt = compile_filter(
                self.qkv_dtype,
                top_k,
                self.capacity,
                dtype,
                sms,
                signature(
                    filter_args,
                    (len(filter_args) - 9,)
                    if heads in (4, 32)
                    else (len(filter_args) - 9, len(filter_args) - 4),
                ),
                safe or prepare_filter_weights,
                8,
                q8192_glm_dual_kv=q8192_glm_dual_kv,
                q8192_pair_queries=glm_pair,
                pair_unaligned=glm_pair and n % 128 != 0,
                q8192_flash_epi=(
                    m >= 8192
                    and heads == 32
                    and top_k == 512
                    and self.qkv_dtype == "fp8"
                    and logits_dtype == torch.float32
                    and n >= 64 * top_k
                ),
                glm_mx_tiny=(
                    heads == 32
                    and top_k == 2048
                    and self.qkv_dtype in ("mxfp4", "mxfp8")
                    and n <= 4 * top_k
                ),
                packed_store_enabled=dsv4 and n > 8 * top_k,
                glm_prepare_sf=prepare_kv_sf,
                full_q_blocks=(
                    (self.qkv_dtype == "fp8" or heads in (4, 32))
                    and m
                    % (
                        256 // heads
                        if heads == 64 or (heads == 32 and self.qkv_dtype == "fp8")
                        else 128 // heads
                    )
                    == 0
                ),
                heads=heads,
                monotone_starts=sm100 and bool(policy.get("monotone_starts")),
                split_block_epilogue=sm100,
                narrow_h4_tile=heads == 4
                and not (sm100 and strict_fp8_fp32 and m >= 32 * sms and m % 32 == 0)
                and (
                    n >= 128 * top_k
                    or (strict_fp8_fp32 and m <= 8 * sms)
                    or (strict_fp8_fp32 and n >= 32 * top_k and m <= 16 * sms)
                ),
                dense_candidates=(heads in (4, 32) and window_rows < 64 * top_k)
                or h32_interleave,
                qsa_weights=qsa_weights,
                qsa_unit_scale=qsa_unit_scale,
                offsets32=(heads in (4, 32) and self.candidates.numel() < 2**31),
                glm_kv_parts=glm_kv_parts,
                glm_dual_kv=glm_dual_kv,
                glm_short_tile=(
                    heads == 32 and (n < 32 * top_k if top_k == 512 else n <= 16 * top_k)
                ),
                glm_mid_kv=(
                    heads == 32
                    and self.qkv_dtype in ("mxfp4", "mxfp8")
                    and 32 * top_k <= n < 256 * top_k
                    and not policy.get("ds41")
                ),
                dsv4=dsv4,
                aligned_k=(
                    (fp16_acc and heads == 64 and n % 128 == 0)
                    or (
                        dsv4
                        or (
                            heads == 32
                            and top_k == 512
                            and (n < 32 * top_k or n >= 64 * top_k)
                        )
                        or (
                            heads == 32
                            and top_k == 2048
                            and (
                                (
                                    logits_dtype in (torch.float16, torch.bfloat16)
                                    and n >= 8 * top_k
                                )
                                or (
                                    logits_dtype == torch.float32
                                    and (n <= 16 * top_k or n >= 64 * top_k)
                                )
                            )
                        )
                    )
                    and n % 128 == 0
                ),
                glm_integer_period=32
                if heads == 32
                and top_k == 2048
                and logits_dtype == torch.float32
                and n >= 256 * top_k
                and not glm_pair
                and n % 128 != 0
                else 0,
                pdl=self.pdl,
                native_bf16=native_bf16,
                native_fp16=native_fp16,
                fp16_acc=fp16_acc,
                gpu_arch=self.filter_gpu_arch,
                shared_kv_queries=shared_kv_queries,
                shared_fp8_queries=shared_fp8_queries,
                publish_blocks=policy.get("publish_blocks", False),
                local_blocks=bool(
                    policy.get("packed_windows") and policy.get("publish_blocks")
                ),
                row_readiness=row_readiness,
                bank_local_candidates=short_publisher,
                enable_strict_interleave=bool(policy.get("strict_interleave"))
                or h32_interleave,
                persistent_grid_multiplier=1 if short_native_ordinary else 0,
                native_broadcast_sum=(short_native_ordinary and shared_kv_queries),
                native_loop_unroll=16
                if (
                    policy.get("ds41")
                    and not policy.get("publish_blocks")
                    and shared_kv_queries
                    and native_bf16
                    and logits_dtype == torch.bfloat16
                    and self.qkv_dtype == "mxfp4"
                    and heads == 32
                    and top_k == 512
                    and compression_ratio == 2
                    and m >= 8192
                    and n >= 256 * top_k
                )
                else 8,
            )
        glm_mid_window = (
            heads == 32
            and top_k == 512
            and self.qkv_dtype == "fp8"
            and 32 * top_k <= window_rows < 64 * top_k
        )
        # Fix the selector geometry from allocated capacity, never live candidate counts.
        publisher_narrow = bool(
            policy.get("ds41")
            and policy.get("publish_blocks")
            and not policy.get("packed_windows")
            and native_bf16
            and logits_dtype == torch.bfloat16
            and heads == 32
            and top_k == 512
            and self.qkv_dtype == "mxfp4"
            and m >= 8192
            and 65536 <= n <= 524288
        )
        blocks_first = publisher_narrow and n <= 262144 and self.pdl

        def make_selector(glm_kv_parts, candidate_split_kv, select_args, raster=None):
            # Dtype-specific epilogues; every KV length uses the same device code.
            compile_selection = (
                compile_precounted_selector
                if shared_kv_queries
                or (self.qkv_dtype == "fp8" and glm_kv_parts == 1)
                or (
                    heads == 32
                    and top_k != 2048
                    and self.qkv_dtype in ("mxfp4", "mxfp8")
                    and not glm_dual_kv
                )
                else compile_mxfp4_selector
            )
            if (
                heads == 32
                and top_k == 2048
                and self.qkv_dtype in ("mxfp4", "mxfp8")
                and n <= 4 * top_k
            ):
                from .crossing_glmfull_short import compile_selector as compile_selection
            if glm_mid_window and n <= 1 << 20:
                from .crossing_glmflash_mid import compile_selector as compile_selection
            if use_banked:
                layout = prefill_binding.selector(glm_kv_parts, candidate_split_kv)
                if layout == "paired":
                    compile_selection = compile_mxfp4_selector
                elif layout == "single":
                    compile_selection = compile_precounted_selector
            self.candidate_banks = (
                4 if compile_selection is compile_precounted_selector else 8
            )
            values = select_args[0]
            capacity_policy = (
                dict(candidate_cols=values.shape[1], compact_h4=sm100 and heads == 4)
                if compile_selection is compile_precounted_selector
                else {}
            )
            if use_banked:
                capacity_policy["arena_cols"] = values.shape[1]
                if raster is not None:
                    self.candidate_banks = raster.num_count_segments
                    capacity_policy["header_slots"] = raster.candidate_header_words
                if compile_selection is compile_precounted_selector:
                    capacity_policy["primsts"] = True
            if (
                compile_selection is compile_precounted_selector
                and policy.get("ds41")
                and not policy.get("publish_blocks")
                and native_bf16
                and logits_dtype == torch.bfloat16
                and self.qkv_dtype == "mxfp4"
                and heads == 32
                and top_k == 512
                and compression_ratio == 2
                and m >= 8192
                and 256 * top_k <= window_rows < 512 * top_k
            ):
                capacity_policy["narrow_cache"] = True
            if n > 1 << 20:
                capacity_policy["wide_indices"] = True
            if row_readiness:
                capacity_policy["row_readiness"] = True
            wide_cache = (
                (heads in (4, 32) or (dsv4 and top_k != 512)) and n >= 256 * top_k
            ) or (
                dsv4
                and top_k == 1024
                and self.qkv_dtype in ("mxfp4", "mxfp8")
                and 32 * top_k <= n < 128 * top_k
            )
            if short_native_ordinary and self.packed and not wide_cache:
                capacity_policy["copy_full_cache"] = True
            if compile_selection is compile_mxfp4_selector:
                capacity_policy["native_bf16"] = native_bf16
                capacity_policy["bank_local"] = short_publisher
                capacity_policy["narrow_cache"] = publisher_narrow
            # Use the smaller K3 CTA for K512 because live rows may be much shorter than capacity.
            det_cross = (
                deterministic
                and raster is None
                and n <= 1048576
                and heads == 32
                and compile_selection
                in (compile_precounted_selector, compile_mxfp4_selector)
            )
            self.emits_scores = (
                _token_score_buffers is not None
                and not deterministic
                and compile_selection
                in (compile_precounted_selector, compile_mxfp4_selector)
            )
            if self.emits_scores:
                capacity_policy["score_dtype"] = _token_score_buffers[0].dtype
            if deterministic and not det_cross:
                from .deterministic import CandidateSelector
                from .sparse.compile import compile_call

                if raster is not None:
                    # Deterministic selection does not use the sample plane.
                    offsets = self._raster_plan(raster)[1]
                    select_args = (*select_args[:6], offsets, *select_args[7:])
                selector = compile_call(
                    CandidateSelector,
                    select_args,
                    top_k,
                    ((window_rows + 8191) // 8192) * 8192,
                    qtile,
                    self.candidate_banks,
                    dtype,
                    short_publisher,
                    self.pdl,
                    row_readiness,
                    sort=sort,
                    local_bitmap=bool(policy.get("packed_windows")),
                    **(dict(raster_tile=raster.tile_q) if raster is not None else {}),
                )
            else:
                if raster is not None:
                    capacity_policy["raster_tile"] = raster.tile_q
                selector = compile_selection(
                    top_k,
                    dtype,
                    15,
                    tuple((t.dtype, t.ndim) for t in select_args),
                    qtile,
                    True,
                    **capacity_policy,
                    **({"det_capacity": ((n + 8191) // 8192) * 8192, "sort": sort} if det_cross else {}),
                    exhaustive=exhaustive,
                    pro_short=(dsv4 and top_k == 1024 and window_rows < 32 * top_k),
                    compact=(heads == 32 or dsv4),
                    glm_short=(
                        heads == 32
                        and top_k == 2048
                        and self.qkv_dtype == "fp8"
                        and logits_dtype in (torch.float16, torch.bfloat16)
                        and n <= 64 * top_k
                    ),
                    exact_ties=(
                        heads == 32
                        and top_k == 2048
                        and logits_dtype in (torch.float16, torch.bfloat16)
                        and n <= 64 * top_k
                    ),
                    wide_cache=wide_cache,
                    **(
                        dict(glm_mid_bins=16 * top_k <= window_rows < 32 * top_k)
                        if heads == 32
                        and top_k == 2048
                        and self.qkv_dtype == "fp8"
                        and glm_kv_parts == 1
                        else {}
                    ),
                    **(
                        dict(
                            cache_twelve=logits_dtype in (torch.float16, torch.bfloat16)
                            and 8 * top_k < n < 32 * top_k
                        )
                        if dsv4
                        and top_k == 1024
                        and self.qkv_dtype in ("mxfp4", "mxfp8")
                        and not shared_kv_queries
                        else {}
                    ),
                    **(
                        dict(boundary_extremes=window_rows >= 64 * top_k)
                        if heads == 4 and self.qkv_dtype in ("mxfp4", "mxfp8")
                        else {}
                    ),
                    **(
                        dict(
                            candidate_cols=values.shape[1],
                            offsets32=values.numel() < 2**31,
                        )
                        if not shared_kv_queries
                        and (
                            (
                                self.qkv_dtype in ("mxfp4", "mxfp8")
                                and (
                                    heads == 4
                                    or (heads == 32 and (top_k == 2048 or glm_dual_kv))
                                )
                            )
                            or glm_kv_parts == 2
                            or raster is not None
                        )
                        else {}
                    ),
                    pdl=self.pdl,
                )
                if raster is not None:
                    values, counts, *rest = select_args
                    select_args = (values, (counts, self._raster_plan(raster)[1]), *rest)
            return selector, select_args

        selector, select_args = make_selector(
            glm_kv_parts, candidate_split_kv if use_banked else 1, select_args, raster_cfg
        )
        tuning = dict(
            max_w_in_reg=16, num_epi_subtiles=4, math_registers=208, store_registers=88
        )
        if heads in (4, 32):
            tuning.update(max_w_in_reg=heads, num_epi_subtiles=1)
        tuning["num_epi_subtiles"] = min(tuning["num_epi_subtiles"], heads // 4)
        if self.qkv_dtype == "fp8":
            tuning["max_umma_pipeline"] = True
        recovery_splits = (
            16
            if self.qkv_dtype == "fp8"
            or (self.single_row_recovery and window_rows >= 524288)
            else 8
        )
        recovery_ctas = (
            min(
                (2 if glm_mid_window else sms // recovery_splits),
                batch_tasks,
            )
            * recovery_splits
        )
        # Preserve the scratch addressing of the recovery scorer. Its TopK,
        # output width and record capacity stay fixed by the instance.
        recovery_signature = signature(
            recovery_args, (len(recovery_args) - 12, len(recovery_args) - 7)
        )
        if use_banked:
            recovery_args = (recovery_args, recovery_ctas)
        if fp16_rescale is not None:
            tuning["fp16_rescale"] = fp16_rescale
        recovery = _compile_gemm(
            self.qkv_dtype,
            "recover",
            top_k,
            self.capacity,
            False,
            dtype,
            0 if use_banked else recovery_ctas,
            recovery_splits,
            512,
            recovery_signature,
            safe and not packed_acc,
            tuple(sorted(tuning.items())),
            heads=heads,
            glm_mid_idle=glm_mid_window,
            glm_short_recovery=(
                heads == 32
                and top_k == 512
                and self.qkv_dtype in ("mxfp4", "mxfp8")
                and n < 32 * top_k
            ),
            pdl=self.pdl,
            native_bf16=native_bf16,
            native_fp16=native_fp16,
            single_row_tasks=self.single_row_recovery,
            deterministic=deterministic,
            sort=sort,
            runtime_grid=use_banked,
            uniform_query_weight=uniform_query_weight,
        )
        def bind_selector_scores(select, output_arg):
            # Keep indices as a stage argument so a shorter plan can rebind the output view.
            def launch(*args):
                select(
                    *args[:output_arg],
                    (args[output_arg], *_token_score_buffers),
                    *args[output_arg + 1 :],
                )

            return launch

        if self.emits_scores:
            selector = bind_selector_scores(selector, 4)

        self.stages = [
            (name, KernelLaunch(fn, testing.JitArguments(*args), out))
            for name, fn, args, out in (
                ("K1", sampler, sample_args, sample_logits),
                ("K2", filt, filter_args, dense),
                ("K3", selector, select_args, self.output),
            )
        ]
        if self.block_scores is not None:
            from .candidate_blocks import compile_block_selector

            self.candidate_blocks = empty((m, 2048), torch.int32)
            self.candidate_valid_lens = empty((m,), torch.int32)
            block_args = (
                self.block_scores,
                _local_ends if _local_ends is not None else ends,
                self.candidate_blocks,
                self.candidate_valid_lens,
                torch.zeros_like(starts) if policy.get("packed_windows") else starts,
            )
            fn = compile_block_selector(
                dtype, block_columns, deterministic=deterministic
            )
            block_stages = []
            for begin in range(0, m, 65528):
                chunk = tuple(arg[begin : begin + 65528] for arg in block_args)
                launch = KernelLaunch(fn, testing.JitArguments(*chunk), chunk[2])
                block_stages.append(("K3.blocks", launch))
            if blocks_first:
                self.stages[2:2] = block_stages
            else:
                self.stages.extend(block_stages)
        self.stages.append(
            ("K4", KernelLaunch(recovery, testing.JitArguments(*recovery_args), dense))
        )
        self._candidate_choices = ()
        if use_banked:
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
                prefill_mixed_incumbent,
                table_prefill_choices,
            )

            from flashinfer.experimental.attn_scores.prims_ts.attn_score_prefill import (
                select_prefill_candidate,
            )
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
                active_sampler_tactic,
            )

            sampler_choices = {}

            def sampler_identity(tactic):
                if tactic is None:
                    return None if prepared_sampler is None else prepared_sampler.variant_name
                if (
                    prepared_sampler is None
                    or prepared_sampler.with_tactic is None
                    or active_sampler_tactic() is not None
                    or candidate_k_block_ids is not None
                    or self.block_scores is not None
                ):
                    raise TacticRejected("the prefill sampler is fixed for this binding")
                if tactic not in sampler_choices:
                    sampler_choices[tactic] = prepared_sampler.with_tactic(tactic)
                return sampler_choices[tactic].variant_name

            cfg = self._geometry_config if packed_acc else self._candidate_config
            cell_choices = {}
            if (
                explicit_candidate_tactic is None
                and self.qkv_dtype == "fp8"
                and (logits_dtype == torch.float32 or packed_acc)
            ):
                cell_choices = table_prefill_choices(
                    candidate_arch,
                    heads=heads,
                    rows=m,
                    keys=n,
                    top_k=top_k,
                    math_mode=relu_mode,
                    capacity=candidate_cols,
                    spec=spec,
                    pdl=self.pdl,
                    max_partitions=self.max_partitions,
                    raster=offered_raster,
                    raster_planner=self._raster_planner,
                    exchange_cluster=exchange_cluster,
                    num_sms=sms,
                    incumbent=(
                        cfg,
                        replace(
                            prefill_binding.resolved_drain(offline_plan, cfg),
                            kv_per_work_item=filter_args[-1],
                        ),
                    ),
                    allow_outside=True,
                    sampler_identity=sampler_identity,
                    uniform_query_weight=uniform_query_weight,
                )
                if packed_acc or resident:
                    cell_choices = prefill_binding.prefill_choices(
                        cell_choices, unit_scale, sampler_identity,
                        resident=resident, packed=packed_acc,
                    )
            if deterministic:
                # Deterministic tie rescue reads the banked arena layout.
                cell_choices = {
                    choice: value
                    for choice, value in cell_choices.items()
                    if choice.publication != "pooled"
                }
            if (not cell_choices and pooled_override is None
                    and not prefill_binding.fits_bank_limit(cfg, max_num_banks)):
                raise TacticRejected("no prefill candidate layout fits max_num_banks")
            if cell_choices:
                if offered_raster is not None and max_partitions is None:
                    self.max_partitions = offered_raster.num_count_segments
                self._candidate_choices = tuple(cell_choices)
                self._table_candidate_indices = {
                    choice: index for choice, (index, _) in cell_choices.items()
                }
            self._candidate_workload = (m, n, q.device)
            if len(self._candidate_choices) > 1:
                self._capacity_profile = functools.partial(
                    prefill_binding.capacity_profile_engine,
                    type(self), q, weights, starts, ends,
                    k=k,
                    k_scale=k_scale,
                    compression_ratio=compression_ratio,
                    score_bounds=_score_ends is not None,
                    sampler_tactic=active_sampler_tactic(),
                    _capacity_staged=self._capacity_staged,
                    top_k=top_k,
                    logits_dtype=logits_dtype,
                    capacity=capacity,
                    _filter_config=_filter_config,
                    chunk_rows=chunk_rows,
                    pdl=self.pdl,
                    math_mode=math_mode,
                    acc_dtype=acc_dtype,
                    unit_scale=unit_scale,
                    uniform_query_weight=uniform_query_weight,
                    _validate_numerics=False,
                    backend=backend,
                    max_partitions=max_partitions,
                    spec=spec,
                    deterministic=deterministic,
                    sort=sort,
                    **(
                        {"score_dtype": _token_score_buffers[0].dtype}
                        if self.emits_scores
                        else {}
                    ),
                )
            self._candidate_context = (
                top_k,
                compression_ratio,
                str(logits_dtype),
                self.qkv_dtype,
                sms,
                candidate_cols,
                self.pdl,
                tuple(sorted(policy.items())),
                tuple(sorted(self._candidate_config.cache_fields().items())),
                *(("return-topk-scores", str(_token_score_buffers[0].dtype))
                  if self.emits_scores else ()),
                ("deterministic", deterministic, "sort", sort),
                *((("spec", spec._key),) if spec is not None else ()),
            )
            # Every candidate chain ends with the output sort, bound to the full output.
            sort_stages = (
                [self._output_sort_stage(n, _token_score_buffers)]
                if sort and not deterministic
                else []
            )
            self.stages.extend(sort_stages)
            self._candidate_chains = {}
            self._candidate_configs = {}
            offered_configs = {}
            incumbent_work_item = filter_args[-1]
            for choice, (_, offered_cfg) in cell_choices.items():
                offered_configs[replace(choice, sampler=None)] = offered_cfg
                if (
                    offered_cfg == self._candidate_config
                    if packed_acc
                    else offered_cfg is cfg
                ) and choice.kv_per_work_item == incumbent_work_item:
                    choice = replace(choice, sampler=None)
                    self._candidate_chains[choice] = [
                        stage for stage in self.stages if stage[0] != "K1"
                    ]
                    self._candidate_configs[choice] = self._candidate_config
            # Sampler variants share the prepared sample plane and bounds.
            sampler_stages = {None: self.stages[0]}

            def build_sampler(tactic):
                prepared = prepared_sampler if tactic is None else sampler_choices[tactic]
                if tactic not in sampler_stages:
                    sampler_stages[tactic] = (
                        "K1",
                        KernelLaunch(
                            prepared.build(),
                            testing.JitArguments(*prepared.arguments),
                            sample_logits,
                        ),
                    )
                return sampler_stages[tactic], prepared

            self._candidate_sample = build_sampler
            recovery_stage = next(stage for stage in self.stages if stage[0] == "K4")

            def build_chain(choice):
                candidate_weights = self._uniform_query_weight if uniform_query_weight else weights
                if choice.publication == "pooled":
                    from flashinfer.experimental.attn_scores.prims_ts.attn_score_prefill import (
                        build_pooled_prefill_candidate,
                    )
                    from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
                        pooled_prefill_config,
                    )
                    from .pooled_selection import compile_pooled_selector

                    pooled_cfg = (
                        offered_configs[choice]
                        if packed_acc and choice in offered_configs
                        else pooled_prefill_config(
                            choice,
                            heads,
                            128,
                            relu_mode,
                            self.pdl,
                            uniform_query_weight=uniform_query_weight,
                        )
                    )
                    if not prefill_binding.fits_bank_limit(pooled_cfg, max_num_banks):
                        raise TacticRejected("pooled candidate segments exceed max_num_banks")
                    compiled, arguments, cursors = build_pooled_prefill_candidate(
                        self,
                        q,
                        k,
                        candidate_weights,
                        starts,
                        ends,
                        k_scale,
                        _score_ends,
                        pooled_cfg,
                        sms,
                        kv_per_work_item=choice.kv_per_work_item,
                        packed_kv_origin=bool(policy.get("packed_windows")),
                    )
                    self._candidate_configs[choice] = self._candidate_config
                    selected = compile_pooled_selector(
                        top_k,
                        qtile,
                        pooled_cfg.num_count_segments,
                        pdl=self.pdl,
                        offsets32=select_args[0].numel() < 2**31,
                        arena_cols=select_args[0].shape[1],
                        **(
                            {"score_dtype": _token_score_buffers[0].dtype}
                            if self.emits_scores
                            else {}
                        ),
                    )
                    if self.emits_scores:
                        selected = bind_selector_scores(selected, 5)
                    selection_args = (
                        select_args[0],
                        cursors,
                        self.counts,
                        starts,
                        ends,
                        self.output,
                        self.thresholds,
                        self.upper_samples,
                        self.recovery_queue,
                    )
                else:
                    offered_cfg = offered_configs.get(choice)
                    raster = offered_cfg if choice.split_kv == "auto" else None
                    resolved = (
                        offered_cfg
                        if packed_acc or (offered_cfg is not None and offered_cfg.ctas_per_sm == 2)
                        else raster
                        or (
                            prefill_mixed_incumbent(
                                offered_cfg,
                                cfg,
                                choice.kv_per_work_item,
                                incumbent_work_item,
                            )
                            if offered_cfg is not None
                            else None
                        )
                    )
                    tactic = choice.tactic
                    if choice.epi_wg_kv > 1:
                        tactic = replace(
                            tactic, epi_wg_kv=choice.epi_wg_kv, store_warpgroup=False
                        )
                    compiled, arguments = build_prefill_candidate(
                        self,
                        q,
                        k,
                        candidate_weights,
                        starts,
                        ends,
                        k_scale,
                        _score_ends,
                        relu_mode,
                        sms,
                        split_kv=choice.split_kv,
                        tactic=tactic,
                        kv_per_work_item=choice.kv_per_work_item,
                        packed_kv_origin=bool(policy.get("packed_windows")),
                        resolved_config=resolved,
                        expected_config=offered_cfg,
                        uniform_query_weight=uniform_query_weight,
                    )
                    self._candidate_configs[choice] = self._candidate_config
                    selection_args = (arguments[3], *select_args[1:])
                    selected, selection_args = make_selector(
                        choice.selector_kv_parts, choice.split_kv, selection_args, raster
                    )
                    if self.emits_scores:
                        selected = bind_selector_scores(selected, 4)
                return [
                    (
                        "K2",
                        KernelLaunch(compiled, testing.JitArguments(*arguments), dense),
                    ),
                    (
                        "K3",
                        KernelLaunch(
                            selected,
                            testing.JitArguments(*selection_args),
                            self.output,
                        ),
                    ),
                    recovery_stage,
                    *sort_stages,
                ]

            self._candidate_build = build_chain
            if pooled_override is not None:
                from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
                    CandidatePlan,
                )

                if deterministic:
                    raise TacticRejected("deterministic selection needs banked candidates")
                choice = CandidatePlan(
                    epi_wg_kv=pooled_override.epi_wg_kv or 2,
                    publication="pooled",
                    query_columns=pooled_override.tile_q * heads
                    if pooled_override.tile_q is not None
                    else 64,
                    split_kv=candidate_split_kv,
                    tactic=replace(pooled_override, epi_wg_kv=None),
                )
                if choice.partitions > self.max_partitions:
                    raise TacticRejected("forced tactic exceeds max_partitions")
                sampler_stage = next(stage for stage in self.stages if stage[0] == "K1")
                self.stages = [sampler_stage, *build_chain(choice)]
                self._candidate_plan = choice
                self.candidate_split_kv = choice.split_kv
                self.glm_kv_parts = choice.selector_kv_parts
            if cell_choices:
                select_prefill_candidate(self, self._candidate_choices[0])
        self._owners = (tensors, gemm_inputs, filter_inputs, self.upper_samples, dense)

        if sort and not deterministic and not use_banked:
            self.stages.append(self._output_sort_stage(n, _token_score_buffers))

    def _append_output_sort(self, capacity, score_buffers):
        self.stages.append(self._output_sort_stage(capacity, score_buffers))

    def _raster_candidates(self, rows, width):
        """Return a [rows, width] int64 raster arena view, allocating on first bind."""
        words = rows * width
        if words <= self._candidate_arena.numel():
            return self._candidate_arena[:words].view(rows, width)
        # Store in the shared workspace dict so shallow-copied pool bindings
        # reuse one raster arena per layout template and release it on clear_pools().
        arena = self.workspace.get("raster_arena")
        if arena is None or arena.numel() < words:
            arena = self._candidate_arena.new_empty((words,))
            self.workspace["raster_arena"] = arena
        return arena[:words].view(rows, width)

    def _raster_plan(self, cfg):
        """Raster table and writer offsets of a balanced config's tile geometry."""
        from flashinfer.experimental.attn_scores.prims_ts import (
            attn_score_prefill_binding as prefill_binding,
        )

        key = prefill_binding.raster_geometry(cfg)
        plan = self._raster_plans.get(key)
        if plan is None:
            table = self._raster_planner(cfg)
            capacity = prefill_binding.raster_capacity(
                cfg, self.top_k, self._max_candidates
            )
            new = self._candidate_raster.new_tensor
            plan = self._raster_plans[key] = (
                new(table),
                new(prefill_binding.raster_offsets(cfg, table, capacity)),
            )
        return plan

    def _output_sort_stage(self, capacity, score_buffers):
        from .deterministic import compile_output_sort

        words = (capacity + 8191) // 8192 if capacity <= 65536 else 0
        args = (
            (self.output,) if score_buffers is None else (self.output, score_buffers[0])
        )
        fn = compile_output_sort(
            self.output.shape[1],
            words,
            DTYPES[args[1].dtype] if score_buffers is not None else None,
        )
        return ("sort", KernelLaunch(fn, testing.JitArguments(*args), self.output))


    def prepare_live_bounds(self, *args):
        if self.candidate_k_block_ids is not None:
            from .sparse.prepare import prepare_live_bounds

            prepare_live_bounds(self, *args)

    def run(self, candidate_k_block_ids=None, *, _lookup_only=False):
        if candidate_k_block_ids is not None and self.candidate_k_block_ids is None:
            raise ValueError("candidate inputs must be supplied during preparation")
        if self._prims_banked_candidates:
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_prefill import run_prefill_candidate

            return run_prefill_candidate(self, lookup_only=_lookup_only)
        if candidate_k_block_ids is None:
            for _, stage in self.stages:
                stage.run()
        else:
            bound = self.candidate_k_block_ids
            if bound is None:
                raise ValueError("candidate inputs must be supplied during preparation")
            if (
                candidate_k_block_ids.shape != bound.shape
                or candidate_k_block_ids.dtype != bound.dtype
                or candidate_k_block_ids.device != bound.device
                or not candidate_k_block_ids.is_contiguous()
                or candidate_k_block_ids.data_ptr() % 16
            ):
                raise ValueError(
                    "candidate table must match the prepared shape, dtype, device and alignment"
                )
            for _, stage in self.stages:
                stage.run(candidate_k_block_ids)
        return self.output
