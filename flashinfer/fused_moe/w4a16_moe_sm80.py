# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM80 W4A16 MoE for NVFP4 and MXFP4 weights on SM8x: the ``csrc/w4a16_moe_sm80.cu`` loader,
tactic runner and the bodies of the flat trtllm / cutlass MoE APIs that ``core`` delegates to."""

import functools
import torch
from .prepare import W4A16_SM80_TACTICS, _sm80_wide_scales, _w4a16_sm80_geometry
from .shared.validation import resolve_moe_act_sf_layout
from .trtllm_gen_routing import (
    _check_trtllm_gen_routing_supported,
    _max_num_ctas_in_batch_dim,
    get_trtllm_gen_routing_module,
)
from .utils import make_hybrid_bucket_mapper, map_to_hybrid_bucket
from ..autotuner import (
    AutoTuner,
    ConstraintSpec,
    DynamicTensorSpec,
    TunableRunner,
    TuningConfig,
)
from ..jit.fused_moe import gen_w4a16_moe_sm80_module
from ..quantization.nvfp4_quantization_utils import (
    _UNSET,
    env_flag_enabled,
    nvfp4_4over6_cache_key,
    resolve_nvfp4_4over6,
)
from ..tllm_enums import (
    ActivationType,
    DEFAULT_POWLU_M,
    DEFAULT_SITU_BETA,
    DEFAULT_SITU_LINEAR_BETA,
    DEFAULT_SWIGLU_LIMIT,
    RoutingMethodType,
)
from ..utils import device_support_pdl
from dataclasses import dataclass, replace
from typing import Any, List, Optional, Sequence, Tuple
from .core import (
    _check_valid_hidden_size_supports_finalize,
    _infer_trtllm_moe_output_hidden_size,
)


@functools.cache
def _w4a16_moe_sm80_module(
    nvfp4_4over6_config=None,
    disable_fp4_quant_fast_math=False,
    act=None,
    f16=False,
    wide=False,
    *,
    compact=False,
):
    return gen_w4a16_moe_sm80_module(
        nvfp4_4over6_config,
        disable_fp4_quant_fast_math,
        act,
        f16,
        wide=wide,
        compact=compact,
    ).build_and_load()


def _w4a16_sm80_compact_flag(
    packed: torch.Tensor, n: int, k: int, gated: bool, wide: bool = False
) -> bool:
    """Whether ``packed`` holds compact (one U5 byte per 32 weights) or legacy SM80 tiles."""
    if packed.dim() != 2:
        raise ValueError(
            f"On SM8x packed weights must be 2D, got {tuple(packed.shape)}."
        )
    cols = packed.shape[1]
    legacy = _w4a16_sm80_geometry(n, k, gated, wide, compact=False)[3]
    if cols == legacy:
        return False
    compact = _w4a16_sm80_geometry(n, k, gated, wide, compact=True)[3]
    if cols == compact:
        return True
    raise ValueError(
        f"On SM8x packed weights width must be {legacy} (or {compact} compact), "
        f"got {cols} for shape ({n}, {k}, gated={gated})."
    )


@dataclass(frozen=True)
class _Sm80EpilogueExt:
    """``_w4a16_moe_sm80``'s epilogue extensions, run by the ``act`` (``ActivationType``) module:
    GEMM1's activation parameters ``params``, FP32 [E] or [1] (None: ``scalars``), bit i of
    ``params_alpha`` scaling parameter i by alpha1[e]; bias ``bias1`` [E, I] (gated [E, 2I],
    linear then gate) and ``bias2`` [E, H], FP32, BF16 or FP16, times alpha1 / alpha2 if
    ``bias_alpha``; ``lora`` BF16 [tokens * top_k, 2I] (linear then gate) added before the
    activation; ``rw`` [tokens, top_k] GEMM1's output times its routing weight (FP32, BF16 or
    FP16); ``act_out`` BF16 [tokens * top_k, I] receives the activation (before ``rw``); ``up``
    FP32 [E] the gated linear half's own alpha (alpha1 [E, 2]); ``fc2_out`` per token SM100's
    ``fc2_input_out`` as uint8 [entries, I' / 2], [entries, I' / 16] and FP32 [entries] (I' >= I;
    not in the key: the autotuner's runs drop it); ``x_fmt`` 1, 2, 3 an MXFP8, FP8 (its scale in
    alpha1) or MXFP4 ``x`` (uint8) under E8M0 ``x_scale`` per 32, restored by the prep; ``fq`` 1,
    2, 3 GEMM2's input MXFP8, MXFP4 or FP8 (its scale in alpha2) of GEMM1's output times ``fq_inv``
    (FP32 [E], or None), quantized and restored in place; both 4 (with ``per_token_scale``): FP8
    E4M3 as SM90's Humming path, of a 16-bit ``x`` per token (``x_scale`` unread) and of GEMM2's
    input per row, under dynamic scales. ``alpha_den`` FP32 [1] each: alpha1 and alpha2 are
    weights' global scales, the GEMM alphas them over these, divided by the prep each call. Swiglu
    at the default ``scalars`` and Relu2, without tensors, run the base module's GEMM1."""

    act: int
    params: Tuple[Optional[torch.Tensor], ...] = (None, None, None)
    scalars: Tuple[float, float, float] = (1.0, 0.0, float("inf"))
    params_alpha: int = 0
    bias1: Optional[torch.Tensor] = None
    bias2: Optional[torch.Tensor] = None
    bias_alpha: bool = False
    lora: Optional[torch.Tensor] = None
    rw: Optional[torch.Tensor] = None
    act_out: Optional[torch.Tensor] = None
    up: Optional[torch.Tensor] = None
    fc2_out: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    x_fmt: int = 0
    fq: int = 0
    fq_inv: Optional[torch.Tensor] = None
    alpha_den: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def hidden(self, x: torch.Tensor) -> int:  # x's values a row
        return x.shape[1] * (
            2 if x.dtype == torch.uint8 and self.x_fmt in (0, 3) else 1
        )

    def key(self) -> tuple:  # the autotuner's: the modules and what they read
        tensors = (
            *self.params,
            self.bias1,
            self.bias2,
            self.lora,
            self.rw,
            self.act_out,
            self.up,
        )
        return (
            self.act,
            self.x_fmt,
            self.fq,
            *(t is None for t in (*tensors, self.fq_inv)),
        )

    def gemms(self, tokens_x_top_k, w16=(torch.float32, torch.bfloat16)):
        """GEMM1's and GEMM2's extension arguments, None where the base module runs it (``rw``
        in FP32 unless of the ``w16`` types)."""
        a, (alpha, beta, limit) = ActivationType(self.act), self.scalars
        base1 = (a == ActivationType.Relu2) or (
            a in (ActivationType.Swiglu, ActivationType.SwigluBias)
            and (alpha, beta) == (1.0, 0.0)
            and limit >= DEFAULT_SWIGLU_LIMIT
        )
        # the autotuner's inputs at other token counts drop the per-row tensors
        m = tokens_x_top_k
        rows = [t if t is not None and t.numel() == m * t.shape[-1] else None
                for t in (self.lora, self.act_out)]  # fmt: skip
        rw = self.rw if self.rw is not None and self.rw.numel() == m else None
        rw = rw.float() if rw is not None and rw.dtype not in w16 else rw
        tensors = (*self.params, self.bias1, self.lora, self.rw, self.act_out, self.up)
        g1 = (*self.params, *self.scalars, self.params_alpha, self.bias1)
        g1 += (self.bias_alpha, rows[0], rw, rows[1], self.up)
        if base1 and all(t is None for t in tensors):
            g1 = None
        g2 = None
        if self.bias2 is not None:
            g2 = _SM80_NO_EPILOGUE_EXT[:7] + (self.bias2, self.bias_alpha) + (None,) * 4
        return g1, g2


_SM80_NO_EPILOGUE_EXT = (None,) * 3 + (0.0,) * 3 + (0, None, False) + (None,) * 4


# per token: the base tiles 8 to 64
_W4A16_SM80_PER_TOKEN_TACTICS = W4A16_SM80_TACTICS[:4]


def _check_sm80_device(x: torch.Tensor, *given: Any) -> None:
    """As SM100's launchers: every tensor (also in a tuple or list) on the input's device."""
    for v in given:
        for t in v if isinstance(v, (tuple, list)) else (v,):
            if isinstance(t, torch.Tensor) and t.device != x.device:
                raise ValueError(
                    "On SM8x the MoE's tensors must be on the input's device."
                )


def _w4a16_moe_sm80(
    x, topk_ids, topk_weights, r1, alpha1, r2, alpha2, out, intermediate_size, gated,
    tactic=-1, x_scale=None, fc2_scale=None, fc2_den=None, slot_experts=None,
    per_token_scale=None, sf_swizzled=False, nvfp4_4over6_config=None,
    disable_fp4_quant_fast_math=False, ext=None, wide=False,
) -> torch.Tensor:  # fmt: skip
    """SM80 W4A16 MoE for NVFP4 weights on SM8x (prep routing, GEMM1 with the activation, GEMM2
    and the top-k sum) at ``tactic`` of ``W4A16_SM80_TACTICS`` (-1: row tile 64). ``x``: BF16 or
    FP16 (an FP16 module end to end) [tokens, K], or
    NVFP4 codes [tokens, K / 2] with ``x_scale`` their E4M3 block scales as uint8 (linear
    [tokens, >= K / 16], or 128x4 ``sf_swizzled``), restored by the prep; per token (ReLU2) the
    codes' ``per_token_scale`` (FP32 [tokens]). With 16-bit ``x`` and ``x_scale`` (W4A4, its FP32
    global scale [1], or [E]: each (token, k) under its expert's) the prep quantizes it to NVFP4
    and restores it, per token writing ``per_token_scale``. GEMM1 quantizes its output to NVFP4 under ``fc2_scale`` (over
    ``fc2_den``), each [1] or [E]; per token row by row under ``fc2_den`` (FP32 [1], the base
    inverse scale; None: the recipe's), GEMM2 dequantizing by ``fc2_scale`` ([1] or [E], or
    None). ``alpha1``/``alpha2``: FP32 [E] (gated ``alpha1`` also [E, 2], linear then gate). Ids outside [0, E) are skipped; with
    ``slot_experts`` they are slots, ``slot_experts[slot]`` their experts. ``out``: the top-k sum
    [tokens, K], or None to return GEMM2's rows [tokens * top_k, K] in (token, k) order. The
    NVFP4 activation quantizers run the 4over6 ``nvfp4_4over6_config`` (or the standard one),
    without fast math if ``disable_fp4_quant_fast_math``. ``ext``: a ``_Sm80EpilogueExt``.
    ``wide``: ``r1`` and ``r2`` hold BF16-exponent block scales (``prepare_sm80_mxfp4_weights``),
    for BF16 only."""
    _check_sm80_device(
        x, topk_ids, topk_weights, r1, alpha1, r2, alpha2, out, x_scale, fc2_scale,
        fc2_den, slot_experts, per_token_scale, *(vars(ext).values() if ext else ()),
    )  # fmt: skip
    if x.dim() != 2:  # before its sizes are read
        raise ValueError(f"On SM8x the MoE's input is 2D, got {tuple(x.shape)}.")
    pt = per_token_scale is not None
    tactics = _W4A16_SM80_PER_TOKEN_TACTICS if pt else W4A16_SM80_TACTICS
    tactic = W4A16_SM80_TACTICS[3] if tactic in (None, -1) else tuple(tactic)
    if tactic not in tactics:
        raise ValueError(f"On SM8x the tactic is one of {tactics}, got {tactic}.")
    row_tile, gemm1, gemm2 = tactic
    dq = x_scale is not None  # the prep restores NVFP4 input into the 16-bit type
    codes, finalize = x.dtype == torch.uint8, out is not None
    xf = 0 if ext is None else ext.x_fmt
    tokens, hidden = x.shape[0], (ext or _Sm80EpilogueExt(0)).hidden(x)
    num_experts, top_k, m = r1.shape[0], topk_ids.shape[1], topk_ids.numel()
    routed = tokens, top_k
    if (topk_ids.shape, topk_weights.shape) != (routed,) * 2 or not (
        topk_weights.is_floating_point()
    ):  # also unfinalized, which return them
        raise ValueError("Routing ids and float weights must be [num_tokens, top_k].")
    xt = out.dtype if codes and finalize else torch.bfloat16 if codes else x.dtype
    if xt not in (torch.bfloat16, torch.float16) or (finalize and out.dtype != xt):
        raise ValueError(f"On SM8x the MoE runs BF16 or FP16 throughout, got {x.dtype} in, "
                         f"{None if out is None else out.dtype} out.")  # fmt: skip
    y = None if finalize else x.new_empty(m, hidden, dtype=xt)
    w16 = (torch.float32, xt)  # 16-bit weights of the other type: FP32, exactly
    if finalize and topk_weights.dtype not in w16:
        topk_weights = topk_weights.float()
    if tokens == 0:
        return out if finalize else y
    if alpha1.numel() == 2 * num_experts:  # [E, 2]: linear then gate half (w1's rows)
        if not gated:
            raise ValueError("alpha1 [E, 2] takes a gated activation.")
        # each half its own alpha, over alpha_den as the prep divides the gate's
        den1 = None if ext is None or ext.alpha_den is None else ext.alpha_den[0]
        up = alpha1[:, 0].contiguous() if den1 is None else alpha1[:, 0] / den1
        alpha1 = alpha1[:, 1].contiguous()
        ext = replace(ext or _Sm80EpilogueExt(ActivationType.Swiglu), up=up)
    # 16-bit input under per-expert global scales: quantized per entry, GEMM1 reading entry rows
    pe = dq and not codes and not xf and x_scale.numel() > 1
    # the prep's slots: R < 64
    if slot_experts is not None and (row_tile >= 64 or not dq or pe):
        topk_ids = slot_experts.index_select(0, topk_ids.view(-1)).view_as(topk_ids)
        slot_experts = None
    inter = intermediate_size
    rows1 = inter * (2 if gated else 1)
    n1 = _w4a16_sm80_geometry(rows1, hidden, gated)[0]
    n2 = _w4a16_sm80_geometry(hidden, inter, False)[0]
    c1 = _w4a16_sm80_compact_flag(r1, rows1, hidden, gated, wide)
    c2 = _w4a16_sm80_compact_flag(r2, hidden, inter, False, wide)
    max_blocks = (m + (row_tile - 1) * min(num_experts, m)) // row_tile
    rows = max_blocks * row_tile
    den = None if ext is None else ext.alpha_den
    # Per token GEMM2's row scales first (8 B aligned); the prep's GEMM alphas last.
    ints = (rows,) * pt + (1 + 2 * max_blocks, rows, (-(-m // 2048) + 1) * num_experts)
    ints += (2 * num_experts * (den is not None),)
    # The GEMM scratch from a 256 B boundary (its tiles on whole 128 B lines), then the restored x.
    start = -(-sum(ints) // 64) * 256
    xrows = m if pe else tokens
    sizes = (rows * inter,) + (m * hidden,) * finalize + (xrows * hidden,) * dq
    ws = x.new_empty(start + 2 * sum(sizes), dtype=torch.uint8)
    *row_scales, meta, rowmap, workspace, alphas = (
        ws[: 4 * sum(ints)].view(torch.int32).split(ints)
    )
    num = None
    if den is not None:  # the prep's, from the scales as a CUDA graph replays
        num, alphas = (alpha1, alpha2), alphas.view(torch.float32)
        alpha1, alpha2 = alphas.split(num_experts)
    blocked, *rest = ws[start:].view(xt).split(sizes)
    y = rest.pop(0).view(m, hidden) if finalize else y
    act = rest[0].view(xrows, hidden) if dq else x
    f16 = xt == torch.float16
    if wide and f16:
        raise ValueError(
            "On SM8x FP16 activations take at most 30 binades of block scales per expert; these "
            "packed weights hold more (prepare_sm80_mxfp4_weights): use BF16."
        )
    module = _w4a16_moe_sm80_module(
        nvfp4_4over6_config, disable_fp4_quant_fast_math, None, f16, wide, compact=c1
    )
    xa = None if ext is None else int(ext.act)  # the extension module's activation
    m1 = module
    m2 = (
        module
        if c2 == c1
        else _w4a16_moe_sm80_module(
            nvfp4_4over6_config,
            disable_fp4_quant_fast_math,
            None,
            f16,
            wide,
            compact=c2,
        )
    )
    e1 = e2 = _SM80_NO_EPILOGUE_EXT
    g1, g2 = (None, None) if ext is None else ext.gemms(m, w16)
    if g1 is not None:
        m1, e1 = (
            _w4a16_moe_sm80_module(
                nvfp4_4over6_config,
                disable_fp4_quant_fast_math,
                xa,
                f16,
                wide,
                compact=c1,
            ),
            g1,
        )
    if g2 is not None:
        m2, e2 = (
            _w4a16_moe_sm80_module(
                nvfp4_4over6_config,
                disable_fp4_quant_fast_math,
                xa,
                f16,
                wide,
                compact=c2,
            ),
            g2,
        )
    if pt and (not codes or ext is not None and ext.fc2_out is not None):
        # The prep (per_token_scale) or row_quant (fc2_out) writes the caller's tensors before
        # the GEMMs check theirs: those checks first.
        e = ext or _Sm80EpilogueExt(0)
        if inter % (32 if e.fq else 16) or inter > 16384:  # row_mx's, row_quant's
            raise ValueError(
                "On SM8x per token the intermediate size is a multiple of 16 (an MX or "
                "FP8 GEMM2 input: 32) of at most 16384."
            )
        scales: List[Tuple[Optional[torch.Tensor], Tuple[int, ...]]] = [
            (fc2_scale, (1, num_experts)), (fc2_den, (1,)),
            *((t, (1, num_experts)) for t in e.params),
        ]  # fmt: skip
        # per expert, GEMM1's (gated: both halves) and GEMM2's output rows
        bias = [(e.bias1, inter * (2 if gated else 1)), (e.bias2, hidden)]
        given = [r1, r2, alpha1, alpha2, *(t for t, _ in scales), *(t for t, _ in bias)]
        given += [out, topk_weights] if finalize else []
        bt = (torch.float32, torch.bfloat16, torch.float16)  # the biases'
        if (
            any(t is not None and not t.is_contiguous() for t in given)
            or any(t is not None and (t.dtype != torch.float32 or t.numel() not in n)
                   for t, n in scales)
            or any(t is not None and (t.dtype not in bt or t.numel() != num_experts * n)
                   for t, n in bias)
            or r1.data_ptr() % 16 or r2.data_ptr() % 16 or per_token_scale.data_ptr() % 4
            or finalize and (out.dim() != 2 or out.shape[1] != hidden or out.data_ptr() % 16)
        ):  # fmt: skip
            raise ValueError(
                "On SM8x per token the SM80 kernels' tensors are contiguous: the scales FP32 "
                "[1] or [num_experts] (fc2_den [1]), the biases FP32, BF16 or FP16 [num_experts, "
                "N], the packed weights and output 16 B and per_token_scale 4 B aligned, the "
                "output [num_tokens, hidden]."
            )
    # MX inputs: the extension module's prep
    (
        _w4a16_moe_sm80_module(
            nvfp4_4over6_config, disable_fp4_quant_fast_math, xa, f16, wide, compact=c1
        )
        if xf
        else module
    ).prep(
        topk_ids, meta, rowmap, workspace, num_experts, row_tile, max_blocks,
        x if dq else None, x_scale, act if dq else None, sf_swizzled, slot_experts,
        None if codes else per_token_scale, xf,
        *((None,) * 5 if num is None else (alphas, *num, *den)),
    )  # fmt: skip
    blocked = blocked.view(rows, inter)
    # per token: GEMM2's scales by row_quant
    fq = (None, None) if pt else (fc2_scale, fc2_den)
    m1.gemm(
        r1, alpha1, act, meta, rowmap, blocked, row_tile, 1 if gated else 2,
        1 if pe else top_k, n1, hidden, inter, max_blocks, gemm1, *fq, None, None, None, None,
        per_token_scale, 0, *e1,
    )  # fmt: skip
    rs2 = row_scales[0].view(torch.float32) if pt else None
    if ext is not None and ext.fq:  # GEMM2's MX or FP8 input, in place
        f4 = ext.fq == 4  # FP8 per row: rs2 alpha2 over the row's quant scale
        _w4a16_moe_sm80_module(
            nvfp4_4over6_config, disable_fp4_quant_fast_math, xa, f16, wide, compact=c1
        ).row_mx(
            blocked, meta, row_tile, max_blocks, ext.fq, alpha2 if f4 else ext.fq_inv,
            rs2 if f4 else None,
        )  # fmt: skip
    elif pt:  # with fc2_out the rows also go there, by rowmap's entries
        fo = None if ext is None else ext.fc2_out
        rq = (
            module
            if fo is None
            else _w4a16_moe_sm80_module(
                nvfp4_4over6_config,
                disable_fp4_quant_fast_math,
                xa,
                f16,
                wide,
                compact=c1,
            )
        )
        rq.row_quant(
            blocked, meta, alpha2, fc2_scale, rs2, row_tile, max_blocks, fc2_den,
            *((None,) * 4 if fo is None else (rowmap, *fo)),
        )  # fmt: skip
    # GEMM2 also writes out, the top-k sum of y (decode at row tile 8: in its last CTAs).
    fin = (topk_weights, topk_ids, out, workspace) if finalize else (None,) * 4
    m2.gemm(
        r2, alpha2, blocked, meta, rowmap, y, row_tile, 0, top_k, n2, inter, hidden, max_blocks,
        gemm2, None, None, *fin, rs2, num_experts if slot_experts is None else slot_experts.numel(),
        *e2,
    )  # fmt: skip
    return out if finalize else y


def _w4a16_moe_sm80_tuning(
    num_experts: int,
    num_tokens: int,
    tune_max_num_tokens: int,
    inputs: Sequence[Optional[torch.Tensor]] = (),
    sf_swizzled: bool = False,
    x_fmt: int = 0,
) -> TuningConfig:
    """Tuning of ``_w4a16_moe_sm80``'s ``inputs`` at ``num_tokens``' bucket: seeded BF16 input
    (or E2M1 codes with E4M3 scales in [2^-1, 2^2)), expert ids (or each (token, k) its own slot of
    ascending slot experts) and softmaxed weights, and the written outputs, at a cold L2."""

    def seeded(fn, *args):
        def init(shape, dtype, device):
            generator = torch.Generator(device).manual_seed(515)
            return fn(*args, shape, dtype=dtype, device=device, generator=generator)

        return init

    def empty(shape, dtype, device):
        return torch.empty(shape, dtype=dtype, device=device)

    def given(i):
        return len(inputs) > i and inputs[i] is not None

    codes, slots = given(0) and inputs[0].dtype == torch.uint8, given(11)
    randn = seeded(torch.randn)
    dynamic = [0, 1, 2] + [7] * given(7) + [8] * (codes and not sf_swizzled)
    dynamic += [11] * slots + [12] * given(12)
    initializers = [
        (0, seeded(torch.randint, 0, 256) if codes else randn),
        (1, seeded(torch.randint, 0, num_experts)),
        (2, lambda *args: randn(*args).softmax(-1)),
    ]
    initializers += [(7, empty)] * given(7)  # written
    if given(12):  # per token: read with codes, else written
        initializers.append((12, seeded(torch.rand) if codes else empty))
    if codes:  # the scales by their bytes: FP8 has no random fill
        scales = seeded(torch.randint, 48, 72)
        initializers.append(
            (8, lambda s, dtype, d: scales(s, torch.uint8, d).view(dtype))
        )
    constraints = []
    if codes and sf_swizzled:  # 128x4 tiles over [tokens, K / 16] (MX: K / 32)
        # x's bytes per 4 scales: NVFP4 32, MXFP8 128, MXFP4 64
        per = {1: 128, 3: 64}.get(x_fmt, 32)
        constraints.append(
            ConstraintSpec(
                8, 0, lambda s: -(-s[0][0] // 128) * 128 * -(-s[0][1] // per) * 4
            )
        )
    if slots:  # a slot per (token, k)
        constraints.append(ConstraintSpec(11, 0, lambda s: s[1][0] * s[1][1]))

    def slot_routing(tensors):
        ids, lut = tensors[1], tensors[11]
        generator = torch.Generator(ids.device).manual_seed(515)
        perm = torch.randperm(ids.numel(), generator=generator, device=ids.device)
        tensors[1] = perm.to(ids.dtype).view_as(ids)
        experts = torch.randint(
            0, num_experts, (ids.numel(),), generator=generator, device=ids.device
        )
        tensors[11] = experts.sort().values.to(lut.dtype)
        return tensors

    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                tuple(dynamic),
                (0,) * len(dynamic),
                (map_to_hybrid_bucket(num_tokens, tune_max_num_tokens),),
                make_hybrid_bucket_mapper(tune_max_num_tokens),
            ),
        ),
        constraint_specs=tuple(constraints),
        tensor_initializers=tuple(initializers),
        inputs_pre_hook=slot_routing if slots else None,
        use_cold_l2_cache=True,
    )


class _W4A16Sm80Runner(TunableRunner):
    """``_w4a16_moe_sm80`` for the flat MoE APIs on SM8x."""

    def __init__(
        self, intermediate_size, gated, sf_swizzled=False, nvfp4_4over6_config=None,
        disable_fp4_quant_fast_math=False, ext=None, wide=False,
    ):  # fmt: skip
        self.intermediate_size, self.gated, self.ext = intermediate_size, gated, ext
        self.wide = wide  # the packed weights' block-scale encoding
        self.sf_swizzled, self.nvfp4_4over6_config, self.disable_fp4_quant_fast_math = (
            sf_swizzled,
            nvfp4_4over6_config,
            disable_fp4_quant_fast_math,
        )

    def __hash__(self) -> int:  # the extension's tensors are per call: its key instead
        ext = None if self.ext is None else (self.ext.key(), self.ext.scalars)
        nvfp4_4over6_key = nvfp4_4over6_cache_key(self.nvfp4_4over6_config)
        return hash(
            (
                self.intermediate_size,
                self.gated,
                self.sf_swizzled,
                nvfp4_4over6_key,
                self.disable_fp4_quant_fast_math,
                ext,
                self.wide,
            )
        )

    def get_cache_key_extras(self, inputs) -> tuple:  # a module each
        ext = None if self.ext is None else self.ext.key()
        out = None if inputs[7] is None else inputs[7].dtype
        # per expert: the prep's rows per entry
        a1 = inputs[8] if len(inputs) > 8 else None
        pe = a1 is not None and a1.dtype == torch.float32 and a1.numel() > 1
        return (
            nvfp4_4over6_cache_key(self.nvfp4_4over6_config),
            self.disable_fp4_quant_fast_math,
            ext,
            inputs[0].dtype,
            out,
            pe,
            inputs[3].shape[1],
            inputs[5].shape[1],
            self.wide,
        )

    def get_valid_tactics(self, inputs, profile) -> List[Tuple[int, int, int]]:
        per_token = len(inputs) > 12 and inputs[12] is not None
        return list(_W4A16_SM80_PER_TOKEN_TACTICS if per_token else W4A16_SM80_TACTICS)

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        return _w4a16_moe_sm80(
            *inputs[:8], self.intermediate_size, self.gated, tactic, *inputs[8:],
            sf_swizzled=self.sf_swizzled, nvfp4_4over6_config=self.nvfp4_4over6_config,
            disable_fp4_quant_fast_math=self.disable_fp4_quant_fast_math, ext=self.ext,
            wide=self.wide,
        )  # fmt: skip


def _sm80_moe(
    inputs,
    intermediate_size,
    gated,
    tune_max_num_tokens,
    tactic=None,
    sf_swizzled=False,
    nvfp4_4over6_config=None,
    ext=None,
    allow_compact=True,
) -> torch.Tensor:
    """The flat APIs' NVFP4 MoE on SM8x on the packed weights of
    ``prepare_sm80_nvfp4_weights``, at ``tactic`` or the AutoTuner's. ``inputs``:
    ``_w4a16_moe_sm80``'s ``x, topk_ids, topk_weights, r1, alpha1, r2, alpha2, out``, then any of
    ``x_scale, fc2_scale, fc2_den, slot_experts, per_token_scale``. With ``x_scale`` (NVFP4
    activations) the quantizers run the 4over6 ``nvfp4_4over6_config``, without fast math under
    FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH (or TRTLLM_...), read each call as on SM100."""
    x, r1, alpha1, r2, alpha2 = (inputs[i] for i in (0, 3, 4, 5, 6))
    experts = r1.shape[0]
    hidden = (ext or _Sm80EpilogueExt(0)).hidden(x)
    rows1 = intermediate_size * (2 if gated else 1)
    wide = allow_compact and _sm80_wide_scales(r1, rows1, hidden, gated)
    legacy = (
        (experts, _w4a16_sm80_geometry(rows1, hidden, gated, wide)[3]),
        (experts, _w4a16_sm80_geometry(hidden, intermediate_size, False, wide)[3]),
    )
    compact = (
        (experts, _w4a16_sm80_geometry(rows1, hidden, gated, wide, compact=True)[3]),
        (
            experts,
            _w4a16_sm80_geometry(hidden, intermediate_size, False, wide, compact=True)[
                3
            ],
        ),
    )
    allowed_r1 = (legacy[0], compact[0]) if allow_compact else (legacy[0],)
    allowed_r2 = (legacy[1], compact[1]) if allow_compact else (legacy[1],)
    if (
        tuple(r1.shape) not in allowed_r1
        or tuple(r2.shape) not in allowed_r2
        or (r1.dtype, r2.dtype) != (torch.uint8, torch.uint8)
        or (alpha1.dtype, alpha2.dtype) != (torch.float32, torch.float32)
        or not (alpha1.numel() == experts or gated and alpha1.shape == (experts, 2))
        or alpha2.numel() != experts
    ):
        layouts = f"{legacy} (or {compact} compact)" if allow_compact else f"{legacy}"
        raise ValueError(
            f"On SM8x the FP4 block scales are the uint8 packed weights {layouts} "
            "of prepare_sm80_nvfp4_weights (or _mxfp4_ for MXFP4) at the valid (unpadded) sizes "
            "and the alphas FP32 [num_experts] (alpha1 gated also [num_experts, 2]), got "
            f"{r1.dtype} {tuple(r1.shape)}, {r2.dtype} {tuple(r2.shape)}, alphas {alpha1.dtype} "
            f"{tuple(alpha1.shape)} and {alpha2.dtype} {tuple(alpha2.shape)}."
        )
    disable_fp4_quant_fast_math = (len(inputs) > 8 and inputs[8] is not None) and any(
        env_flag_enabled(f"{p}_DISABLE_FP4_QUANT_FAST_MATH")
        for p in ("FLASHINFER", "TRTLLM")
    )
    runner = functools.partial(
        _W4A16Sm80Runner,
        intermediate_size,
        gated,
        sf_swizzled,
        nvfp4_4over6_config,
        disable_fp4_quant_fast_math,
        wide=wide,
    )
    if tactic is None:  # the profiles do not write fc2_out
        x_fmt = 0 if ext is None else ext.x_fmt
        tuning = _w4a16_moe_sm80_tuning(
            experts, x.shape[0], tune_max_num_tokens, inputs, sf_swizzled, x_fmt
        )
        tuned = runner(ext if ext is None else replace(ext, fc2_out=None))
        _, tactic = AutoTuner.get().choose_one(
            "flashinfer::w4a16_moe_sm80", [tuned], tuning, inputs
        )
    return runner(ext)(inputs, tactic=tactic)


def _trtllm_routing_sm80(
    routing_logits, routing_bias, routing_method_type, top_k, n_group, topk_group,
    routed_scaling_factor, norm_topk_prob, enable_pdl, num_fused_shared_experts=0, gather=True,
) -> Tuple[torch.Tensor, ...]:  # fmt: skip
    """TRT-LLM routing on SM8x: global ids, BF16 weights, fused shared experts last. As
    ``trtllm_gen_routing``, but one-token tiles make each (token, k)'s permuted slot its own CTA
    tile, so one gather gives its expert; without ``gather``, the slots, weights and each slot's
    expert."""
    method = RoutingMethodType(routing_method_type)
    _check_trtllm_gen_routing_supported(routing_logits, routing_bias, method, top_k)
    device, (tokens, experts) = routing_logits.device, routing_logits.shape
    k, all_experts = (n + num_fused_shared_experts for n in (top_k, experts))
    ctas = _max_num_ctas_in_batch_dim(tokens, k, all_experts, 1)
    i32 = functools.partial(torch.empty, dtype=torch.int32, device=device)
    slots, expert_of_slot = i32(tokens * k), i32(ctas)
    weights = torch.empty((tokens, k), dtype=torch.bfloat16, device=device)
    if tokens:  # the binding takes a token at least; it launches on the current device
        with torch.cuda.device(device):
            get_trtllm_gen_routing_module().trtllm_gen_routing(
                routing_logits, routing_bias, i32(tokens * k), weights, i32(max(2 * all_experts, 512)),
                i32(1), slots, i32(ctas), expert_of_slot, i32(ctas), i32(1), top_k,
                num_fused_shared_experts, n_group or 0, topk_group or 0, 0, experts,
                1.0 if routed_scaling_factor is None else float(routed_scaling_factor), 1, int(method),
                norm_topk_prob, device_support_pdl(device) if enable_pdl is None else enable_pdl,
            )  # fmt: skip
    if not gather:
        return slots.view(tokens, k), weights, expert_of_slot
    return expert_of_slot.index_select(0, slots).view(tokens, k), weights


def _trtllm_fp4_sm80_moe(
    a, ids, weights, slot_experts=None, tactic=None
) -> List[torch.Tensor]:
    """The TRT-LLM FP4 MoE on SM8x on ``prepare_sm80_nvfp4_weights`` (or ``_mxfp4_``) packed weights
    in the weight-scale slots; ``a``: the arguments of ``trtllm_fp4_block_scale_(routed_)moe``, with
    global expert ``ids`` and ``weights`` (or slots with ``slot_experts``). Hidden states: NVFP4 (linear
    E4M3 scales; per token with ``per_token_scale``), BF16 (quantized as routed under
    ``hidden_states_scale`` FP32 [1]; per token ``per_token_scale`` receives the scales), or with MXFP4
    weights MXFP8 / FP8 per tensor. GEMM1's output is quantized under ``output1_scale_scalar`` (over
    ``output1_scale_gate_scalar`` when gated but SiTU, as on SM100). With NVFP4 activations biases and
    SiTU / SwigluStep limits are in accumulator units as on SM100 (limits in output units with
    ``_out_limits``), with MXFP4 weights in output units. MXFP4 global scales ride in the scalars: ``output1_scale_gate_scalar`` [E] or [E, 2] (linear, then
    gate), a gated ``output1_scale_scalar`` with the gate half's. ``gemm1_lora_delta``: the activation
    (BF16, (token, k) order) is appended to the return list. With valid sizes the packed weights are
    unpadded and the rest padded as on SM100; without them a narrower finalized ``output`` gets the
    leading columns. ``_input_scales`` (``SM80Nvfp4Runner``'s FP32 [1] GEMM1 / GEMM2 input scales): the
    scalars are the weights' global scales, the alphas divided by the prep each call."""
    x, x_scale, pt = a["hidden_states"], a["hidden_states_scale"], a["per_token_scale"]
    dens = a.get("_input_scales")
    s1, s_gate, s2 = (
        a[f"output{i}_scalar"] for i in ("1_scale", "1_scale_gate", "2_scale")
    )
    act, finalize = ActivationType(a["activation_type"]), a["do_finalize"]
    r1, r2 = a["gemm1_weights_scale"], a["gemm2_weights_scale"]
    # SM100's experts: the local ones, then the fused shared
    if "local_num_experts" in a:
        rows = a["local_num_experts"] + a["_nfse"]
        if min(r1.shape[0], r2.shape[0]) < rows:
            raise ValueError(
                f"On SM8x the packed weights hold local_num_experts + num_fused_shared_experts "
                f"({rows}) experts, got {r1.shape[0]} and {r2.shape[0]}."
            )
        r1, r2 = r1[:rows], r2[:rows]
        s1, s_gate, s2 = (
            t if t is None or not t.dim() else t[:rows] for t in (s1, s_gate, s2)
        )
    fp8 = x.dtype == torch.float8_e4m3fn  # MXFP8 (with x_scale) or FP8 per tensor
    codes, w4a4 = x.dtype != torch.bfloat16, x_scale is not None and not fp8
    if codes and x_scale is not None and "hidden_states_scale_layout" in a:  # SM100's
        resolve_moe_act_sf_layout(a["hidden_states_scale_layout"])
    nv = codes and not fp8  # NVFP4 codes
    tokens, hidden = x.shape[0], x.shape[1] * (2 if nv else 1)
    inter, out, fo = (a[n] for n in ("intermediate_size", "output", "fc2_input_out"))
    _check_sm80_device(x, out, fo)  # before they are replaced or written
    # SM100's checks: GEMM2's roundUp(valid, 128) columns within hidden, unfinalized rows as wide
    _infer_trtllm_moe_output_hidden_size(hidden, a["valid_hidden_size"])
    _check_valid_hidden_size_supports_finalize(a["valid_hidden_size"], finalize, hidden)
    vh, vi = a["valid_hidden_size"], a["valid_intermediate_size"]
    hv, iv = hidden if vh is None else vh, inter if vi is None else vi
    gated, top_k = act.is_gated, ids.shape[1]
    bf16_scale = (
        not codes and w4a4 and (x_scale.dtype, x_scale.numel()) == (torch.float32, 1)
    )
    if (
        (w4a4 != (nv or bf16_scale))
        or x.dtype not in (torch.uint8, torch.bfloat16, torch.float8_e4m3fn)
        or (nv and x_scale.dtype not in (torch.float8_e4m3fn, torch.uint8))
        or (fp8 and x_scale is not None and (
            x_scale.element_size() != 1 or x_scale.dtype == torch.bool
        ))
        or (pt is not None and (
            not w4a4 or pt.dtype != torch.float32 or pt.numel() != tokens
            or not pt.is_contiguous()
        ))
        or hv % 16 or iv % 16 or not 0 < iv <= inter or (fp8 and (hv % 32 or iv % 32))
        or (finalize and out is not None and (out.dim() != 2 or out.shape[0] != tokens or not (
            out.shape[1] == hv if vh is not None else 0 < out.shape[1] <= hidden
        )))
        or s_gate is None or s2 is None or ((w4a4 or fp8 and x_scale is None) and s1 is None)
        or a.get("workspace_buffer") is not None or a.get("routing_metadata") is not None
        or any(a.get(f"localized_{k}") is not None for k in ("weights", "streams", "sm_count"))
    ):  # fmt: skip
        raise NotImplementedError(
            "On SM8x TRT-LLM FP4 runs on packed weights: NVFP4 hidden states, BF16 ones (with "
            "an FP32 global scale for NVFP4 activations), per token NVFP4 activations, MXFP8 or "
            "FP8 ones (MXFP4 packed weights), with the GEMM scalars; valid sizes multiples of 16 "
            "(MXFP8 and FP8: 32), the output [num_tokens, valid hidden] (without valid sizes at "
            "most hidden wide: its leading columns); no workspace_buffer, routing_metadata or "
            "localized_* arguments."
        )
    if fo is not None and (  # SM100's checks
        not isinstance(fo, (tuple, list)) or len(fo) != 3
        or pt is None or a.get("_nfse") or inter % 16
        or any(not t.is_contiguous() or t.dim() < 2 or t.shape[0] < tokens
               or t.shape[1] != top_k for t in fo)
        or (fo[0].dtype, fo[0].shape[2:]) != (torch.uint8, (inter // 2,)) or fo[0].data_ptr() % 8
        or fo[1].dtype not in (torch.uint8, torch.float8_e4m3fn)
        or fo[1].shape[2:] != (inter // 16,) or (fo[2].dtype, fo[2].dim()) != (torch.float32, 2)
    ):  # fmt: skip
        raise ValueError(
            "fc2_input_out takes per_token_scale without fused shared experts or routing "
            "metadata, three tensors: uint8 codes [>= num_tokens, top_k, intermediate_size / "
            "2] (8 B aligned), E4M3 or uint8 block scales [..., intermediate_size / 16], FP32 "
            "token scales [>= num_tokens, top_k], contiguous."
        )
    # localized_* (per-domain copies of the weights passed in full) only steer the SM100 kernels.
    if a["local_expert_offset"]:  # local ids; the other ranks' are skipped
        ids = ids - a["local_expert_offset"]
    if codes and x_scale is not None:  # NVFP4's hidden / 16 bytes a token, MXFP8's / 32
        cols = hidden // (16 if nv else 32)
        if x_scale.numel() != tokens * cols:  # SM100 infers the block size from it
            raise ValueError(
                f"On SM8x hidden_states_scale is linear [num_tokens, hidden / "
                f"{16 if nv else 32}], got {tuple(x_scale.shape)}."
            )
        x_scale = x_scale.view(torch.uint8).reshape(tokens, cols)
    if codes:
        x = x.view(torch.uint8)
    if hv < hidden:  # the valid columns
        x = x[:, : hv // 2 if nv else hv].contiguous()
        if codes and x_scale is not None:
            x_scale = x_scale[:, : hv // (16 if nv else 32)].contiguous()
    # GEMM2's input under s1, gated (but SiTU, or with dens) over the gate half's s_gate
    sit = gated and act != ActivationType.Situ and dens is None
    experts = r1.shape[0]
    if s1 is not None and (s1.dim() > 1 or s1.numel() not in (1, experts)):
        raise ValueError(  # SM100's [local_num_experts], or one for all
            f"output1_scale_scalar must be [num_experts] or [1], got {tuple(s1.shape)}."
        )
    inv = None  # FP8 GEMM2 input, per expert
    if fp8 and s1 is not None:
        inv = s1.float().expand(experts)
        inv = (
            inv / s_gate.view(s_gate.shape[0], -1)[:, -1] if sit else inv
        ).contiguous()
    if fp8 and x_scale is None:  # per tensor: the codes stand in for the unread scales
        x_scale = x

    def valid(t, v, halves=1):  # the leading v columns of each half of t's rows
        n = 0 if t is None else t.shape[-1] // halves
        if n in (0, v):
            return t
        return t.unflatten(-1, (halves, n))[..., :v].flatten(-2).contiguous()

    # SM100's narrower output without valid sizes: the leading columns of the full width
    narrow = out if finalize and out is not None and out.shape[1] < hv else None
    if finalize and (out is None or narrow is not None):
        out = x.new_empty(
            tokens, hv, dtype=torch.bfloat16 if narrow is None else narrow.dtype
        )
    inf, g = float("inf"), 2 if gated else 1
    lora, act_out = a.get("gemm1_lora_delta"), None
    if lora is not None:  # the routed slots: fused shared experts last, no delta
        nfse = a.get("_nfse") or 0
        shape = (tokens, top_k - nfse, 2 * inter)  # as SM100's launcher
        if not gated or lora.dtype != torch.bfloat16 or lora.shape != shape:
            raise ValueError(  # on SM8x GEMM1's gated epilogue adds it
                "gemm1_lora_delta takes a gated activation, BF16 [num_tokens, top_k, 2 * "
                "intermediate_size]."
            )
        lora = torch.nn.functional.pad(lora, (0, 0, 0, nfse))
        lora = valid(lora.flatten(0, 1), iv, g)
        act_out = x.new_empty(ids.numel(), iv, dtype=torch.bfloat16)
    # Limits in accumulator units with NVFP4 activations, as SM100's; MoELayer's in output units
    unit = ActivationType.Situ, ActivationType.SwigluStep
    p = {  # per expert, the local ones first as on SM100
        k: a[f"gemm{k}"] if a[f"gemm{k}"] is None else a[f"gemm{k}"][:experts]
        for k in ("1_alpha", "1_beta", "1_clamp_limit", "1_bias", "2_bias")
    }
    p["1_bias"], p["2_bias"] = valid(p["1_bias"], iv, g), valid(p["2_bias"], hv)
    if act in (ActivationType.Geglu, ActivationType.GegluTanh):
        if p["1_clamp_limit"] is not None:
            raise ValueError("On SM8x GeGLU takes no gemm1_clamp_limit.")
    if act == ActivationType.SwigluStep:  # its limit only, as on SM100
        if p["1_alpha"] is not None or p["1_beta"] is not None:
            raise ValueError("SwigluStep takes no gemm1_alpha or gemm1_beta.")
    if fo is not None:  # by (token, k) entry
        fo = (fo[0][:tokens].flatten(0, 1), fo[1][:tokens].view(torch.uint8).flatten(0, 1),
              fo[2][:tokens].view(-1))  # fmt: skip
    ext = _Sm80EpilogueExt(
        act,
        (p["1_alpha"], p["1_beta"], p["1_clamp_limit"]),
        {unit[0]: (1.0, 1.0, inf), unit[1]: (1.0, 0.0, 7.0)}.get(act, (1.0, 0.0, inf)),
        4 if w4a4 and act in unit and not a.get("_out_limits") else 0,
        p["1_bias"],
        p["2_bias"],
        w4a4,
        lora,
        act_out=act_out,
        fc2_out=fo,
        x_fmt=(2 if x_scale is x else 1) if fp8 else 0,
        fq=(3 if x_scale is x else 1) if fp8 else 0,
        fq_inv=inv,
        alpha_den=dens,
    )
    inputs = [x, ids, weights, r1, s_gate, r2, s2, out if finalize else None]
    if w4a4:  # NVFP4 GEMM2 input under s1, gated but SiTU over s_gate
        den = s_gate if sit else None
        if pt is not None:  # rows per token, GEMM2 dequantizing by s1 over s_gate
            s1 = s1 if den is None else s1 / den.view(experts, -1)[:, -1]
        inputs += [x_scale, s1, None if pt is not None else den]
    else:
        inputs += [x_scale if fp8 else None, None, None]
    # 4over6 requantizes per token only, as on SM100.
    nvfp4_4over6_config = (
        None if pt is None else resolve_nvfp4_4over6(a["nvfp4_4over6"])
    )
    y = _sm80_moe(
        inputs + [slot_experts, pt],
        iv,
        gated,
        a["tune_max_num_tokens"],
        tactic,
        nvfp4_4over6_config=nvfp4_4over6_config,
        ext=ext,
        allow_compact=not nv,
    )
    if (
        fo is not None
        and (
            experts < a["num_experts"] or a.get("routing_logits") is None or iv < inter
        )
    ):  # once the call ran, what the SM80 kernels skip zero as on SM100: the other experts'
        # entries and the padded columns
        e = ids if slot_experts is None else slot_experts.index_select(0, ids.view(-1))
        skip = ((e < 0) | (e >= experts)).view(-1, 1)
        for t, n in zip((*fo[:2], fo[2][:, None]), (iv // 2, iv // 16, 1), strict=True):
            t[:, n:].zero_()
            t[:, :n].masked_fill_(skip, 0)
    pad = torch.nn.functional.pad  # to the padded widths, as on SM100
    y = y if finalize or hv == hidden else pad(y, (0, hidden - hv))
    act_out = (
        act_out if act_out is None or iv == inter else pad(act_out, (0, inter - iv))
    )
    out = out if narrow is None else narrow.copy_(out[:, : narrow.shape[1]])
    res = [out] if finalize else [y, weights]
    if lora is not None or not finalize:
        # (token, k) order: each (token, k) its own row, -1 on other ranks' experts.
        rows = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
        res.append(torch.where(((ids >= 0) & (ids < experts)).view(-1), rows, -1))
    return res + ([act_out] if lora is not None else [])


def _cutlass_fused_moe_sm80(a):
    activation_type = a["activation_type"]
    cluster_size = a["cluster_size"]
    enable_alltoall = a["enable_alltoall"]
    ep_rank = a["ep_rank"]
    ep_size = a["ep_size"]
    fc1_expert_biases = a["fc1_expert_biases"]
    fc1_expert_weights = a["fc1_expert_weights"]
    fc2_expert_biases = a["fc2_expert_biases"]
    fc2_expert_weights = a["fc2_expert_weights"]
    input = a["input"]
    input_sf = a["input_sf"]
    is_nvfp4 = a["is_nvfp4"]
    nvfp4_4over6 = a["nvfp4_4over6"]
    output = a["output"]
    output_dtype = a["output_dtype"]
    profile_ids = a["profile_ids"]
    quant_scales = a["quant_scales"]
    resolved_nvfp4_4over6 = a.get("resolved_nvfp4_4over6")  # unbound when _UNSET
    situ_beta = a["situ_beta"]
    situ_linear_beta = a["situ_linear_beta"]
    swiglu_alpha = a["swiglu_alpha"]
    swiglu_beta = a["swiglu_beta"]
    swiglu_limit = a["swiglu_limit"]
    swizzled_input_sf = a["swizzled_input_sf"]
    token_final_scales = a["token_final_scales"]
    token_selected_experts = a["token_selected_experts"]
    tp_rank = a["tp_rank"]
    tune_max_num_tokens = a["tune_max_num_tokens"]
    use_mxfp8_act_scaling = a["use_mxfp8_act_scaling"]
    use_packed_weights = a["use_packed_weights"]
    use_w4_group_scaling = a["use_w4_group_scaling"]
    use_wfp4afp8_humming = a["use_wfp4afp8_humming"]
    workspace_buffer = a["workspace_buffer"]
    # On SM8x the packed weights come in the block-scale slots (codes included): the weight
    # tensors give only shapes. MXFP4 takes MXFP8, FP8 or 16-bit input, or Humming-style FP8
    # per token and row as on SM90.
    fp8 = input.dtype == torch.float8_e4m3fn
    mxfp4 = not use_packed_weights and (
        (fp8 and fc1_expert_weights.dtype == torch.int64)
        or (use_w4_group_scaling and fc1_expert_weights.dtype == torch.uint8)
    )
    if is_nvfp4 or mxfp4:
        # quant_scales: NVFP4 W4A4 [a1, w1, alpha1, a2, w2, alpha2] (16-bit input quantized as
        # routed, or NVFP4 with input_sf); 16-bit NVFP4 and MXFP4 (MXFP8 or 16-bit input)
        # [w1, alpha1, w2, alpha2], w the packed weights of prepare_sm80_{nvfp4,mxfp4}_weights
        # (MXFP4: global scales in the alphas); FP8 per tensor adds GEMM2's input scale third,
        # Humming-style an unread scalar or [E] there.
        w4a4 = is_nvfp4 and len(quant_scales) == 6
        if (
            not w4a4
            and nvfp4_4over6 is not _UNSET
            and resolved_nvfp4_4over6 is not None
        ):
            raise ValueError(
                "nvfp4_4over6 requires NVFP4 activations; the W4A16 SM80 path "
                "(four quant_scales) quantizes none. Pass None or omit it."
            )
        codes = input_sf is not None
        n = 5 if (fp8 and not use_mxfp8_act_scaling) or use_wfp4afp8_humming else 4
        if (
            len(quant_scales) != (6 if w4a4 else n)
            or output_dtype not in (torch.bfloat16, torch.float16)
            or input.dtype
            != (torch.float8_e4m3fn if fp8 else torch.uint8 if codes else output_dtype)
            or codes
            != (w4a4 and input.dtype == torch.uint8 or fp8 and use_mxfp8_act_scaling)
            or cluster_size != 1
            or workspace_buffer is not None
            or profile_ids is not None
            or a["num_active_tokens"] is not None
            or use_wfp4afp8_humming
            and (
                fp8
                or not mxfp4
                or quant_scales[2].shape not in ((), (fc1_expert_weights.shape[0],))
                or quant_scales[2].dtype != torch.float32
            )
        ):
            raise NotImplementedError(
                "On SM8x FP4 runs on packed weights: NVFP4 with BF16 or FP16 input (or with "
                "input_sf NVFP4), MXFP4 with MXFP8 (input_sf), FP8 per tensor or 16-bit input, and "
                "output of BF16 or FP16 (16-bit input: that type); Humming-style MXFP4 16-bit "
                "input, its third scale FP32, a scalar or [num_experts]"
                "; no workspace_buffer, profile_ids or num_active_tokens."
            )
        act = ActivationType(activation_type)
        if act == ActivationType.InvalidType:  # as CUTLASS's dispatch
            raise ValueError(f"Invalid activation type: {activation_type}")
        situ, inf = act == ActivationType.Situ, float("inf")
        pt8 = (
            fp8 and not codes
        )  # FP8 per tensor: GEMM2's input FP8 under quant_scales[2]
        idx = (1, 2, 4, 5) if w4a4 else (0, 1, 3, 4) if n == 5 else range(4)
        r1, alpha1, r2, alpha2 = (quant_scales[i] for i in idx)
        ext = _Sm80EpilogueExt(
            act,
            (situ_beta, situ_linear_beta, None)
            if situ
            else (None, None, None)  # CUTLASS's GeGLU reads none of them
            if act in (ActivationType.Geglu, ActivationType.GegluTanh)
            else (swiglu_alpha, swiglu_beta, swiglu_limit),
            {
                ActivationType.Situ: (DEFAULT_SITU_BETA, DEFAULT_SITU_LINEAR_BETA, inf),
                ActivationType.SwigluStep: (1.0, 0.0, 7.0),
                ActivationType.PowLU: (DEFAULT_POWLU_M, 0.0, inf),
            }.get(act, (1.0, 0.0, inf)),
            bias1=fc1_expert_biases,
            bias2=fc2_expert_biases if tp_rank == 0 else None,  # rank 0 adds it
            x_fmt=(2 if pt8 else 1) if fp8 else 4 * use_wfp4afp8_humming,
            fq=(3 if pt8 else 1) if fp8 else 4 * use_wfp4afp8_humming,
            fq_inv=quant_scales[2].float().reshape(-1).expand(r1.shape[0]).contiguous()
            if pt8
            else None,
        )
        ids = token_selected_experts
        if ep_rank:  # local ids; the other ranks' are skipped
            ids = ids - ep_rank * r1.shape[0]
        # all-to-all: the rows without a local expert stay as they are, as on SM100
        keep = enable_alltoall and ep_size > 1
        dst = torch.empty_like(output) if keep else output
        x = input.view(torch.uint8) if fp8 else input
        x_sf = input_sf
        if codes and not swizzled_input_sf:
            # NVFP4's K / 16 bytes a token, MXFP8's K / 32: the leading tokens', as SM100 reads
            tokens, cols = input.shape[0], input.shape[1] // (32 if fp8 else 8)
            byte = input_sf.element_size() == 1 and input_sf.dtype != torch.bool
            if not byte or input_sf.numel() < tokens * cols:
                raise ValueError(
                    f"input_sf must hold a byte per linear block scale, {tokens} tokens of "
                    f"{cols} at least; got {input_sf.dtype} {tuple(input_sf.shape)}."
                )
            x_sf = input_sf.view(torch.uint8).reshape(-1)[: tokens * cols]
            x_sf = x_sf.view(tokens, cols)
        inputs = [x, ids, token_final_scales, r1, alpha1, r2, alpha2, dst]
        if w4a4:
            inputs += [x_sf if codes else quant_scales[0], quant_scales[3]]
        elif fp8:  # FP8 per tensor: the codes stand in for the unread scales
            inputs += [x if pt8 else x_sf, None, None]
        elif use_wfp4afp8_humming:  # x stands in for the unread scale
            ts = x.new_empty(x.shape[0], dtype=torch.float32)  # token scales, written
            inputs += [x, None, None, None, ts]
        gated = act.is_gated
        # int64 packs 16 E2M1 codes, uint8 two
        inter = fc2_expert_weights.shape[2] * (
            16 if fc2_expert_weights.dtype == torch.int64 else 2
        )
        # SM100's sizes: fc2's experts and hidden size (the input's), fc1's (gated) rows
        experts = fc2_expert_weights.shape[0]
        if (
            fc1_expert_weights.shape[0] != experts
            or r1.shape[0] != experts
            or fc1_expert_weights.shape[1] != inter * (2 if gated else 1)
            or fc2_expert_weights.shape[1]
            != input.shape[1] * (2 if input.dtype == torch.uint8 else 1)
        ):
            raise ValueError(
                "On SM8x the packed weights hold fc2_expert_weights' experts at its hidden "
                "size (the input's), and fc1_expert_weights the same experts with "
                "intermediate_size rows (gated: twice as many), as SM100 reads them."
            )
        swizzled = codes and swizzled_input_sf
        nvfp4_4over6_config = resolve_nvfp4_4over6(nvfp4_4over6) if w4a4 else None
        _sm80_moe(
            inputs,
            inter,
            gated,
            tune_max_num_tokens,
            None,
            swizzled,
            nvfp4_4over6_config,
            ext,
            allow_compact=mxfp4,
        )
        if keep:
            local = ((ids >= 0) & (ids < r1.shape[0])).any(1, keepdim=True)
            output.copy_(dst.where(local, output))
        return [output]


def _trtllm_fp4_block_scale_sm80(a):
    _nfse = a["_nfse"]
    activation_type = a["activation_type"]
    do_finalize = a["do_finalize"]
    enable_pdl = a["enable_pdl"]
    hidden_states = a["hidden_states"]
    local_expert_offset = a["local_expert_offset"]
    local_num_experts = a["local_num_experts"]
    n_group = a["n_group"]
    norm_topk_prob = a["norm_topk_prob"]
    num_experts = a["num_experts"]
    routed_scaling_factor = a["routed_scaling_factor"]
    routing_bias = a["routing_bias"]
    routing_logits = a["routing_logits"]
    routing_method_type = a["routing_method_type"]
    routing_replay_out = a["routing_replay_out"]
    top_k = a["top_k"]
    topk_group = a["topk_group"]
    if activation_type >= ActivationType.InvalidType:  # TRT-LLM's launcher's range
        raise ValueError(f"Invalid activation type: {activation_type}")
    _check_sm80_device(hidden_states, routing_logits, routing_bias, routing_replay_out)
    if routing_logits.shape != (hidden_states.shape[0], num_experts) or (
        routing_bias is not None
        and (routing_bias.shape, routing_bias.dtype)
        not in (((num_experts,), torch.bfloat16), ((num_experts,), torch.float32))
    ):  # as SM100's launcher
        raise ValueError(
            "routing_logits must be [num_tokens, num_experts], routing_bias BF16 or FP32 "
            "[num_experts]."
        )
    # The SM80 kernels look each slot's expert up as they route, unless the ids are replayed,
    # local to an EP rank (fewer local experts than routed) or returned unfinalized.
    gather = (
        routing_replay_out is not None
        or local_expert_offset
        or local_num_experts != routing_logits.shape[1]
        or not do_finalize
    )
    ids, weights, *slot_experts = _trtllm_routing_sm80(
        routing_logits, routing_bias, routing_method_type, top_k, n_group, topk_group,
        routed_scaling_factor, norm_topk_prob, enable_pdl, _nfse, bool(gather),
    )  # fmt: skip
    res = _trtllm_fp4_sm80_moe(a, ids, weights, *slot_experts)
    if routing_replay_out is not None:  # a call that runs
        routing_replay_out[: ids.shape[0]].copy_(ids[:, :top_k])
    return res


def _trtllm_fp4_block_scale_routed_sm80(a):
    _nfse = a["_nfse"]
    activation_type = a["activation_type"]
    hidden_states = a["hidden_states"]
    num_experts = a["num_experts"]
    top_k = a["top_k"]
    topk_ids_tensor = a["topk_ids_tensor"]
    topk_weights = a["topk_weights"]
    if activation_type >= ActivationType.InvalidType:  # TRT-LLM's launcher's range
        raise ValueError(f"Invalid activation type: {activation_type}")
    ids, weights = topk_ids_tensor, topk_weights
    routed = (hidden_states.shape[0], top_k)
    w16 = (torch.bfloat16, torch.float32)
    if (ids.dtype, ids.shape) != (torch.int32, routed) or not (
        weights is None or weights.dtype in w16 and weights.shape == routed
    ):  # as SM100's launcher, before any output is written
        raise ValueError(
            "topk_ids must be int32 [num_tokens, top_k], topk_weights BF16 or FP32 as wide."
        )
    if weights is None:  # (expert id << 16) | BF16 weight
        weights, ids = ids.view(torch.bfloat16)[..., ::2].contiguous(), ids >> 16
    if _nfse:  # every token to the shared experts, weight 1
        shared = torch.arange(_nfse, device=ids.device)
        shared = (shared + num_experts).to(ids.dtype).expand(ids.shape[0], -1)
        ids = torch.cat((ids, shared), 1)
        weights = torch.cat((weights, torch.ones_like(shared, dtype=weights.dtype)), 1)
    return _trtllm_fp4_sm80_moe(a, ids, weights)


def sm8x_cute_dsl_fused_moe_nvfp4(a):
    """The SM80 body of ``cute_dsl_fused_moe`` (on SM8x)."""
    from ..utils import check_shape_dtype_device
    from .cute_dsl.fused_moe import _check_gemm2_input_scale
    from .cute_dsl.moe_utils import (
        normalize_cute_dsl_moe_activation_type,
        validate_cute_dsl_moe_clamped_relu2_config,
        validate_cute_dsl_moe_situ_config,
        validate_pre_fc2_routing,
    )

    activation_type = a["activation_type"]
    clamped_relu2_limit = a["clamped_relu2_limit"]
    fc2_input_scale = a["fc2_input_scale"]
    local_expert_offset = a["local_expert_offset"]
    localized_weights = a["localized_weights"]
    moe_output = a["moe_output"]
    num_experts = a["num_experts"]
    num_local_experts = a["num_local_experts"]
    nvfp4_4over6 = a["nvfp4_4over6"]
    output_dtype = a["output_dtype"]
    per_token_scale = a["per_token_scale"]
    quant_mode = a["quant_mode"]
    routing_weights_before_fc2 = a["routing_weights_before_fc2"]
    situ_beta = a["situ_beta"]
    situ_linear_beta = a["situ_linear_beta"]
    swap_ab = a["swap_ab"]
    swiglu_alpha = a["swiglu_alpha"]
    swiglu_beta = a["swiglu_beta"]
    swiglu_limit = a["swiglu_limit"]
    tactic = a["tactic"]
    token_final_scales = a["token_final_scales"]
    token_selected_experts = a["token_selected_experts"]
    top_k = a["top_k"]
    w1_alpha = a["w1_alpha"]
    w1_weight_sf = a["w1_weight_sf"]
    w2_alpha = a["w2_alpha"]
    w2_weight = a["w2_weight"]
    w2_weight_sf = a["w2_weight_sf"]
    x = a["x"]
    x_sf = a["x_sf"]
    # On SM8x the packed weights (prepare_sm80_nvfp4_weights; W4A8 prepare_sm80_mxfp4_weights,
    # global scales in the alphas) come in the weight-scale slots: the weights give only shapes.
    # localized_* only steer the SM100 kernels.
    if swap_ab:  # SM100 and SM103 only, as SM100's check below
        from .prepare import _cute_dsl_gated_weight_group_size

        _cute_dsl_gated_weight_group_size(x.device, swap_ab)
    activation, gated = normalize_cute_dsl_moe_activation_type(activation_type)
    validate_cute_dsl_moe_clamped_relu2_config(
        activation, clamped_relu2_limit, x.device
    )
    validate_cute_dsl_moe_situ_config(activation, situ_beta, situ_linear_beta)
    w4a4, pt = quant_mode == "w4a4", per_token_scale is not None
    w4a8 = quant_mode == "w4a8"  # MXFP8 x, GEMM2's input MXFP8 as on SM100
    validate_pre_fc2_routing(
        routing_weights_before_fc2, quant_mode, activation, output_dtype, swap_ab,
        per_token_scale=pt, localized_weights=localized_weights is not None,
    )  # fmt: skip
    x16 = (torch.bfloat16, torch.float16)
    if quant_mode == "w4a16" and (x_sf is not None or fc2_input_scale is not None):
        raise ValueError(  # as on SM100
            "x_sf, fc2_input_scale, and per_token_scale must be None "
            "when quant_mode='w4a16'"
        )
    if (
        quant_mode not in ("w4a4", "w4a16", "w4a8")
        or (x.dtype in x16) == (w4a4 or w4a8)
        or output_dtype not in x16
        or (quant_mode == "w4a16" and x.dtype != output_dtype)
        or (x_sf is None or fc2_input_scale is None) == w4a4
        or (w4a8 and (x.dtype != torch.float8_e4m3fn or x_sf is None))
        or (w4a8 and x_sf.dtype != torch.uint8)
        or (w4a8 and x_sf.shape != (len(x), x.shape[1] // 32))  # as on SM100
        or (w4a4 and x.dtype != torch.uint8)
        or (w4a4 and x_sf.dtype not in (torch.float8_e4m3fn, torch.uint8))
        or (pt and not w4a4)
    ):
        raise NotImplementedError(
            "On SM8x CuTe-DSL MoE runs W4A4, W4A16 and W4A8 on packed weights: BF16 or FP16 "
            "output (the W4A16 input of that type), per token with W4A4."
        )
    if w4a8 and output_dtype is not torch.bfloat16:  # as on SM100
        raise ValueError("MXFP8 activations support only torch.bfloat16 output")
    if w4a8 and token_final_scales.dtype is not torch.float32:  # as on SM100
        raise TypeError("W4A8 token_final_scales must have dtype torch.float32")
    nvfp4_4over6_config = (
        resolve_nvfp4_4over6(nvfp4_4over6) if pt else None
    )  # as on SM100
    if pt and nvfp4_4over6 is not _UNSET:
        _check_gemm2_input_scale(fc2_input_scale, nvfp4_4over6_config)
    shape = (x.shape[0], w2_weight.shape[1])
    if moe_output is None:
        moe_output = x.new_empty(shape, dtype=output_dtype)
    else:
        check_shape_dtype_device(
            moe_output, shape, output_dtype, x.device, "moe_output"
        )
    ids = token_selected_experts
    if ids.shape[1:] != (top_k,):  # the rows and weights: the SM80 kernels' checks
        raise ValueError("token_selected_experts must be [num_tokens, top_k].")
    if local_expert_offset:  # local ids; the other ranks' are skipped
        ids = ids - local_expert_offset
    local = num_experts if num_local_experts is None else num_local_experts
    if {w1_weight_sf.shape[0], w2_weight_sf.shape[0]} != {local}:  # as on SM100
        raise ValueError("num_local_experts must match the expert weights")
    inputs = [x, ids, token_final_scales, w1_weight_sf, w1_alpha]
    inputs += [w2_weight_sf, w2_alpha, moe_output]
    if w4a4:  # per token GEMM2 quantizes its rows under fc2_input_scale
        if x_sf.numel() != x.shape[0] * (x.shape[1] // 8):
            raise ValueError(
                "On SM8x W4A4 x_sf must be linear: [num_tokens, K / 16] E4M3 scales."
            )
        x_sf = x_sf.view(torch.uint8).reshape(x.shape[0], x.shape[1] // 8)
        inputs[0] = x.view(torch.uint8)
        inputs += [x_sf] + ([None, fc2_input_scale] if pt else [fc2_input_scale, None])
        inputs += [None, per_token_scale]
    elif w4a8:  # its E8M0 scales [tokens, K / 32]
        inputs[0] = x.view(torch.uint8)
        inputs += [x_sf, None, None]  # uint8 [tokens, K / 32], checked above
    situ, inf = situ_beta is not None, float("inf")
    rw = token_final_scales if routing_weights_before_fc2 else None
    if rw is not None:  # GEMM1 weights its rows, the top-k sum adds them
        inputs[2] = torch.ones_like(rw)
    ext = _Sm80EpilogueExt(
        ActivationType.Situ if situ else activation,
        (None, None, clamped_relu2_limit),
        (situ_beta, situ_linear_beta or inf, inf)
        if situ
        else (1.0, 0.0, inf)  # GeGLU-tanh reads none of them, as on SM100
        if activation == ActivationType.GegluTanh
        else (swiglu_alpha, swiglu_beta, swiglu_limit),
        rw=rw,
        x_fmt=int(w4a8),
        fq=int(w4a8),
    )
    inter = w2_weight.shape[2] * 2
    return _sm80_moe(
        inputs,
        inter,
        gated,
        8192,
        tactic,
        nvfp4_4over6_config=nvfp4_4over6_config,
        ext=ext,
        allow_compact=not w4a4,
    )
