# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Replicated-input SM120 NVFP4 TP MoE with explicit preparation and tuning."""

from copy import deepcopy
from dataclasses import asdict
import json
from types import SimpleNamespace

import torch
import torch.distributed as dist

from ...api_logging import flashinfer_experimental_api
from ...comm.pcie_ipc_collectives._lifecycle import joint_check
from .config import (
    CE_RING_TP8_FUSED_MIN_TOKENS,
    Sm12xMoETpConfig,
    _canonical_weights,
    _validate_plan,
    ce_ring_min_tokens,
    is_ce_ring_plan,
    plan_row_bands,
    supports_colband_ce,
)


class Sm12xMoETpLayer:
    """Own one ordered-stream TP collective and its warmed token buckets."""

    is_experimental = True

    @flashinfer_experimental_api(feature="Sm12xMoETpLayer")
    def __init__(self, group, config: Sm12xMoETpConfig, weights, *, device=None):
        if not dist.is_initialized():
            if isinstance(config, Sm12xMoETpConfig) and (
                config.input_layout != "replicated"
            ):
                raise NotImplementedError("this release supports replicated input")
            raise RuntimeError(
                "initialize the TP process group before constructing the layer"
            )
        self.group, self.config = group, config
        self.rank, self.world_size = dist.get_rank(group), dist.get_world_size(group)
        self._closed, self._workspace, self._tune_group = False, None, None
        self._plans: dict[int, dict] = {}
        self._buckets: dict[tuple, SimpleNamespace] = {}
        self._fixed_plan = None
        self.device = torch.device("cuda", torch.cuda.current_device())
        error, descriptor, unsupported = None, None, False
        control_device = self.device
        try:
            selected = (
                self.device
                if device is None
                else torch.device("cuda", device)
                if isinstance(device, int)
                else torch.device(device)
            )
            if selected.type != "cuda":
                raise ValueError("device must be CUDA")
            if selected.index is None:
                selected = torch.device("cuda", torch.cuda.current_device())
            with torch.cuda.device(selected):
                control_device = selected
                if not isinstance(config, Sm12xMoETpConfig):
                    raise TypeError("config must be Sm12xMoETpConfig")
                unsupported = config.input_layout != "replicated"
                self._fixed_plan = (
                    None if config.plan is None else _validate_plan(config.plan, config)
                )
                descriptor = asdict(config)
                descriptor["activation"] = {
                    "kind": type(config.activation).__name__,
                    **asdict(config.activation),
                }
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("construct the layer outside CUDA Graph capture")
                if self.world_size not in (2, 4, 8) or self.rank < 0:
                    raise ValueError(
                        "SM120 TP MoE requires a two-, four-, or eight-rank TP group"
                    )
                props = torch.cuda.get_device_properties(selected)
                if (props.major, props.minor) != (12, 0):
                    raise ValueError("SM120 TP MoE requires compute capability 12.0")
                from ...cute_dsl import is_cute_dsl_available
                from ...jit.cpp_ext import get_cuda_version
                from ...fused_moe.runners import _sm12x_nvfp4_activation_kwargs

                if not is_cute_dsl_available() or get_cuda_version().major < 13:
                    raise RuntimeError("SM120 TP MoE requires CuTe DSL and CUDA 13+")
                self.weights = (
                    {} if unsupported else _canonical_weights(weights, config, selected)
                )
                self._activation = _sm12x_nvfp4_activation_kwargs(config.activation)
                self.num_sms = props.multi_processor_count
                self.sm_version = f"sm_{props.major}{props.minor}"
                local_uuid = str(props.uuid)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        with torch.cuda.device(control_device):
            joint_check(
                group,
                self.world_size,
                dict(error=error, config=descriptor),
                "validating construction",
                collective_name="SM120 TP MoE",
            )
        if unsupported:
            raise NotImplementedError("this release supports replicated input")
        self.device = selected
        with torch.cuda.device(self.device):
            self._device_uuids = [None] * self.world_size
            dist.all_gather_object(self._device_uuids, local_uuid, group=group)
            if len(set(self._device_uuids)) != self.world_size:
                raise ValueError("each TP rank must use a distinct physical GPU")
            error = None
            try:
                unit = None
                for key in ("w1_input_global_scale", "w2_input_global_scale"):
                    if self.weights[key] is None:
                        if unit is None:
                            unit = torch.ones(
                                1, dtype=torch.float32, device=self.device
                            )
                        self.weights[key] = unit
                from .kernels.fc2_tp_fusion import Nvfp4Fc2TpFusionWorkspace
                from .kernels.comm import TpCollective
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            self._joint(error, "preparing workspace construction")

            collective = (
                TpCollective.REDUCE_SCATTER
                if config.output_layout == "sharded"
                else TpCollective.ALL_REDUCE
            )
            self._workspace = Nvfp4Fc2TpFusionWorkspace(
                group, config, self.device, collective=collective
            )

    def _check_open(self):
        if self._closed or self._workspace is None:
            raise RuntimeError("SM120 TP MoE layer is closed")

    def _joint(self, error, where, **identity):
        with torch.cuda.device(self.device):
            return joint_check(
                self.group,
                self.world_size,
                dict(error=error, **identity),
                where,
                collective_name="SM120 TP MoE",
            )

    def _default_plan(self, tokens):
        from ...fused_moe.cute_dsl.blackwell_sm12x import moe_fp4_fc1_act_q1 as fc1
        from .kernels.fc2_tp_fusion import _select_fc2_tactic

        cfg = self.config
        tile, gather = fc1.select_tactic(
            total_rows=tokens * cfg.top_k,
            n=cfg.local_intermediate_size,
            k=cfg.hidden_size,
            num_experts=cfg.num_experts,
            num_sms=self.num_sms,
            activation=cfg.activation.type,
        )
        if tokens >= ce_ring_min_tokens(self.world_size) and supports_colband_ce(
            cfg.hidden_size, 4
        ):
            if cfg.output_layout == "replicated" and self.world_size > 2:
                row_bands = (
                    4
                    if tokens >= CE_RING_TP8_FUSED_MIN_TOKENS
                    else (
                        2 if tokens >= (4096 if self.world_size == 8 else 6144) else 1
                    )
                )
                if row_bands > 1 and tokens >= row_bands * self.world_size * 3:
                    mb_tokens = (tokens + row_bands - 1) // row_bands
                    mb_tile, mb_gather = fc1.select_tactic(
                        total_rows=mb_tokens * cfg.top_k,
                        n=cfg.local_intermediate_size,
                        k=cfg.hidden_size,
                        num_experts=cfg.num_experts,
                        num_sms=self.num_sms,
                        activation=cfg.activation.type,
                    )
                    fc1_bm = max(32, mb_tile[0])
                    fc1_bn = mb_tile[1] if mb_tile[0] >= 32 else 128
                    fc2_bm = (
                        128 if (mb_tokens * cfg.top_k) // cfg.num_experts >= 64 else 64
                    )
                    return {
                        "version": 1,
                        "kind": "tp",
                        "fc1": {"tile": [fc1_bm, fc1_bn], "gather": mb_gather},
                        "fc2": {
                            "bm": fc2_bm,
                            "release_columns": cfg.hidden_size,
                            "row_bands": row_bands,
                        },
                    }
            fc1_bm = max(32, tile[0])
            fc1_bn = tile[1] if tile[0] >= 32 else 128
            use_b1 = (
                self.world_size == 8 and tokens < CE_RING_TP8_FUSED_MIN_TOKENS
            ) or (
                cfg.output_layout == "replicated"
                and self.world_size == 4
                and tokens < CE_RING_TP8_FUSED_MIN_TOKENS
                and not (2048 <= tokens < 4096)
            )
            num_bands = 1 if use_b1 else 4
            return {
                "version": 1,
                "kind": "tp",
                "fc1": {"tile": [fc1_bm, fc1_bn], "gather": gather},
                "fc2": {"bm": 128, "release_columns": cfg.hidden_size // num_bands},
            }
        bm, width = _select_fc2_tactic(
            tokens, cfg, self.num_sms, world_size=self.world_size
        )
        return {
            "version": 1,
            "kind": "tp",
            "fc1": {"tile": list(tile[:2]), "gather": gather},
            "fc2": {"bm": bm, "release_columns": width},
        }

    def _plan_key(self, tokens):
        cfg = self.config
        return json.dumps(
            dict(
                version=1,
                tokens=tokens,
                experts=cfg.num_experts,
                hidden=cfg.hidden_size,
                intermediate=cfg.local_intermediate_size,
                top_k=cfg.top_k,
                activation={
                    "kind": type(cfg.activation).__name__,
                    **asdict(cfg.activation),
                },
                pdl=cfg.enable_pdl,
                world=self.world_size,
                uuids=self._device_uuids,
                capacity=cfg.max_total_tokens,
            ),
            sort_keys=True,
            allow_nan=False,
        )

    def _resolve_plan(self, tokens):
        if self._fixed_plan is not None:
            return deepcopy(self._fixed_plan)
        from .tuner import _lookup_plan

        plan = _lookup_plan(self, tokens)
        if plan is not None:
            return _validate_plan(plan, self.config)
        return (
            deepcopy(self._plans[tokens])
            if tokens in self._plans
            else self._default_plan(tokens)
        )

    def _token_count(self, tokens):
        if type(tokens) is not int or not 1 <= tokens <= self.config.max_total_tokens:
            raise ValueError(
                "num_tokens must be within the configured positive capacity"
            )

    def _make_bucket(self, tokens, plan):
        from ...fused_moe.cute_dsl.blackwell_sm12x import moe_fp4_fc1_act_q1 as fc1
        from ...fused_moe.cute_dsl.blackwell_sm12x import (
            moe_fp4_fc2_finalize as fc2_mod,
        )
        from ...fused_moe.cute_dsl.blackwell_sm12x import (
            moe_fp4_q0_route_triton as route,
        )
        from ...fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_epilogue import (
            EpiMethod,
        )
        from ...quantization.fp4_quantization import gen_fp4_quantization_sm120f_module

        cfg = self.config
        tile = (*plan["fc1"]["tile"], 128)
        gather, bm = plan["fc1"]["gather"], plan["fc2"]["bm"]
        row_bands = plan_row_bands(plan)
        key = (tokens, tile, gather, bm, row_bands)
        if key in self._buckets:
            return self._buckets[key]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "warmup this token count and plan before CUDA Graph capture"
            )
        x = torch.zeros(
            (tokens, cfg.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        ids = (
            torch.arange(cfg.top_k, dtype=torch.int32, device=self.device)
            .expand(tokens, -1)
            .contiguous()
        )
        weights = torch.full(
            (tokens, cfg.top_k),
            1.0 / cfg.top_k,
            dtype=torch.float32,
            device=self.device,
        )
        decode = tile[0] == 8
        if row_bands > 1:
            if self.world_size < 4:
                raise ValueError("row_bands > 1 requires TP4 or TP8")
            if tokens < row_bands * self.world_size:
                raise ValueError("tokens too small for requested row_bands")
            base, rem = divmod(tokens, row_bands)
            slices = []
            cur = 0
            for i in range(row_bands):
                ln = base + (1 if i < rem else 0)
                slices.append((cur, cur + ln))
                cur += ln
            max_mb_tokens = max(e - s for s, e in slices)
            metas = {}
            for s, e in slices:
                ln = e - s
                if ln not in metas:
                    if gather:
                        metas[ln] = route.make_nvfp4_route_meta_workspace(
                            ids[:ln],
                            cfg.num_experts,
                            tile_m=tile[0] if decode else None,
                        )
                    else:
                        metas[ln] = route.make_nvfp4_q0_route_workspace(
                            x[:ln], ids[:ln], cfg.num_experts
                        )
            q0 = (
                torch.empty(
                    (max_mb_tokens, cfg.hidden_size // 2),
                    dtype=torch.uint8,
                    device=self.device,
                )
                if gather
                else None
            )
            sf0 = (
                torch.empty(
                    (max_mb_tokens, cfg.hidden_size // 16),
                    dtype=torch.uint8,
                    device=self.device,
                )
                if gather
                else None
            )
            raw = (
                gen_fp4_quantization_sm120f_module().build_and_load()
                if gather
                else None
            )
            fc1_work = (
                route.make_nvfp4_worklist_workspace(
                    max_mb_tokens * cfg.top_k, cfg.num_experts, tile[0], self.device
                )
                if decode and not gather
                else (None, None)
            )
            fc1_op = fc1.CuteDslSm120GroupedNvfp4Fc1ActQ1Op(
                n=cfg.local_intermediate_size,
                k=cfg.hidden_size,
                tile=tile,
                out_dtype=torch.uint8,
                enable_pdl=cfg.enable_pdl,
                gather=gather,
                **dict(self._activation),
            )
            fc2_op = fc2_mod.CuteDslSm120GroupedNvfp4Fc2FinalizeOp(
                cfg.hidden_size,
                cfg.local_intermediate_size,
                (bm, 128, 128),
                EpiMethod.WG_SCATTER,
                cfg.enable_pdl,
            )
            bucket = SimpleNamespace(
                tokens=tokens,
                tile=tile,
                gather=gather,
                row_bands=row_bands,
                slices=tuple(slices),
                max_mb_tokens=max_mb_tokens,
                metas=metas,
                meta=None,
                q0=q0,
                sf0=sf0,
                quantizer=raw,
                fc1_work=fc1_work,
                fc2_work=(None, None),
                fc1_op=fc1_op,
                fc2_op=fc2_op,
                q1=torch.empty(
                    (max_mb_tokens * cfg.top_k, cfg.local_intermediate_size // 2),
                    dtype=torch.uint8,
                    device=self.device,
                ),
                sf1=torch.zeros(
                    fc1.out_sf_shape(
                        max_mb_tokens * cfg.top_k,
                        cfg.local_intermediate_size,
                        cfg.num_experts,
                    ),
                    dtype=torch.uint8,
                    device=self.device,
                ),
                dummy=(x, ids, weights),
            )
            self._buckets[key] = bucket
            return bucket
        if gather:
            meta = route.make_nvfp4_route_meta_workspace(
                ids, cfg.num_experts, tile_m=tile[0] if decode else None
            )
            q0 = torch.empty(
                (tokens, cfg.hidden_size // 2), dtype=torch.uint8, device=self.device
            )
            sf0 = torch.empty(
                (tokens, cfg.hidden_size // 16), dtype=torch.uint8, device=self.device
            )
            raw = gen_fp4_quantization_sm120f_module().build_and_load()
        else:
            meta = route.make_nvfp4_q0_route_workspace(x, ids, cfg.num_experts)
            q0, sf0, raw = meta.q_out, meta.scale_out, None
        ce_ring = is_ce_ring_plan(plan)
        shared_wl = not ce_ring and gather and decode and tile[0] == bm
        if ce_ring:
            fc2_work = (None, None)
        elif shared_wl:
            fc2_work = meta.worklist, meta.workcount
        else:
            fc2_work = route.make_nvfp4_worklist_workspace(
                tokens * cfg.top_k, cfg.num_experts, bm, self.device
            )
        fc1_work = (
            (meta.worklist, meta.workcount)
            if gather and decode
            else route.make_nvfp4_worklist_workspace(
                tokens * cfg.top_k, cfg.num_experts, tile[0], self.device
            )
            if decode
            else (None, None)
        )
        bucket = SimpleNamespace(
            tokens=tokens,
            tile=tile,
            gather=gather,
            meta=meta,
            q0=q0,
            sf0=sf0,
            quantizer=raw,
            fc1_work=fc1_work,
            fc2_work=fc2_work,
            q1=torch.empty(
                (tokens * cfg.top_k, cfg.local_intermediate_size // 2),
                dtype=torch.uint8,
                device=self.device,
            ),
            sf1=torch.zeros(
                fc1.out_sf_shape(
                    tokens * cfg.top_k, cfg.local_intermediate_size, cfg.num_experts
                ),
                dtype=torch.uint8,
                device=self.device,
            ),
            dummy=(x, ids, weights),
        )
        self._buckets[key] = bucket
        return bucket

    def _prefix(self, x, ids, topk_weights, bucket, plan, *, shared_out=None):
        from ...fused_moe.cute_dsl.blackwell_sm12x import moe_fp4_fc1_act_q1 as fc1
        from ...fused_moe.cute_dsl.blackwell_sm12x import (
            moe_fp4_q0_route_triton as route,
        )
        from ...quantization.nvfp4_quantization_utils import nvfp4_4over6_code
        from .kernels import routing

        cfg, weights = self.config, self.weights
        fc1_bm = bucket.tile[0] if bucket.tile[0] == 8 else None
        if is_ce_ring_plan(plan):
            stream = torch.cuda.current_stream(self.device)
            if bucket.gather:
                route.nvfp4_route_meta_triton(
                    ids,
                    topk_weights,
                    cfg.num_experts,
                    workspace=bucket.meta,
                    tile_m=fc1_bm,
                )
                bucket.quantizer.fp4_quantize(
                    x,
                    weights["w1_input_global_scale"],
                    bucket.q0,
                    bucket.sf0,
                    16,
                    False,
                    False,
                    False,
                    False,
                    cfg.enable_pdl,
                    nvfp4_4over6_code(None),
                )
            else:
                route.nvfp4_q0_route_triton(
                    x,
                    ids,
                    topk_weights,
                    cfg.num_experts,
                    weights["w1_input_global_scale"],
                    workspace=bucket.meta,
                    enable_pdl=cfg.enable_pdl,
                )
                if fc1_bm is not None and bucket.fc1_work[0] is not None:
                    route.build_nvfp4_worklist(
                        bucket.meta.offsets,
                        bucket.fc1_work[0],
                        bucket.fc1_work[1],
                        fc1_bm,
                        total_rows=ids.numel(),
                    )
            num_bands = cfg.hidden_size // plan["fc2"]["release_columns"]
            self._workspace.prepare_ce_ring(
                bucket.meta.offsets,
                bucket.tokens,
                plan["fc2"]["bm"],
                num_bands,
                shared_out,
                stream,
            )
        elif bucket.gather:
            routing.route_meta_prepare(
                ids,
                topk_weights,
                cfg.num_experts,
                bucket.meta,
                self._workspace,
                plan["fc2"]["bm"],
                fc1_bm=fc1_bm,
                fc2_work=bucket.fc2_work,
            )
            bucket.quantizer.fp4_quantize(
                x,
                weights["w1_input_global_scale"],
                bucket.q0,
                bucket.sf0,
                16,
                False,
                False,
                False,
                False,
                cfg.enable_pdl,
                nvfp4_4over6_code(None),
            )
        else:
            routing.quantize_q0_route_prepare(
                x,
                ids,
                topk_weights,
                cfg.num_experts,
                weights["w1_input_global_scale"],
                bucket.meta,
                self._workspace,
                plan["fc2"]["bm"],
                bucket.fc2_work,
                fc1_bm=fc1_bm,
                fc1_work=bucket.fc1_work,
                enable_pdl=cfg.enable_pdl,
            )
        fc1.cute_dsl_sm12x_fc1_act_q1_nvfp4(
            bucket.q0,
            bucket.sf0,
            weights["w1"],
            weights["w1_scale"],
            bucket.meta.offsets,
            weights["w1_global_scale"],
            weights["w1_input_global_scale"],
            weights["w2_input_global_scale"],
            tile=bucket.tile,
            tune=False,
            enable_pdl=cfg.enable_pdl,
            out_q=bucket.q1,
            out_sf=bucket.sf1,
            token_map=bucket.meta.token_map if bucket.gather else None,
            worklist=bucket.fc1_work[0],
            workcount=bucket.fc1_work[1],
            **self._activation,
        )

    def _warmup_plan(self, num_tokens, plan, with_shared):
        error, bucket = None, None
        try:
            bucket = self._make_bucket(num_tokens, plan)
            if not with_shared and not is_ce_ring_plan(plan):
                self._workspace.zero_shared(num_tokens)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        self._joint(
            error,
            "allocating warmup buffers",
            tokens=num_tokens,
            plan=plan,
            with_shared=with_shared,
        )
        self._workspace.warmup(self, bucket, plan)
        self._plans[num_tokens] = deepcopy(plan)

    def warmup(self, num_tokens: int, *, with_shared: bool = True):
        self._check_open()
        error, plan = None, None
        with torch.cuda.device(self.device):
            try:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("warmup must run outside CUDA Graph capture")
                self._token_count(num_tokens)
                if type(with_shared) is not bool:
                    raise TypeError("with_shared must be bool")
                plan = _validate_plan(self._resolve_plan(num_tokens), self.config)
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            self._joint(
                error,
                "preparing warmup",
                tokens=num_tokens,
                plan=plan,
                with_shared=with_shared,
            )
            self._warmup_plan(num_tokens, plan, with_shared)

    def get_selected_plan(self, num_tokens: int) -> dict:
        self._check_open()
        self._token_count(num_tokens)
        if num_tokens not in self._plans:
            raise RuntimeError(
                "warmup or tune this token count before querying its selected plan"
            )
        return deepcopy(self._plans[num_tokens])

    def _validate_inputs(self, x, ids, topk_weights, shared, out):
        cfg = self.config
        for name, value in (
            ("hidden_states", x),
            ("topk_ids", ids),
            ("topk_weights", topk_weights),
        ):
            if (
                not isinstance(value, torch.Tensor)
                or value.device != self.device
                or not value.is_contiguous()
            ):
                raise ValueError(f"{name} must be a contiguous tensor on {self.device}")
        if (
            x.ndim != 2
            or x.shape[1] != cfg.hidden_size
            or x.dtype is not torch.bfloat16
            or x.data_ptr() % 16
        ):
            raise ValueError("hidden_states must be 16-byte-aligned BF16[T,H]")
        self._token_count(x.shape[0])
        shape = (x.shape[0], cfg.top_k)
        if (
            ids.dtype is not torch.int32
            or topk_weights.dtype is not torch.float32
            or tuple(ids.shape) != shape
            or tuple(topk_weights.shape) != shape
        ):
            raise ValueError("routing inputs must be int32[T,top_k] and FP32[T,top_k]")
        if shared is not None and (
            not isinstance(shared, torch.Tensor)
            or shared.device != self.device
            or shared.dtype is not torch.bfloat16
            or shared.shape != x.shape
            or not shared.is_contiguous()
            or shared.data_ptr() % 16
        ):
            raise ValueError("shared_out must be 16-byte-aligned contiguous BF16[T,H]")
        self._workspace.validate_external(
            (x, ids, topk_weights, *self.weights.values()), shared, out, x.shape[0]
        )

    def forward(
        self, hidden_states, topk_ids, topk_weights, shared_out=None, *, out=None
    ):
        self._check_open()
        with torch.cuda.device(self.device):
            self._validate_inputs(
                hidden_states, topk_ids, topk_weights, shared_out, out
            )
            tokens = hidden_states.shape[0]
            if tokens not in self._plans:
                raise RuntimeError("warmup or tune this token count before forward")
            plan = self._plans[tokens]
            bucket = self._make_bucket(tokens, plan)
            self._workspace.check_stream()
            stream = torch.cuda.current_stream(self.device)
            for tensor in (hidden_states, topk_ids, topk_weights):
                tensor.record_stream(stream)
            if is_ce_ring_plan(plan):
                if plan_row_bands(plan) > 1:
                    return self._workspace.run_row_band_ce(
                        self,
                        hidden_states,
                        topk_ids,
                        topk_weights,
                        shared_out,
                        bucket,
                        plan,
                        out=out,
                    )
                self._prefix(
                    hidden_states,
                    topk_ids,
                    topk_weights,
                    bucket,
                    plan,
                    shared_out=shared_out,
                )
                return self._workspace.run_fc2_ce_ring(
                    self.weights, bucket, plan, shared_out, out=out
                )
            shared = (
                self._workspace.zero_shared(tokens)
                if shared_out is None
                else shared_out
            )
            self._prefix(hidden_states, topk_ids, topk_weights, bucket, plan)
            return self._workspace.run_fc2_tp_fusion(
                self.weights, bucket, plan, shared, out=out
            )

    def tune(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        shared_out=None,
        *,
        tune_group=None,
        warmup=5,
        repeat=20,
        force=False,
    ) -> dict:
        self._check_open()
        from .tuner import _tune

        return _tune(
            self,
            hidden_states,
            topk_ids,
            topk_weights,
            shared_out,
            tune_group=tune_group,
            warmup=warmup,
            repeat=repeat,
            force=force,
        )

    def rebind_stream(self):
        self._check_open()
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("rebind_stream must run outside CUDA Graph capture")
            self._workspace.rebind_stream()

    def destroy(self):
        if self._closed and self._workspace is None and self._tune_group is None:
            return
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("destroy must run outside CUDA Graph capture")
            original_error = None
            try:
                if self._workspace is not None:
                    self._workspace.destroy()
            except BaseException as error:
                original_error = error
                raise
            finally:
                try:
                    if self._tune_group is not None:
                        dist.destroy_process_group(self._tune_group)
                except BaseException as cleanup_error:
                    if original_error is None:
                        raise
                    raise original_error from cleanup_error
                else:
                    self._tune_group = None
                finally:
                    if self._workspace is not None and self._workspace._closed:
                        self._workspace = None
                    self._buckets.clear()
                    self._plans.clear()
                    self._closed = True

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.destroy()
        return False
