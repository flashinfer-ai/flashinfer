# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.

"""Compile the tune tool's launch fixtures from a CPU process."""

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import torch

from ..attn_score_aot import FixtureWorkload, _arch, _DeviceView, representative_binding


def _compile_prefill_sampler(workload, plan, tensor, weights):
    """Prepare the offered K1 through the serving builder without other launches."""
    from unittest.mock import patch

    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import api
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_kernel import (
        PrimsTSPrefillSampler,
    )

    from .. import attn_score_prefill as prefill
    from ..attn_score_tactics import AttnScoreTactic, use_tactic

    rows, heads, keys = workload.query_rows, workload.heads, workload.keys
    compile_candidate = prefill._compile_prefill_candidate

    def compile_selected(kernel, arguments, arch):
        if isinstance(kernel, PrimsTSPrefillSampler):
            return compile_candidate(kernel, arguments, arch)
        return None

    starts, ends = tensor((rows,)), tensor((rows,))

    def skip(*args, **kwargs):
        return None

    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda _: True)),
        patch.object(prefill, "_compile_prefill_candidate", compile_selected),
        patch.multiple(
            api,
            compile_sampler=skip,
            _compile_gemm=skip,
            # Selector dispatch compares these two compilers by identity.
            compile_precounted_selector=skip,
            compile_mxfp4_selector=lambda *_args, **_kwargs: None,
        ),
        use_tactic(AttnScoreTactic(), sampler=plan.sampler),
    ):
        api.ThrowawayTopK(
            tensor((rows, heads, 128), torch.float8_e4m3fn),
            tensor((keys, 128), torch.float8_e4m3fn),
            None if workload.uniform_query_weight else weights,
            starts,
            ends,
            k_scale=tensor((keys,), torch.float32),
            backend="primsts",
            pdl=True,
            **workload.score_options(),
            _score_ends=ends,
            _validate_numerics=False,
        )


def compile_cell_fixture(fixture):
    """Compile the offered PrimsTS stages on the CPU."""
    from contextlib import ExitStack
    from types import SimpleNamespace
    from unittest.mock import patch

    import flashinfer.utils as flashinfer_utils

    import cutlass.cute as cute
    from cutlass.cute import runtime

    from .. import attn_score_compile_cache as cache
    from .. import attn_score_prefill as prefill
    from .. import attn_score_prefill_binding as prefill_binding
    from ..attn_score_plans import prefill_binding_for, prefill_mixed_incumbent

    target, index = fixture["target"], fixture["tactics"][0]
    workload = FixtureWorkload(**fixture["workload"])
    digest, launch = representative_binding(target, workload, index)
    if digest != fixture["resolved_sha256"]:
        raise ValueError("compile fixture needs regeneration")
    batch, queries = workload.batch, workload.query_rows
    heads, keys = workload.heads, workload.keys
    arch = _arch(target)
    rows = batch * queries
    properties = SimpleNamespace(multi_processor_count=arch.num_sms)
    layer_k1 = None
    if workload.phase == "decode":
        plan, page_count, l2_cache_bytes, layer_k1 = launch
        properties.L2_cache_size = l2_cache_bytes
    if layer_k1 != fixture.get("layer_k1"):
        raise ValueError("compile fixture is missing its later-layer K1")
    views = []
    from_dlpack = runtime.from_dlpack
    compile_kernel = cute.compile
    compiled = 0
    compiled_layer_k1 = False

    def dlpack(tensor, **kwargs):
        view = _DeviceView(tensor)
        views.append(view)
        return from_dlpack(view, **kwargs)

    def compile_stage(kernel, *args, options):
        nonlocal compiled, compiled_layer_k1
        options = options.replace(f"--gpu-arch {arch.name}", f"--gpu-arch {target}")
        compiled += 1
        owner = getattr(kernel, "__self__", kernel)
        cfg = getattr(owner, "cfg", None)
        try:
            result = compile_kernel(kernel, *args, options=options)
            if layer_k1 is not None and getattr(cfg, "variant_name", None) == layer_k1:
                compiled_layer_k1 = True
            return result
        finally:
            views.clear()

    def tensor(shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device="meta")

    capability = (10, 0 if target == "sm_100a" else 3)
    with ExitStack() as patches:
        for obj, name, replacement in (
            (torch.cuda, "get_device_capability", lambda *_: capability),
            # The cutedsl prefill driver probes the device through this helper.
            (flashinfer_utils, "get_compute_capability", lambda *_: capability),
            (
                torch.cuda,
                "get_device_properties",
                lambda *_: properties,
            ),
            (runtime, "from_dlpack", dlpack),
            (cute, "compile", compile_stage),
            (
                cache,
                "compile_decode_stage",
                lambda _, args, options, arch, build: build(),
            ),
            (
                prefill,
                "compile_or_load",
                lambda _, args, options, arch, build, **kw: build(),
            ),
        ):
            patches.enter_context(patch.object(obj, name, replacement))

        weights = (
            1.0
            if workload.uniform_query_weight
            else tensor((rows, heads), torch.float32)
        )
        if workload.phase == "decode":
            from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import (
                crossing_precounted,
                crossing_precounted_mxfp4,
                decode_queue_recovery,
                pooled_selection,
            )
            from flashinfer.experimental.attn_scores.selective_decode import (
                DecodeInputs,
                DecodeSelectiveWorkspace,
            )

            def skip_recovery(self, **kwargs):
                self.marks = self.queue = None

            for module, name in (
                (crossing_precounted, "compile_selector"),
                (crossing_precounted_mxfp4, "compile_selector"),
                (pooled_selection, "compile_pooled_selector"),
                (decode_queue_recovery.DecodeQueueRecovery, "__init__"),
            ):
                stub = (
                    skip_recovery if name == "__init__" else lambda *_args, **_kw: None
                )
                patches.enter_context(patch.object(module, name, stub))
            page = workload.page_size
            DecodeSelectiveWorkspace(
                DecodeInputs(
                    q=tensor((batch, queries, heads, 128), torch.float8_e4m3fn),
                    weights=weights,
                    pages=tensor((page_count, page * 132), torch.uint8),
                    seq_lens=tensor((batch,)),
                    block_table=tensor((batch, (keys + page - 1) // page)),
                ),
                page_size=page,
                max_keys=keys,
                next_n=queries,
                candidate_plan=plan,
                **workload.score_options(),
            )
        else:
            plan, cfg, capacity = launch
            _compile_prefill_sampler(workload, plan, tensor, weights)
            buffers = cfg.candidate_buffers(rows, capacity)
            # Segmented K2 skips the selector's eight reserved words.
            header = cfg.candidate_header_words if cfg.banked_raster else 8
            engine = SimpleNamespace(
                candidates=tensor((rows, capacity + header), torch.int64),
                counts=tensor(buffers.counts),
                thresholds=tensor((rows,), torch.float32),
                pdl=True,
                qkv_dtype="fp8",
                top_k=workload.top_k,
            )
            args = (
                engine,
                tensor((rows, heads, 128), torch.float8_e4m3fn),
                tensor((keys, 128), torch.float8_e4m3fn),
                weights,
                tensor((rows,)),
                tensor((rows,)),
                tensor((keys,), torch.float32),
                None,
            )
            if plan.publication == "pooled":
                prefill.build_pooled_prefill_candidate(
                    *args, cfg, arch.num_sms, kv_per_work_item=plan.kv_per_work_item
                )
            else:
                tactic = plan.tactic
                if plan.epi_wg_kv > 1:
                    tactic = dataclasses.replace(
                        tactic, epi_wg_kv=plan.epi_wg_kv, store_warpgroup=False
                    )
                resolved = None
                if cfg.banked_raster:
                    engine._candidate_arena = engine.candidates.flatten()
                    # The kernel binds the table's width: plan it as serving does.
                    table = prefill_binding._banked_raster(
                        cfg, rows, keys, arch.num_sms, workload.compression_ratio
                    )
                    plan_tensors = (
                        tensor((len(table), len(table[0]))),
                        tensor((rows // cfg.tile_q, cfg.num_count_segments + 1)),
                    )
                    engine._raster_plan = lambda _cfg: plan_tensors
                    resolved = cfg
                elif cfg.relu_alu_count:
                    binding = prefill_binding_for(
                        arch,
                        heads=heads,
                        rows=rows,
                        keys=keys,
                        capacity=capacity,
                        **workload.score_options(),
                    )
                    incumbent, incumbent_plan = binding.incumbent
                    resolved = prefill_mixed_incumbent(
                        cfg,
                        incumbent,
                        plan.kv_per_work_item,
                        incumbent_plan.kv_per_work_item,
                    )
                prefill.build_prefill_candidate(
                    *args,
                    workload.math_mode,
                    arch.num_sms,
                    split_kv=plan.split_kv,
                    tactic=tactic,
                    kv_per_work_item=plan.kv_per_work_item,
                    resolved_config=resolved,
                    expected_config=cfg,
                    uniform_query_weight=workload.uniform_query_weight,
                )
    if layer_k1 is not None and not compiled_layer_k1:
        raise ValueError(f"later-layer K1 {layer_k1} was not compiled")
    return compiled


def _compile_fixture(job, *, collect_cubins=False):
    from contextlib import nullcontext
    from time import monotonic
    from unittest.mock import patch

    name, fixture = job
    compiles = []
    scope = nullcontext()
    if collect_cubins:
        import cutlass.cute as cute

        compile_kernel = cute.compile

        def observed_compile(*args, **kwargs):
            started = monotonic()
            result = compile_kernel(*args, **kwargs)
            seconds = monotonic() - started
            cubin = getattr(result, "__cubin__", None)
            if isinstance(cubin, str):
                cubin = Path(cubin).read_bytes()
            digest = (
                hashlib.sha256(cubin).hexdigest()
                if isinstance(cubin, (bytes, bytearray))
                and cubin.startswith(b"\x7fELF")
                else None
            )
            compiles.append(dict(seconds=seconds, cubin_sha256=digest))
            return result

        scope = patch.object(cute, "compile", observed_compile)
    with scope:
        try:
            count = compile_cell_fixture(fixture)
        except Exception as error:
            return name, 0, f"{type(error).__name__}: {error}", compiles
    return name, count, None, compiles


def build_inventory(document, workers, *, report_path=None):
    """Build fixtures on the CPU, optionally resuming a verified receipt."""
    from functools import partial
    from multiprocessing import get_context
    from time import monotonic

    from .benchmark_utils import _save_result, source_identity

    jobs = [
        (f"{f['target']} {f['cell']} {f['tactics']}", f) for f in document["cell_specs"]
    ]
    completed = {}
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        from flashinfer.jit.cute_dsl_core import _get_cute_dsl_version

        source = source_identity(script=Path(__file__))
        identity = dict(
            inventory=hashlib.sha256(
                json.dumps(document, sort_keys=True).encode()
            ).hexdigest(),
            source={
                name: source.get(name)
                for name in ("commit", "diff_sha256", "script_sha256")
            },
            torch=torch.__version__,
            cuda=torch.version.cuda,
            compiler_stack=_get_cute_dsl_version(),
            compiler_options={
                name: os.environ.get(name)
                for name in (
                    "CUTE_DSL_ARCH",
                    "CUTE_DSL_COMPILER_OPT",
                    "CUTE_DSL_KEEP",
                )
            },
        )
        if report_path.is_file():
            saved = json.loads(report_path.read_text())
            if source.get("commit") is None or saved["identity"] != identity:
                raise ValueError("AOT report belongs to a different inventory or build")
            completed = saved["fixtures"]
    pending = [
        job for job in jobs if job[0] not in completed or completed[job[0]]["error"]
    ]
    reused = len(jobs) - len(pending)
    started = monotonic()
    if pending:
        # MLIR and ptxas retain allocations across builds. Recycle CPU workers.
        compile_job = partial(_compile_fixture, collect_cubins=report_path is not None)
        with get_context("spawn").Pool(workers, maxtasksperchild=12) as pool:
            for index, (name, count, error, compiles) in enumerate(
                pool.imap_unordered(compile_job, pending), reused + 1
            ):
                completed[name] = dict(stages=count, error=error, compiles=compiles)
                if error:
                    print(f"{name}: {error}", flush=True)
                if report_path is not None:
                    _save_result(
                        report_path, dict(identity=identity, fixtures=completed)
                    )
                if index % 25 == 0:
                    print(f"Compiled {index}/{len(jobs)} fixtures", flush=True)
    failures = sum(row["error"] is not None for row in completed.values())
    stages = sum(row["stages"] for row in completed.values())
    print(
        f"{len(jobs) - failures}/{len(jobs)} fixtures, {stages} stages; "
        f"{reused} fixtures reused, {monotonic() - started:.2f} s for this invocation"
    )
    if failures:
        raise ValueError(f"{failures} fixtures failed to compile")
