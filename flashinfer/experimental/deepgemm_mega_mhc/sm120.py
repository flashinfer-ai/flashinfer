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

"""SM120a (RTX PRO Blackwell) backend for ``flashinfer.mega_mhc.prepare_mega_mhc``.

One persistent launch over all SMs (BF16 output, normal and shifted modes,
H in {4096, 5120, 7168}), reading FP32 ``fn[24, 4*H]`` directly and compiled
per (hidden, shifted, producer, R' L2 evict_last token bound) through
``flashinfer.jit.core.gen_jit_spec``.
"""

from __future__ import annotations

import functools
import math
import threading
import weakref
from typing import Any

SM120_CAPABILITIES = {(12, 0): "sm_120a"}
SM120_HIDDEN_SIZES = (4096, 5120, 7168)

BLOCK_M = 64
BLOCK_K = 64
NORM_PACK = 256
NOUT = 24
MAX_TOKENS = 1 << 20
MAX_SPLITS = 64
SPLIT_BARRIER_WORDS = 2 * (MAX_TOKENS // BLOCK_M) * 16
DEFAULT_NUM_SPLITS = 16
WG_K_TASK_KB = (2, 4, 3)  # tasks of 2-4 k-blocks, 3 preferred
WARP_K_SPLIT_MAX_TOKENS = 16
HIDDEN_CLASSES = (4096, 5120)

PRODUCERS = {"chunk": 0, "wg_k": 1, "warp_k": 2}

# Policy tables keyed by device-name substring ("default" = RTX PRO 5000),
# then mode ("normal" / "shifted"), then per hidden-size class:
# (H <= 4096, H <= 5120, H > 5120).
WG_K_SPLIT_TOKENS: dict[str, dict[str, Any]] = {
    "default": {
        "normal": ((17, 64), (17, 64), (17, 64)),
        "shifted": ((17, 24), (17, 64), (17, 24)),
    },
    "RTX PRO 6000 Blackwell Server Edition": {
        "normal": ((25, 64), (17, 64), (17, 64)),
        "shifted": ((33, 64), (17, 64), (17, 64)),
    },
}
WG_K_FROM_TOKENS: dict[str, Any] = {"normal": 65, "shifted": (768, 65, 768)}
WG_K_ONE_WAVE_MAX_KB: dict[str, Any] = {"normal": 8, "shifted": (8, 5, 8)}
WARP_K_SPLITS: dict[str, dict[str, Any]] = {
    "default": {"normal": (32, None, None), "shifted": None},
    "RTX PRO 6000 Blackwell Server Edition": {"normal": None, "shifted": None},
}
RES_EVICT_LAST_MIB: dict[str, dict[str, float]] = {
    "default": {"normal": 30, "shifted": 20},
    "RTX PRO 6000 Blackwell Server Edition": {"normal": 38, "shifted": 18},
}


def _per_hidden(value: Any, hidden: int) -> Any:
    if not isinstance(value, tuple):
        return value
    if len(value) == 2:
        return value[hidden > HIDDEN_CLASSES[0]]
    return value[sum(hidden > bound for bound in HIDDEN_CLASSES)]


def _gpu_key(table: dict[str, Any], device_name: str) -> str:
    return next((k for k in table if k != "default" and k in device_name), "default")


def sm120_get_producer(
    num_tokens: int,
    hidden: int,
    shifted: bool,
    device_name: str = "",
    deterministic: bool = False,
) -> str:
    """Producer schedule: ``warp_k`` (T <= 16), ``wg_k``, or ``chunk``."""
    if deterministic:
        return "chunk"
    if num_tokens <= WARP_K_SPLIT_MAX_TOKENS:
        return "warp_k"
    mode = "shifted" if shifted else "normal"
    if num_tokens <= 64:
        gpu = _gpu_key(WG_K_SPLIT_TOKENS, device_name)
        first, last = _per_hidden(WG_K_SPLIT_TOKENS[gpu][mode], hidden)
        if first <= num_tokens <= last:
            return "wg_k"
        return "chunk"
    first = _per_hidden(WG_K_FROM_TOKENS.get(mode), hidden)
    return "wg_k" if first is not None and num_tokens >= first else "chunk"


@functools.lru_cache(maxsize=None)
def _compute_num_splits(
    num_m_blocks: int,
    num_k_blocks: int,
    num_sms: int,
    wg_k: bool,
    one_wave_max_kb: int = 8,
) -> int:
    def fewest(max_splits: int) -> int:
        max_splits = max(1, min(MAX_SPLITS, max_splits))
        return math.ceil(num_k_blocks / math.ceil(num_k_blocks / max_splits))

    if not wg_k:
        return fewest(max(DEFAULT_NUM_SPLITS, num_sms // num_m_blocks))
    one_wave = fewest(num_sms // num_m_blocks)
    if math.ceil(num_k_blocks / one_wave) <= one_wave_max_kb:
        return one_wave
    lo, hi, preferred = WG_K_TASK_KB
    best = None
    for splits in range(1, min(MAX_SPLITS, num_k_blocks) + 1):
        task_kb = math.ceil(num_k_blocks / splits)
        if lo <= task_kb <= hi:
            key = (
                math.ceil(num_m_blocks * splits / num_sms) * task_kb,
                abs(task_kb - preferred),
                splits,
            )
            best = min(best or key, key)
    return best[2] if best else one_wave


def sm120_get_num_splits(
    num_m_blocks: int,
    hidden: int,
    num_sms: int,
    producer: str = "chunk",
    shifted: bool = False,
    device_name: str = "",
    deterministic: bool = False,
) -> int:
    """Split-K count for SM120a (fixed at 16 when ``deterministic=True``)."""
    if deterministic:
        return DEFAULT_NUM_SPLITS
    mode = "shifted" if shifted else "normal"
    if producer == "warp_k":
        gpu = _gpu_key(WARP_K_SPLITS, device_name)
        splits = _per_hidden(WARP_K_SPLITS[gpu].get(mode), hidden)
        if splits:
            return min(splits, MAX_SPLITS, hidden // BLOCK_K)
    wg_k = producer == "wg_k"
    one_wave_max_kb = (
        _per_hidden(WG_K_ONE_WAVE_MAX_KB.get(mode, 8), hidden) if wg_k else 0
    )
    return _compute_num_splits(
        num_m_blocks, hidden // BLOCK_K, num_sms, wg_k, one_wave_max_kb
    )


def sm120_get_num_norm_parts(num_tokens: int, hidden: int, num_sms: int) -> int:
    """Shifted-mode RMSNorm hidden partitions per token."""
    num_packs = hidden // NORM_PACK
    for parts in range(1, num_packs + 1):
        if num_packs % parts == 0 and num_tokens * parts >= 2 * num_sms:
            return parts
    return num_packs


def sm120_res_evict_last_max_tokens(
    hidden: int, shifted: bool, device_name: str = ""
) -> int:
    """Max token count for storing R' with L2::evict_last (``-1`` means always)."""
    gpu = _gpu_key(RES_EVICT_LAST_MIB, device_name)
    mib = RES_EVICT_LAST_MIB[gpu]["shifted" if shifted else "normal"]
    if mib == float("inf"):
        return -1
    bound = int(mib * (1 << 20)) // ((10 if shifted else 8) * hidden)
    return -1 if bound >= MAX_TOKENS else max(bound, 0)


def sm120_scratch_floats(num_tokens: int, num_splits: int) -> int:
    """Scratch buffer floats: 64 * (24 gemm + 1 hc + 1 x1) per (m_block, split)."""
    return ((num_tokens + BLOCK_M - 1) // BLOCK_M) * num_splits * (BLOCK_M * (NOUT + 2))


def sm120_launch_config(
    num_tokens: int,
    hidden: int,
    shifted: bool,
    num_sms: int,
    device_name: str = "",
    deterministic: bool = False,
) -> tuple[int, str, int, int]:
    """Return ``(num_splits, producer, num_norm_parts, res_bound)`` for SM120a."""
    num_m_blocks = (num_tokens + BLOCK_M - 1) // BLOCK_M
    producer = sm120_get_producer(
        num_tokens, hidden, shifted, device_name, deterministic=deterministic
    )
    num_splits = sm120_get_num_splits(
        num_m_blocks,
        hidden,
        num_sms,
        producer=producer,
        shifted=shifted,
        device_name=device_name,
        deterministic=deterministic,
    )
    num_norm_parts = (
        sm120_get_num_norm_parts(num_tokens, hidden, num_sms) if shifted else 1
    )
    res_bound = sm120_res_evict_last_max_tokens(hidden, shifted, device_name)
    return num_splits, producer, num_norm_parts, res_bound


def sm120_use_tma(producer: str, device_name: str = "") -> bool:
    """Whether to load ``fn`` via 3-D TMA (vs ``cp.async``) for this producer and GPU.

    TMA wins on ``wg_k`` and ``chunk`` across both SM120 SKUs (eliminating per-thread
    ``LDGSTS`` issue and reducing shifted spills to 0) and on ``warp_k`` on the RTX PRO
    6000 Server Edition (-3.5%); on the RTX PRO 5000 (``default``), ``cp.async`` stays
    faster for ``warp_k`` (T <= 16).
    """
    if producer != "warp_k":
        return True
    return "RTX PRO 6000 Blackwell Server Edition" in device_name


def sm120_supported(hidden: int, sf_layout: str) -> bool:
    """Whether SM120a serves ``(hidden, sf_layout)``."""
    return sf_layout == "bf16" and hidden in SM120_HIDDEN_SIZES


@functools.cache
def load_sm120_program(
    hidden: int, shifted: bool, producer: str, res_bound: int, use_tma: bool = False
):
    """JIT-compile and load one SM120a specialization via ``gen_jit_spec``."""
    from flashinfer.jit import env
    from flashinfer.jit.core import gen_jit_spec, sm120a_nvcc_flags

    mode_tag = "shifted" if shifted else "normal"
    rb_tag = "all" if res_bound < 0 else str(res_bound)
    tma_tag = "_tma" if use_tma else ""
    name = (
        f"deepgemm_mega_mhc_sm120a_h{hidden}_{mode_tag}_{producer}_rb{rb_tag}{tma_tag}"
    )
    sm120_dir = env.FLASHINFER_CSRC_DIR / "experimental/deepgemm_mega_mhc/sm120"
    spec = gen_jit_spec(
        name=name,
        sources=[sm120_dir / "mega_mhc_sm120_binding.cu"],
        extra_cuda_cflags=[
            *sm120a_nvcc_flags,
            "-std=c++17",
            "--fmad=false",
            f"-DMEGA_MHC_HIDDEN={hidden}",
            f"-DMEGA_MHC_SHIFTED={1 if shifted else 0}",
            f"-DMEGA_MHC_PRODUCER={PRODUCERS[producer]}",
            f"-DMEGA_MHC_RES_BOUND={res_bound}",
            f"-DMEGA_MHC_USE_TMA={1 if use_tma else 0}",
        ],
        extra_ldflags=["-lcuda"] if use_tma else None,
        extra_include_paths=[
            sm120_dir,
            env.FLASHINFER_CSRC_DIR,
            env.FLASHINFER_INCLUDE_DIR,
        ],
        use_fast_math=False,
    )
    return spec.build_and_load(), str(spec.get_library_path())


_BARRIER_EPOCHS: dict = {}
_BARRIER_EPOCHS_LOCK = threading.Lock()


def _check_no_overlap(readonly, writable):
    """Reject any byte-range overlap between a writable tensor (outputs,
    ``scratch``, ``split_barriers``, ``launch_epochs``) and any other tensor.

    Disjoint slices of a shared arena buffer are allowed for outputs and
    ``scratch``; synchronization buffers still require whole-storage ownership.
    """

    def span(tensor):
        lo = tensor.data_ptr()
        return lo, lo + tensor.numel() * tensor.element_size()

    w_spans = [(name, *span(t)) for name, t in writable]
    r_spans = [(name, *span(t)) for name, t in readonly]
    for i, (n1, lo1, hi1) in enumerate(w_spans):
        for n2, lo2, hi2 in w_spans[i + 1 :]:
            if lo1 < hi2 and lo2 < hi1:
                raise ValueError(
                    f"{n1} and {n2} overlap in device memory "
                    f"([{lo1:#x}, {hi1:#x}) vs [{lo2:#x}, {hi2:#x}))"
                )
        for n2, lo2, hi2 in r_spans:
            if lo1 < hi2 and lo2 < hi1:
                raise ValueError(
                    f"{n1} overlaps input {n2} in device memory "
                    f"([{lo1:#x}, {hi1:#x}) vs [{lo2:#x}, {hi2:#x}))"
                )


def _split_barrier_key(split_barriers):
    b_storage = split_barriers.untyped_storage()
    b_nbytes = split_barriers.numel() * split_barriers.element_size()
    if split_barriers.storage_offset() != 0 or b_storage.nbytes() != b_nbytes:
        raise ValueError(
            "split_barriers must own its whole storage (storage offset 0 and "
            f"{split_barriers.numel()} elements spanning the storage); a sliced or "
            f"offset view (offset {split_barriers.storage_offset()}, storage of "
            f"{b_storage.nbytes()} bytes) is refused"
        )
    return b_storage, (b_storage.data_ptr(), b_nbytes, split_barriers.device.index)


def _validate_split_barriers(split_barriers, launch_epochs):
    """Validate ``split_barriers`` ownership and pairing compatibility without
    recording a new claim (so a later failure in JIT compilation or scalar
    conversion cannot poison an unused ``split_barriers`` buffer)."""
    _b_storage, barrier_key = _split_barrier_key(split_barriers)
    e_storage = launch_epochs.untyped_storage()
    with _BARRIER_EPOCHS_LOCK:
        for stale in [
            k for k, (b_ref, _e_ref) in _BARRIER_EPOCHS.items() if b_ref() is None
        ]:
            del _BARRIER_EPOCHS[stale]
        existing = _BARRIER_EPOCHS.get(barrier_key)
        if existing is not None:
            _b_ref, e_ref = existing
            if e_ref() is not e_storage:
                raise ValueError(
                    "split_barriers is already paired with a different launch_epochs "
                    "storage; plans sharing or reusing split_barriers must also share "
                    "the same launch_epochs tensor"
                )


def _commit_split_barriers(split_barriers, launch_epochs):
    """Record the ``(split_barriers, launch_epochs)`` storage pairing for the
    lifetime of the ``split_barriers`` storage.

    Split barriers encode ``(epoch << 7) | count`` from ``launch_epochs``:
    reusing a ``split_barriers`` buffer with a different (or freshly zeroed)
    ``launch_epochs`` storage — even after the earlier plan has been deleted —
    can leave stale barrier values in ``[base, base + num_splits)``, erasing
    arrivals (hang) or letting consumers pass ``wait_all_splits`` early (wrong
    output). Keeping weakrefs to both ``UntypedStorage`` objects preserves
    serial sharing of the same ``(split_barriers, launch_epochs)`` pair across
    plans while rejecting any re-pairing until ``split_barriers`` itself is
    released.
    """
    b_storage, barrier_key = _split_barrier_key(split_barriers)
    e_storage = launch_epochs.untyped_storage()
    with _BARRIER_EPOCHS_LOCK:
        for stale in [
            k for k, (b_ref, _e_ref) in _BARRIER_EPOCHS.items() if b_ref() is None
        ]:
            del _BARRIER_EPOCHS[stale]
        existing = _BARRIER_EPOCHS.get(barrier_key)
        if existing is not None:
            _b_ref, e_ref = existing
            if e_ref() is not e_storage:
                raise ValueError(
                    "split_barriers is already paired with a different launch_epochs "
                    "storage; plans sharing or reusing split_barriers must also share "
                    "the same launch_epochs tensor"
                )
        else:
            _BARRIER_EPOCHS[barrier_key] = (
                weakref.ref(b_storage),
                weakref.ref(e_storage),
            )


def init_sm120_plan(
    plan,
    *,
    x,
    residual,
    post_mix,
    comb_res_mix,
    shifted_prev_mix,
    fn,
    mix_scales,
    mix_bases,
    rmsnorm_weight,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    sinkhorn_eps,
    num_sinkhorn_iters,
    rmsnorm_eps,
    rmsnorm_scale,
    sf_layout,
    out,
    deterministic,
    scratch,
    split_barriers,
    launch_epochs,
    fnp,
    claim_launch_epochs,
    new_outputs,
):
    """Initialize a ``MegaMHCPlan`` instance for an SM120a device."""
    import torch

    tokens, hidden = x.shape
    shifted = shifted_prev_mix is not None
    if not sm120_supported(hidden, sf_layout):
        raise NotImplementedError(
            f"No SM120a mHC program for hidden={hidden}, sf_layout={sf_layout!r}; "
            f"supported on sm_120a: hidden in {SM120_HIDDEN_SIZES}, "
            "sf_layout='bf16' (normal and shifted)."
        )
    if fnp is not None:
        raise ValueError(
            "fnp is only used by the SM100/SM103/SM107 BF16 programs; "
            "SM120a reads fn directly"
        )

    props = torch.cuda.get_device_properties(x.device)
    sms = props.multi_processor_count
    device_name = props.name
    splits, producer, num_norm_parts, res_bound = sm120_launch_config(
        tokens, hidden, shifted, sms, device_name, deterministic=bool(deterministic)
    )
    use_tma = sm120_use_tma(producer, device_name)
    launch_sms = sms
    scratch_shape = (sm120_scratch_floats(tokens, splits),)

    program = (
        f"mega_mhc_sm120_h{hidden}_{'shifted' if shifted else 'normal'}_{producer}"
        + ("_tma" if use_tma else "")
    )
    plan.config = dict(
        num_splits=splits,
        num_sms=sms,
        num_launch_sms=launch_sms,
        program=program,
        regime=producer,
        use_tma=use_tma,
    )
    plan.program = program
    plan.defines = dict(
        MEGA_MHC_HIDDEN=hidden,
        MEGA_MHC_SHIFTED=int(shifted),
        MEGA_MHC_PRODUCER=PRODUCERS[producer],
        MEGA_MHC_RES_BOUND=res_bound,
        MEGA_MHC_USE_TMA=int(use_tma),
    )
    plan.sf_layout = sf_layout

    def require(name, tensor, dtype, shape, *, contiguous=True, align=16):
        if (
            tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or tensor.device != x.device
        ):
            raise ValueError(f"{name} must be {dtype}{shape} on the input CUDA device")
        if contiguous and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if align and tensor.data_ptr() % align:
            raise ValueError(f"{name} must be {align}-byte aligned")

    for name, tensor, dtype, shape, align in (
        ("x", x, torch.bfloat16, (tokens, hidden), 16),
        ("residual", residual, torch.bfloat16, (tokens, 4, hidden), 16),
        ("post_mix", post_mix, torch.float32, (tokens, 4, 1), 16),
        ("comb_res_mix", comb_res_mix, torch.float32, (tokens, 4, 4), 16),
        ("fn", fn, torch.float32, (NOUT, 4 * hidden), 16),
        ("mix_scales", mix_scales, torch.float32, (3,), 4),
        ("mix_bases", mix_bases, torch.float32, (NOUT,), 4),
        ("rmsnorm_weight", rmsnorm_weight, torch.bfloat16, (hidden,), 16),
    ):
        require(name, tensor, dtype, shape, align=align)
    if shifted:
        require("shifted_prev_mix", shifted_prev_mix, torch.float32, (tokens, 4, 1))

    if out is None:
        out = new_outputs(
            x, residual, post_mix, comb_res_mix, shifted_prev_mix, sf_layout, 0
        )
    for name, dtype, shape in (
        ("new_residual", torch.bfloat16, (tokens, 4, hidden)),
        ("new_post_mix", torch.float32, (tokens, 4, 1)),
        ("new_comb_res_mix", torch.float32, (tokens, 4, 4)),
        ("y_bf16", torch.bfloat16, (tokens, hidden)),
    ):
        require(name, out[name], dtype, shape)
    if shifted:
        require("new_prev_mix", out["new_prev_mix"], torch.float32, (tokens, 4, 1))

    if scratch is None:
        scratch = torch.empty(scratch_shape, dtype=torch.float32, device=x.device)
    if split_barriers is None:
        split_barriers = torch.zeros(
            (SPLIT_BARRIER_WORDS,), dtype=torch.uint64, device=x.device
        )
    if launch_epochs is None:
        launch_epochs = torch.zeros((sms,), dtype=torch.uint64, device=x.device)
    require("scratch", scratch, torch.float32, scratch_shape)
    require("split_barriers", split_barriers, torch.uint64, (SPLIT_BARRIER_WORDS,))
    require("launch_epochs", launch_epochs, torch.uint64, (sms,))

    readonly = [
        ("x", x),
        ("residual", residual),
        ("post_mix", post_mix),
        ("comb_res_mix", comb_res_mix),
        ("fn", fn),
        ("mix_scales", mix_scales),
        ("mix_bases", mix_bases),
        ("rmsnorm_weight", rmsnorm_weight),
    ]
    if shifted:
        readonly.append(("shifted_prev_mix", shifted_prev_mix))
    writable = [
        ("new_residual", out["new_residual"]),
        ("new_post_mix", out["new_post_mix"]),
        ("new_comb_res_mix", out["new_comb_res_mix"]),
        ("y_bf16", out["y_bf16"]),
        ("scratch", scratch),
        ("split_barriers", split_barriers),
        ("launch_epochs", launch_epochs),
    ]
    if shifted:
        writable.append(("new_prev_mix", out["new_prev_mix"]))
    _check_no_overlap(readonly, writable)
    _validate_split_barriers(split_barriers, launch_epochs)

    # Convert scalars and compile/load the specialization before claiming
    # launch_epochs / split_barriers so a failure here cannot poison unused state.
    f_hc_norm_eps = float(hc_norm_eps)
    f_hc_pre_eps = float(hc_pre_eps)
    f_hc_post_scale = float(hc_post_scale)
    f_sinkhorn_eps = float(sinkhorn_eps)
    i_num_sinkhorn_iters = int(num_sinkhorn_iters)
    f_rmsnorm_eps = float(rmsnorm_eps)
    f_rmsnorm_scale = float(rmsnorm_scale)

    prev = shifted_prev_mix if shifted else post_mix
    new_prev = out["new_prev_mix"] if shifted else out["new_post_mix"]
    module, plan.library_path = load_sm120_program(
        hidden, shifted, producer, res_bound, use_tma=use_tma
    )
    run_fn = module["run"]
    claim_launch_epochs(plan, launch_epochs, launch_sms)
    _commit_split_barriers(split_barriers, launch_epochs)

    plan.bindings = dict(
        x=x,
        residual=residual,
        post_mix=post_mix,
        comb_res_mix=comb_res_mix,
        prev_mix=prev,
        fn=fn,
        mix_scales=mix_scales,
        mix_bases=mix_bases,
        rmsnorm_weight=rmsnorm_weight,
        new_residual=out["new_residual"],
        new_prev_mix=new_prev,
        new_post_mix=out["new_post_mix"],
        new_comb_res_mix=out["new_comb_res_mix"],
        y_bf16=out["y_bf16"],
        scratch=scratch,
        split_barriers=split_barriers,
        launch_epochs=launch_epochs,
        num_tokens=tokens,
        num_splits=splits,
        num_norm_parts=num_norm_parts,
        hc_norm_eps=f_hc_norm_eps,
        hc_pre_eps=f_hc_pre_eps,
        hc_post_scale=f_hc_post_scale,
        sinkhorn_eps=f_sinkhorn_eps,
        num_sinkhorn_iters=i_num_sinkhorn_iters,
        rmsnorm_eps=f_rmsnorm_eps,
        rmsnorm_scale=f_rmsnorm_scale,
        grid_x=launch_sms,
    )
    args = (
        x,
        residual,
        post_mix,
        comb_res_mix,
        prev,
        fn,
        mix_scales,
        mix_bases,
        rmsnorm_weight,
        out["new_residual"],
        new_prev,
        out["new_post_mix"],
        out["new_comb_res_mix"],
        out["y_bf16"],
        scratch,
        split_barriers,
        launch_epochs,
        tokens,
        splits,
        num_norm_parts,
        f_hc_norm_eps,
        f_hc_pre_eps,
        f_hc_post_scale,
        f_sinkhorn_eps,
        i_num_sinkhorn_iters,
        f_rmsnorm_eps,
        f_rmsnorm_scale,
        launch_sms,
    )
    plan._submission = (run_fn, args)
    plan._retained = (
        module,
        x,
        residual,
        post_mix,
        comb_res_mix,
        shifted_prev_mix,
        fn,
        mix_scales,
        mix_bases,
        rmsnorm_weight,
    )
    plan.fn, plan.fnp = fn, None
    plan.outputs, plan.scratch, plan.split_barriers, plan.launch_epochs = (
        out,
        scratch,
        split_barriers,
        launch_epochs,
    )
