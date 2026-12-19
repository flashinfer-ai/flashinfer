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

"""Correctness, determinism, CUDA Graph, and workspace tests for SM120a Mega mHC."""

import pytest
import torch

from flashinfer.experimental.deepgemm_mega_mhc import sm120 as _sm120
from flashinfer.mega_mhc import prepare_mega_mhc

HC_MULT = 4
NOUT = HC_MULT * (HC_MULT + 2)
DIFF_TOL = {
    "new_residual": 1e-6,
    "new_prev_mix": 1e-6,
    "new_post_mix": 1e-6,
    "new_comb_res_mix": 1e-6,
    "y_bf16": 1e-5,
}


def _require_sm120():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cap = torch.cuda.get_device_capability()
    if cap != (12, 0):
        pytest.skip(f"SM120a test requires compute capability (12, 0), got {cap}")


def _make_inputs(num_tokens: int, hidden: int, shifted: bool, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(shape, dtype):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=gen)

    inputs = dict(
        x=randn((num_tokens, hidden), torch.bfloat16),
        residual=randn((num_tokens, HC_MULT, hidden), torch.bfloat16),
        post_mix=randn((num_tokens, HC_MULT, 1), torch.float32).sigmoid(),
        comb_res_mix=torch.rand(
            (num_tokens, HC_MULT, HC_MULT), device="cuda", generator=gen
        ),
        shifted_prev_mix=(
            randn((num_tokens, HC_MULT, 1), torch.float32).sigmoid()
            if shifted
            else None
        ),
        fn=randn((NOUT, HC_MULT * hidden), torch.float32).mul_(1e-2),
        mix_scales=randn((3,), torch.float32).mul_(0.1),
        mix_bases=randn((NOUT,), torch.float32).mul_(0.1),
        rmsnorm_weight=randn((hidden,), torch.float32).mul_(0.1).add_(1.0).bfloat16(),
        hc_mult=HC_MULT,
        hc_norm_eps=2e-5,
        hc_pre_eps=3e-4,
        hc_post_scale=1.25,
        sinkhorn_eps=2e-6,
        num_sinkhorn_iters=10,
        rmsnorm_eps=7e-6,
        rmsnorm_scale=1.25,
    )
    for _ in range(3):
        inputs["comb_res_mix"] /= inputs["comb_res_mix"].sum(-1, keepdim=True)
        inputs["comb_res_mix"] /= inputs["comb_res_mix"].sum(-2, keepdim=True)
    duplicates = tuple(
        i for i in (63, 64, 511, 512, num_tokens - 1) if 0 < i < num_tokens
    )
    for name in ("x", "residual", "post_mix", "comb_res_mix", "shifted_prev_mix"):
        if inputs[name] is not None and duplicates:
            inputs[name][list(set(duplicates))] = inputs[name][0].clone()
    return inputs, duplicates


def _sinkhorn_ref(value: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    value = value.softmax(dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


@torch.no_grad()
def _mhc_reference(inputs: dict) -> dict:
    x = inputs["x"]
    residual = inputs["residual"]
    post_mix = inputs["post_mix"]
    comb_res_mix = inputs["comb_res_mix"]
    shifted_prev_mix = inputs["shifted_prev_mix"]
    fn = inputs["fn"]
    mix_scales = inputs["mix_scales"]
    mix_bases = inputs["mix_bases"]
    rmsnorm_weight = inputs["rmsnorm_weight"]
    hc_mult = inputs["hc_mult"]

    new_residual = x.float().unsqueeze(1) * post_mix
    new_residual += torch.einsum("tij,tih->tjh", comb_res_mix, residual.float())
    new_residual = new_residual.bfloat16()
    norm_input = (
        None
        if shifted_prev_mix is None
        else (new_residual.float() * shifted_prev_mix).sum(dim=1).bfloat16()
    )

    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        mixes = new_residual.flatten(1).float() @ fn.mT
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32

    hc_sqr_sum = new_residual.float().square().sum((1, 2))
    mixes *= torch.rsqrt(
        hc_sqr_sum / (hc_mult * x.size(1)) + inputs["hc_norm_eps"]
    ).unsqueeze(1)
    scales = torch.cat(
        (
            mix_scales[0].expand(hc_mult),
            mix_scales[1].expand(hc_mult),
            mix_scales[2].expand(hc_mult * hc_mult),
        )
    )
    mixes = mixes * scales + mix_bases
    new_prev_mix = mixes[:, :hc_mult].sigmoid().unsqueeze(2) + inputs["hc_pre_eps"]
    new_post_mix = (
        mixes[:, hc_mult : 2 * hc_mult].sigmoid() * inputs["hc_post_scale"]
    ).unsqueeze(2)
    new_comb_res_mix = _sinkhorn_ref(
        mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult),
        inputs["num_sinkhorn_iters"],
        inputs["sinkhorn_eps"],
    )
    if norm_input is None:
        norm_input = (new_residual.float() * new_prev_mix).sum(dim=1).bfloat16()

    norm_f = norm_input.float()
    y_bf16 = (
        norm_f
        * torch.rsqrt(norm_f.square().mean(1) + inputs["rmsnorm_eps"]).unsqueeze(1)
        * (rmsnorm_weight.float() * inputs["rmsnorm_scale"])
    ).bfloat16()
    out = dict(
        new_residual=new_residual,
        new_post_mix=new_post_mix,
        new_comb_res_mix=new_comb_res_mix,
        y_bf16=y_bf16,
    )
    if shifted_prev_mix is not None:
        out["new_prev_mix"] = new_prev_mix
    return out


def _calc_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    denom = (a * a + b * b).sum()
    if denom == 0:
        return 0.0
    return float(1.0 - 2.0 * (a * b).sum() / denom)


def _check_outputs(got: dict, ref: dict, duplicates: tuple[int, ...] = ()):
    for key, expected in ref.items():
        actual = got[key]
        diff = _calc_diff(actual, expected)
        assert diff <= DIFF_TOL[key], f"{key}: calc_diff={diff:.3e} > {DIFF_TOL[key]}"
        for idx in duplicates:
            assert torch.equal(actual[idx], actual[0]), (
                f"{key}: duplicate token {idx} differs from token 0"
            )


# ------------------------------------------------------------------ CPU unit tests


def test_sm120_heuristics_cpu():
    assert _sm120.sm120_supported(4096, "bf16")
    assert _sm120.sm120_supported(5120, "bf16")
    assert _sm120.sm120_supported(7168, "bf16")
    assert not _sm120.sm120_supported(2048, "bf16")
    assert not _sm120.sm120_supported(5120, "col")
    assert not _sm120.sm120_supported(4096, "fp8_group128")

    # RTX PRO 5000 (default, 110 SMs) vs RTX PRO 6000 Server (188 SMs)
    splits, prod, parts, rb = _sm120.sm120_launch_config(1, 4096, False, 110, "")
    assert (splits, prod, parts) == (32, "warp_k", 1)
    assert rb == (30 * (1 << 20)) // (8 * 4096)

    splits, prod, parts, rb = _sm120.sm120_launch_config(
        1, 4096, False, 188, "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    )
    assert (splits, prod, parts) == (64, "warp_k", 1)
    assert rb == (38 * (1 << 20)) // (8 * 4096)

    splits, prod, parts, _ = _sm120.sm120_launch_config(24, 5120, True, 188, "")
    assert prod == "wg_k" and parts > 1

    # Deterministic mode always uses chunk + 16 splits
    for tokens in (1, 16, 24, 64, 256, 4096):
        splits, prod, _, _ = _sm120.sm120_launch_config(
            tokens, 5120, True, 188, "", deterministic=True
        )
        assert (splits, prod) == (16, "chunk")

    assert _sm120.sm120_scratch_floats(65, 16) == 2 * 16 * 1664
    assert not _sm120.sm120_use_tma("warp_k", "NVIDIA Graphics Device")
    assert _sm120.sm120_use_tma("wg_k", "NVIDIA Graphics Device")
    assert _sm120.sm120_use_tma("chunk", "NVIDIA Graphics Device")
    assert _sm120.sm120_use_tma(
        "warp_k", "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    )


# ------------------------------------------------------------------ SM120a GPU tests


@pytest.mark.parametrize("hidden", (4096, 5120, 7168))
@pytest.mark.parametrize("shifted", (False, True))
@pytest.mark.parametrize("tokens", (1, 7, 16, 17, 24, 32, 64, 65, 128, 256, 1024))
def test_sm120_mega_mhc_correctness(hidden, shifted, tokens):
    _require_sm120()
    inputs, duplicates = _make_inputs(
        tokens, hidden, shifted, seed=hidden * 10 + int(shifted) + tokens
    )
    ref = _mhc_reference(inputs)
    plan = prepare_mega_mhc(**inputs, sf_layout="bf16")
    out1 = {k: v.clone() for k, v in plan.run().items()}
    torch.cuda.synchronize()
    _check_outputs(out1, ref, duplicates)

    # Bitwise repeatability on a second run of the same plan
    out2 = plan.run()
    torch.cuda.synchronize()
    for k in ref:
        assert torch.equal(out1[k], out2[k]), f"{k} not bitwise repeatable"


@pytest.mark.parametrize("hidden", (4096, 5120, 7168))
@pytest.mark.parametrize("shifted", (False, True))
def test_sm120_mega_mhc_deterministic_batch_invariance(hidden, shifted):
    _require_sm120()
    sizes = (1, 16, 17, 64, 65, 200)
    full, _ = _make_inputs(max(sizes), hidden, shifted, seed=42)

    def slice_inputs(t):
        out = dict(full)
        for k in ("x", "residual", "post_mix", "comb_res_mix", "shifted_prev_mix"):
            if out[k] is not None:
                out[k] = out[k][:t].contiguous()
        return out

    base_plan = prepare_mega_mhc(
        **slice_inputs(sizes[0]), sf_layout="bf16", deterministic=True
    )
    base = {k: v.clone() for k, v in base_plan.run().items()}
    torch.cuda.synchronize()
    assert base_plan.config["num_splits"] == 16
    assert base_plan.config["regime"] == "chunk"

    for t in sizes[1:]:
        plan = prepare_mega_mhc(**slice_inputs(t), sf_layout="bf16", deterministic=True)
        got = plan.run()
        torch.cuda.synchronize()
        for k, ref_v in base.items():
            assert torch.equal(got[k][: sizes[0]], ref_v), (
                f"{k} changed between T={sizes[0]} and T={t}"
            )


@pytest.mark.parametrize("hidden,shifted", ((4096, False), (5120, True)))
def test_sm120_mega_mhc_cuda_graph_and_epochs(hidden, shifted):
    _require_sm120()
    tokens = 65
    inputs, duplicates = _make_inputs(tokens, hidden, shifted, seed=7)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        plan = prepare_mega_mhc(**inputs, sf_layout="bf16")
        plan.run()  # warm up before capture
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        plan.run()
    stream.synchronize()

    sms = plan.config["num_sms"]
    previous = plan.launch_epochs.cpu().tolist()
    assert len(previous) == sms
    assert len(set(previous)) == 1

    for repeat in range(6):
        with torch.cuda.stream(stream):
            inputs["x"].add_(0.015625)
            graph.replay()
        stream.synchronize()
        ref = _mhc_reference(inputs)
        _check_outputs(plan.outputs, ref, duplicates)
        current = plan.launch_epochs.cpu().tolist()
        assert current == [p + 1 for p in previous], (
            f"epoch mismatch at repeat {repeat}"
        )
        previous = current


def test_sm120_mega_mhc_caller_owned_buffers_and_errors(monkeypatch):
    _require_sm120()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    barriers = torch.zeros(
        (_sm120.SPLIT_BARRIER_WORDS,), dtype=torch.uint64, device="cuda"
    )
    epochs = torch.zeros((sms,), dtype=torch.uint64, device="cuda")

    # Two different shapes/token counts share caller-owned split_barriers + launch_epochs
    in1, dup1 = _make_inputs(1, 4096, False, seed=11)
    in2, dup2 = _make_inputs(128, 5120, True, seed=12)
    p1 = prepare_mega_mhc(
        **in1, sf_layout="bf16", split_barriers=barriers, launch_epochs=epochs
    )
    p2 = prepare_mega_mhc(
        **in2, sf_layout="bf16", split_barriers=barriers, launch_epochs=epochs
    )
    assert p1.launch_epochs is epochs and p2.launch_epochs is epochs
    for plan, inp, dup in ((p1, in1, dup1), (p2, in2, dup2), (p1, in1, dup1)):
        plan.run()
        torch.cuda.synchronize()
        _check_outputs(plan.outputs, _mhc_reference(inp), dup)
    assert epochs.cpu().tolist() == [3] * sms

    # Sliced launch_epochs view is refused
    storage = torch.zeros((sms + 4,), dtype=torch.uint64, device="cuda")
    with pytest.raises(ValueError, match="must own its whole storage"):
        prepare_mega_mhc(**in1, sf_layout="bf16", launch_epochs=storage[:sms])

    # Shared split_barriers with separate launch_epochs is refused
    other_epochs = torch.zeros((sms,), dtype=torch.uint64, device="cuda")
    with pytest.raises(ValueError, match="different launch_epochs"):
        prepare_mega_mhc(
            **in1, sf_layout="bf16", split_barriers=barriers, launch_epochs=other_epochs
        )
    with pytest.raises(ValueError, match="different launch_epochs"):
        prepare_mega_mhc(**in1, sf_layout="bf16", split_barriers=barriers)

    # Deleting earlier plans must keep the barrier pairing while barriers stays alive:
    # serial sharing with the same epochs works, re-pairing with fresh epochs is refused.
    import gc

    retained_barriers = torch.zeros(
        (_sm120.SPLIT_BARRIER_WORDS,), dtype=torch.uint64, device="cuda"
    )
    retained_epochs = torch.zeros((sms,), dtype=torch.uint64, device="cuda")
    p_tmp = prepare_mega_mhc(
        **in1,
        sf_layout="bf16",
        deterministic=True,
        split_barriers=retained_barriers,
        launch_epochs=retained_epochs,
    )
    p_tmp.run()
    torch.cuda.synchronize()
    del p_tmp
    gc.collect()
    with pytest.raises(ValueError, match="different launch_epochs"):
        prepare_mega_mhc(**in1, sf_layout="bf16", split_barriers=retained_barriers)
    with pytest.raises(ValueError, match="different launch_epochs"):
        prepare_mega_mhc(
            **in1,
            sf_layout="bf16",
            split_barriers=retained_barriers,
            launch_epochs=other_epochs,
        )
    p_serial = prepare_mega_mhc(
        **in1,
        sf_layout="bf16",
        deterministic=False,
        split_barriers=retained_barriers,
        launch_epochs=retained_epochs,
    )
    p_serial.run()
    torch.cuda.synchronize()
    _check_outputs(p_serial.outputs, _mhc_reference(in1), dup1)
    assert retained_epochs.cpu().tolist() == [2] * sms

    # Sliced split_barriers view is refused
    bar_storage = torch.zeros(
        (_sm120.SPLIT_BARRIER_WORDS + 4,), dtype=torch.uint64, device="cuda"
    )
    with pytest.raises(ValueError, match="must own its whole storage"):
        prepare_mega_mhc(
            **in1,
            sf_layout="bf16",
            split_barriers=bar_storage[: _sm120.SPLIT_BARRIER_WORDS],
        )

    # Misaligned (non-16-byte-aligned) contiguous views are refused
    flat_x = torch.zeros((1 * 4096 + 1,), dtype=torch.bfloat16, device="cuda")
    bad_in = dict(in1, x=flat_x[1:].view(1, 4096))
    with pytest.raises(ValueError, match="16-byte aligned"):
        prepare_mega_mhc(**bad_in, sf_layout="bf16")
    bad_out = {k: v.clone() for k, v in p1.outputs.items()}
    bad_out["y_bf16"] = flat_x[1:].view(1, 4096)
    with pytest.raises(ValueError, match="16-byte aligned"):
        prepare_mega_mhc(**in1, sf_layout="bf16", out=bad_out)

    # Overlapping buffers are refused (e.g., scratch aliasing split_barriers,
    # outputs aliasing inputs or each other)
    overlap_barriers = torch.zeros(
        (_sm120.SPLIT_BARRIER_WORDS,), dtype=torch.uint64, device="cuda"
    )
    scratch_floats = _sm120.sm120_scratch_floats(1, 16)
    with pytest.raises(ValueError, match="overlap"):
        prepare_mega_mhc(
            **in1,
            sf_layout="bf16",
            deterministic=True,
            split_barriers=overlap_barriers,
            scratch=overlap_barriers.view(torch.float32)[
                524288 : 524288 + scratch_floats
            ],
        )
    alias_out = {k: v.clone() for k, v in p1.outputs.items()}
    alias_out["y_bf16"] = in1["x"]
    with pytest.raises(ValueError, match="overlap"):
        prepare_mega_mhc(**in1, sf_layout="bf16", out=alias_out)
    alias_out2 = {k: v.clone() for k, v in p1.outputs.items()}
    alias_out2["y_bf16"] = alias_out2["new_residual"][:, 0, :]
    with pytest.raises(ValueError, match="overlap"):
        prepare_mega_mhc(**in1, sf_layout="bf16", out=alias_out2)

    # Disjoint 16-byte-aligned slices of a shared arena are permitted for scratch + outputs
    arena = torch.empty((1 << 20,), dtype=torch.uint8, device="cuda")

    def alloc_slice(offset, shape, dtype):
        nbytes = (
            int(torch.tensor(shape).prod().item())
            * torch.empty((), dtype=dtype).element_size()
        )
        nbytes_aligned = (nbytes + 15) // 16 * 16
        view = arena[offset : offset + nbytes].view(dtype).view(shape)
        return view, offset + nbytes_aligned

    off = 0
    arena_scratch, off = alloc_slice(off, (scratch_floats,), torch.float32)
    arena_out = {}
    arena_out["new_residual"], off = alloc_slice(off, (1, 4, 4096), torch.bfloat16)
    arena_out["new_post_mix"], off = alloc_slice(off, (1, 4, 1), torch.float32)
    arena_out["new_comb_res_mix"], off = alloc_slice(off, (1, 4, 4), torch.float32)
    arena_out["y_bf16"], off = alloc_slice(off, (1, 4096), torch.bfloat16)
    p_arena = prepare_mega_mhc(
        **in1,
        sf_layout="bf16",
        deterministic=True,
        out=arena_out,
        scratch=arena_scratch,
    )
    p_arena.run()
    torch.cuda.synchronize()
    _check_outputs(p_arena.outputs, _mhc_reference(in1), dup1)

    # Failed preparation (e.g., module load error) must not poison unused split_barriers
    retry_barriers = torch.zeros(
        (_sm120.SPLIT_BARRIER_WORDS,), dtype=torch.uint64, device="cuda"
    )

    def _boom(*_args, **_kwargs):
        raise RuntimeError("injected load failure")

    with monkeypatch.context() as mp:
        mp.setattr(_sm120, "load_sm120_program", _boom)
        with pytest.raises(RuntimeError, match="injected load failure"):
            prepare_mega_mhc(**in1, sf_layout="bf16", split_barriers=retry_barriers)
    gc.collect()
    p_retry = prepare_mega_mhc(**in1, sf_layout="bf16", split_barriers=retry_barriers)
    p_retry.run()
    torch.cuda.synchronize()
    _check_outputs(p_retry.outputs, _mhc_reference(in1), dup1)

    # update_fn() with no arg is a no-op; passing a new fn is refused
    p1.update_fn()
    with pytest.raises(ValueError, match="read the fn bound at plan time"):
        p1.update_fn(in1["fn"].clone())

    # Unsupported layouts / hidden / fnp
    for layout in ("col", "extra", "fp8_group128", "nvfp4"):
        kw = (
            {"fp4_global_scale": torch.ones(1, device="cuda")}
            if layout == "nvfp4"
            else {}
        )
        with pytest.raises(NotImplementedError, match="SM120a"):
            prepare_mega_mhc(**in1, sf_layout=layout, **kw)
    in_bad, _ = _make_inputs(16, 2048, False, seed=13)
    with pytest.raises(NotImplementedError, match="SM120a"):
        prepare_mega_mhc(**in_bad, sf_layout="bf16")
    with pytest.raises(ValueError, match="SM120a reads fn directly"):
        prepare_mega_mhc(
            **in1,
            sf_layout="bf16",
            fnp=torch.empty((3, 32, 4 * 4096), dtype=torch.bfloat16, device="cuda"),
        )


def _round_tf32_rna(t: torch.Tensor) -> torch.Tensor:
    """Round FP32 tensor to TF32 using round-to-nearest-away (cvt.rna.tf32.f32)."""
    u = t.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    # TF32 keeps top 19 bits (1 sign + 8 exp + 10 mantissa); round bit is bit 12.
    # For normal/subnormal non-NaN values, cvt.rna adds 0x1000 and truncates low 13 bits.
    rounded = (u + 0x1000) & ~0x1FFF
    return rounded.to(torch.int32).view(torch.float32)


def test_sm120_mega_mhc_h4096_tf32_precision_and_cancellation():
    """Verify SM120a's documented single-pass TF32 projection precision on H=4096:
    1) Typical relative L2 error vs full-precision FP32 reference is ~2e-5 (< 5e-5).
    2) Cancellation-sensitive fn values match the TF32-rounded reference closely,
       confirming cvt.rna.tf32.f32 rounding rather than SM100's 3-piece BF16 split."""
    _require_sm120()
    # 1. Realistic H=4096 normal inputs vs full-precision FP32 reference
    inputs, duplicates = _make_inputs(200, 4096, False, seed=2026)
    plan = prepare_mega_mhc(**inputs, sf_layout="bf16")
    plan.run()
    torch.cuda.synchronize()
    ref_fp32 = _mhc_reference(inputs)
    _check_outputs(plan.outputs, ref_fp32, duplicates)
    for key in ("new_post_mix", "new_comb_res_mix"):
        diff = (plan.outputs[key].float() - ref_fp32[key].float()).norm()
        denom = ref_fp32[key].float().norm().clamp_min(1e-12)
        assert float(diff / denom) < 5e-5, f"{key} rel L2 {float(diff / denom):.3e}"

    # 2. Cancellation-sensitive fn: low-order bits below TF32 mantissa cancel to 0
    #    after cvt.rna.tf32.f32, matching the TF32-quantized reference.
    inputs_c, _ = _make_inputs(1, 4096, False, seed=2026)
    inputs_c["x"].zero_()
    inputs_c["residual"].fill_(1.0)
    inputs_c["comb_res_mix"].copy_(torch.eye(4, device="cuda").view(1, 4, 4))
    inputs_c["mix_scales"].fill_(0.1)
    inputs_c["mix_bases"].zero_()
    inputs_c["fn"].zero_()
    inputs_c["fn"][4:8, :8192] = 2.0**-6 + 3.0 * 2.0**-19
    inputs_c["fn"][4:8, 8192:] = -(2.0**-6)
    plan_c = prepare_mega_mhc(**inputs_c, sf_layout="bf16")
    plan_c.run()
    torch.cuda.synchronize()
    inputs_tf32 = dict(inputs_c, fn=_round_tf32_rna(inputs_c["fn"]))
    ref_tf32 = _mhc_reference(inputs_tf32)
    assert _calc_diff(plan_c.outputs["new_post_mix"], ref_tf32["new_post_mix"]) < 1e-6


@pytest.mark.parametrize(
    "tokens,hidden,shifted,deterministic",
    (
        (1, 4096, False, True),  # chunk TMA, 8 chunks/task (multi-chunk stage reuse)
        (17, 5120, True, False),  # wg_k TMA, shifted exchange
        (17, 4096, False, False),  # wg_k TMA, normal exchange
    ),
)
def test_sm120_mega_mhc_tma_stage_reuse_graph_replay(
    tokens, hidden, shifted, deterministic
):
    """Repeated graph replays exercising multi-chunk TMA stage reuse and wg_k exchange."""
    _require_sm120()
    inputs, duplicates = _make_inputs(tokens, hidden, shifted, seed=31)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        plan = prepare_mega_mhc(**inputs, sf_layout="bf16", deterministic=deterministic)
        plan.run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        plan.run()
    stream.synchronize()
    for _ in range(4):
        with torch.cuda.stream(stream):
            inputs["x"].add_(0.015625)
            graph.replay()
        stream.synchronize()
        _check_outputs(plan.outputs, _mhc_reference(inputs), duplicates)
