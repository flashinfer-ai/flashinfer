# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM90 checkpointed GDN prefill contract from #9595.

Compare both native routes against an FP32 reference for ragged inputs and
T=8177 serving cases (hk=4, hv=12, D=128), including each checkpoint slot.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from flashinfer import gdn_prefill
from flashinfer.cute_dsl.availability import is_cute_dsl_arch_supported
from flashinfer.gdn_prefill import chunk_gated_delta_rule
from flashinfer.utils import is_sm90a_supported

from .reference_delta_rule import blockwise_delta_rule, exclusive_cumsum

_MAX_REL_L2 = 2e-2
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _skip_unless_sm90() -> None:
    if not torch.cuda.is_available() or not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("Requires Hopper (SM90)")
    if (
        gdn_prefill.chunk_gated_delta_rule_sm90 is None
        or gdn_prefill.cp_delta_rule_dsl_sm90 is None
        or not is_cute_dsl_arch_supported(9, 0)
    ):
        pytest.skip("Requires CuTe-DSL SM90 GDN prefill kernels")


def _assert_rel_l2_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    label: str,
) -> None:
    # Only FP8 state stores need a wider bound. Outputs stay BF16.
    max_rel_l2 = 1e-1 if got.dtype in _FP8_DTYPES else _MAX_REL_L2
    got_f = got.float()
    ref_f = ref.float()
    diff = (got_f - ref_f).abs()
    rel_l2 = float((diff.norm() / ref_f.norm().clamp_min(1e-12)).item())
    max_abs = float(diff.max().item())
    assert rel_l2 <= max_rel_l2, (
        f"{label}: rel_l2={rel_l2:.6f} exceeds {max_rel_l2:.6f} (max_abs={max_abs:.6f})"
    )


@torch.inference_mode()
def _fp32_reference_with_checkpoints(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha_linear: torch.Tensor,
    beta: torch.Tensor,
    seq_lens: list[int],
    *,
    scale: float,
    initial_state: torch.Tensor | None,
    checkpoint_every_n_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 reference built directly on ``reference_delta_rule.blockwise_delta_rule``.

    Returns ``(output, final_state[N,H,V,K], checkpoints[C,H,V,K])`` in the
    public ``[*, H, V, K]`` state layout.
    """
    device = q.device
    num_sab_heads = max(q.shape[1], v.shape[1])
    head_size = q.shape[2]

    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    alpha_f = alpha_linear.float()
    beta_f = beta.float()

    outputs: list[torch.Tensor] = []
    final_states: list[torch.Tensor] = []
    checkpoints: list[torch.Tensor] = []

    seq_offsets = exclusive_cumsum(seq_lens)
    for seq_idx, seq_len in enumerate(seq_lens):
        seq_start = seq_offsets[seq_idx]
        if initial_state is not None:
            # Public layout is [N, H, V, K]; blockwise_delta_rule uses [N, H, K, V].
            carried = initial_state[seq_idx : seq_idx + 1].float().transpose(-1, -2)
        else:
            carried = torch.zeros(
                (1, num_sab_heads, head_size, head_size),
                dtype=torch.float32,
                device=device,
            )

        tok = 0
        while tok < seq_len:
            seg_len = min(checkpoint_every_n_tokens, seq_len - tok)
            s = seq_start + tok
            e = s + seg_len
            seg_o, carried = blockwise_delta_rule(
                q_f[s:e],
                k_f[s:e],
                v_f[s:e],
                [seg_len],
                alpha=alpha_f[s:e],
                beta=beta_f[s:e],
                block_size=64,
                scale_factor=scale,
                state_dtype=torch.float32,
                initial_state=carried,
            )
            outputs.append(seg_o)
            tok += seg_len
            if seg_len == checkpoint_every_n_tokens:
                checkpoints.append(carried[0].transpose(-1, -2).clone())

        final_states.append(carried[0].transpose(-1, -2).clone())

    return (
        torch.cat(outputs, dim=0),
        torch.stack(final_states, dim=0),
        torch.stack(checkpoints, dim=0),
    )


def _make_serve_inputs(
    seq_lens: list[int],
    *,
    hk: int = 4,
    hv: int = 12,
    head_dim: int = 128,
    checkpoint_every_n_tokens: int = 64,
    state_dtype: torch.dtype = torch.float32,
    gate_domain: str = "linear",
    with_initial_state: bool = True,
    seed: int = 9595,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    total_tokens = sum(seq_lens)
    num_seqs = len(seq_lens)

    q = (
        F.normalize(
            torch.randn(
                (total_tokens, hk, head_dim),
                generator=gen,
                dtype=torch.float32,
                device=device,
            ),
            p=2.0,
            dim=-1,
        )
        .to(torch.bfloat16)
        .contiguous()
    )
    k = (
        F.normalize(
            torch.randn(
                (total_tokens, hk, head_dim),
                generator=gen,
                dtype=torch.float32,
                device=device,
            ),
            p=2.0,
            dim=-1,
        )
        .to(torch.bfloat16)
        .contiguous()
    )
    v = (
        (
            torch.randn(
                (total_tokens, hv, head_dim),
                generator=gen,
                dtype=torch.float32,
                device=device,
            )
            * 0.5
        )
        .to(torch.bfloat16)
        .contiguous()
    )

    log_g = -(
        0.001
        + 0.049
        * torch.rand(
            (total_tokens, hv), generator=gen, dtype=torch.float32, device=device
        )
    )
    alpha_linear = torch.exp(log_g).contiguous()
    g = log_g.contiguous() if gate_domain == "log" else alpha_linear
    beta = (
        0.05
        + 0.45
        * torch.rand(
            (total_tokens, hv), generator=gen, dtype=torch.float32, device=device
        )
    ).contiguous()

    cu_seqlens = torch.tensor(
        exclusive_cumsum(seq_lens), dtype=torch.int64, device=device
    )
    ckpt_counts = [s // checkpoint_every_n_tokens for s in seq_lens]
    ckpt_cu = exclusive_cumsum(ckpt_counts)
    checkpoint_cu_starts = torch.tensor(ckpt_cu, dtype=torch.int64, device=device)

    initial_state = (
        (
            torch.randn(
                (num_seqs, hv, head_dim, head_dim),
                generator=gen,
                dtype=torch.float32,
                device=device,
            )
            * 0.05
        ).to(state_dtype)
        if with_initial_state
        else None
    )

    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "alpha_linear": alpha_linear,
        "beta": beta,
        "cu_seqlens": cu_seqlens,
        "checkpoint_cu_starts": checkpoint_cu_starts,
        "total_ckpts": ckpt_cu[-1],
        "initial_state": initial_state,
        "scale": 1.0 / math.sqrt(head_dim),
    }


@torch.inference_mode()
def test_sm90_checkpointed_backend_rejections() -> None:
    _skip_unless_sm90()
    device = torch.device("cuda")
    inp = _make_serve_inputs([128, 128], seed=1)
    out = torch.empty_like(inp["v"])
    out_state = torch.empty_like(inp["initial_state"])
    ckpt = torch.empty(
        (inp["total_ckpts"], 12, 128, 128), dtype=torch.float32, device=device
    )

    common_kwargs = dict(
        q=inp["q"],
        k=inp["k"],
        v=inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        scale=inp["scale"],
        initial_state=inp["initial_state"],
        output_final_state=True,
        cu_seqlens=inp["cu_seqlens"],
        output=out,
        output_state=out_state,
        state_checkpoints=ckpt,
        checkpoint_cu_starts=inp["checkpoint_cu_starts"],
        checkpoint_every_n_tokens=64,
    )

    if gdn_prefill._CAKE_GDN_AVAILABLE and gdn_prefill._cake_gdn is not None:
        with pytest.raises(
            gdn_prefill._cake_gdn.CakeGDNUnsupportedError,
            match="SM100a/SM103a/SM107a",
        ):
            chunk_gated_delta_rule(**common_kwargs, backend="cake_gdn")
    else:
        with pytest.raises(RuntimeError, match="Cake GDN backend is not installed"):
            chunk_gated_delta_rule(**common_kwargs, backend="cake_gdn")

    with pytest.raises(ValueError, match="SM100/SM103/SM107"):
        chunk_gated_delta_rule(**common_kwargs, backend="cake_gdn", use_cp=True)

    with pytest.raises(NotImplementedError, match="checkpoint_every_n_tokens"):
        chunk_gated_delta_rule(**common_kwargs, backend="cudnn")


@torch.inference_mode()
@pytest.mark.parametrize("checkpoint_every_n_tokens", [64, 128])
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16, torch.float16, *_FP8_DTYPES], ids=str
)
@pytest.mark.parametrize(
    "seq_lens, gate_domain, with_initial_state",
    [
        ([200, 150], "linear", False),
        ([200, 150], "linear", True),
        ([200, 150], "log", True),
        # Exact serve-shaped contract from #9595: T=8177 over 2 seqs, 127 slots at N=64.
        ([4096, 4081], "linear", True),
        ([5000, 3177], "linear", True),
        ([5000, 3177], "log", True),
    ],
)
def test_sm90_cp_and_non_cp_checkpointed_numerical_contract(
    seq_lens: list[int],
    gate_domain: str,
    with_initial_state: bool,
    state_dtype: torch.dtype,
    checkpoint_every_n_tokens: int,
) -> None:
    _skip_unless_sm90()
    device = torch.device("cuda")
    hk, hv, head_dim = 4, 12, 128

    inp = _make_serve_inputs(
        seq_lens,
        hk=hk,
        hv=hv,
        head_dim=head_dim,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        gate_domain=gate_domain,
        state_dtype=state_dtype,
        with_initial_state=with_initial_state,
    )
    if sum(seq_lens) == 8177:
        assert inp["total_ckpts"] == {64: 127, 128: 63}[checkpoint_every_n_tokens]

    ref_o, ref_state, ref_ckpt = _fp32_reference_with_checkpoints(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["alpha_linear"],
        inp["beta"],
        seq_lens,
        scale=inp["scale"],
        initial_state=inp["initial_state"],
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
    )

    route_outputs = {}
    for use_cp in (False, True):
        route = "cp" if use_cp else "non_cp"
        out = torch.full_like(inp["v"], float("nan"))
        out_state = torch.full(
            (len(seq_lens), hv, head_dim, head_dim),
            float("nan"),
            dtype=torch.float32,
            device=device,
        ).to(state_dtype)
        ckpt = torch.full(
            (inp["total_ckpts"], hv, head_dim, head_dim),
            float("nan"),
            dtype=torch.float32,
            device=device,
        ).to(state_dtype)
        chunk_gated_delta_rule(
            q=inp["q"],
            k=inp["k"],
            v=inp["v"],
            g=inp["g"],
            beta=inp["beta"],
            scale=inp["scale"],
            initial_state=inp["initial_state"],
            output_final_state=True,
            cu_seqlens=inp["cu_seqlens"],
            use_qk_l2norm_in_kernel=False,
            output=out,
            output_state=out_state,
            state_checkpoints=ckpt,
            checkpoint_cu_starts=inp["checkpoint_cu_starts"],
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            use_cp=use_cp,
            backend="flashinfer",
            gate_domain=gate_domain,
        )
        torch.cuda.synchronize()

        assert torch.isfinite(out).all(), f"{route} produced non-finite output"
        assert torch.isfinite(out_state.float()).all(), (
            f"{route} produced non-finite output_state"
        )
        assert torch.isfinite(ckpt.float()).all(), (
            f"{route} left unwritten/non-finite checkpoint slots"
        )

        _assert_rel_l2_close(out, ref_o, label=f"{route} output vs ref")
        _assert_rel_l2_close(out_state, ref_state, label=f"{route} output_state vs ref")
        _assert_rel_l2_close(ckpt, ref_ckpt, label=f"{route} state_checkpoints vs ref")
        for slot in range(inp["total_ckpts"]):
            _assert_rel_l2_close(
                ckpt[slot],
                ref_ckpt[slot],
                label=f"{route} state_checkpoints[{slot}] vs ref",
            )
        route_outputs[route] = (out, out_state, ckpt)

    non_cp_o, non_cp_s, non_cp_c = route_outputs["non_cp"]
    cp_o, cp_s, cp_c = route_outputs["cp"]
    _assert_rel_l2_close(cp_o, non_cp_o, label="cp vs non_cp output")
    _assert_rel_l2_close(cp_s, non_cp_s, label="cp vs non_cp output_state")
    _assert_rel_l2_close(cp_c, non_cp_c, label="cp vs non_cp state_checkpoints")
