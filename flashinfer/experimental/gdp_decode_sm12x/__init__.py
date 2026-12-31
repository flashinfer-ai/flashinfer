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

"""Launch the SM12x GDP recurrence without host reads of any slot or gate."""

from functools import cache

import torch
from packaging.version import Version

from ... import cake_gdp_backend as gdp


@cache
def _get_kernel():
    import triton

    # On 3.8 the FP32 recurrence can change with the snapshot destination.
    if Version(triton.__version__) < Version("3.9"):
        raise RuntimeError(
            f"SM12x GDP decode requires Triton >= 3.9, found {triton.__version__}"
        )

    from .kernel import decode

    return decode


def run(
    q,
    k,
    v,
    pool,
    read,
    A_log,
    a,
    dt_bias,
    b,
    scale,
    output,
    scatter,
    disable_state_update,
    use_qk_l2norm,
    write,
    rand_seed,
    philox_rounds,
    lower_bound,
    state_checkpoints=None,
):
    if not isinstance(q, torch.Tensor) or q.ndim != 4 or not q.is_cuda:
        raise ValueError("q must be a CUDA tensor [B, T, H, 128]")
    device = q.device
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        raise ValueError("Triton GDP decode requires SM120 or SM121")
    B, T, H, K = q.shape
    if T > 16 or K != 128 or H == 0:
        raise ValueError("expected T <= 16, H > 0 and K = 128")
    if (
        not isinstance(k, torch.Tensor)
        or k.ndim != 5
        or k.size(2) not in gdp.NUM_HOUSEHOLDER
    ):
        raise ValueError(
            "k must be [B, T, num_householder, H, 128] with 1 to 4 updates"
        )
    n = k.size(2)
    model_dtypes = (torch.bfloat16, torch.float16)
    gdp._check_tensor(q, "q", shape=(B, T, H, K), device=device, dtypes=model_dtypes)
    for x, name, shape in (
        (k, "k", (B, T, n, H, K)),
        (v, "v", (B, T, n, H, 64)),
        (a, "a", (B, T, H)),
        (b, "b", (B, T, n, H)),
    ):
        gdp._check_tensor(x, name, shape=shape, device=device, dtypes=(q.dtype,))
    gdp._check_tensor(
        A_log, "A_log", shape=(H,), device=device, dtypes=(torch.float32,)
    )
    gdp._check_tensor(
        dt_bias,
        "dt_bias",
        shape=(H,),
        device=device,
        dtypes=(torch.float32, *model_dtypes),
    )
    gdp._state_pool(pool, heads=H, device=device)
    bound = gdp._lower_bound(lower_bound)
    if rand_seed is not None:
        if pool.dtype != torch.float16:
            raise ValueError("rand_seed requires a float16 state pool")
        rand_seed, philox_rounds = gdp._rounding(pool, rand_seed, philox_rounds)
    gdp._check_tensor(
        read,
        "initial_state_indices",
        shape=(B,),
        device=device,
        dtypes=(torch.int32, torch.int64),
    )
    if write is None:
        write = read
    else:
        gdp._check_tensor(
            write,
            "output_state_indices",
            shape=(B,),
            device=device,
            dtypes=(torch.int32, torch.int64),
        )
    if scatter is not None:
        if disable_state_update:
            raise ValueError("ssm_state_indices requires disable_state_update=False")
        gdp._check_tensor(
            scatter,
            "ssm_state_indices",
            shape=(B, T),
            device=device,
            dtypes=(torch.int32,),
        )
    if output is not None:
        gdp._check_tensor(
            output, "output", shape=(B, T, H, 64), device=device, dtypes=model_dtypes
        )
    if state_checkpoints is not None:
        from ...gdp_checkpoint import check_disjoint

        if scatter is None:
            raise ValueError("state_checkpoints requires ssm_state_indices")
        if (
            not isinstance(state_checkpoints, torch.Tensor)
            or state_checkpoints.ndim != 4
            or state_checkpoints.size(0) == 0
            or state_checkpoints.shape[1:] != (H, 64, 128)
            or state_checkpoints.device != device
            or state_checkpoints.dtype != pool.dtype
            or not state_checkpoints.is_contiguous()
            or (torch.is_grad_enabled() and state_checkpoints.requires_grad)
            or (
                torch.is_inference(state_checkpoints)
                and not torch.is_inference_mode_enabled()
            )
        ):
            raise ValueError(
                "state_checkpoints must be writable, contiguous [P,H,64,128] "
                "on the same device with the state pool dtype"
            )
        check_disjoint(
            output, pool, message="output must be disjoint from initial_state"
        )
        check_disjoint(
            state_checkpoints,
            pool,
            read,
            write if write is not read else None,
            scatter,
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            output,
            rand_seed,
        )
    if output is None:
        output = q.new_zeros((B, T, H, 64))
    if B == 0 or T == 0:
        return output, pool

    decode = _get_kernel()

    # One warp reduces each K row locally. Split V for parallelism even at B=1.
    block_v = 8
    with torch.cuda.device(device):
        decode[(B * H, 64 // block_v)](
            q,
            k,
            v,
            pool,
            read,
            A_log,
            a,
            dt_bias,
            b,
            output,
            scatter,
            state_checkpoints,
            None if disable_state_update or scatter is not None else write,
            rand_seed,
            K**-0.5 if scale is None else float(scale),
            bound,
            pool.size(0),
            state_checkpoints.size(0) if state_checkpoints is not None else None,
            T,
            H,
            n,
            q.stride(),
            k.stride(),
            v.stride(),
            pool.stride(),
            read.stride(0),
            A_log.stride(0),
            a.stride(),
            dt_bias.stride(0),
            b.stride(),
            output.stride(),
            scatter.stride() if scatter is not None else (0, 0),
            write.stride(0),
            bool(use_qk_l2norm),
            philox_rounds if rand_seed is not None else 0,
            block_v,
            num_warps=1,
            # Keep identical FP32 arithmetic across pool dtypes and seeds.
            # Only the explicit FMA in the state update should contract.
            enable_fp_fusion=False,
        )
    return output, pool
