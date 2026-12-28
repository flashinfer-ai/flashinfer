# SPDX-License-Identifier: Apache-2.0
"""Packed K64 and V64 operand shapes used by both DeCo backends."""

import torch

from flashinfer.experimental.deco_bsa_q64._shared.constants import (
    HEAD_DIM,
    QK_CHANNELS,
    QK_ROW_BYTES,
    QK_SCALE_ATOMS,
    key_tiles,
)


K_STEPS = QK_CHANNELS // 64
KA_BYTES = 64 * 32
K_CODE_BYTES = K_STEPS * KA_BYTES
K_BYTES = K_CODE_BYTES + K_STEPS * 32 * 8
V_BYTES = 64 * HEAD_DIM
V_PAYLOAD_BYTES = V_BYTES + 4 * 256

MIN_SCORE_LOG2 = -10
HOST_BUFFERS = (
    "q4",
    "k4",
    "q_sf",
    "k_sf",
    "score_scale",
    "v8",
    "v_mean",
    "v8_scale",
    "v_flags",
    "ut",
    "vmax",
    "gmax",
    "prov",
    "done",
)


def fp8_layout(b, s, h, nsm):
    from .chain import scratch

    t = key_tiles(s)
    return dict(
        q4=(torch.uint8, (b, s, h, QK_ROW_BYTES)),
        k4=(torch.uint8, (b, s, h, QK_ROW_BYTES)),
        q_sf=(torch.uint8, (b, h, t, QK_SCALE_ATOMS, 512)),
        k_sf=(torch.uint8, (b, h, t, QK_SCALE_ATOMS, 512)),
        v8=(torch.float8_e4m3fn, (b, s, h, HEAD_DIM)),
        v_mean=(torch.bfloat16, (b, h, t * 8, HEAD_DIM)),
        score_scale=(torch.float32, (1,)),
        v8_scale=(torch.float32, (1,)),
        v_flags=(torch.int32, (b, h, t)),
        partial=(torch.float32, (1,)),
        **scratch(b, s, h, nsm),
    )
