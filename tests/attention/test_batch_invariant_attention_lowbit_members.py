# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The LSE member and the sink member of the low-bit KV classes of the batch-invariant attention (``attention.e4m3kv`` /
``attention.e5m2kv`` / ``attention.nvfp4kv`` / ``attention.e4m3kv_th`` / ``attention.e5m2kv_th``), in both mask modes and on
the three wrappers: bitwise tests only, and the device-free checks of the members' receipts, terms and kernel names.

Both members read a row's final ``(m, l)``. The scales of a low-bit class are where the members need them: the per-tensor
key scale is inside the softmax constant ``c`` and the token-head key scales inside the scores, so the LSE is that of the
scaled scores and the sink logit meets the scaled maximum; no value scale enters ``(m, l)``, so the LSE does not move with
one, and the per-tensor value scale multiplies the output once, after the sink's normaliser. The oracles:

* the bf16 class's members over the class's exact leaves, with the key scale folded into ``sm_scale`` and the value scales 1
  (for the token-head-scale classes: one power-of-two key scale for every key), bit for bit -- output and LSE, with and
  without sinks;
* the LSE of a run with the class's own value scales is the LSE of the run with unit value scales, bit for bit;
* for the token-head-scale classes with their own scales, the specification's sink member evaluated on the CPU
  (``ExactModel``) on problems whose opaque steps are exact.
"""

import math

import pytest
import torch

import flashinfer
from flashinfer import batch_invariant as bi
from flashinfer.attention.batch_invariant import fixup, spec
from flashinfer.attention.batch_invariant.blocks.compile import kernel_name
from flashinfer.batch_invariant.fp_interface.term import sexpr
from tests.attention.test_batch_invariant_attention import (
    WRAPPERS,
    bits,
    sink_logits,
    workspace,
)
from tests.attention.test_batch_invariant_attention import (
    run_paged_prefill as bf16_paged_prefill,
)
from tests.attention.test_batch_invariant_attention import (
    run_ragged_prefill as bf16_ragged_prefill,
)
from tests.attention.test_batch_invariant_attention_lowbit_kv import needs_device
from tests.attention.test_batch_invariant_attention_lowbit_noncausal import (
    BF16,
    FP8,
    KINDS,
    Case,
)
from tests.attention.test_batch_invariant_attention_token_head_sf import (
    SM_EXACT,
    ExactModel,
    exact_problem,
)

KIND = pytest.mark.parametrize("kind", KINDS)
HEAD_DIMS = pytest.mark.parametrize("D", [64, 128, 256])
MODE = pytest.mark.parametrize("causal", [True, False], ids=["causal", "noncausal"])
MEMBERS = (
    ("lse-log2", dict(lse_base="log2")),
    ("lse-ln", dict(lse_base="ln")),
    ("sink", dict(sinks=True)),
    ("sink-lse-log2", dict(sinks=True, lse_base="log2")),
    ("sink-lse-ln", dict(sinks=True, lse_base="ln")),
)
#: The recorded receipts of the members: ``(kind, D, causal, member) -> fingerprint``.
MEMBER_FINGERPRINTS = {
    ("e4m3", 64, True, "lse-log2"): "attn-e4m3kv-d64-lse-log2-62c6e45d5160bbb4",
    ("e4m3", 64, True, "lse-ln"): "attn-e4m3kv-d64-lse-ln-369297f66c17f00c",
    ("e4m3", 64, True, "sink"): "attn-e4m3kv-d64-sink-4de004321903c3f1",
    (
        "e4m3",
        64,
        True,
        "sink-lse-log2",
    ): "attn-e4m3kv-d64-sink-lse-log2-3eaad5f4ec12bcd8",
    ("e4m3", 64, True, "sink-lse-ln"): "attn-e4m3kv-d64-sink-lse-ln-f9ae58f1c525e4e8",
    ("e4m3", 64, False, "lse-log2"): "attn-e4m3kv-d64-nc-lse-log2-80650f5c388445b0",
    ("e4m3", 64, False, "lse-ln"): "attn-e4m3kv-d64-nc-lse-ln-a49f90631ebfcdce",
    ("e4m3", 64, False, "sink"): "attn-e4m3kv-d64-nc-sink-e489b679c1afd4bc",
    (
        "e4m3",
        64,
        False,
        "sink-lse-log2",
    ): "attn-e4m3kv-d64-nc-sink-lse-log2-163f303140d1c82d",
    (
        "e4m3",
        64,
        False,
        "sink-lse-ln",
    ): "attn-e4m3kv-d64-nc-sink-lse-ln-e270794e1b19efe7",
    ("e4m3", 128, True, "lse-log2"): "attn-e4m3kv-d128-lse-log2-5d2be3e7e66a40c6",
    ("e4m3", 128, True, "lse-ln"): "attn-e4m3kv-d128-lse-ln-39b8675509728872",
    ("e4m3", 128, True, "sink"): "attn-e4m3kv-d128-sink-f55cec18e3ffc9d1",
    (
        "e4m3",
        128,
        True,
        "sink-lse-log2",
    ): "attn-e4m3kv-d128-sink-lse-log2-bb887c5f50597c67",
    ("e4m3", 128, True, "sink-lse-ln"): "attn-e4m3kv-d128-sink-lse-ln-54d032f82ded80f7",
    ("e4m3", 128, False, "lse-log2"): "attn-e4m3kv-d128-nc-lse-log2-4d88402b79ac2fc2",
    ("e4m3", 128, False, "lse-ln"): "attn-e4m3kv-d128-nc-lse-ln-6c2bf55ffcbce9de",
    ("e4m3", 128, False, "sink"): "attn-e4m3kv-d128-nc-sink-748eef61410a631f",
    (
        "e4m3",
        128,
        False,
        "sink-lse-log2",
    ): "attn-e4m3kv-d128-nc-sink-lse-log2-1262fc84ed50a2db",
    (
        "e4m3",
        128,
        False,
        "sink-lse-ln",
    ): "attn-e4m3kv-d128-nc-sink-lse-ln-46c5f0736cfecca9",
    ("e4m3", 256, True, "lse-log2"): "attn-e4m3kv-d256-lse-log2-2aefd745addc2ab1",
    ("e4m3", 256, True, "lse-ln"): "attn-e4m3kv-d256-lse-ln-b5241afb02018f83",
    ("e4m3", 256, True, "sink"): "attn-e4m3kv-d256-sink-8047b99dc2548f81",
    (
        "e4m3",
        256,
        True,
        "sink-lse-log2",
    ): "attn-e4m3kv-d256-sink-lse-log2-7af93c73826ba8fa",
    ("e4m3", 256, True, "sink-lse-ln"): "attn-e4m3kv-d256-sink-lse-ln-b3aa2cf9c8d82386",
    ("e4m3", 256, False, "lse-log2"): "attn-e4m3kv-d256-nc-lse-log2-3c6e3b29c26ca026",
    ("e4m3", 256, False, "lse-ln"): "attn-e4m3kv-d256-nc-lse-ln-bb43726326f7980a",
    ("e4m3", 256, False, "sink"): "attn-e4m3kv-d256-nc-sink-c4c1d06726113411",
    (
        "e4m3",
        256,
        False,
        "sink-lse-log2",
    ): "attn-e4m3kv-d256-nc-sink-lse-log2-5197f78527eef15c",
    (
        "e4m3",
        256,
        False,
        "sink-lse-ln",
    ): "attn-e4m3kv-d256-nc-sink-lse-ln-574d8a1615bc34ee",
    ("e5m2", 64, True, "lse-log2"): "attn-e5m2kv-d64-lse-log2-05394fab7435fc7a",
    ("e5m2", 64, True, "lse-ln"): "attn-e5m2kv-d64-lse-ln-962bf538d96e9c98",
    ("e5m2", 64, True, "sink"): "attn-e5m2kv-d64-sink-769648f95a31c966",
    (
        "e5m2",
        64,
        True,
        "sink-lse-log2",
    ): "attn-e5m2kv-d64-sink-lse-log2-0b7983a74aced1be",
    ("e5m2", 64, True, "sink-lse-ln"): "attn-e5m2kv-d64-sink-lse-ln-1a096cce4edd00ea",
    ("e5m2", 64, False, "lse-log2"): "attn-e5m2kv-d64-nc-lse-log2-29ddb8ad7ed5a596",
    ("e5m2", 64, False, "lse-ln"): "attn-e5m2kv-d64-nc-lse-ln-3fd2644465b330da",
    ("e5m2", 64, False, "sink"): "attn-e5m2kv-d64-nc-sink-77d11646c15bdaff",
    (
        "e5m2",
        64,
        False,
        "sink-lse-log2",
    ): "attn-e5m2kv-d64-nc-sink-lse-log2-34641bfd80db0812",
    (
        "e5m2",
        64,
        False,
        "sink-lse-ln",
    ): "attn-e5m2kv-d64-nc-sink-lse-ln-0d58a7e539c22b5d",
    ("e5m2", 128, True, "lse-log2"): "attn-e5m2kv-d128-lse-log2-41dc781614360d76",
    ("e5m2", 128, True, "lse-ln"): "attn-e5m2kv-d128-lse-ln-f4f0c81d3be5e4be",
    ("e5m2", 128, True, "sink"): "attn-e5m2kv-d128-sink-f7d4e8fae9ee2ec8",
    (
        "e5m2",
        128,
        True,
        "sink-lse-log2",
    ): "attn-e5m2kv-d128-sink-lse-log2-e0ec3b47357d6c19",
    ("e5m2", 128, True, "sink-lse-ln"): "attn-e5m2kv-d128-sink-lse-ln-b1f449f33c323ff4",
    ("e5m2", 128, False, "lse-log2"): "attn-e5m2kv-d128-nc-lse-log2-2682622dee78c055",
    ("e5m2", 128, False, "lse-ln"): "attn-e5m2kv-d128-nc-lse-ln-e03ec98da04cf967",
    ("e5m2", 128, False, "sink"): "attn-e5m2kv-d128-nc-sink-b85987f80915d420",
    (
        "e5m2",
        128,
        False,
        "sink-lse-log2",
    ): "attn-e5m2kv-d128-nc-sink-lse-log2-8ae92231aa4e3893",
    (
        "e5m2",
        128,
        False,
        "sink-lse-ln",
    ): "attn-e5m2kv-d128-nc-sink-lse-ln-daca48a373f567ce",
    ("e5m2", 256, True, "lse-log2"): "attn-e5m2kv-d256-lse-log2-aef07bf5a6ab94bf",
    ("e5m2", 256, True, "lse-ln"): "attn-e5m2kv-d256-lse-ln-34dcad235cae19b2",
    ("e5m2", 256, True, "sink"): "attn-e5m2kv-d256-sink-e9fc2dadafce2d12",
    (
        "e5m2",
        256,
        True,
        "sink-lse-log2",
    ): "attn-e5m2kv-d256-sink-lse-log2-120b8bb5f538350d",
    ("e5m2", 256, True, "sink-lse-ln"): "attn-e5m2kv-d256-sink-lse-ln-c0bb1c12555139c9",
    ("e5m2", 256, False, "lse-log2"): "attn-e5m2kv-d256-nc-lse-log2-ecbb4f82bcf98fb0",
    ("e5m2", 256, False, "lse-ln"): "attn-e5m2kv-d256-nc-lse-ln-d26f077f728fc107",
    ("e5m2", 256, False, "sink"): "attn-e5m2kv-d256-nc-sink-54e6605634fbff82",
    (
        "e5m2",
        256,
        False,
        "sink-lse-log2",
    ): "attn-e5m2kv-d256-nc-sink-lse-log2-d1bc85e94f9dc189",
    (
        "e5m2",
        256,
        False,
        "sink-lse-ln",
    ): "attn-e5m2kv-d256-nc-sink-lse-ln-add5c808943fc842",
    ("nvfp4", 64, True, "lse-log2"): "attn-nvfp4kv-d64-lse-log2-4c6e2690a123029d",
    ("nvfp4", 64, True, "lse-ln"): "attn-nvfp4kv-d64-lse-ln-5b864bc1050cb0c7",
    ("nvfp4", 64, True, "sink"): "attn-nvfp4kv-d64-sink-ec8d68b664d4c841",
    (
        "nvfp4",
        64,
        True,
        "sink-lse-log2",
    ): "attn-nvfp4kv-d64-sink-lse-log2-bd82c9a22dfaa9dd",
    ("nvfp4", 64, True, "sink-lse-ln"): "attn-nvfp4kv-d64-sink-lse-ln-0f0033e44fff0756",
    ("nvfp4", 64, False, "lse-log2"): "attn-nvfp4kv-d64-nc-lse-log2-daffceee2a75f819",
    ("nvfp4", 64, False, "lse-ln"): "attn-nvfp4kv-d64-nc-lse-ln-a7d4ba530b5e7738",
    ("nvfp4", 64, False, "sink"): "attn-nvfp4kv-d64-nc-sink-fbdcb117ed2b09e0",
    (
        "nvfp4",
        64,
        False,
        "sink-lse-log2",
    ): "attn-nvfp4kv-d64-nc-sink-lse-log2-4237658003386c2f",
    (
        "nvfp4",
        64,
        False,
        "sink-lse-ln",
    ): "attn-nvfp4kv-d64-nc-sink-lse-ln-949c31996a58a25f",
    ("nvfp4", 128, True, "lse-log2"): "attn-nvfp4kv-d128-lse-log2-fec3aa925eb21e73",
    ("nvfp4", 128, True, "lse-ln"): "attn-nvfp4kv-d128-lse-ln-a78f2dc6dbe61550",
    ("nvfp4", 128, True, "sink"): "attn-nvfp4kv-d128-sink-dc1263816e20fdba",
    (
        "nvfp4",
        128,
        True,
        "sink-lse-log2",
    ): "attn-nvfp4kv-d128-sink-lse-log2-c3b290aead2bfd9c",
    (
        "nvfp4",
        128,
        True,
        "sink-lse-ln",
    ): "attn-nvfp4kv-d128-sink-lse-ln-0cc869984c7aa4c6",
    ("nvfp4", 128, False, "lse-log2"): "attn-nvfp4kv-d128-nc-lse-log2-16783cf5fd83374d",
    ("nvfp4", 128, False, "lse-ln"): "attn-nvfp4kv-d128-nc-lse-ln-884b3a7ce1283e58",
    ("nvfp4", 128, False, "sink"): "attn-nvfp4kv-d128-nc-sink-5e29706a3601100d",
    (
        "nvfp4",
        128,
        False,
        "sink-lse-log2",
    ): "attn-nvfp4kv-d128-nc-sink-lse-log2-5043d70d0e938406",
    (
        "nvfp4",
        128,
        False,
        "sink-lse-ln",
    ): "attn-nvfp4kv-d128-nc-sink-lse-ln-2a8c4185901d9576",
    ("nvfp4", 256, True, "lse-log2"): "attn-nvfp4kv-d256-lse-log2-2dcaf834d61bbc5a",
    ("nvfp4", 256, True, "lse-ln"): "attn-nvfp4kv-d256-lse-ln-fa4487227dadac8e",
    ("nvfp4", 256, True, "sink"): "attn-nvfp4kv-d256-sink-8963bf307b99f7ff",
    (
        "nvfp4",
        256,
        True,
        "sink-lse-log2",
    ): "attn-nvfp4kv-d256-sink-lse-log2-58099ec7a80f9fb5",
    (
        "nvfp4",
        256,
        True,
        "sink-lse-ln",
    ): "attn-nvfp4kv-d256-sink-lse-ln-931a3070652dddff",
    ("nvfp4", 256, False, "lse-log2"): "attn-nvfp4kv-d256-nc-lse-log2-f45e5a7c41a59726",
    ("nvfp4", 256, False, "lse-ln"): "attn-nvfp4kv-d256-nc-lse-ln-7a0d961dbfd1a8f7",
    ("nvfp4", 256, False, "sink"): "attn-nvfp4kv-d256-nc-sink-1de0ab9c2d9b2d15",
    (
        "nvfp4",
        256,
        False,
        "sink-lse-log2",
    ): "attn-nvfp4kv-d256-nc-sink-lse-log2-7cc297579f902de9",
    (
        "nvfp4",
        256,
        False,
        "sink-lse-ln",
    ): "attn-nvfp4kv-d256-nc-sink-lse-ln-eb8a6cc1b2ab01c1",
    ("e4m3th", 64, True, "lse-log2"): "attn-e4m3kv_th-d64-lse-log2-f3e6870a05492361",
    ("e4m3th", 64, True, "lse-ln"): "attn-e4m3kv_th-d64-lse-ln-c4cb6748becbcbb1",
    ("e4m3th", 64, True, "sink"): "attn-e4m3kv_th-d64-sink-5bf0f6525dc8bf4c",
    (
        "e4m3th",
        64,
        True,
        "sink-lse-log2",
    ): "attn-e4m3kv_th-d64-sink-lse-log2-60b34c05f7044e13",
    (
        "e4m3th",
        64,
        True,
        "sink-lse-ln",
    ): "attn-e4m3kv_th-d64-sink-lse-ln-cc1ad0839387fdc7",
    (
        "e4m3th",
        64,
        False,
        "lse-log2",
    ): "attn-e4m3kv_th-d64-nc-lse-log2-18e297bc7326896a",
    ("e4m3th", 64, False, "lse-ln"): "attn-e4m3kv_th-d64-nc-lse-ln-b221ceb3dc892ec2",
    ("e4m3th", 64, False, "sink"): "attn-e4m3kv_th-d64-nc-sink-7f84541f5cdd6839",
    (
        "e4m3th",
        64,
        False,
        "sink-lse-log2",
    ): "attn-e4m3kv_th-d64-nc-sink-lse-log2-67e461b93215a8c1",
    (
        "e4m3th",
        64,
        False,
        "sink-lse-ln",
    ): "attn-e4m3kv_th-d64-nc-sink-lse-ln-8bc7d1ff91a21524",
    ("e4m3th", 128, True, "lse-log2"): "attn-e4m3kv_th-d128-lse-log2-b077056cff4cf437",
    ("e4m3th", 128, True, "lse-ln"): "attn-e4m3kv_th-d128-lse-ln-c2063e4eb2723faa",
    ("e4m3th", 128, True, "sink"): "attn-e4m3kv_th-d128-sink-b033c8159ba9dc97",
    (
        "e4m3th",
        128,
        True,
        "sink-lse-log2",
    ): "attn-e4m3kv_th-d128-sink-lse-log2-a084db82381baed0",
    (
        "e4m3th",
        128,
        True,
        "sink-lse-ln",
    ): "attn-e4m3kv_th-d128-sink-lse-ln-bbbf920af5f7d2fa",
    (
        "e4m3th",
        128,
        False,
        "lse-log2",
    ): "attn-e4m3kv_th-d128-nc-lse-log2-70ee0ac36e5c69db",
    ("e4m3th", 128, False, "lse-ln"): "attn-e4m3kv_th-d128-nc-lse-ln-9e5ccd83f4aa6ceb",
    ("e4m3th", 128, False, "sink"): "attn-e4m3kv_th-d128-nc-sink-0fda0f64f2c48ba9",
    (
        "e4m3th",
        128,
        False,
        "sink-lse-log2",
    ): "attn-e4m3kv_th-d128-nc-sink-lse-log2-2c6e9ef64c95b564",
    (
        "e4m3th",
        128,
        False,
        "sink-lse-ln",
    ): "attn-e4m3kv_th-d128-nc-sink-lse-ln-a4ad1b0a371af269",
    ("e4m3th", 256, True, "lse-log2"): "attn-e4m3kv_th-d256-lse-log2-fd01be833f7fae36",
    ("e4m3th", 256, True, "lse-ln"): "attn-e4m3kv_th-d256-lse-ln-19c881a5fc583898",
    ("e4m3th", 256, True, "sink"): "attn-e4m3kv_th-d256-sink-5d44430672577551",
    (
        "e4m3th",
        256,
        True,
        "sink-lse-log2",
    ): "attn-e4m3kv_th-d256-sink-lse-log2-8e1a3c5facae6f16",
    (
        "e4m3th",
        256,
        True,
        "sink-lse-ln",
    ): "attn-e4m3kv_th-d256-sink-lse-ln-b518735749b0d644",
    (
        "e4m3th",
        256,
        False,
        "lse-log2",
    ): "attn-e4m3kv_th-d256-nc-lse-log2-8d41439ee15a9e0f",
    ("e4m3th", 256, False, "lse-ln"): "attn-e4m3kv_th-d256-nc-lse-ln-6b96de9a4b24015e",
    ("e4m3th", 256, False, "sink"): "attn-e4m3kv_th-d256-nc-sink-0b5ccf0f7d0ee15b",
    (
        "e4m3th",
        256,
        False,
        "sink-lse-log2",
    ): "attn-e4m3kv_th-d256-nc-sink-lse-log2-f6ecb2a3976d1948",
    (
        "e4m3th",
        256,
        False,
        "sink-lse-ln",
    ): "attn-e4m3kv_th-d256-nc-sink-lse-ln-05fecb516b5e0649",
    ("e5m2th", 64, True, "lse-log2"): "attn-e5m2kv_th-d64-lse-log2-6b97e6b48a9c92da",
    ("e5m2th", 64, True, "lse-ln"): "attn-e5m2kv_th-d64-lse-ln-1ad50455173fff32",
    ("e5m2th", 64, True, "sink"): "attn-e5m2kv_th-d64-sink-abe4cc6bef60be99",
    (
        "e5m2th",
        64,
        True,
        "sink-lse-log2",
    ): "attn-e5m2kv_th-d64-sink-lse-log2-c1cd0f23e9339df7",
    (
        "e5m2th",
        64,
        True,
        "sink-lse-ln",
    ): "attn-e5m2kv_th-d64-sink-lse-ln-fdbf8df4d55e2ec6",
    (
        "e5m2th",
        64,
        False,
        "lse-log2",
    ): "attn-e5m2kv_th-d64-nc-lse-log2-1bf94cdf69842b62",
    ("e5m2th", 64, False, "lse-ln"): "attn-e5m2kv_th-d64-nc-lse-ln-3b1501384870b855",
    ("e5m2th", 64, False, "sink"): "attn-e5m2kv_th-d64-nc-sink-b98ffb854d76d4f0",
    (
        "e5m2th",
        64,
        False,
        "sink-lse-log2",
    ): "attn-e5m2kv_th-d64-nc-sink-lse-log2-16c1273dc02e3e25",
    (
        "e5m2th",
        64,
        False,
        "sink-lse-ln",
    ): "attn-e5m2kv_th-d64-nc-sink-lse-ln-fc1b92326f5eadaa",
    ("e5m2th", 128, True, "lse-log2"): "attn-e5m2kv_th-d128-lse-log2-e15849bd4c438983",
    ("e5m2th", 128, True, "lse-ln"): "attn-e5m2kv_th-d128-lse-ln-be19346d574cabb4",
    ("e5m2th", 128, True, "sink"): "attn-e5m2kv_th-d128-sink-2900e718e33962ec",
    (
        "e5m2th",
        128,
        True,
        "sink-lse-log2",
    ): "attn-e5m2kv_th-d128-sink-lse-log2-c7bee2b068846040",
    (
        "e5m2th",
        128,
        True,
        "sink-lse-ln",
    ): "attn-e5m2kv_th-d128-sink-lse-ln-d6fc52f526021cb5",
    (
        "e5m2th",
        128,
        False,
        "lse-log2",
    ): "attn-e5m2kv_th-d128-nc-lse-log2-5bc91b8f5ac204c0",
    ("e5m2th", 128, False, "lse-ln"): "attn-e5m2kv_th-d128-nc-lse-ln-eb96ec8a8d2a04bd",
    ("e5m2th", 128, False, "sink"): "attn-e5m2kv_th-d128-nc-sink-34a202b3221e0976",
    (
        "e5m2th",
        128,
        False,
        "sink-lse-log2",
    ): "attn-e5m2kv_th-d128-nc-sink-lse-log2-d3140bb472036d29",
    (
        "e5m2th",
        128,
        False,
        "sink-lse-ln",
    ): "attn-e5m2kv_th-d128-nc-sink-lse-ln-ce646d8e77372877",
    ("e5m2th", 256, True, "lse-log2"): "attn-e5m2kv_th-d256-lse-log2-33e21e3aa89e54e4",
    ("e5m2th", 256, True, "lse-ln"): "attn-e5m2kv_th-d256-lse-ln-633de17c05857242",
    ("e5m2th", 256, True, "sink"): "attn-e5m2kv_th-d256-sink-818f4fce86fec3fc",
    (
        "e5m2th",
        256,
        True,
        "sink-lse-log2",
    ): "attn-e5m2kv_th-d256-sink-lse-log2-f2f5ea4dd55ca1b0",
    (
        "e5m2th",
        256,
        True,
        "sink-lse-ln",
    ): "attn-e5m2kv_th-d256-sink-lse-ln-c9359359ee4357e5",
    (
        "e5m2th",
        256,
        False,
        "lse-log2",
    ): "attn-e5m2kv_th-d256-nc-lse-log2-18b08906ed40c022",
    ("e5m2th", 256, False, "lse-ln"): "attn-e5m2kv_th-d256-nc-lse-ln-dc95e1dff0d9bdc0",
    ("e5m2th", 256, False, "sink"): "attn-e5m2kv_th-d256-nc-sink-ebfc6f6d4ff93ad7",
    (
        "e5m2th",
        256,
        False,
        "sink-lse-log2",
    ): "attn-e5m2kv_th-d256-nc-sink-lse-log2-cb58958abe6a04d8",
    (
        "e5m2th",
        256,
        False,
        "sink-lse-ln",
    ): "attn-e5m2kv_th-d256-nc-sink-lse-ln-c972dd853762e415",
}


def both(res):
    """The bits of an ``(out, lse)`` pair."""
    out, lse = res
    return bits(out), bits(lse)


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


# ------------------------------------------------------------------------------------------------------ device-free
@pytest.mark.parametrize("op", WRAPPERS)
def test_member_fingerprints(op):
    """Every low-bit class has the LSE and sink receipts of its own per head dim and mask mode, through the public
    ``fingerprint`` of the three wrappers: the recorded values, the specification's, distinct from the class's output receipt,
    from the bf16 class's members and from every other class's."""
    seen = {}
    for kind in KINDS:
        th = kind.endswith("th")
        kv = FP8[kind[:4]] if kind != "nvfp4" else torch.uint8
        for D in (64, 128, 256):
            for causal in (True, False):
                base = bi.fingerprint(op, head_dim=D, causal=causal, kv_dtype=kind)
                for name, member in MEMBERS:
                    got = bi.fingerprint(
                        op, head_dim=D, causal=causal, kv_dtype=kind, **member
                    )
                    assert got == MEMBER_FINGERPRINTS[(kind, D, causal, name)]
                    assert got == bi.fingerprint(
                        op,
                        head_dim=D,
                        causal=causal,
                        kv_dtype=kv,
                        use_token_head_sf=th,
                        **member,
                    )
                    if "lse_base" in member:
                        want = spec.lse_fingerprint(
                            D,
                            member["lse_base"],
                            member.get("sinks", False),
                            causal=causal,
                            kv_fmt=kind,
                        )
                    else:
                        want = spec.sink_fingerprint(D, causal=causal, kv_fmt=kind)
                    assert got == want
                    tag = spec.kv_tag(kind)
                    assert got.startswith(
                        f"attn-{tag}-d{D}-{'' if causal else 'nc-'}{name}-"
                    )
                    assert got != base
                    assert got != bi.fingerprint(
                        op, head_dim=D, causal=causal, **member
                    )
                    assert got not in seen, (got, seen.get(got))
                    seen[got] = (kind, D, causal, name)
    assert len(seen) == len(MEMBER_FINGERPRINTS) == 150


def test_member_terms_and_the_scales():
    """Where the scales are in the members' terms: a per-tensor class's LSE names no ``v_scale`` (with and without the sink)
    and its sink output names it once, outside the sink's normaliser; a token-head class's LSE names the key scales of its
    visible keys and no value scale; the sink step itself is the bf16 class's."""
    for causal in (True, False):
        row = (
            spec.RowSpec(p=40, row=1)
            if causal
            else spec.RowSpec(p=3, row=1, causal=False, kv_len=41)
        )
        for kind in ("e4m3", "e5m2", "nvfp4"):
            s = spec.AttentionSpec(64, T=16, C=32, kv_fmt=kind)
            for sinks in (False, True):
                for base in spec.LSE_BASES:
                    assert "v_scale" not in sexpr(s.lse(row, base, sinks=sinks))
                out = sexpr(s.output(row, 1, sinks=sinks))
                assert out.count("(sym v_scale)") == 1
                assert ("(sym sink)" in out) == sinks
            # the value scale multiplies the sink-normalised row: mul(mul(O, mul(a, div(1, l'))), v_scale)
            alg = s.alg
            st = s.state(row, 1)
            inv = spec.sink_normaliser(alg, spec.sink_merge(alg, st, s.sink, s.c))
            want = alg.cvt_out(
                alg.add(alg.mul(alg.mul(st.o, inv), s.v_scale), alg.const(0.0)), "bf16"
            )
            assert sexpr(s.output(row, 1, sinks=True)) == sexpr(want)
        for kind in ("e4m3th", "e5m2th"):
            s = spec.AttentionSpec(64, T=16, C=32, kv_fmt=kind)
            for sinks in (False, True):
                lse = sexpr(s.lse(row, "log2", sinks=sinks))
                assert "(sfk " in lse and "(sfvt " not in lse
                out = sexpr(s.output(row, 1, sinks=sinks))
                assert "(sfk " in out and "(sfvt " in out and "v_scale" not in out
            # the sink output is the bf16 class's sink epilogue of the class's own state
            st = s.state(row, 1)
            assert sexpr(s.output(row, 1, sinks=True)) == sexpr(
                spec.output_elem_sink(s.alg, st, s.sink, s.c)
            )


def test_member_kernel_identity():
    """The sink member is a kernel of its own for every cache format (``_sink`` after the format and the mode); the LSE is a
    run-time mode of the same kernels. The bf16 names are those of the class without the low-bit formats."""
    assert kernel_name(128, 4, 16, 4, kv_fmt="e4m3", sinks=True).endswith(
        "_kve4m3_sink"
    )
    assert kernel_name(
        128,
        4,
        16,
        4,
        kv_fmt="nvfp4",
        v_sf_swizzled=True,
        mask_mode="non_causal",
        sinks=True,
    ).endswith("_kvnvfp4_vsfswz_nc_sink")
    assert kernel_name(128, 4, 16, 4, kv_fmt="e5m2th", sinks=True).endswith(
        "_kve5m2th_sink"
    )
    assert "kv" not in kernel_name(128, 4, 16, 4, mask_mode="non_causal", sinks=True)
    assert fixup.kernel_name(
        128, 4, scaled=True, mask_mode="non_causal", sinks=True
    ).endswith("_vs_nc_sink")
    assert fixup.kernel_name(128, 4, scaled=True, sinks=True).endswith("_vs_sink")
    assert fixup.kernel_name(
        128, 4, mask_mode="non_causal", sinks=True
    ) == fixup.kernel_name(128, 4, scaled=False, mask_mode="non_causal", sinks=True)
    assert "_vs" not in fixup.kernel_name(128, 4, mask_mode="non_causal", sinks=True)
    names = {
        kernel_name(
            128, 4, 16, 4, kv_fmt=f, mask_mode="causal" if c else "non_causal", sinks=s
        )
        for f in spec.KV_FMTS
        for c in (True, False)
        for s in (True, False)
    }
    assert len(names) == 4 * len(spec.KV_FMTS)


# ------------------------------------------------------------------------------------------------------ the bf16 oracle
# every request has at least the four query tokens of the multi-token decode step
Q_LENS, KV_LENS = [256, 4, 1000, 33], [1500, 2500, 1000, 4096]


@needs_device
@KIND
@HEAD_DIMS
@MODE
def test_bf16_members_over_the_exact_leaves_are_the_oracle(D, kind, causal):
    """With unit value scales the low-bit class's output and LSE -- with and without sinks, both bases -- are, bit for bit,
    the bf16 class's members over the class's exact leaves with the key scale folded into ``sm_scale``: paged prefill for
    every head dim; at D = 128 also the ragged wrapper, and the decode wrapper against the same rows of the prefill."""
    c = Case.make(kind, Q_LENS, KV_LENS, D, seed=11)
    w, sm = c.oracle()
    sinks = sink_logits(c.pr, seed=3)
    for with_sinks in (False, True):
        sk = dict(sinks=sinks) if with_sinks else {}
        for base in ("log2", "ln"):
            run = dict(return_lse=True, lse_base=base, **sk)
            got = both(c.paged(causal=causal, unit=True, run=run))
            want = both(bf16_paged_prefill(w, causal=causal, sm_scale=sm, run_kw=run))
            assert same(got, want), (with_sinks, base)
        # the output of the member without the LSE is the same bits
        out = c.paged(causal=causal, unit=True, run=sk)
        assert torch.equal(bits(out), got[0])
        if D != 128:
            continue
        run = dict(return_lse=True, lse_base="ln")
        rag = both(
            c.ragged(
                causal=causal, unit=True, run=run, sinks=sinks if with_sinks else None
            )
        )
        want_rag = both(
            bf16_ragged_prefill(
                w,
                causal=causal,
                sm_scale=sm,
                run_kw=run,
                sinks=sinks if with_sinks else None,
            )
        )
        assert same(rag, want_rag) and same(rag, got), with_sinks
        # decode returns base 2: the rows of the prefill's base-2 member
        pre = both(
            c.paged(
                causal=causal,
                unit=True,
                run=dict(return_lse=True, lse_base="log2", **sk),
            )
        )
        q_len = 1 if causal else 4
        dec, rows = c.decode(
            q_len,
            is_causal=None if causal else False,
            unit=True,
            run=dict(return_lse=True, **sk),
        )
        assert same(both(dec), (pre[0][rows], pre[1][rows])), with_sinks


def _wrapper(c, causal, **plan):
    pr = c.pr
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        causal=causal,
        **c.plan_kw(),
        **plan,
    )
    return w


def _unit_values(c, kw):
    """``kw`` (the class's own scales) with every value scale 1 and the key scales kept."""
    kw = dict(kw)
    if c.th:
        ksf, vsf = kw["kv_cache_sf"]
        kw["kv_cache_sf"] = (ksf, torch.ones_like(vsf))
    else:
        kw["v_scale"] = 1.0
    return kw


@needs_device
@KIND
@MODE
def test_lse_does_not_depend_on_the_value_scales(kind, causal):
    """The LSE of a run with the class's own value scales is the LSE of the run with unit value scales, bit for bit, with and
    without sinks and in both bases, while the outputs differ: the value scales (the per-tensor one in the epilogue, the
    per-key ones on the PV operands) never enter ``(m, l)``. Requesting the LSE does not change an output bit."""
    c = Case.make(kind, Q_LENS, KV_LENS, 128, seed=12)
    pr, t = c.pr, c.pool
    w = _wrapper(c, causal)
    own = c.run_kw(t)
    unit_v = _unit_values(c, own)
    sinks = sink_logits(pr, seed=4)
    for sk in ({}, dict(sinks=sinks)):
        plain = bits(w.run(pr.q, (t["k"], t["v"]), **own, **sk))
        for base in ("log2", "ln"):
            run = dict(return_lse=True, lse_base=base, **sk)
            out, lse = w.run(pr.q, (t["k"], t["v"]), **own, **run)
            out1, lse1 = w.run(pr.q, (t["k"], t["v"]), **unit_v, **run)
            assert torch.isfinite(lse).all()
            assert torch.equal(bits(lse), bits(lse1)), (bool(sk), base)
            assert not torch.equal(bits(out), bits(out1))
            assert torch.equal(bits(out), plain)
    # the LSE with sinks is another member: the sink adds to the denominator
    lse_plain = w.run(pr.q, (t["k"], t["v"]), **own, return_lse=True)[1]
    lse_sink = w.run(pr.q, (t["k"], t["v"]), **own, return_lse=True, sinks=sinks)[1]
    assert not torch.equal(bits(lse_sink), bits(lse_plain))


@needs_device
@KIND
def test_member_arguments_buffers_and_declarations(kind):
    """The members' arguments on a low-bit plan are the bf16 class's: the ``HN`` layout is the ``NH`` bits transposed, an
    ``lse`` buffer is written in place, a ``-inf`` sink gives the bits of the run without sinks, ``has_sinks`` is enforced with
    the typed error of the planned class, and an ``lse`` buffer that shares bytes with a scale tensor of the cache is
    refused."""
    c = Case.make(kind, [64, 300], [700, 1300], 64, seed=13)
    pr, t = c.pr, c.pool
    own = c.run_kw(t)
    kv = (t["k"], t["v"])
    w = _wrapper(c, True)
    out, lse = w.run(pr.q, kv, **own, return_lse=True)
    assert lse.shape == (pr.q.shape[0], pr.Hq) and lse.dtype == torch.float32
    out_hn, lse_hn = w.run(pr.q, kv, **own, return_lse=True, lse_layout="HN")
    assert torch.equal(bits(out_hn), bits(out))
    assert torch.equal(bits(lse_hn), bits(lse.t().contiguous()))
    buf = torch.empty_like(lse)
    _, back = w.run(pr.q, kv, **own, return_lse=True, lse=buf)
    assert back is buf and torch.equal(bits(buf), bits(lse))
    none = torch.full((pr.Hq,), float("-inf"), device=pr.device)
    out_s, lse_s = w.run(pr.q, kv, **own, return_lse=True, sinks=none)
    assert torch.equal(bits(out_s), bits(out)) and torch.equal(bits(lse_s), bits(lse))
    cls = spec.class_name(kind)
    sinks = sink_logits(pr, seed=5)
    declared = _wrapper(c, True, has_sinks=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match=cls):
        declared.run(pr.q, kv, **own)
    with_sinks = declared.run(pr.q, kv, **own, sinks=sinks)
    assert not torch.equal(bits(with_sinks), bits(out))
    refused = _wrapper(c, False, has_sinks=False)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match=cls):
        refused.run(pr.q, kv, **own, sinks=sinks)
    if "ksf" in t:
        # an LSE row stored into a scale tensor would be read back as a scale by another CTA
        ksf, vsf = own["kv_cache_sf"]
        n = lse.numel()
        if ksf.dtype == torch.float32:
            arena = torch.zeros(n + ksf.numel(), device=pr.device)
            inside = arena[n - 8 : n - 8 + ksf.numel()].view(ksf.shape)
            inside.copy_(ksf)
            shared = arena[:n].view(lse.shape)
        else:  # the NVFP4 block scales: bytes inside the LSE buffer's storage
            arena = torch.zeros(
                n * 4 + ksf.numel(), dtype=torch.uint8, device=pr.device
            )
            inside = arena[n * 4 - 16 : n * 4 - 16 + ksf.numel()].view(ksf.shape)
            inside.copy_(ksf.view(torch.uint8))
            shared = arena[: n * 4].view(torch.float32).view(lse.shape)
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="lse buffer"):
            w.run(
                pr.q,
                kv,
                **dict(own, kv_cache_sf=(inside, vsf)),
                return_lse=True,
                lse=shared,
            )


# ------------------------------------------------------------------------------------------------------ the specification
LN2 = spec.LN2
#: Sink logits whose base-2 value ``mul(sink, LOG2E)`` is an integer (``fp32(ln 2) * fp32(log2 e)`` rounds to 1), so the sink
#: step's two ``ex2`` are exact; ``-inf`` is the sink that is not there.
EXACT_SINKS = (0.0, LN2, -LN2, 2 * LN2, -2 * LN2, 4 * LN2, float("-inf"), LN2)


def model_sink_output(tp, req, row, head, d, kv_fmt, sink, causal):
    """The specification's sink member at output element ``(row of request req, query head, d)``, as bf16 bits."""
    pr = tp.pr
    g = pr.Hq // pr.Hkv
    q0, k0 = int(pr.qo_indptr[req]), int(pr.kv_indptr_rag[req])
    kl, ql = pr.kv_lens[req], pr.q_lens[req]
    kh = head // g
    model = ExactModel(
        pr.q[q0 + row, head].float().tolist(),
        tp.k_rag[k0 : k0 + kl, kh].float().tolist(),
        tp.v_rag[k0 : k0 + kl, kh].float().tolist(),
        tp.ksf_rag[k0 : k0 + kl, kh].tolist(),
        tp.vsf_rag[k0 : k0 + kl, kh].tolist(),
        spec.scale_log2(SM_EXACT),
        sink=sink,
    )
    rs = (
        spec.RowSpec(p=kl - ql + row, row=0)
        if causal
        else spec.RowSpec(p=row, row=0, causal=False, kv_len=kl)
    )
    val = spec.AttentionSpec(pr.D, alg=model, kv_fmt=kv_fmt).output(rs, d, sinks=True)
    return torch.tensor(val, dtype=torch.float32).to(BF16).view(torch.int16).item()


@needs_device
@pytest.mark.parametrize("kind", ["e4m3th", "e5m2th"])
@MODE
def test_token_head_sink_specification_evaluated_on_the_cpu(kind, causal):
    """The token-head-scale kernels compute the sink member's term with the class's own scales: on a problem whose opaque
    steps are exact and with sinks whose base-2 values are integers, the output with sinks equals the specification
    evaluated on the CPU bit for bit -- negative, zero and fractional key and value scales, rows of one tile, of several
    tiles and of two chunks, the three wrappers -- and the LSE is the same on the three wrappers."""
    q_lens, kv_lens = [70, 3, 9, 17], [300, 131, 640, 17]
    tp = exact_problem(q_lens, kv_lens, 8, 4, 64, 16, 502, FP8[kind[:4]])
    c = Case.of_token_head(kind, tp)
    pr = c.pr
    for s in EXACT_SINKS:
        if math.isfinite(s):
            s2 = spec.to_f32(spec.to_f32(s) * spec.LOG2E)
            assert s2 == int(s2), s
    sinks = torch.tensor(EXACT_SINKS, dtype=torch.float32, device=pr.device)
    run = dict(return_lse=True, sinks=sinks)
    got = both(c.paged(causal=causal, sm_scale=SM_EXACT, run=run))
    rag = both(
        c.ragged(
            "HND",
            causal=causal,
            sm_scale=SM_EXACT,
            run=dict(return_lse=True),
            sinks=sinks,
        )
    )
    assert same(got, rag)
    q_len = 1 if causal else 3
    dec, rows = c.decode(
        q_len, is_causal=None if causal else False, sm_scale=SM_EXACT, run=run
    )
    assert same(both(dec), (got[0][rows], got[1][rows]))
    plain = bits(c.paged(causal=causal, sm_scale=SM_EXACT))
    assert not torch.equal(plain, got[0])
    picks = [  # (request, row, query head, d)
        (0, 0, 0, 0),
        (0, 26, 3, 63),
        (0, 69, 5, 17),
        (0, 40, 6, 9),
        (1, 0, 7, 1),
        (1, 2, 2, 32),
        (2, 0, 1, 5),
        (2, 8, 6, 2),
        (3, 0, 4, 33),
        (3, 16, 0, 40),
    ]
    for req, row, head, d in picks:
        want = model_sink_output(tp, req, row, head, d, kind, EXACT_SINKS[head], causal)
        at = (req, row, head, d)
        assert got[0][int(pr.qo_indptr[req]) + row, head, d].item() == want, at
        if EXACT_SINKS[head] == float("-inf"):
            assert plain[int(pr.qo_indptr[req]) + row, head, d].item() == want, at
