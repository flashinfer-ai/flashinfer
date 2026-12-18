# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Rubin tuner timing: CUDA graph replay unless a MeasurementPolicy says otherwise."""

from flashinfer.moe_ep.core.tuning_measurement import (
    CaptureUnsupported as CaptureUnsupported,
    measurement_settings as _settings,
    measure_samples as measure_samples,
)


def measurement_settings(context, calls_per_sample=8, warmup_iters=8):
    # An eager sample includes the Python launch code, which is about a third
    # of a small workspace's sample and varies from run to run. Replaying a
    # captured candidate times the kernel alone.
    return _settings(
        context,
        native_graph_calls=calls_per_sample,
        native_warmups=warmup_iters,
    )
