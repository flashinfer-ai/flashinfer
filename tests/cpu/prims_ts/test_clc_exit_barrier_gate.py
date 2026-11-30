# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""CPU tests for the Prims-TS CLC teardown compatibility gate."""

import pytest

from flashinfer.prims_ts import cutlass_dsl


class _DrainingWorkQueue:
    CLC_PRODUCER_TAIL_DRAINS = True


class _NonDrainingWorkQueue:
    CLC_PRODUCER_TAIL_DRAINS = False


class _UnmarkedWorkQueue:
    pass


@pytest.mark.cpu_only
def test_capability_marker_takes_precedence_over_version():
    assert not cutlass_dsl._dsl_skips_clc_producer_tail(
        _DrainingWorkQueue, "4.9.0.dev1"
    )
    assert cutlass_dsl._dsl_skips_clc_producer_tail(_NonDrainingWorkQueue, "4.8.1")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("dsl_version", "needs_barrier"),
    [
        ("4.7.1", False),
        ("4.8.0.dev0", False),
        ("4.8.1", False),
        ("4.9.0.dev1", True),
        ("4.10.0a0.dev0+internal.master.20261124010000.9b3dab2", True),
        ("0.3.0", True),
        ("0.0.0", True),
        (None, True),
        ("not-a-version", True),
    ],
)
def test_unmarked_work_queue_uses_conservative_version_window(
    dsl_version, needs_barrier
):
    assert (
        cutlass_dsl._dsl_skips_clc_producer_tail(_UnmarkedWorkQueue, dsl_version)
        is needs_barrier
    )


@pytest.mark.cpu_only
def test_environment_override(monkeypatch):
    monkeypatch.setattr(
        cutlass_dsl, "_installed_dsl_skips_clc_producer_tail", lambda: True
    )

    monkeypatch.delenv("FLASHINFER_PRIMS_TS_CLC_EXIT_BARRIER", raising=False)
    assert cutlass_dsl.clc_exit_cluster_barrier_required()

    monkeypatch.setenv("FLASHINFER_PRIMS_TS_CLC_EXIT_BARRIER", "auto")
    assert cutlass_dsl.clc_exit_cluster_barrier_required()

    monkeypatch.setenv("FLASHINFER_PRIMS_TS_CLC_EXIT_BARRIER", "1")
    assert cutlass_dsl.clc_exit_cluster_barrier_required()

    monkeypatch.setenv("FLASHINFER_PRIMS_TS_CLC_EXIT_BARRIER", "0")
    assert not cutlass_dsl.clc_exit_cluster_barrier_required()

    monkeypatch.setenv("FLASHINFER_PRIMS_TS_CLC_EXIT_BARRIER", "true")
    with pytest.raises(ValueError, match="must be one of auto, 0, or 1"):
        cutlass_dsl.clc_exit_cluster_barrier_required()
