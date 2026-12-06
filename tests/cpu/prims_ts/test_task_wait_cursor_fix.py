# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""CPU tests for the Prims-TS wait-cursor advance compatibility fix."""

from dataclasses import dataclass
import enum
from types import SimpleNamespace

from packaging.version import Version
import pytest

from flashinfer.prims_ts import cutlass_dsl


class _Role(enum.Enum):
    Producer = "producer"
    Consumer = "consumer"


class _Signaling(enum.Enum):
    All = "all"
    CtaLeader = "cta_leader"


@dataclass(eq=False)
class _Cfg:
    consumer_signaling_threads: _Signaling = _Signaling.CtaLeader
    consumer_wait_signaling_threads: _Signaling | None = _Signaling.All
    producer_signaling_threads: _Signaling = _Signaling.All
    advance_on_wait: bool = True


def _node(role, slot, cfg):
    resource = SimpleNamespace(pipeline_config=cfg)
    return SimpleNamespace(
        state=SimpleNamespace(resource=resource, role=role, slot=slot)
    )


def _release_gated_task():
    # Mirrors the DSL 4.9 lowering: the gate result selects whether the cursor
    # advances on this CTA.
    class Task:
        def _leader_cta_gate(self, cfg, signaling):
            return signaling

        def _run_state_advance(self, node):
            state = node.state
            cfg = state.resource.pipeline_config
            self.gate = (
                self._leader_cta_gate(cfg, cfg.producer_signaling_threads)
                if state.role is _Role.Producer
                else self._leader_cta_gate(cfg, cfg.consumer_signaling_threads)
            )

    return Task


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("role", "slot", "cfg", "expected"),
    [
        (_Role.Consumer, 0, _Cfg(), _Signaling.All),
        (_Role.Consumer, 1, _Cfg(), _Signaling.CtaLeader),
        (_Role.Consumer, 0, _Cfg(advance_on_wait=False), _Signaling.CtaLeader),
        (
            _Role.Consumer,
            0,
            _Cfg(consumer_wait_signaling_threads=None),
            _Signaling.CtaLeader,
        ),
        (_Role.Producer, 0, _Cfg(), _Signaling.All),
    ],
)
def test_only_split_wait_cursor_uses_wait_policy(role, slot, cfg, expected):
    task_cls = _release_gated_task()
    assert cutlass_dsl._install_wait_cursor_advance_fix(task_cls, _Role.Producer)

    task = task_cls()
    task._run_state_advance(_node(role, slot, cfg))
    assert task.gate is expected


@pytest.mark.cpu_only
def test_gate_outside_wait_cursor_advance_is_unchanged():
    task_cls = _release_gated_task()
    cutlass_dsl._install_wait_cursor_advance_fix(task_cls, _Role.Producer)
    cfg = _Cfg()

    task = task_cls()
    task._run_state_advance(_node(_Role.Consumer, 0, cfg))
    assert task._leader_cta_gate(cfg, cfg.consumer_signaling_threads) is (
        _Signaling.CtaLeader
    )


@pytest.mark.cpu_only
def test_fix_installs_once():
    task_cls = _release_gated_task()
    assert cutlass_dsl._install_wait_cursor_advance_fix(task_cls, _Role.Producer)
    patched = task_cls.__dict__["_run_state_advance"]
    assert not cutlass_dsl._install_wait_cursor_advance_fix(task_cls, _Role.Producer)
    assert task_cls.__dict__["_run_state_advance"] is patched


class _LegacyTask:
    def _leader_cta_gate(self, cfg, signaling):
        return signaling


class _FixedTask:
    def _leader_cta_gate(self, cfg, signaling):
        return signaling

    def _run_state_advance(self, node):
        cfg = node.state.resource.pipeline_config
        signaling = cfg.consumer_wait_signaling_threads
        self.gate = self._leader_cta_gate(cfg, signaling)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("dsl_version", "task_cls", "affected"),
    [
        ("4.8.1", _release_gated_task(), False),
        ("4.9.0.dev1", _FixedTask, True),
        ("4.9.0", _FixedTask, True),
        ("4.9.1", _FixedTask, True),
        ("4.10.0.dev0", _release_gated_task(), False),
        ("4.10.0", _release_gated_task(), False),
        ("0.0.0", _release_gated_task(), True),
        ("0.3.0", _FixedTask, False),
        (None, _LegacyTask, False),
        ("not-a-version", _release_gated_task(), True),
    ],
)
def test_release_versions_decide_and_placeholders_use_source(
    dsl_version, task_cls, affected
):
    assert (
        cutlass_dsl._dsl_gates_wait_cursor_by_release(task_cls, dsl_version) is affected
    )


@pytest.mark.cpu_only
def test_fix_requires_both_task_hooks():
    with pytest.raises(RuntimeError, match="defines no _run_state_advance"):
        cutlass_dsl._install_wait_cursor_advance_fix(_LegacyTask, _Role.Producer)


@pytest.mark.cpu_only
def test_installed_dsl_task_has_fixed_wait_cursor_lowering():
    if not cutlass_dsl.ensure_cutlass_dsl_experimental():
        pytest.skip("CUTLASS DSL is not installed")
    import cutlass
    from cutlass.experimental.task_scheduling.task import Task

    installed = cutlass_dsl._wait_cursor_fix_installed(Task)
    # Fails loudly if a DSL outside the patched window still has the bug.
    assert installed or not cutlass_dsl._gates_wait_cursor_by_release(Task)
    version = cutlass_dsl._parse_dsl_version(getattr(cutlass, "__version__", None))
    if version is not None and version >= Version("4.7"):
        assert installed is (Version("4.9.0.dev0") <= version < Version("4.10.0.dev0"))
