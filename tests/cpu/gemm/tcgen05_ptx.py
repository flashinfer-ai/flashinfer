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

"""PTX instruction matching and control-flow walks for the TMEM hand-off tests."""

import re

import pytest

_PRED = r"(@!?%\w+\s+)?"
_LD = r"tcgen05\.ld\."
_WAIT = r"mbarrier\.try_wait\."
_WAIT_LD = r"tcgen05\.wait::ld\b"
_FENCE_BEFORE = r"tcgen05\.fence::before_thread_sync;"
_FENCE_AFTER = r"tcgen05\.fence::after_thread_sync;"


def _require_cute_dsl(arch):
    from flashinfer.cute_dsl.availability import (
        is_cute_dsl_available,
        is_rubin_cute_dsl_available,
    )

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")
    if arch == "sm_107a" and not is_rubin_cute_dsl_available():
        pytest.skip("The SM107 kernel needs nvidia-cutlass-dsl >= 4.8.")


def _compile_ptx(arch, dump_dir, kernel, *args):
    import cutlass.cute as cute
    from cutlass.base_dsl.common import DSLRuntimeError

    opts = (
        f"--opt-level 2 --enable-tvm-ffi --gpu-arch {arch} "
        f"--keep-ptx --dump-dir {dump_dir}"
    )
    try:
        compiled = cute.compile(kernel, *args, options=opts)
    except DSLRuntimeError as exc:
        # DSL 4.9 can expose rubin_helpers even if the toolkit rejects SM107.
        if arch == "sm_107a" and (
            f"Unsupported GPU architecture '{arch}' with CUDA toolkit version"
            in str(exc)
        ):
            pytest.skip("The installed CuTe DSL toolkit cannot target SM107.")
        raise
    assert compiled.__ptx__ is not None
    return [
        line.strip()
        for line in compiled.__ptx__.splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]


def _is(pattern, line):
    return re.match(_PRED + pattern, line) is not None


def _find(lines, pattern, start=0, stop=None):
    stop = len(lines) if stop is None else stop
    return [i for i in range(start, stop) if _is(pattern, lines[i])]


def _successors(lines):
    """Control-flow successors of every instruction. Only branches to PTX
    labels are followed; the spin loops inside inline-asm blocks (local labels)
    fall through."""
    labels = {}
    for i, line in enumerate(lines):
        m = re.match(r"(\$L__\w+):$", line)
        if m:
            labels[m.group(1)] = i
    succ = []
    for i, line in enumerate(lines):
        branch = re.match(_PRED + r"bra(?:\.uni)?\s+(\$L__\w+);", line)
        if branch:
            nxt = [labels[branch.group(2)]] + ([i + 1] if branch.group(1) else [])
        elif re.match(r"(ret|exit|trap);", line):
            nxt = []
        else:
            nxt = [i + 1]
        succ.append([j for j in nxt if j < len(lines)])
    return succ


def _updated_facts(line, facts, guards):
    # Only track predicates used as guards or as inputs to not.pred. In
    # particular, don't fork the state for each unrolled MMA operand.
    write = re.match(_PRED + r"(\S+)\s+([\w%|]+),\s*([^,;\s]+)", line)
    if not write or "%p" not in write[3]:
        return facts
    _, op, dst, src = write.groups()
    known = dict(facts)
    value = known.get(src)
    # elect.sync and setp can also write a predicate after a pipe.
    for reg in dst.split("|"):
        known.pop(reg, None)
    if dst in guards:
        if op == "mov.pred" and src in ("-1", "1", "0"):
            known[dst] = src != "0"
        elif op == "not.pred" and value is not None:
            known[dst] = not value
    return frozenset(known.items())


def _paths_violating(lines, starts, step, *, track_predicates=False):
    """Walk from starts. step(index, line, state) returns the next state,
    "ok" to end the path or "bad" to report the line.

    The dense tests start at individual waits or loads and conservatively
    ignore guarded fences. Walks from kernel entry can track guard values.
    """
    succ = _successors(lines)
    if track_predicates:
        code = "\n".join(lines)
        guards = set(re.findall(r"@!?(%\w+)", code))
        guards.update(re.findall(r"not\.pred\s+%\w+,\s*(%\w+)", code))
    worklist = [(i, 0, frozenset()) for i in starts]
    seen, bad = set(worklist), set()

    def enqueue(edges, state, facts):
        for j in edges:
            if (j, state, facts) not in seen:
                seen.add((j, state, facts))
                worklist.append((j, state, facts))

    while worklist:
        i, state, facts = worklist.pop()
        line, edges = lines[i], succ[i]
        if track_predicates:
            guard = re.match(r"@(!?)(%\w+)\s+(\S+)", line)
            if guard:
                negated, reg, op = guard.groups()
                enabled = not negated
                value = dict(facts).get(reg)
                if op in ("bra", "bra.uni"):
                    # SM103's first-iteration guard rules out bypassing
                    # the acquire on entry. Keep both edges if unknown.
                    if value is not None:
                        edges = edges[:1] if value == enabled else edges[1:]
                elif value is None:
                    # The next instruction may reuse the same predicate.
                    enqueue(edges, state, facts | {(reg, not enabled)})
                    facts = facts | {(reg, enabled)}
                elif value != enabled:
                    enqueue(edges, state, facts)
                    continue
            facts = _updated_facts(line, facts, guards)
        state = step(i, line, state)
        if state == "bad":
            bad.add(line)
        elif state != "ok":
            enqueue(edges, state, facts)
    return sorted(bad)
