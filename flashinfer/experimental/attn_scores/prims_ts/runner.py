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

"""Online shortlist selection with persistent ``autotune_v2`` winners.

Prefill ranks K1 through K3. Decode prefers CUPTI spans for a later layer
including recovery, after each candidate publishes its own step metadata.
Eager calls reuse cached winners and fall back to the offline entry on a miss.

The caller owns the tuning context. By default, ``PrimsTsAttnScoreRunner``
profiles shortlisted chains under a CUDA graph with cold L2 and a short
pre-warm so multi-kernel launch overhead and cold GPU clocks do not skew
tactic ranking. Callers may override the policy via ``autotune_v2`` with an
explicit ``MeasurementPolicy`` (for example ``MeasurementPolicy(
execution_mode="cuda_graph", cold_l2=True, _timer="cupti")``) before caller
graph capture, or pass a custom ``tuning_config`` (as prefill does for
sustained hot-L2 graph timing).

The zero-size key tensor has no dynamic dimensions. Explicit key extras
carry workload buckets and, for prefill chains, the caller contract and
candidate topologies. Lookup and caller capture never profile.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time

import torch

from flashinfer.autotuner import TunableRunner, TuningConfig, is_in_profile_measurement

# NOTE: Do NOT add global constants here.


def _node_rank_rotated(items):
    """Start compilation at this process's share of the node's local ranks."""
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if world <= 1 or not 0 <= rank < world:
        return items
    start = len(items) * rank // world
    return items[start:] + items[:start]


_KEY_TENSORS: dict[torch.device, torch.Tensor] = {}


def _key_inputs(device):
    if device not in _KEY_TENSORS:
        _KEY_TENSORS[device] = torch.empty(0, dtype=torch.int8, device=device)
    return [_KEY_TENSORS[device]]


def decode_winner_source_digest() -> str:
    """Hash paged winner inputs relative to the installed FlashInfer package."""
    from flashinfer.jit._cute_dsl_source import _initializer_digest, _key_sources
    from .attn_score_compile_cache import _decode_source_files

    package = Path(__file__).resolve().parents[3]
    files, initializers = _key_sources(_decode_source_files())
    digest = hashlib.sha256()

    def relative(path):
        return Path(path).relative_to(package).as_posix()

    def add(path, kind, contents):
        digest.update(relative(path).encode() + b"\0" + kind)
        digest.update(hashlib.sha256(contents).digest())

    for path in sorted(files, key=relative):
        add(path, b"F", Path(path).read_bytes())
    for path in sorted(initializers, key=relative):
        add(path, b"I", _initializer_digest(Path(path), initializers[path]).encode())
    return digest.hexdigest()


def _fill_profile_fp8(keys, generator):
    # E4M3FN codes 0x7f and 0xff are NaNs.
    data = keys.view(torch.uint8)
    data[..., ::2].random_(0, 127, generator=generator)
    data[..., 1::2].random_(128, 255, generator=generator)


class PrimsTsAttnScoreRunner(TunableRunner):
    """Compile and run the shortlisted public chains under the caller's tuner."""

    tuning_config = TuningConfig(
        use_cuda_graph=True,
        use_cold_l2_cache=True,
    )
    cache_version = "prims-ts-attn-score-v3"

    def __init__(
        self,
        operation,
        tactics,
        prepare,
        context,
        *,
        tactic_keys=None,
        tactic_indices=None,
        capture_owned=False,
        tuning_config=None,
        warmup_seconds=0.5,
    ):
        self.operation_name = operation
        self.tactics = tactics
        self.tactic_indices = (
            tuple(range(len(tactics))) if tactic_indices is None else tactic_indices
        )
        self.tactic_keys = tactic_keys
        self.profile_observations = {}
        self.prepare = prepare
        self.context = context
        self.capture_owned = capture_owned
        if tuning_config is not None:
            self.tuning_config = tuning_config
        self.warmup_seconds = warmup_seconds
        self._prepared = {}
        self._captured = set()

    def tactic(self, index):
        return self.tactics[max(index, 0)]

    def get_valid_tactics(self, inputs, profile):
        return list(range(len(self.tactics)))

    def get_cache_key_extras(self, inputs):
        return (
            self.cache_version,
            self.tactic_keys
            if self.tactic_keys is not None
            else tuple(tactic.key() for tactic in self.tactics),
            self.context,
        )

    def __hash__(self):
        return hash((type(self), self.operation_name, self.get_cache_key_extras([])))

    def choose_index(self, tuner, device, *, lookup_only=False):
        """Resolve a ranked offer and release the private profiling workspace."""
        try:
            inputs = _key_inputs(device)
            if lookup_only and tuner.is_tuning_mode:
                hit, _, index, _ = tuner.search_cache(
                    self.operation_name,
                    [self],
                    tuple(tuple(t.shape) for t in inputs),
                    self.tuning_config,
                    inputs=inputs,
                )
                if not hit:
                    return 0
            else:
                _, index = tuner.choose_one(
                    self.operation_name, [self], self.tuning_config, inputs
                )
            return index if 0 <= index < len(self.tactics) else 0
        finally:
            self.close()

    def _call(self, index):
        if index not in self._prepared:
            self._prepared[index] = self.prepare(index)
        return self._prepared[index]

    def _prewarm(self, device, call):
        from flashinfer.autotuner import AutoTuner
        from flashinfer.autotuner._graph_timing import profile_graph_pool
        from flashinfer.jit.core import MissingJITCacheError
        from flashinfer.tllm_utils import delay_kernel, get_trtllm_utils_module

        tuner = AutoTuner.get()
        policy = tuner._effective_measure_policy
        config = (
            self.tuning_config
            if policy is None
            else tuner._apply_measure_policy(self.tuning_config, policy)
        )
        use_graph = config.use_cuda_graph
        delayed_events = (
            not config.requests_cupti(policy)
            and (policy is None or policy.timer != "events_no_delay")
            and (
                config.use_cold_l2_cache
                or not (use_graph and config.use_cuda_graph_individual_timing)
            )
            and (
                tuner._CUDA_GRAPH_DELAY_MICRO_SECS
                if use_graph
                else tuner.stream_delay_micro_secs
            )
            > 0
        )
        with torch.cuda.device(device):
            if delayed_events:
                try:
                    get_trtllm_utils_module()
                    delay_kernel(1)
                except MissingJITCacheError:
                    return False
            call()
            torch.cuda.synchronize(device)
            deadline = time.perf_counter() + self.warmup_seconds
            if use_graph:
                repeat = max(8, config.profiling_repeat or 8)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=profile_graph_pool()):
                    for _ in range(repeat):
                        call()
                call = graph.replay
            try:
                while time.perf_counter() < deadline:
                    call()
                    torch.cuda.synchronize(device)
            finally:
                if use_graph:
                    del call, graph
            return use_graph

    def precompile_tactics(self, inputs, tactics, profile, **kwargs):
        indices = list(dict.fromkeys(max(index, 0) for index in tactics))
        for index in _node_rank_rotated(indices):
            self._call(index)
        if (
            self.warmup_seconds > 0.0
            and len(indices) > 1
            and inputs
            and isinstance(inputs[0], torch.Tensor)
            and inputs[0].is_cuda
            and self._prewarm(inputs[0].device, self._prepared[indices[0]])
            and self.capture_owned
        ):
            del self._prepared[indices[0]]
            self._call(indices[0])
        return True

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        index = max(tactic, 0)
        if do_preparation:
            self._call(index)
            return None
        if self.capture_owned and is_in_profile_measurement():
            if torch.cuda.is_current_stream_capturing():
                self._captured.add(index)
            elif index in self._captured:
                # Stock profiling warms eagerly before each capture. A new
                # graph takes a fresh workspace before it enters capture.
                del self._prepared[index]
                self._captured.remove(index)
        return self._call(index)()

    def close(self):
        self._prepared.clear()
        self.prepare = None
