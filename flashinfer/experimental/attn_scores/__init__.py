# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Experimental MQA TopK backends; imported only on explicit use."""

import functools
import threading


@functools.cache
def _continuous_plan_factory(backend):
    outcome = []

    def load():
        try:
            # Load capture helpers without retaining caller tensors.
            from . import _capture_status  # noqa: F401

            from .selective_prefill import (
                _CapacitySelectiveTopKPlan,
                _complete_candidate_domain,
            )
            from .batched_prefill import _PackedCandidatePlan, _PackedWindowPlan

            def make_plan(**options):
                batch = options["max_batch_size"]
                if type(batch) is not int or not 0 < batch < 2**31:
                    raise ValueError("max_batch_size must be a positive int32 value")
                import torch

                try:
                    options["device"] = torch.device(options["device"])
                except (TypeError, RuntimeError) as exc:
                    raise ValueError("capacity device must be CUDA") from exc
                if options["device"].type != "cuda":
                    raise ValueError("capacity device must be CUDA")
                if (
                    options.get("acc_dtype", torch.float32) == torch.float32
                    and options.get("math_mode") is None
                ):
                    options["math_mode"] = (
                        "relu_strict"
                        if options.get("qkv_dtype") == "mxfp8"
                        or options.get("publish_candidate_blocks")
                        or options.get("candidate_capacity")
                        else "relu_fast"
                    )
                complete = _complete_candidate_domain(options)
                if complete:
                    options["_complete_candidates"] = True
                if (
                    options["max_batch_size"] > 1
                    and options.get("candidate_capacity")
                    and not complete
                ):
                    return _PackedCandidatePlan(**options)
                if options["max_batch_size"] > 1:
                    return _PackedWindowPlan(**options)
                return _CapacitySelectiveTopKPlan(**options)

            outcome.append(make_plan)
        except BaseException as error:
            outcome.append(error)

    thread = threading.Thread(
        target=load, name="flashinfer-continuous-topk-definitions"
    )
    thread.start()
    thread.join()
    if isinstance(outcome[0], BaseException):
        raise outcome[0]
    return outcome[0]
