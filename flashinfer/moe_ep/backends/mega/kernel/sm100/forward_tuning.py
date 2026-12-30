"""The complete forward used by explicit Blackwell inner EP searches."""

from __future__ import annotations

import dataclasses
import os


class ForwardExecution:
    def __init__(self, backend, tensors, *, quantize_input, output):
        self.backend, self.tensors = backend, tensors
        self.quantize_input, self.output = quantize_input, output

    def prepare_trial_output(self):
        """Match the output layout without letting trials overwrite caller inputs."""
        import torch

        if self.output is not None:
            output = self.output[: self.tensors.num_tokens]
            self.output = torch.empty_strided(
                output.shape, output.stride(), dtype=output.dtype, device=output.device
            )

    def contract(self):
        from .....batch_invariant.spec import f32_bits

        def layout(value, *, batched=False):
            if value is None:
                return None
            if isinstance(value, (int, float)):
                return {"scalar_f32": f32_bits(value)}
            return [
                str(value.dtype),
                list(value.shape[1:] if batched else value.shape),
                list(value.stride()),
                value.device.type,
            ]

        cfg = self.backend._config
        batched = (
            "hidden_states",
            "topk_ids",
            "topk_weights",
            "scales",
            "fc1_activation_per_token_scale",
        )
        if getattr(cfg, "shared_expert", None) is not None:
            batched += "shared_hidden_states", "shared_scales"
        inputs = {name: getattr(self.tensors, name) for name in batched}
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            value = getattr(self.tensors, name)
            inputs[name] = value if value is not None else getattr(cfg, name, None)
        # Staging takes normalization as a runtime scalar. Preserve its exact
        # value in the batch-invariant arithmetic contract.
        input_norm_const = (
            getattr(cfg, "input_norm_const", 1.0)
            if getattr(cfg, "batch_invariant", False)
            else 1.0
        )
        return {
            "quantize_input": self.quantize_input,
            "input_norm_const": input_norm_const,
            "inputs": {
                name: layout(value, batched=name in batched)
                for name, value in inputs.items()
            },
            "num_valid_tokens": layout(getattr(cfg, "num_valid_tokens_tensor", None)),
            "output": layout(self.output, batched=True),
            "staging": {
                "FLASHINFER_MEGA_FUSED_STAGE": os.environ.get(
                    "FLASHINFER_MEGA_FUSED_STAGE", "1"
                )
            },
        }

    def make_trial(self, workspace):
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.tuning import (
            knob_keys,
        )

        config = dataclasses.replace(
            self.backend._config,
            knobs={
                name: getattr(workspace.config, name)
                for name in knob_keys(workspace.config)
            },
        )
        backend = type(self.backend)(config)
        backend.bind_ep_bootstrap(self.backend._ep_bootstrap)
        return _ForwardTrial(self, backend, workspace)


class _ForwardTrial:
    def __init__(self, execution, backend, workspace):
        self.execution, self.backend, self.workspace = execution, backend, workspace
        self.config, self.device = workspace.config, workspace.device

    def launch(self, l1, l2):
        self.backend.stage_inputs(
            self.execution.tensors,
            self.workspace,
            quantize_input=self.execution.quantize_input,
        )
        weights = (l1, l2)
        if self.workspace.config.shared_expert is not None:
            from .shared_expert import Sm100SharedExpertWeights

            weights = Sm100SharedExpertWeights(weights, self.workspace._shared_weights)
        self.backend.compute(self.workspace, weights, output=self.execution.output)
