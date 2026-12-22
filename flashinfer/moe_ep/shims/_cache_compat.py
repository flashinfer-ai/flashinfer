# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Read ordinary MegaMoE records written before cuDNN took over BI rollout."""


def is_native_record(record):
    """Old files can mix ordinary and batch-invariant winners for the same shape."""
    return (
        record.get("batch_invariant", False) is False
        and record.get("batch_invariant_version") is None
        and record.get("batch_invariant_fingerprint") is None
    )


# A field removed from one provider can still affect arithmetic on another.
# Only ignore a retired default if it is absent from the current contract.
_RETIRED_DEFAULTS = {
    "batch_invariant": False,
    "batch_invariant_cake_finalize": False,
    "has_fc1_alpha": True,
    "has_fc2_alpha": True,
    "has_fc1_norm_const": True,
    "input_norm_const": 1.0,
    "activation": "swiglu",
    "swiglu_alpha": None,
    "swiglu_beta": None,
    "situ_beta": None,
    "situ_linear_beta": None,
}


def normalized_contract(saved, current):
    """Compare older native records without mutating shared tuning files."""
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return saved
    if "kernel" in saved and "kernel" in current:
        kernel = normalized_contract(saved["kernel"], current["kernel"])
        return {**saved, "kernel": kernel}
    for name in ("problem", "configuration", "config"):
        old, new = saved.get(name), current.get(name)
        if not isinstance(old, dict) or not isinstance(new, dict):
            continue
        if "batch_invariant" not in old and "batch_invariant_cake_finalize" not in old:
            return saved
        fields = old.copy()
        for key, default in _RETIRED_DEFAULTS.items():
            if key in fields and key not in new and fields[key] == default:
                del fields[key]
        return {**saved, name: fields}
    return saved


def previous_variant_contract(contract):
    """Reconstruct the old ordinary variant key before hashing the full contract."""
    if "inference" in contract.get("kernels", {}):
        # Only the Blackwell standard variant carried a CAKE finalize flag.
        kernels = contract["kernels"]
        standard = kernels["inference"]
        problem = {"batch_invariant_cake_finalize": False, **standard["problem"]}
        standard = {**standard, "problem": problem}
        return {**contract, "kernels": {**kernels, "inference": standard}}
    if "native" in contract:
        native = contract["native"]
        config = {
            "batch_invariant": False,
            "has_fc1_alpha": True,
            "has_fc2_alpha": True,
            "has_fc1_norm_const": True,
            "swiglu_alpha": None,
            "swiglu_beta": None,
            **native["config"],
        }
        return {**contract, "native": {**native, "config": config}}
    return None
