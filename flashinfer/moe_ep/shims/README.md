# MoE provider adapters

Adapters are grouped by SM capability, then implementation. They translate the
framework interface into provider calls and own tensor preparation, temporary
and symmetric workspaces, compilation, tuning and graph lifetime handling.
Kernel sources live under `../kernels/` and retain their independent update
records.

Blackwell uses `sm100/cutedsl_megamoe/sources/` for standard and GenPhase
and `sm100/cutedsl_megamoe/pre_unification/` for retained NVFP4 and BF16.
Rubin uses `sm107/cutedsl_megamoe/`; Hopper uses `sm90/cutedsl_megamoe/`.
SM120's branch implementations use sibling `split_cutedsl/` (W4A8),
`split_mxfp8_cutedsl/` (W8A8), `nvfp4_split_cutedsl/` (NVFP4), and `swapab_cutedsl/` adapters. Implementation-specific helpers stay with their
adapter; backends retain SM, datatype and provider selection.

`cutedsl_internal_wiring.py` lists what FlashInfer reads from the
`../kernels/cutedsl_internal/` snapshot: the `_cutedsl_internal` kernel names
with the snapshot entry points they build, the modules `cutedsl_provider.py`
imports, and the entry points left unexposed. The kernel registrations, the
loader and the SM100 and SM107 adapters read that file.
`tests/cpu/moe_ep/test_cutedsl_internal_wiring.py` fails when a snapshot
refresh renames, adds or removes an entry point or moves one of those modules.

Backends import adapter package exports. Provider imports and any source-path setup stay inside the adapter. The old `kernel_src/` and `cute_dsl/megamoe/`
packages have been removed. Direct imports and `python -m` commands must use the
paths listed in `docs/design_docs/moe_ep_architecture.md`.
