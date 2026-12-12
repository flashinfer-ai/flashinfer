# Validation Record

Date: 2026-12-01

## Environment

- Execution host devices: 8 x Ascend910B3 (`torch.npu.is_available() == True`).
- Available interpreter: `/home/ubuntu/miniconda3/envs/lfz/bin/python`.
- CATLASS runtime: `ascend-catlass==2.3.0`, isolated under the task dependency
  directory.
- The repository-documented `flashinfer-a5` interpreter and `/mnt/fi` mount are
  absent on this host, so no local Ascend950 device was available.

## Passed

- Python compilation and Ruff checks passed.
- Host contract tests: `11 passed`.
- `compile_for_shape(72, 0)` completed successfully for `T=256` and `T=512`
  without launching.
- The device kernel body is byte-for-byte unchanged from the submitted source
  (`SHA-256 51fba9d619050fed1539945d7285583a34ceb0c85c58264e6dc931fc0f2b64ef`).
  The diff is confined to host validation, cache ownership, and float8 staging.
- Compiling the original and packaged host implementations with the same
  CATLASS 2.3.0 toolchain resolves to the same artifact cache key
  (`1eebba9286e9679e`). The generated `kernel.o` is identical:
  `24edab230d0a0bf880b8690f5a38bd6719fc44ca25d8c959b05a21ac2f441990`
  (`202616` bytes). This establishes unchanged device-side instructions; host
  wall-clock impact was not measurable on the unavailable Ascend950 target.

Commands:

```bash
python -m py_compile flashinfer/catlass_dsl/indexer_prologue_qw_new_optim/*.py
ruff check flashinfer/catlass_dsl/indexer_prologue_qw_new_optim
python -m pytest -p no:cacheprovider -q \
  tests/experimental/catlass_dsl/test_contract.py
```

## Not passed

The NPU precision test was executed on the available Ascend910B3. The device
reported `fftsplus aicore error` / `Illegal instruction` before producing
outputs. This matches the upstream operator constraint that the kernel targets
Ascend950; the CATLASS 2.3.0 artifact records the `hivmc-a5` compiler. It is not
accepted as a precision pass.

An Ascend950 CAModel run was also attempted. It stopped before kernel execution
because `npu_format_cast` requires the `TransData` operator package, which is
not installed in this environment. This is recorded as `not_run`, not as a
pass.

Therefore:

- Bitwise `q` / `descale_q` precision on Ascend950: not verified locally.
- W tolerance and repeatability on Ascend950: not verified locally.
- Hot-path latency comparison on Ascend950: not measured locally.

The host-only changes do not alter the device kernel body, but a fresh
Ascend950 run remains required before release acceptance.
