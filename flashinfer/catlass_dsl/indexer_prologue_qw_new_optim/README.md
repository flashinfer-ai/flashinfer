# Indexer Prologue Q/W (optimized)

This package contains the fused CATLASS Python DSL implementation of
`indexer_prologue_qw_new_optim`.

## Contract

`run(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
softmax_scale)` returns `(q, descale_q, w)`.

| Tensor | Shape | Dtype | Layout |
| --- | --- | --- | --- |
| `x` | `(T, 5120)` | `bfloat16` | ND |
| `qr` | `(T, 1280)` | `float8_e4m3fn` or byte view `uint8` | ND |
| `wqb` | `(4096, 1280)` | `float8_e4m3fn` or byte view `uint8` | ND or FRACTAL_NZ |
| `ww` | `(32, 5120)` | `bfloat16` | ND or FRACTAL_NZ |
| `descale_qr` | `(T, 20, 2)` | `uint8` | ND |
| `descale_wqb` | `(4096, 20, 2)` | `uint8` | ND |
| `rope_sin`, `rope_cos` | `(T, 64)` | `float32` | ND |

Outputs:

- `q`: `(T, 32, 64)` `uint8`, two E2M1 nibbles packed per byte.
- `descale_q`: `(T, 32, 2, 2)` `uint8`, paired E8M0 scale bytes.
- `w`: `(T, 32)` `float32`, already multiplied by `softmax_scale`.

The upstream operator is frozen to `DIM=5120`, `Q_LORA=1280`, `N=32`,
`HEAD_DIM=128`, and `ROPE_DIM=64`. Its documented hardware target is
Ascend950.

## Host caches and memory ownership

Repeated inference calls avoid rebuilding dynamic dispatch objects:

- Compiled kernels are cached by `(device, row_groups, tile_height)`.
- One captured graph is retained per device.
- One padded staging workspace and one output workspace set are retained per
  device; changing shape replaces the previous workspace.
- The E2M1 lookup table is cached per device.
- Converted FRACTAL_NZ weights are cached through a weak reference. Dropping
  the caller's original weight releases the converted copy as well.

`clear_caches(empty_device_cache=False)` drops all process-local references.
Set `empty_device_cache=True` when the device is healthy and cached allocator
memory should also be returned.

The caches are process-local and intentionally bound to one active graph per
device. They remove shape/scale-driven cache growth, but they do not provide
multi-threaded graph ownership or per-call output retention.

## Determinism and consistency

- `q` and `descale_q` are produced by integer epilogue operations and must be
  bitwise equal to the CPU golden.
- The W reduction uses a fixed block order and FP32 additions; it does not use
  unordered atomic accumulation.
- Graph replay is deterministic for unchanged inputs, graph key, device, and
  stream ordering.

Not implemented:

- Captured graph outputs alias cached output buffers. A later call with the
  same graph key overwrites tensors previously returned to the caller. Copy
  the outputs if they must outlive the next call.
- Concurrent replay of the same cached graph on multiple host threads is not
  supported.
- `T > 512` requires chunked host scheduling. The public contract records the
  upstream `T <= 256K` range, but this single-launch kernel raises
  `NotImplementedError` above 512 rather than risking an invalid resource
  configuration. Extending the range needs an explicit multi-launch design
  and a throughput decision from the operator owner.
- Determinism across different tile plans or devices is not claimed.

## Resource review

The kernel uses L1, L0A/L0B, L0C, and UB directly. It does not request a large
explicit L2 allocation or keep an L2-resident software cache.

For the default `T=72` plan (`m=96`), the Q/B windows occupy about 280 KiB in
L1. The separate W staging window adds about 80 KiB, keeping the default path
around 360 KiB before small scale buffers. The output partial `wp` is in GM
and is reduced immediately by AIVs. At larger tiles the resident windows are
reused rather than duplicated. The current single-launch upper bound is 512
rows; larger row counts exceed the intended L1/L0C/UB working set and are
therefore rejected.

## Verification

CPU contract tests:

```bash
python -m pytest -p no:cacheprovider -q \
  tests/experimental/catlass_dsl/test_contract.py
```

Ascend950 precision/determinism test:

```bash
timeout -k 5 60s python -m pytest -p no:cacheprovider -q \
  tests/experimental/catlass_dsl/test_npu_precision.py
```

The NPU test requires CATLASS DSL, `torch_npu`, an Ascend950 device, and the
CANN operator package needed by `npu_format_cast`.
