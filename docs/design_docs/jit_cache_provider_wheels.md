# JIT Cache Provider Wheels

## Status

This document describes the provider-based `flashinfer-jit-cache` layout. The
runtime discovery contract and provider release/nightly paths are implemented.
The implementation removes monolithic wheel production; the complete provider
inventory must still be validated before deploying it in production.

## Problem

The previous monolithic wheel put every generated AOT shared library in one
distribution. Adding a CUDA architecture adds code to many of those libraries,
so the wheel continues to grow and is already close to release-asset limits. A
local-version split such as `flashinfer-jit-cache+cu130.sm90` does not solve
installation: those artifacts are versions of the same distribution, and pip
can install only one of them at a time.

The published jit-cache wheels contain host code plus SASS cubins. They do not
contain PTX. An unsuffixed sm80 cubin has CUDA's same-major binary compatibility,
but cannot provide a fallback for Hopper or Blackwell. Architecture-specific
targets such as sm90a and sm121a are exact-target binaries and are not forward
compatible.

The previous monolithic build also used size-oriented fatbin compression,
omitted single-request prefill/decode modules, and excluded selected
architectures from size-constrained matrix entries. Those are useful tactical
reductions, but they do not replace provider splitting: removing an architecture
from an aggregate wheel removes its warm-cache coverage entirely. Provider
coverage must therefore be a separate policy from the architecture list used to
keep a monolithic wheel under its publication limit. In particular, standalone
sm75 and sm121a providers can retain coverage even when those targets are absent
from the corresponding aggregate wheel.

The new layout must support both of these workflows:

- A normal installation gets every provider published for its CUDA and CPU
  platform.
- A size-sensitive installation gets only the provider for the target GPU, or
  an explicitly selected set of GPU architectures.

## Package Model

`flashinfer-jit-cache` becomes a small shim. For a CUDA 13.0 build, its version
remains aligned with FlashInfer, for example `0.6.16+cu130`, and its dependency
metadata names all providers built in that release.

Each binary wheel has a distinct distribution name and can therefore coexist:

| Distribution | Python package | Declared target |
| --- | --- | --- |
| `flashinfer-jit-cache-sm80` | `flashinfer_jit_cache.providers.sm80` | `sm80` |
| `flashinfer-jit-cache-sm90a` | `flashinfer_jit_cache.providers.sm90a` | `sm90a` |
| `flashinfer-jit-cache-sm120f` | `flashinfer_jit_cache.providers.sm120f` | `sm120f` |

CUDA compatibility remains in the version, and CPU compatibility remains in
the wheel platform tag. For example, an x86 CUDA 13 provider is
`flashinfer_jit_cache_sm120f-0.6.16+cu130-...-manylinux_2_28_x86_64.whl`.

```mermaid
flowchart LR
    subgraph install["Install time"]
        shim["flashinfer-jit-cache shim"]
        wheels["installed provider wheels<br/>(sm80, sm90a, sm120f, ...)"]
        shim -->|"default dependency metadata"| wheels
    end

    subgraph runtime["Runtime"]
        resolver["FlashInfer AOT resolver"]
        registry["shim provider registry"]
        selected["selected provider root(s)"]
        modules["loaded module .so file(s)"]

        resolver -->|"query installed providers"| registry
        registry -->|"manifests + provider roots"| resolver
        resolver -->|"filter by module + target SM"| selected
        selected -->|"load directly"| modules
    end

    shim -.->|"exposes"| registry
    wheels -.->|"entry-point manifests"| registry
    wheels -.->|"contain"| selected
```

The direct load is intentional, but provider roots become eligible only after
the shim registry discovers and returns their entry-point manifests.

Provider wheels register the `flashinfer.jit_cache.providers` entry-point group.
The entry point returns a generated manifest with this schema:

```json
{
  "schema_version": 1,
  "provider_id": "sm120f",
  "distribution": "flashinfer-jit-cache-sm120f",
  "version": "0.6.16+cu130",
  "cuda_architectures": ["sm120f"],
  "modules": ["module_name_1", "module_name_2"]
}
```

The module list is generated from the packaged files, rather than maintained by
hand. Runtime accepts a provider only when its full CUDA-specific version
matches the shim, its manifest contains the requested module, and its
architecture set covers at least one target in the active compilation context.
If no provider matches a call's target device, normal JIT compilation remains
the fallback.

### Target Compatibility Policy

CUDA distinguishes three target kinds:

- An architecture-specific `smXXa` or `compute_XXa` target runs only on that
  exact compute capability. It is neither forward nor backward compatible.
- A family-specific `smXXf` or `compute_XXf` target runs only on devices in the
  same or later compatible feature set in its compute-capability major. Family
  targets are ordered by compute capability, so newly supported targets such as
  `sm107f` do not require another hand-maintained membership table.
- An unsuffixed cubin uses CUDA's baseline binary-compatibility rules, including
  forward compatibility to a higher minor compute capability in the same major
  family. Unsuffixed cubins are not compatible across major families.

Artifact validation applies these rules to the SASS target in each shared
library, rather than requiring that target to be textually identical to the
provider name. For example, a module containing baseline `sm100` SASS is valid
in an `sm103a` provider, while one containing exact `sm100a` SASS is not. Every
non-host module must contain only targets usable by the declared devices and
must cover every architecture in the manifest. PTX remains prohibited.

Runtime selection applies the same compatibility rules to the target declared
by each installed provider and chooses the closest compatible provider. Exact
targets win over family targets, family targets win over unsuffixed baselines,
and a higher compatible minor wins within either forward-compatible class. The
resolver still checks each provider's module inventory and file before using it,
so an absent module falls back to JIT instead of requiring every compatible
provider to have an identical inventory. The `sm80` provider therefore serves
SM86 without claiming `sm86` in its manifest, while an installed native `sm89`
provider remains preferred on SM89. Architecture-specific `a` providers remain
exact.

### Heterogeneous Systems

Provider selection is performed independently for every visible CUDA
architecture. If a process sees both SM103 and SM120 devices, for example, a
module available from both providers resolves to both shared libraries. The
JIT loader keeps both modules loaded and dispatches each exported function call
using the CUDA devices referenced by its tensor arguments. Calls that pass only
raw pointers or planning metadata use PyTorch's current CUDA device. TVM FFI
loads each shared library with handle-local symbol resolution on Linux, so the
same exported function names can coexist. Modules that use FlashInfer's cubin
callback register it separately for every selected provider library.

An architecture-specific module does not need to exist in every provider. It
can load from the SM103 provider and run on an SM103 tensor even while an SM120
device is visible. If a call targets an architecture not covered by any loaded
copy, or one call spans architectures that no single provider covers, the
loader lazily builds and uses the normal multi-architecture JIT module. With
`FLASHINFER_DISABLE_JIT=1`, that uncovered call raises the existing
`MissingJITCacheError` instead.

A minimal installation for that heterogeneous system can request both providers
explicitly:

```bash
flashinfer install-jit-cache-wheel --mode minimal --sm sm103a --sm sm120f
```

## Installation Modes

The normal mode installs the shim with dependencies enabled:

```bash
flashinfer install-jit-cache-wheel
```

This leaves provider selection to the shim's static `Requires-Dist` metadata.
Pip does not detect GPUs and should not be asked to make a hardware-dependent
resolution decision.

Minimal mode first downloads the small exact shim wheel without dependencies and
reads its `Requires-Dist` metadata. It then installs the shim and the best
compatible providers from that published CUDA/CPU inventory in one
no-dependencies transaction:

```bash
flashinfer install-jit-cache-wheel --mode minimal
flashinfer install-jit-cache-wheel --mode minimal --sm sm120f
```

Without `--sm`, the CLI uses the visible CUDA devices. `--sm` may be repeated
when preparing an image on a different machine, and implies `--mode minimal`
when no mode is given; combining it with `--mode all` is an error. Each provider is self-contained
for its declared target. Minimal mode ranks only providers named by that shim,
so SM86 currently selects `sm80` because it is the closest compatible published
target, not because SM86 is a special case. No cross-major baseline is added.

## SM80 Is Not a Cross-Major Baseline

FlashInfer's NVCC flags emit SASS targets such as `code=sm_80`; they do not emit
a PTX fallback such as `code=compute_80`. NVIDIA documents unsuffixed cubin
compatibility within the same major compute capability. Unsuffixed PTX can
provide broader forward compatibility, but architecture-specific `compute_XXa`
PTX remains exact-target only. An sm80 cubin therefore cannot run on Hopper or
Blackwell.

Artifact inspection confirms that this is also true of the published wheels,
not just the current source flags. Every CUDA-bearing `.so` in the complete
v0.4.0 cu128, cu129, and cu130 matrix for both x86_64 and AArch64 contained SASS
and no PTX. A complete scan of the v0.6.16.post1 cu130 AArch64 wheel also found
no PTX. The standalone `flashinfer-jit-cache` package has therefore never
provided the proposed compute_80 PTX fallback in the audited release range.

The sm80 provider remains useful for SM80 and later compatible 8.x GPUs.
It is an independent provider, not a dependency of sm90, sm100, sm120, or sm121
providers. Shim dependency lists are literal: sm80 is installed only when the
published all-provider set includes it or minimal selection chooses it.

The existing `sm80` capability in `flashinfer/aot.py` is a source and module
enumeration condition: it selects kernels whose implementation requires the
Ampere `cp.async` baseline. It does not establish binary portability. Adding
`8.0` to a Blackwell build can change which module names are generated, but it
does not make those modules usable on Blackwell, and it can conceal missing AOT
registration conditions.

For this design, use these terms precisely:

- **Common module**: a module name used by several runtime architectures.
- **Architecture module**: a module name selected only by architecture-specific
  dispatch.
- **Provider coverage**: the SASS or PTX targets actually present in every
  `.so` in a provider.

The initial provider build compiles the common and architecture modules together
for one target. This duplicates common modules across the complete provider set,
but it gives minimal installations correct native binaries and makes each wheel
small enough to publish independently. A later common-module split would be a
size optimization only. It is not needed for compatibility and should be added
only if inventory data shows that it materially reduces total size.

The first SM121 experiment found 652 SM121a-only modules, one host-only module,
and four SM90a-only FA3 attention-sink modules in a 657-module provider. The
foreign modules were 6.1 MB compressed out of a 250.2 MB compressed shared-object
payload. They came from unconditional FA3 registration, not from a reusable
binary base, and are now omitted unless the AOT target includes SM90. This is an
example of an AOT inventory bug that a provider-wide architecture label alone
would conceal.

Relevant CUDA compatibility references:

- [CUDA Programming Guide: Binary Compatibility](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#binary-compatibility)
- [Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)

## Provider Builds

Build one provider from `flashinfer-jit-cache-provider`:

```bash
FLASHINFER_JIT_CACHE_PROVIDER_ARCH=12.0f \
FLASHINFER_LOCAL_VERSION=cu130 \
python -m build --wheel flashinfer-jit-cache-provider
```

A direct build uses the native `linux_<arch>` platform tag. The wheelhouse
wrapper opts into `manylinux_2_28` only after verifying the selected container
uses glibc 2.28 or older; custom `DOCKER_IMAGE` values remain native-tagged
unless the caller explicitly requests and satisfies that check.

Build a shim whose default dependencies include the tested provider set:

```bash
# sm80 is an independent provider in this explicit all-provider set.
FLASHINFER_JIT_CACHE_PROVIDER_ARCHS="8.0 9.0a 12.0f" \
FLASHINFER_LOCAL_VERSION=cu130 \
python -m build --wheel flashinfer-jit-cache
```

The provider backend forces `FLASHINFER_CUDA_ARCH_LIST` to exactly one declared
target, installs the centrally configured provider-build dependencies in its
isolated build environment, compiles the AOT inventory, and generates the
manifest from the copied libraries. Shim requirements exactly pin every provider
to the shim version.

### One-off SM121 wheelhouse

On an AArch64 Docker host, the experiment can be built with:

```bash
scripts/infra/build_jit_cache_provider_wheelhouse.sh
```

The wrapper defaults to target `12.1a`, local version `cu130`, one NVCC thread,
and at most four concurrent jobs. It resolves the CUDA version, PyTorch index,
and manylinux builder from `ci/cuda-versions.json`, then constrains isolated PEP
517 builds to the selected PyTorch distribution. It builds these aligned-version
artifacts under `dist/`:

- `flashinfer-python`
- `flashinfer-jit-cache-sm121a`
- `flashinfer-jit-cache`, with an exact dependency on the SM121 provider only

Set `OUTPUT_DIR`, `FLASHINFER_DEV_RELEASE_SUFFIX`, or
`FLASHINFER_JIT_CACHE_PROVIDER_ARCH` to override the one-off defaults. Existing
output is retained unless `CLEAN_OUTPUT=1` is explicit.

Use the same wrapper for a CUDA 13.4 provider by selecting the central matrix
label. This chooses the `cu134` PyTorch index and CUDA 13.4 builder:

```bash
FLASHINFER_LOCAL_VERSION=cu134 \
FLASHINFER_JIT_CACHE_PROVIDER_ARCH=12.1a \
scripts/infra/build_jit_cache_provider_wheelhouse.sh
```

`--print-config` resolves and prints this configuration without starting Docker.
The selected provider inventory is explicit for each CUDA and CPU platform.

The build does not require a GPU. Its final validation checks distribution and
version metadata, the shim's exact provider pin, provider entry-point discovery,
manifest/module parity, and `cuobjdump --list-elf` output for every shared
library. It writes `wheelhouse.json` with sizes, hashes, the module inventory,
and observed per-module CUDA targets, plus a conventional `SHA256SUMS` file.
Strict CUDA target validation is the default; set
`CUDA_ARCHITECTURE_POLICY=report` only when inventorying a known mixed-target
prototype. After installing the resulting wheels on the target system, run the
JIT-disabled GPU gate with:

```bash
FLASHINFER_DISABLE_JIT=1 \
python scripts/infra/smoke_test_jit_cache_provider.py --provider sm121a
```

For a provider with GDN prefill objects, run this additional GPU smoke check
after installing matching FlashInfer, shim and provider wheels. Select a matching
GPU and use the same CuTe DSL and TVM-FFI versions as the build. For example,
on SM100 with CUDA 13, run

```bash
python -I scripts/infra/smoke_test_gdn_prefill_provider.py --provider sm100a
```

The script uses an empty workspace, disables JIT and checks that the loaded GDN
objects belong to the specified wheel. It also exercises context parallelism
on supported targets.

The initial DGX Spark build produced a 250,767,917-byte provider wheel containing
657 modules (487,366,496 bytes uncompressed), a 16,105,950-byte
`flashinfer-python` wheel, and a 4,349-byte shim. The build generated 3,404 Ninja
steps with seven concurrent jobs. The installed provider resolved and launched
`silu_and_mul` on an SM121 GB10 with JIT disabled. These are historical prototype
measurements; current module pruning and compression flags require a fresh
wheelhouse measurement before release integration.

## Release Rollout

`ci/cuda-versions.json` owns the literal `<cpu>_provider_architectures`
inventory for each CUDA and CPU platform. Release and nightly workflows always
perform three provider stages:

1. Build every CUDA/CPU/provider matrix entry and reject incompatible cubins or
   PTX.
2. Build one platform-specific shim per CUDA/CPU entry whose exact dependencies
   name every provider in that entry's configured inventory.
3. Assemble each set and exercise both dependency-driven default installation
   and a one-provider, no-dependencies minimal installation before publication.

The existing nightly GPU test then installs the assembled x86_64 wheel set with
JIT disabled. Its SM86 runner validates generic forward-compatible selection of
the SM80 provider without a separate SM86 wheel.

Provider publication and wheel-index updates occur only after the complete set
passes. Rollback after this stage requires reverting the release workflow to a
revision that still builds monolithic wheels.

## Validation Gates

Before deploying the provider-only release workflow:

1. Build each CUDA and CPU matrix entry on the fork and record compressed size,
   uncompressed size, module count, and build time per provider.
2. Use `cuobjdump --list-elf` and `cuobjdump --list-ptx` on every packaged `.so`.
   Require each cubin target to be executable on the manifest's declared
   devices, require every declared device to be covered, and reject PTX.
3. Compare module inventories from one-target builds with the current multi-arch
   build. Any module that appears only when `8.0` is added needs its AOT
   registration condition corrected or an explicit support decision.
4. Install only the target provider and run with `FLASHINFER_DISABLE_JIT=1` on
   representative sm80, sm90a, sm100a, sm120f, and sm121a systems.
5. Install the default shim with every provider and repeat the tests to verify
   deterministic architecture selection.
6. Install both matching providers on a heterogeneous host, then run one process
   with JIT disabled and exercise the same module on each GPU. Verify that each
   call resolves to its device's provider and that modules present in only one
   provider still remain usable on that provider's device. The canary accepts
   both providers in one invocation: `--provider sm103a --provider sm120f`.
7. Keep selection tests proving that architecture-specific providers do not
   match another compute capability, compatible baselines and family targets are
   ranked below exact targets, and new family targets do not require a code
   table update.
8. Exercise the release and nightly matrices from the fork, including
   wheel-index generation. Decide stale-provider uninstall behavior before
   declaring minimal installation stable.

## Open Decisions

- Whether a measured common module set warrants separate common-module
  providers as a size optimization.
- Whether provider manifests should include hashes and per-module code targets,
  rather than the provider-wide target list used by the prototype.
- Which architectures, including sm75 and sm121a, should remain in each
  platform's default provider set.
