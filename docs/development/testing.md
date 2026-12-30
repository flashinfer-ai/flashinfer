# Testing and resource scheduling

Use the targeted commands in [AGENTS.md](../../AGENTS.md) for routine changes.
This reference covers test authoring first, followed by runner behavior and
reporting:

- [Test script imports](#test-script-imports)
- [CPU-only PR lane](#cpu-only-pr-lane)
- [Architecture guards](#architecture-guards)
- [Runner scheduling](#sharded-test-runner)
  - [GPU requirements](#scheduling-and-memory)
  - [Isolation and memory](#isolation-and-memory-constraints)
  - [Test selection and launchers](#test-selection-and-launchers)
  - [Single-node rendezvous](#single-node-rendezvous-and-cleanup)
  - [Multi-node coordination](#multi-node-coordination)
  - [Resource accounting](#resource-accounting)
  - [MegaMoE qualification](#megamoe-batch-invariant-qualification)
  - [GPU-group packing](#packing-independent-local-gpu-groups)
  - [File cost estimates](#estimating-file-cost)
- [Resource telemetry](#resource-telemetry)
- [Collection and completion reports](#collection-and-completion-reports)
- [MXFP8 startup benchmark](#mxfp8-startup-benchmark)

## Test script imports

Keep standard-library imports in one group before third-party and repository
imports. In scripts launched by path (`python tests/.../script.py` or
`torchrun tests/.../script.py`), put path setup after that group and before
imports of shared checkout helpers. Find the checkout by looking for the
required helper in the script's parent directories so the setup still works
if the script moves within the checkout.

```python
import sys
from pathlib import Path

if not __package__:
    for checkout in Path(__file__).resolve().parents:
        if (checkout / "tests/comm/test_helpers/distributed.py").is_file():
            sys.path.insert(0, str(checkout))
            break
    else:
        raise ImportError("Could not locate the FlashInfer checkout for this test")

from tests.comm.test_helpers.distributed import file_rendezvous, run_processes
```

Import `sys` and `Path` at module scope before the guard and shared-helper
imports.
Keep any script-directory removal needed to avoid shadowing installed packages
(for example `nccl_ep` / `nixl_ep`) before importing those packages. Preserve
intentional environment configuration before affected imports and keep optional,
GPU-dependent, or worker-only imports at their required execution point.

Check both path and module startup from outside the checkout with `PYTHONPATH`
unset, supplying the checkout on `sys.path` for module execution. For GPU entry
points, the startup/import prefix can be checked separately without running GPU
work. The CPU regression in
`tests/infra/test_sharding/test_distributed_helpers.py` exercises the actual path
setup and shared imports this way. It excludes `tests/experimental/` so stable
checks remain independent of experimental scripts. Plain pytest collection can
hide an incorrect standalone path because the checkout may already be on
`sys.path`.

Ruff's general import sorting (`I`) is disabled in `pyproject.toml`, and `E402`
is ignored to allow required startup setup. Passing the default pre-commit hooks
does not establish correct import grouping or startup order; review these
explicitly instead of blindly sorting across setup statements.

## CPU-only PR lane

Every public run that executes tests also runs all of `tests/cpu` in the
"CPU Unittest" lane on a CPU runner, regardless of selected targets. These tests
must not require a GPU; GPU lanes exclude them. Docs-only PRs run no tests, and
`workflow_dispatch` with `skip_gpu` also drops the CPU lane.

## Architecture guards

FlashInfer supports NVIDIA SM75, SM80, SM86, SM89, SM90, SM100, SM103, SM110,
SM120, and SM121. Support varies by operation and backend.

Use `flashinfer.utils.get_compute_capability(device)` for `(major, minor)`
checks and the feature helpers for architecture-specific kernels:
`is_sm90a_supported`, `is_sm100a_supported`, `is_sm100f_supported`,
`is_sm110a_supported`, `is_sm120a_supported`, `is_sm120f_supported`, and
`is_sm121a_supported`.

Common architecture checks for specific kernel paths:

| Kernel path | Architecture requirement | Guard |
| --- | --- | --- |
| FlashAttention-3 | SM90a, CUDA 12.3+ | `is_sm90a_supported(device)` |
| SM100a MLA attention | SM100a, CUDA 12.8+ | `is_sm100a_supported(device)` |
| FP8 GEMM hardware support | SM89+ | `get_compute_capability(device) >= (8, 9)` |

These checks do not replace an API's backend-support checks or its dtype and
shape requirements.

The H100 CI lane requires external FlashAttention-3. Its x86-64 CUDA 12.9 image
builds the Hopper package from upstream commit `203b9b3` (FA3 PR #1851), which
provides the public `return_attn_probs`/LSE API used by parallel attention.
The v2.8.3 release tags lack that API. Image validation checks both entrypoints;
GPU parallel-attention tests validate their output and LSE behavior. Missing FA3
remains a test failure on supported hardware, including with older images.

For example, guard a Hopper-specific test with:

```python
import pytest
import torch

from flashinfer.utils import is_sm90a_supported


def test_hopper_attention():
    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("Requires SM90a")
    # Test the operation here.
```

APIs decorated with `@backend_requirement` expose
`is_compute_capability_supported(cc)` and `is_backend_supported(backend, cc)`.
`cc` is an integer, `major * 10 + minor` (e.g. `90`), not the tuple returned by
`get_compute_capability`. Without `cc`, `is_backend_supported` only reports
whether the backend name is registered, not whether it runs on the current GPU;
pass `cc` in architecture guards. Use these checks rather than assuming all
backends support an architecture. Self-validating modes that
replace backend selection, such as `batch_invariant=True` in `mm_bf16`,
`bmm_fp8`, `mm_mxfp8`, and `mm_fp4`, use the decorator's `bypass=` predicate;
see the kernel tutorial.

Choose problem sizes that avoid OOM; the OOM handling in `tests/conftest.py`
is a fallback, not a sizing policy.

## Sharded test runner

Run `pytest --confcutdir=tests/infra/test_sharding tests/infra/test_sharding/` for the
CPU-only coordinator suite.

Planning writes `run-summary.json` before execution. Its `planning` section
records sizing options, timing coverage per collected case, and source isolation
markers. `capacity` reports per-shard unit/batch counts, worker loads, overhead
and makespan.

All durations are estimates. Provided timings may come from other hardware;
missing provenance is unclassified. Summary capacity assumes one worker per
shard until execution settings exist; console estimates use the CLI worker
count. CI should report its GPU allocation separately.

The default is one worker per visible GPU. H100 PR CI uses
`--workers-per-gpu 2` (eight workers on four GPUs) and `--pack-gpu-groups`;
other lanes keep the default.
Locally, use `scripts/infra/task_run_unit_tests.sh --workers-per-gpu 2` for sharing or
`--workers N` for a total count. Workers share the JIT compilation budget.
The script prepares a CI container: it installs the Python requirements and the
local package, and runs `apt-get` when `jq` is missing. Run it in a disposable
container or environment, not in a development environment you want unchanged.

### Scheduling and memory

GPU requirements and isolation are independent. Declare physical GPUs and a
launcher with the single `gpu_resources` marker:

```python
@pytest.mark.parametrize("world_size", [
    pytest.param(2, marks=pytest.mark.gpu_resources(count=2)),
    pytest.param(4, marks=pytest.mark.gpu_resources(count=4)),
])
def test_collective(world_size):
    ...  # One pytest parent starts its own ranks.
```

`launcher="self"` is the default and also permits multi-GPU work in one process.
External launchers require an explicit rank count, for example
`gpu_resources(count=4, launcher="torchrun", ranks=4)` or `launcher="mpi"`.
GPU and rank counts are separate: ranks may intentionally share a device.
The resource declaration replaces the older numbered GPU markers, which mixed
physical-device and process-count requirements. Use `count=2` with the default
self launcher for a single process accessing two devices; use an external
launcher and `ranks` for a distributed group. Supported explicit single-GPU Gloo
sharing retains its physical count of one independently of its rank count.
`count` is the total number of distinct GPUs in the group. `nodes=(1,)` is the
default placement. A declaration such as
`gpu_resources(count=4, launcher="mpi", ranks=4, nodes=(1, 4))` permits either
four GPUs on one host or one GPU on each of four hosts. Counts must divide
evenly across supported node counts. Self-managed groups are single-node.
Native local jobs select only declarations permitting one node.
Optional `architecture=107` declares an exact compute capability; such batches
set the matching CuTe DSL target and strict distributed-test environment, and
skip unsupported architectures/CUDA versions before test setup.

Requirements are per collected item. In files mixing host, single-GPU, and
multi-GPU tests, mark only the cases that need extra devices; a module-wide
GPU count also applies to otherwise unmarked host and single-GPU cases.
Batches and logical units never mix
incompatible resource declarations. Multi-GPU and externally launched batches
run sequentially by default after ordinary workers drain, see only their
reserved subset of the allocation, and retain it through rank cleanup. See
[GPU-group packing](#packing-independent-local-gpu-groups) for opt-in overlap. An
explicit one-GPU declaration also prevents sharing on that GPU. A declaration
exceeding the allocation is reported as unavailable coverage; a capable declared
case that skips for insufficient GPUs or a missing launcher fails.

### Isolation and memory constraints

Isolation markers continue to apply to the whole source file:

- `node_exclusive`: run alone across this allocation after parallel work. It
  defaults to one GPU; additional devices require `gpu_resources`.
- `gpu_exclusive`: run alone on the assigned GPU; other GPUs can keep working.
- `host_memory_heavy`: prioritize and serialize this source with other host-heavy
  work, while lighter work may overlap. This does not increase GPU visibility.

Sharing remains explicit:
`--workers-per-gpu 2` (including the current H100 workflow) or a total `--workers`
count greater than the allocation allows ordinary workers to share a device.
Reservations are local to this coordinator, not host-wide locks against other
jobs. Never widen the runner's allocation mask to obtain more GPUs.

### Test selection and launchers

Direct pytest accepts `--gpu-resources-mode all|single|multi` to select cases
using the same declarations. This only selects cases; it does not start ranks.
A direct run skips a declared external group when its launcher is missing
(or errors with `FAIL_ON_DISTRIBUTED_SKIP=1`). Native collection retains those
requirements so the coordinator can start the declared group afterward.
Native batches apply their node selection before strict launcher checks, so
unselected distributed cases in the same file cannot reject a single-GPU batch.
MPI world sizes are read from MPI launch variables as well as `WORLD_SIZE`.
Rank artifact paths use the selected launcher's rank variables: MPI ranks take
precedence over an inherited `RANK`, while torchrun retains its own `RANK`.

The native runner accepts `--gpu-mode all|single|multi` (environment default:
`UNIT_TEST_GPU_MODE`). `single` and `multi` partition declared distributed cases;
`all` retains both in one lane. Plans freeze this choice and resource metadata;
older schema manifests remain readable for reports but must be regenerated to
resume. The dedicated multi-GPU wrapper discovers declarations throughout the
requested test scope, including MegaMoE BI cases. GPU declarations select their
launcher and group size; the `megamoe_bi` marker retains strict qualification
checks without a separate wrapper-owned file list.
Internal CI selects `single` for ordinary unit-test jobs and `multi` for
dedicated multi-GPU jobs. Both honor the requested test scope. A hardware/CUDA
stream without a multi-GPU job has no multi-GPU coverage; the job role is
independent of its hardware and CUDA version. Standalone native runs default
to `all` unless configured otherwise.

Static discovery reads marker declarations without importing test modules;
collected metadata determines the actual cases and launchers. Keep declarations
in the test source. The shared `gpu_cases` parameter helper is recognized too.
Single mode rejects dynamically generated declarations that cannot be routed
by discovery. Syntax/import failures are errors, not empty coverage.
MPI flags come from `UNIT_TEST_MPI_PREFIX` (or the legacy
`PYTEST_COMMAND_PREFIX`); torchrun uses `TORCHRUN_PREFIX`. Rank counts in those
prefixes are replaced by the marker's declared rank count. Every expected rank must publish
complete results; per-rank XML is retained and the logical verdict includes the
worst rank outcome. Batch metadata records the declaration and assigned mask.

### Single-node rendezvous and cleanup

For single-node self-spawning tests, use
`tests.comm.test_helpers.distributed.file_rendezvous` and `run_processes`.
The private FileStore path lives until all ranks stop; failures and timeouts
terminate and reap peers. Do not select a TCPStore port by binding and closing
a temporary socket. Multi-node groups require a reachable, retained store and
cannot use a node-local file path. The migrated single-node communication suites
use this helper; legacy unmarked tests still need a separate rendezvous audit.

### Multi-node coordination

The multi-node wrapper discovers declarations permitting the current node
count. CI launches one Slurm task per host and the executor joins those ranks;
it does not invoke a nested torchrun or mpirun. This executor currently supports
one GPU per rank, with one rank on each distinct host. MPI declarations require
a matching MPI communicator, provided by Slurm PMI2 in internal CI. The pytest
supervisor preserves Slurm's `PMI_FD` connection descriptor. Observed test
outcomes and fallback JUnit XML are saved together in an atomic checkpoint
before publishing an abort. On interruption, the supervisor restores both
reports from that checkpoint; incomplete ranks retain their observed failures
without claiming that unexecuted cases passed.

Every task has a separate report directory on the shared report mount. The CI
host can set one fresh `FLASHINFER_DISTRIBUTED_RUN_ID` for all tasks. Otherwise,
the executor derives it from `SLURM_JOB_ID` (or `CI_JOB_ID`) and `SLURM_STEP_ID`;
it rejects reuse. Rank exchanges under `distributed-<id>` compare
collected node IDs/resource declarations and synchronize setup and verdicts.
Different collection or skip decisions fail the group before peers can proceed.
An abort or missing rank cannot produce complete coverage. Supervisors terminate
and reap pytest process groups on peer failure, cancellation or deadline.
`UNIT_TEST_DISTRIBUTED_STARTUP_TIMEOUT_SECONDS` bounds the initial collection
exchange, including installation skew between ranks (default 1800 seconds).
`UNIT_TEST_DISTRIBUTED_TIMEOUT_SECONDS` bounds subsequent peer waits (default 600 seconds);
`UNIT_TEST_TIMEOUT_SECONDS` bounds each rank's complete run. Both local and
cross-node reports retain the actual selected cases and outcomes.

### Resource accounting

Host/GPU reservations are acquired together and cover setup through cleanup.
Blocked units stay queued; workers can run other work or steal from another
queue. GPU-exclusive work can drain one GPU without holding the host-heavy slot
or blocking other GPUs. `RESOURCE WAIT` reports idle periods of at least one
second when queued work cannot use that worker's resources.

Markers control overlap, not memory limits. Most H100 annotations reflect
peaks above 128 GiB host RSS or 32 GiB GPU memory. Attention sink uses both
narrower markers: 89.2 GiB host RSS and 4.5 GiB GPU on a single-GPU H100 run,
allowing other GPUs to work. Cold JIT and other GPUs can change these peaks.
For concurrency changes, compare completion rate, OOM failures, and repeated
wall times with matching scope and cache conditions.

Capacity reports include the host-heavy/node-exclusive serial floor, but use
worker counts without topology or measured memory capacity. Treat their GPU
contention estimates as optimistic.

### MegaMoE batch-invariant qualification

Multi-GPU CI discovers MegaMoE BI cases from their `gpu_resources` declarations
and executes them with the same native runner as other distributed tests.
There is no wrapper-owned BI filename list or family expansion: a file scope
executes that file's declared cases. The tests declare physical torchrun groups
of 2, 4 and 8 GPUs; an allocation cannot execute a group larger than its visible
GPU capacity, and the runner records that unavailable coverage.

Direct torchrun selects BI cases matching its world size. In native multi-GPU
runs, the `megamoe_bi` marker applies strict qualification. Collection deselects
unsupported arithmetic classes on supported GPUs, including W8A16 on CUDA
toolkits older than 13. A group of GPUs with the same unsupported architecture
reports its planned cases as skipped. On supported hardware, execution checks
that the group is homogeneous, has local peer access and matches the declared
world size. Skips, xfails or missing passing source coverage fail the batch.
The common runner owns rank launch, timeouts and per-rank artifacts.
The standalone `tests/moe_ep/qualify_batch_invariant.py` command remains available
for host/Lean, single-GPU and explicitly sized multi-GPU qualification.

### Packing independent local GPU groups

`--pack-gpu-groups` (or `UNIT_TEST_PACK_GPU_GROUPS=1`) enables disjoint-device
reservations during the native runner's distributed phase. Ordinary local work
still drains first. Independent declared groups can then overlap when their
physical GPU counts fit: two four-GPU groups can use an eight-GPU allocation.
Each group receives its own CUDA visibility, physical capacity, worker port
block, claim, timeout/checkpoints and rank-report directory. Automatically
selected port blocks are leased across packed coordinators in the same local
network namespace and exclude ports already occupied when the lease is acquired.
Reservations last through subprocess cleanup. Infrastructure errors stop new packed launches
before reservations are released. This does not change the declared rank count.

Files explicitly marked `node_exclusive` remain whole-allocation barriers.
Barriers, and groups with no compatible subset, are queued after the packable
groups, so the allocation drains for them once rather than once per barrier.
Architecture-declared groups are packed onto GPUs of the requested compute
capability. If there is no confirmed compatible subset, the group keeps serial
placement. A phase with only single-GPU self-managed work also runs serially.
Host-memory-heavy sources retain their mutual exclusion. These are categorical
constraints, not measured memory admission; mark allocation-wide tests explicitly.
Groups larger than the allocation record unavailable coverage without launching.
Failures and retries retain the existing unit checkpoint contract. Packing is
opt-in (the H100 PR workflow enables it); without it the distributed phase
remains serial.

Group worker slots are bounded by visible GPU count and queued units, separately
from the ordinary `--workers` pool. Automatic JIT budgets account for the visible
GPU count to avoid giving each concurrent rank the full host compilation budget.
An explicit `MASTER_PORT`, or a non-standalone `TORCHRUN_PREFIX` when a pending
batch uses torchrun, forces one group worker so independently launched tests
cannot share a fixed rendezvous.
Multi-node placement and coordination are unchanged.

### Estimating file cost

Run the file-cost helper from the repository root to estimate the cost of a
test file on an eight-GPU allocation.

```bash
python -m scripts.infra.test_sharding.file_costs --capacity 8 \
    tests/comm/test_allreduce_unified_api.py
```

Pass `--duration-estimates` with a timing CSV to use observed durations.
The helper parses test source without importing it and reuses
`EstimateBook` and its runtime first-row policy,
combining measured function durations, fallback case counts and source overhead
with conservative GPU-width hints. Statically ordinary and remote-only functions
are excluded using inherited module/class/function resource marks; dynamic marks
and parameter declarations are retained conservatively. Its JSON includes
estimated GPU-seconds and
timing coverage per file. Unknown/dynamic resource widths, node-exclusive files
and host-memory-heavy files use whole-allocation cost. The helper also uses
whole-allocation cost for `--serial` and for fixed or malformed rendezvous
settings, since it cannot rule out torchrun before collection. These estimates guide
placement only: pytest and the native executor still determine actual cases,
resource eligibility and scheduling. Mixed-resource files and changing parameter
matrices can make static costs approximate; they are not throughput guarantees.

## Resource telemetry

Allocation telemetry defaults to a 5-second interval (`RESOURCE_MONITOR_INTERVAL`);
per-batch sampling defaults to 2 seconds (`MEMORY_MONITOR_INTERVAL`).
`resource_monitor.py` separates sampling, CSV persistence, and aggregation;
allocation/batch monitors share `scripts/infra/test_sharding/host_cpu.py` readers.
Unavailable per-process GPU memory stays unknown and marks source summaries
partial; `memory_summary.csv` leaves maxima blank without valid observations.
Host rows flush before GPU queries, whose costs appear in `sampler.csv`.
Nested runners reuse samplers only while the exported owner PID lives.
Attribute namespace-relative cgroup paths only with membership evidence.

## Collection and completion reports

Public CI uploads collection stdout/stderr and best-effort JIT prewarm warnings
from `junit/collection-*/*.log`. Separate directories preserve concurrent and
previous attempts' diagnostics; collection metadata remains temporary.

Set `UNIT_TEST_RUN_STATUS_DIR` to a fresh directory unique to each
communication-test wrapper and container/rank to enable completion reports.
`test_run_status.sh` records pytest invocations; `test_run_status.py` atomically
writes `script-result.json` with schema version 1, `complete`, `exit_code`,
`tests_executed`, and `infrastructure_errors`. A pytest plugin records execution,
collection, and internal errors inside each MPI/torchrun worker. Launcher exit
1 alone does not prove an assertion failure.

Cache publication requires every local worker rank to finish and at least one
test to execute. Completed assertion failures remain eligible; crashes, timeouts,
and unfinished invocations do not. Unsetting the variable disables reports,
while missing JUnit output and file timeouts still fail the wrapper. The CPU
coordinator suite covers this contract without GPUs.

## MXFP8 startup benchmark

Run `python benchmarks/bench_mxfp8_startup.py --output-dir /path/to/new/results` on
B200/B300 to compare persistence disabled, serial/parallel disk-cache population,
fresh-process disk hits, and saved tuning winners. The benchmark isolates caches
and checks results after CUDA graph replay. Default shapes exercise the
SM100-family persistent/split-K runner; see
[cache scope and layers](../design_docs/cute_dsl_kernel_cache.md).

MXFP8 precompile workers use a dedicated interpreter entry point. They do not
rerun application scripts or require callers to add a `__main__` guard.

### Rubin shuffled GEMM cache prefill

Pytest prefills the cache for the two largest GPU matrices in
`tests/prims_ts/test_batched_gemm_rubin_shuffled.py`. Prefill requires native
SM107 compiler support and an enabled cache. Set
`FLASHINFER_PRIMS_TS_PREFILL_WORKERS` to change the per-session limit of eight.
Available CPU, memory, and test count can lower it. Set it to `0` for sessions
that share a GPU or to compile misses on demand.

Workers run the test fixtures to load or build the GEMM and, when needed, its
descriptor preparation helper. They stop before GEMM launch. Each test binds
descriptors to its own buffers. Pytest warns if prefill fails or times out and
compiles remaining misses on demand. On POSIX, workers exit if the parent dies.

Default runs check representative schedules exhaustively, including BlockMajorK.
The other cases retain structural checks and all numerical assertions. Nightly
CI uses `--full` to check every case in both matrices exhaustively. A scoped run
can set `FLASHINFER_PRIMS_TS_EXHAUSTIVE_CHECKS=1`. Both options skip prefill and
compile each selected case in those matrices from scratch.

#### Timing Rubin graph replay

On a Rubin GPU, use pytest's duration report to measure each case's wall-clock
time. To compare cold and warm runs, start with `FLASHINFER_WORKSPACE_BASE`
pointing to a fresh directory and repeat the command in a new process with the
same directory.

```bash
test_file=tests/prims_ts/test_batched_gemm_rubin_shuffled.py
scope="$test_file::test_preloaded_epilogue_scale_graph_replay_gpu"
python -m pytest --durations=0 "$scope"
```

Run `cProfile` separately to inspect where time goes in the pytest process. Use a
fresh workspace for a compilation profile. In `pstats`, enter `sort cumulative`,
then use `stats _compile_gemm` or `stats exhaustive_checker.py` to find the
compiler and schedule-checker entries. Cumulative times include nested calls
and can overlap.

```bash
python -m cProfile -o rubin-graph.prof -m pytest "$scope"
python -m pstats rubin-graph.prof
```
