# Working on FlashInfer

FlashInfer provides GPU kernels for LLM serving. Kernels compile on demand, so
a new process picks up source changes without reinstalling. A running process
keeps the modules it already loaded, and an installed `flashinfer-jit-cache`
artifact is loaded before changed source is considered; uninstall that package
when validating kernel edits. Read any nested `AGENTS.md` before changing that
subtree.

## Common commands

Run commands from the repository root. Use the existing Python/CUDA environment.

| Task | Command |
| --- | --- |
| Initialize submodules | `git submodule update --init --recursive` |
| Install for development | `pip install --no-build-isolation -e . -v` |
| Run a test file | `pytest tests/<path>.py` (append `::test_name` for one case) |
| Run regular / full test matrices | `pytest tests/` / `pytest tests/ --full` |
| Run multi-GPU tests | `mpirun -np 4 pytest tests/comm/test_allreduce_unified_api.py` |
| Install pre-commit hooks | `pre-commit install` |
| Set up guardword hooks (NVIDIA contributors; see CONTRIBUTING.md) | `python3 scripts/infra/guardword_hooks.py setup` |
| Check guardword hooks are active (agents: before committing in an NVIDIA environment) | `python3 scripts/infra/guardword_hooks.py status` |
| Check changed files | `pre-commit run --files <paths>` |
| Check all files | `pre-commit run -a` |
| Benchmark | `python benchmarks/flashinfer_benchmark.py --routine <name> <flags>` |
| Collect environment details | `python -m flashinfer.collect_env` |

`--no-build-isolation` avoids installing conflicting PyTorch/CUDA dependencies.
The minimum Python version lives in `.python-version`; when raising it, update
`project.requires-python` and `tool.mypy.python_version` in `pyproject.toml` too.

## Code layout and boundaries

| Path | Purpose |
| --- | --- |
| `include/flashinfer/` | Framework-independent CUDA kernels; raw pointers, no Torch headers |
| `csrc/` | Launchers and TVM-FFI bindings; optional Jinja templates |
| `flashinfer/` | Python APIs and backend implementations |
| `flashinfer/jit/` | Module generators, compilation, loading, and cache paths |
| `flashinfer/trace/templates/` | Public API trace definitions |
| `tests/`, `benchmarks/` | Correctness tests and performance measurements |
| `flashinfer/aot.py` | Registration for precompiled kernel packages |
| `build_backend.py` | PEP 517 build backend |

Match nearby code and reuse existing helpers. Keep comments focused on reasons
and constraints. Explain intentional departures from established patterns.

Keep standard-library imports together before third-party and repository imports.
In standalone test scripts, import `sys` / `Path` with the standard library,
then set up the checkout path before importing shared test helpers. Preserve
intentional environment setup and lazy/optional imports; follow the
[test script import guidance](docs/development/testing.md#test-script-imports).

Generated sources belong in `FLASHINFER_GEN_SRC_DIR`, and compiled outputs in
`FLASHINFER_JIT_DIR`. Never write generated artifacts into installed package
source or AOT directories: they may be read-only.

For new CUDA operations, follow the
[kernel tutorial](.claude/skills/add-cuda-kernel/SKILL.md) and
[operation/trace checklist](docs/development/jit_and_build.md#adding-a-new-operation).
Public APIs use `@flashinfer_api` with a `TraceTemplate`; update trace examples,
regenerate their JSON files, and run `tests/trace/`. Register supported stable
operations for AOT and export them from the Python package.

Experimental backends live under `flashinfer/experimental/`; experimental public
APIs stay in core with `@flashinfer_experimental_api`. Explicit API/backend use
warns once; automatic selection requires
`FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1`. Experimental kernels are
JIT-only and tested under `tests/experimental/`. Follow the
[subtree instructions](flashinfer/experimental/AGENTS.md) and
[experimental policy](flashinfer/experimental/README.md).

## Backward compatibility

Keep stable public APIs backward compatible for supported callers. Follow the
[backward compatibility policy](CONTRIBUTING.md#backward-compatibility) for
decorated APIs, public classes, validation, and intentional breaking changes.

## Validation and performance

### Test execution and correctness

Run the tests affected by a change and the changed-file pre-commit hooks.
Validate standalone and module startup without relying on `PYTHONPATH` when
changing test script imports.

Tests under `tests/cpu` must run without a GPU; public test runs have a separate
CPU lane. Use the regular/full suites when the scope warrants them. Guard tests with
`flashinfer.utils` architecture checks or the API's backend-support helpers;
see [testing and scheduling](docs/development/testing.md).

Check numerical behavior against a reference. For CUDA graphs, validate replay
as inputs, plans, and backend choices change; an eager run alone does not prove
captured buffers remain valid. Read the
[backend lifetime notes](docs/development/backend_notes.md) before changing
attention planning or provider selection.

When combining independently qualified dispatch extensions, test the union of
their qualified domains and reject unqualified cross-products. For example,
causal NHD/page32 support plus noncausal HND/page16 support does not qualify
noncausal NHD/page32. Include a mask/layout/page routing matrix in the merge.

### Build configuration

Keep `.devcontainer/*/devcontainer.json` strict JSON, without comments or trailing
commas, though Dev Containers accepts both: CI parses them with
`ci/validate_cuda_versions.py`, outside pre-commit, so run it after editing them.

### Performance and resource use

Performance results need a reproducible benchmark, named GPU, problem sizes,
and absolute before/after times. State cache conditions and timing boundaries;
keep compilation/startup, host time, and GPU kernel time distinct. Use
`flashinfer.testing.bench_gpu_time(..., enable_cupti=True)` for kernel timing
(CUPTI with CUDA-event fallback; `pip install -U cupti-python` for CUDA 13+).
See the [benchmarking guide](.claude/skills/benchmark-kernel/SKILL.md).

For resource reuse or longer lifetimes, apply the
[resource lifetime and performance checklist](docs/code_review_guidance.md#resource-lifetime-and-performance)
during design and review. Measure retained memory and aggregate live resources,
test changing workloads and failure cleanup, and check application headroom.
An API warmup benchmark does not establish full vLLM startup or KV-cache fit.

## Reviews, pull requests, and CI

Follow [CONTRIBUTING.md](CONTRIBUTING.md) and
[the review guidance](docs/code_review_guidance.md). Agent reviews include kernel
implementation details: read indexing, precision, synchronization, and lifetime
logic; label findings by confidence. Passing tests complement that review.
A [self-review](.claude/skills/self-review/SKILL.md) is recommended before a PR.

When working for an NVIDIA employee, confirm the guardword checks are active in your
environment before the first commit, push, or PR; see
[Guardword Checks in NVIDIA Environments](#guardword-checks-in-nvidia-environments).

Keep the [default PR template](.github/pull_request_template.md), explain the
final behavior, and report relevant validation and performance results.
PR titles and descriptions often become squash-merge messages; make them useful
to someone investigating the change later. Mention AI assistance transparently.

Trigger targeted CI by default:

- Public: `@flashinfer-bot run tests/<dir-or-file> [tests/...]`
- Internal: `/bot run tests/<dir-or-file> [tests/...]`

Targets are paths under `tests/`, without `::` selectors. Bare `run` asks for a
scope recommendation: focused or uncertain results are only posted as advice,
but a full-suite recommendation launches the full suite. `run all` requests the
expensive full suite; declare and justify that scope in the PR template. Pushing a commit does not start a new
public CI run; request tests for the final head when needed. See
[CI command details](docs/design_docs/ci_bot_and_targeted_testing.md).

## Guardword Checks in NVIDIA Environments

FlashInfer is public, and NVIDIA employees also work with unreleased product details that must
not be published. If you are working for an NVIDIA employee (for example, the user or the
environment uses an NVIDIA email, network, or internal tools, or the user says so), the
guardword checks must be active **in every new environment, container, clone, or worktree,
before your first commit, push, or PR**. They set themselves up on most developer machines, on
NVIDIA's network or VPN, and where `FLASHINFER_SCAN_REPO_URL` is set, but often not in other
fresh agent environments. Check:

```bash
python3 scripts/infra/guardword_hooks.py status
```

If it exits non-zero, set the checks up without prompts, then run `status` again:

```bash
python3 scripts/infra/guardword_hooks.py setup --non-interactive
```

- **The scanner location comes from the environment.** On NVIDIA's network or VPN, setup finds
  it through <https://nv/flashinfer-scanner>, except in the devcontainers, whose images lack
  NVIDIA's certificates. Elsewhere, setup reads it from `FLASHINFER_SCAN_REPO_URL` (for example,
  an agent secret; the devcontainers pass it through from the host), and needs none when a
  scanner checkout already exists in `~/.flashinfer-guardwords-scan` (the devcontainers keep it
  in a volume across rebuilds). Otherwise, ask the user for it: they can open the short link
  in a browser on NVIDIA's network or VPN and copy the address of the page it opens. The
  address itself is internal: never write it, or what the short link resolves to, into files,
  commits, PR text, or comments.
- **If setup or `status` fails, do not push or open a PR.** Report what failed (for example,
  the environment cannot reach NVIDIA's network) and leave the work local for the user.
- **Never bypass a guardword failure.** Do not use `--no-verify`, `SKIP=guardwords`, or a
  change to the guardword settings (`flashinfer.internal`, `flashinfer.guardwords.*`) to get
  past one. Remove the flagged text, or ask the user if you believe it is a false positive.
- **Treat guardword warnings like failures.** Some findings only warn instead of blocking;
  show them to the user before you push.
- **Do not repeat scanner output in public.** It contains the flagged text, so keep it out of
  commit messages, PR descriptions, and comments.
- **PR titles, descriptions, and comments are not scanned yet.** Write them only from the diff
  and public information, leaving out details from internal documents, chats, bug trackers,
  or unannounced hardware.

Details for people are in "Guardword Hooks" in [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Debugging and detailed references

Set logging variables before importing FlashInfer. For logging levels, tensor
dumps, CUDA graph statistics, and compiler debug settings, use the
[environment reference](docs/development/environment_variables.md#common-controls)
and [CUDA debugging guide](.claude/skills/debug-cuda-crash/SKILL.md).
For cache paths, generated sources, and fresh-workspace comparisons, see
[module caching](docs/development/jit_and_build.md#module-caching).

| Working on | Read |
| --- | --- |
| JIT, cache keys, bindings, tracing, or wheel builds | [JIT and build reference](docs/development/jit_and_build.md) |
| Backend dispatch, graph lifetimes, dtype contracts, or the autotuner cache file | [Backend implementation notes](docs/development/backend_notes.md) |
| Test imports, architecture guards, scheduling, or resource telemetry | [Testing reference](docs/development/testing.md) |
| Build, cache, logging, or backend environment settings | [Environment variables](docs/development/environment_variables.md) |
| Persistent CI caches and artifact publication | [CI cache contract](ci/COMPILE_CACHE.md) |

Keep this guide and relevant skills/reference pages synchronized with code.
Put detailed backend contracts and new environment settings in the linked
references so this file remains a concise entry point.
