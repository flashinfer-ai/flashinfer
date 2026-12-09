# Setting Up a Development Environment

This section gets you to the point where you can build FlashInfer, run the CPU
tests, and run tests that fit on a single consumer GPU (for example an RTX 30,
40 or 50 series card). Most of the test suite needs datacenter or multi-GPU
hardware and runs in [CI](#continuous-integration-ci); you do not need to
reproduce it locally.

For package installation and supported Python/CUDA versions, see the
[installation guide](https://docs.flashinfer.ai/installation.html)
([source](docs/installation.rst)); see [GPU support](README.md#gpu-support)
for the architecture matrix. The steps below cover an editable source checkout.

## Development prerequisites

* **Linux with glibc, x86_64 or aarch64.** The instructions below assume
  Ubuntu 24.04. Alpine and other musl-based distributions are not supported:
  NVIDIA does not publish a CUDA Toolkit for them and PyTorch does not publish
  wheels for them.
* **CUDA Toolkit 12.9 or 13.0**, including `nvcc`. A GPU driver alone is not
  enough to build FlashInfer. These examples use the stable toolkit versions; see
  [`ci/cuda-versions.json`](ci/cuda-versions.json).
* **Python 3.11**, the version in [`.python-version`](.python-version). Ubuntu
  24.04 does not package it; see [Python](#2-python) below.
* **Disk space:** about 25 GB for the toolkit, PyTorch, CUDA wheels and the
  build. Builds use a lot of RAM; see [Build](#5-build) to limit
  parallelism.

## 1. System packages

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl git git-lfs jq patchelf wget
```

`build-essential` provides the host C/C++ compiler used alongside `nvcc`, and
`patchelf` is used by the build backend to fix up shared-library paths.

## 2. Python

Ubuntu 24.04 ships Python 3.12 only, so install 3.11 separately and work in a
virtual environment. One way is [uv](https://docs.astral.sh/uv/), which
downloads a standalone Python build:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"   # put uv on PATH in the current shell
uv venv --seed --python 3.11 ~/.venvs/flashinfer
source ~/.venvs/flashinfer/bin/activate
```

`--seed` installs `pip` into the environment, which the later steps use.
Conda, or Python 3.11 from your distribution where it is available, works just
as well.

## 3. Get the source

```bash
git clone --recursive https://github.com/flashinfer-ai/flashinfer.git
cd flashinfer
```

If you cloned without `--recursive`, fetch the submodules (CUTLASS, CCCL,
spdlog and NIXL) with `git submodule update --init --recursive`.

## 4. Python packages

Install PyTorch first, from the index that matches your CUDA Toolkit (`cu129`
for CUDA 12.9, `cu130` for CUDA 13.0), so that later installs do not replace it
with a build for a different CUDA version:

```bash
python -m pip install --upgrade "pip>=24" "setuptools>=77"
# CUDA 13.0:
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
# For CUDA 12.9, run this instead:
# python -m pip install torch --index-url https://download.pytorch.org/whl/cu129
```

Then install FlashInfer's runtime, build and test dependencies. Pin `torch` to
the version you just installed so that pip keeps it, and pick the
`cuda-python` version that matches your toolkit (`cuda-python==12.9` for
CUDA 12.9). First save the torch constraint for either toolkit:

```bash
python -c 'import torch; print("torch==" + torch.__version__.split("+")[0])' > /tmp/torch-pin.txt
```

For CUDA 13.0:

```bash
python -m pip install -c /tmp/torch-pin.txt \
    -r requirements.txt \
    -r requirements-test.txt \
    "cuda-python==13.0" \
    build wheel pytest pytest-xdist responses scipy
```

For CUDA 12.9, use this dependency command instead:

```bash
python -m pip install -c /tmp/torch-pin.txt \
    -r requirements.txt \
    -r requirements-test.txt \
    "cuda-python==12.9" \
    build wheel pytest pytest-xdist responses scipy
```

## 5. Build

For development, the easiest way to install flashinfer is through editable installation:

```bash
export FLASHINFER_CUDA_ARCH_LIST="8.9"  # your GPU's compute capability; see below
export BUILD_NIXL_EP=0                  # skip the NIXL-EP transport
export BUILD_NCCL_EP=0                  # skip the NCCL-EP transport
export MAX_JOBS=4                       # limit parallel compile jobs to save RAM
pip install --no-build-isolation -e . -v
```

* `FLASHINFER_CUDA_ARCH_LIST` sets which GPU architectures kernels are compiled
  for. Without it, FlashInfer compiles for the GPUs it can see, so it must be
  set on a machine with no GPU. Use `8.6` for RTX 30 series, `8.9` for RTX 40
  series and `12.0f` for RTX 50 series; list several separated by spaces.
  `nvidia-smi --query-gpu=compute_cap --format=csv` prints the value for your
  card.
* `BUILD_NIXL_EP=0` and `BUILD_NCCL_EP=0` skip the expert-parallel
  transports. Set both explicitly: they take precedence over the legacy
  `BUILD_NVEP` alias. These transports target multi-GPU datacenter systems,
  and leaving them on adds build-time dependencies that consumer setups usually
  lack.
* Raise `MAX_JOBS` if you have plenty of RAM; lower it if the build is killed
  for running out of memory.

Check the install with:

```bash
python -c "import flashinfer; print(flashinfer.__version__)"
```

We recommend using the `--no-build-isolation` flag to ensure compatibility with your existing environment. Without it, `pip` may attempt to resolve dependencies (e.g., `torch`) from PyPI, which could pull in packages built with older CUDA versions and lead to incompatibility issues.

> **Note:** When using `--no-build-isolation`, pip does not automatically install build dependencies. FlashInfer requires `setuptools>=77`. If you encounter an error like `AttributeError: module 'setuptools.build_meta' has no attribute 'prepare_metadata_for_build_editable'`, upgrade pip and setuptools first:
> ```bash
> python -m pip install --upgrade pip setuptools
> ```

## 6. Run tests locally

Before opening a PR, run the tests that do not need datacenter hardware:

```bash
# Tests that can run without a GPU. Public CI runs these on every test run.
pytest tests/cpu -q
```

Do not collect the entire `tests` tree on a host without a GPU: some modules
query CUDA during import, before marker filtering takes effect.

If you have a GPU, also run the tests for the code you changed, skipping the
ones that need hardware you do not have:

```bash
pytest tests/<area-you-changed> -q --gpu-resources-mode single \
    -m "not (arch_hopper or arch_blackwell or arch_rubin)"
```

Tests marked `arch_sm120` run on RTX 50 series cards. Request targeted CI with
`@flashinfer-bot run tests/<paths>`
(see [Continuous Integration](#continuous-integration-ci)). Multi-GPU coverage
depends on the available CI lanes and their hardware; a requested path alone
does not guarantee it ran. For local distributed tests, use the launcher
declared by the test (for example `torchrun`) on suitable hardware. See
[testing and resource scheduling](docs/development/testing.md) for details.

## Pre-commit checks

Pre-commit checks must pass before merging. Running the hooks locally lets you
catch formatting and lint issues before you push; CI also runs the checks on
pull requests.

```bash
python -m pip install pre-commit
pre-commit install           # run the hooks on every commit
pre-commit run --all-files   # or run them once by hand
```

The hooks run ruff (lint and format), mypy, clang-format and some file-hygiene
checks, as configured in [`.pre-commit-config.yaml`](.pre-commit-config.yaml).
Each hook installs its own pinned tool version, so you do not need ruff or
clang-format on your system. The first run downloads these environments and
can take several minutes. If your editor formats C++/CUDA on save, use
clang-format 19 (`sudo apt-get install -y clang-format-19`) so its output
matches the hook.

# Code Structure

```
flashinfer/
| --include/  # kernel definitions and common utilities functions
| --csrc/  # op registration to frameworks (pytorch), and binding codes
| --flashinfer/  # python interface exposed to users
| --docs/  # documentation (using sphinx)
| --tests/  # unittests in python (using pytest)
| --benchmarks/  # kernel benchmarks in python
| --3rdparty/  # 3rdparty dependencies such as cutlass
```

Kernel definitions (framework-agnostic cuda code, accepting raw pointer as input) should be placed under the `include` directory. Whenever possible, reuse existing FlashInfer infrastructure such as logging, exception handling, and utility functions.
The operator registration code (i.e., framework-specific components, accepting torch tensors as input) should reside in the `csrc` directory. This is where Torch headers may be included and operators can be bound to PyTorch. Note that Torch headers must not be included in any files under the `include` directory.

Code Contribution Procedure
* Write kernel definitions in `include/`
* Write kernel registration and pytorch interface under `csrc/`
* Write python interface under `flashinfer/`
* Write unit tests in `tests/`
* (Optional) Add benchmark suites under `benchmarks/`
* Update (python) documentation index under `docs/`
* Update `pyproject.toml` if you created new module in flashinfer

# Experimental APIs and Backends

FlashInfer distinguishes stable functionality (normal review and support
expectations) from **experimental** functionality intended for fast-moving
work — client-GPU (e.g. SM12x) kernels, new operations from the latest
models, or highly specialized kernels for specific problem sizes. Two
separate concerns:

* an **experimental API** — a public interface that may change or disappear;
* an **experimental backend** — an implementation not yet ready for stable support.

A stable API may route to an experimental backend once experimental features
are enabled, and an experimental API must be clearly identified and gated.

**Placement:**

* Experimental **APIs** live in core, marked with `@flashinfer_experimental_api`
  (defined in `flashinfer/api_logging.py`). The core entry point stays thin:
  signature, shared validation, feature-gate check, backend selection,
  direct handoff.
* Experimental **backends** and all backend-specific logic (support checks,
  heuristics, routing, compilation, caching, kernels) live under
  `flashinfer/experimental/`.

**Opt-in:** using experimental functionality is always explicit. Calling an
`@flashinfer_experimental_api` function, or naming an experimental backend
(`backend="<name>"`) in a stable API, needs no environment variable; both warn
once. Only *automatic* selection is gated: `backend="auto"` (dispatch
heuristics and autotuning) may pick an experimental backend only with
`FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1`. Experimental backends are marked
with `@experimental_backend` on their `@backend_requirement` checker, which
enforces this; hand-rolled `"auto"` routing calls
`require_experimental_auto_backends(...)`.

**Requirements for every experimental feature:**

* a named owner and a tracking issue (use case, reason for the experimental
  path, graduation plan and target release — default intent is graduation
  within four weeks);
* declaration in the PR: tick the **Experimental Track** checkbox in the PR
  template and link the tracking issue there (maintainers add the
  `experimental` label);
* correctness tests against a reference in `tests/experimental/`, validated on
  the intended hardware, plus a runnable example;
* no registration in `flashinfer/aot.py` (experimental features are JIT-only
  and never ship in pre-built packages).

Experimental features provide no compatibility guarantees and may be removed
without deprecation. Changes under `flashinfer/experimental/` receive narrower
review (eligibility, correctness, containment, licensing, obvious risks);
changes to core — including thin entry points — follow the normal review
process.

For the full policy (admission criteria, lifecycle reviews, containment rules,
graduation checklist), see
[flashinfer/experimental/README.md](flashinfer/experimental/README.md).

# Pull Request Guidelines

* **Use the default PR template.** When opening a PR, fill in the repository's PR template
  (`.github/pull_request_template.md`) — do not overwrite or replace it with a custom or
  tool-generated description format. The PR title and description normally become the commit
  title and message on (squash) merge, and are relied on when bisecting changes to identify
  owners and possible bugs — keep both accurate.
* **Declare what your tests need.** In the template's *Test Coverage Requirements* subsection,
  state the GPU architecture, CUDA Toolkit, environment variables and optional packages the
  changed code path needs. Tests skip when a requirement is missing, so a passing run on the
  wrong lane does not show the change was covered.
* **Report performance results for optimizations.** If your PR is a performance optimization,
  report the observed performance improvement in the PR description: before/after numbers from
  a reproducible benchmark (e.g. `benchmarks/flashinfer_benchmark.py`), along with the GPU and
  problem sizes used.
* **Understand your changes.** We support AI-assisted contributions, but we expect authors to
  understand the idea and rationale of their changes. Reviewers may raise questions about the
  design — especially when the code touches a relatively durable area of the library — and if
  the author cannot walk through the rationale upon being asked, the PR submission may be
  rejected.

For how we review, see [docs/code_review_guidance_human.md](docs/code_review_guidance_human.md)
(agent reviewers follow [docs/code_review_guidance.md](docs/code_review_guidance.md)).

# Guardword Hooks (NVIDIA Contributors)

NVIDIA contributors also work with names and details that must not be published. For them,
two checks scan with NVIDIA's internal guardword scanner:

* **The push check**, a git pre-push hook, scans what a push to GitHub publishes: new commits
  (with git 2.36 or later, including what merges add themselves), their messages and the names
  of the files they add, branch and tag names, and tag messages. Pushes to other remotes are
  not scanned. This check is the gate. `pip install -e .`, `pytest`, and the commit check install it
  when they detect an NVIDIA contributor. It runs on every branch, including branches that
  predate it, and then runs whatever pre-push hook it replaced, kept as
  `.git/hooks/pre-push.chained`.
* **The commit check**, the `guardwords` hook in `.pre-commit-config.yaml`, scans staged changes
  and the names of the files they add next to the formatters, while a problem is easiest to fix. It runs wherever the pre-commit
  framework's git hook is installed (`pre-commit install`). The push check installs that hook
  once per clone, along with itself; `pre-commit uninstall` turns off both the formatters and
  the commit check, and stays in effect.

"Pre-commit" names two things here: the pre-commit framework (the `pre-commit` tool, configured
by `.pre-commit-config.yaml`), and git's `pre-commit` hook, the script git runs before each
commit, which the framework installs itself as. The commit check is a framework hook. The push
check deliberately is not, although the framework supports pre-push hooks: those see only one
branch of a push, so other branches and tags in it would go unscanned, and they don't run on
branches whose `.pre-commit-config.yaml` predates the check.

What to scan, and how, is decided by a hook runner that ships with the scanner and updates together
with its rules; `scripts/infra/guardword_hooks.py` recognizes NVIDIA contributors, installs the push
check, and applies the settings below.

Everyone else is unaffected. Detection checks the `flashinfer.internal` git setting, then for an
`@nvidia.com` commit email, a guardword scanner checkout on the machine, or
`FLASHINFER_SCAN_REPO_URL` in the environment. Then, at most once a day, it checks whether
<https://nv/flashinfer-scanner> answers, which it only does on NVIDIA's network or VPN, and
whether the account logged in to the GitHub CLI (`gh`) belongs to the NVIDIA GitHub org. Either
answer is recorded as `flashinfer.internal true` in your global git config. These daily checks
run only when a person is there, in a terminal, an IDE (Cursor, VS Code, or JetBrains), or a
coding agent (Cursor or Claude Code), so build machines and CI jobs on NVIDIA's network are left
alone. When `CI` is set, nothing is installed automatically and commits are not scanned; an
explicit `setup` still installs the push check, and an installed one still scans.

The scanner lives in an internal repository and updates itself on every push; if it can't be
updated for a week, pushes and `status` say so. On NVIDIA's network or VPN, the short link
<https://nv/flashinfer-scanner> leads to it, so no setup step is needed: the checks clone the
scanner when they install themselves with a person there, or at the first push to GitHub. The
scanner's address is never stored in this repository; it is kept only in the scanner checkout,
`~/.flashinfer-guardwords-scan`, which every clone on the machine shares. The devcontainers keep
that directory in a volume across rebuilds. Their images lack NVIDIA's certificates, which the
short link needs, so in a new devcontainer run `setup` once and paste the location, or set
`FLASHINFER_SCAN_REPO_URL` on your host: the devcontainers pass it through.

To set up by hand, or to check for pre-commit and `gh` as well, run:

```bash
python3 scripts/infra/guardword_hooks.py setup
```

It installs both checks and clones the scanner. Off NVIDIA's network, or where the short link
can't be used, it asks for the scanner's location instead: open <https://nv/flashinfer-scanner>
in a browser on NVIDIA's network or VPN, and paste the address of the page it opens. Until the
scanner is cloned, pushes to GitHub are blocked; commits go through unscanned.

The scanner is cloned over HTTPS and updates without credentials. If you turned off git's
certificate checks (`http.sslVerify` false, or `GIT_SSL_NO_VERIFY`), its clone and updates go
unverified too, and `setup` and `status` say so. A checkout cloned over SSH
instead updates over SSH: if both it and GitHub use a key that has a passphrase and no
ssh-agent holds it, a push asks for the passphrase twice, once for GitHub and once for the
update. To be asked only once, load the key into a running agent with `ssh-add`, or add
`AddKeysToAgent yes` to `~/.ssh/config` so the first use loads it; on macOS, `UseKeychain yes`
also keeps it across restarts.

Fresh environments, such as containers, cloud machines, and coding agents' sandboxes, often
can't recognize you automatically. Coding agents are instructed (in `AGENTS.md`) to check and,
if needed, set up the checks before their first commit, and to stop rather than push if setup
fails. For agents and other automation off NVIDIA's network, give the environment the scanner's
location in `FLASHINFER_SCAN_REPO_URL`, for example as a secret: the checks then install
themselves, and `setup --non-interactive` runs without prompts.

| Task | Command |
|------|---------|
| Check whether a checkout is protected (exits non-zero if not) | `python3 scripts/infra/guardword_hooks.py status` |
| Set up without prompts, for agents and automation | `python3 scripts/infra/guardword_hooks.py setup --non-interactive` |
| Skip the checks once | `SKIP=guardwords git commit`, `git commit --no-verify`, or `git push --no-verify` |
| Stop scanning commits (pushes stay scanned) | `git config flashinfer.guardwords.scanCommits false` |
| Detected by mistake (installed hooks then do nothing) | `git config --global flashinfer.internal false` |
| Opt back in after opting out | `git config --global --unset flashinfer.internal` |

If `core.hooksPath` is set, the push check is not installed; the warning gives the line to add
to your own pre-push hook, and `status` checks for it.

# Continuous Integration (CI)

FlashInfer has two CI systems: a public CI running on GitHub Actions and an NVIDIA internal CI running on GitLab.

> **Targeted tests are the default when you trigger CI.** Public: `@flashinfer-bot run tests/<dir-or-file> [tests/...]`;
> internal: `/bot run tests/<dir-or-file> [tests/...]` — whitespace-separated paths under `tests/`,
> naming the test files or directories your change touches. Bare `run` asks AI for a recommendation;
> focused and inconclusive results only post advice for review. `run all` requests the
> **full** suite, which is expensive and appropriate for a cross-cutting change or final check — tick the full-scope box in the PR template and say why.

## API compatibility check

The API check classifies public changes as `BREAKING` (error), `LIKELY_BREAKING`
(warning), or `NON_BREAKING`. When configured as required, **API compatibility**
blocks merging on errors or an incomplete scan. A non-author maintainer with
`maintain`/`admin` permission can accept all API breaks for the current head by
commenting `@flashinfer-bot API BREAK expected`. The bot reacts 👀 while processing
and 👍 after successful unblock; a new push requires a new approval. See the
[API policy, reports, exceptions and rollout guide](docs/design_docs/pr_api_compatibility.md).

## Public CI (GitHub Actions)

Public CI runs AOT build tests (x64/arm64) and GPU unit tests across different hardware on AWS self-hosted runners.

Every public CI run that runs tests, targeted or full, also runs all of `tests/cpu` in a "CPU Unittest" lane on a
CPU runner, whatever paths you named; the GPU lanes never run it. Tests under `tests/cpu` must therefore run without a GPU.
Two runs leave it out:
a PR that changes only docs or other skipped paths runs no tests at all, and a manual `workflow_dispatch` with
`skip_gpu` drops every unit-test lane, this one included.

The commands below are the user-facing reference. The design behind them -- why there are two CI systems, how a run is narrowed to specific tests, and the constraints that follow -- is recorded in [`docs/design_docs/ci_bot_and_targeted_testing.md`](docs/design_docs/ci_bot_and_targeted_testing.md).

Public CI does not start on its own for any PR. An explicit `@flashinfer-bot run <paths>` or `@flashinfer-bot run all` starts it, and works for anyone who can label the PR as well as for members of the `ci-users` team. Adding the `run-ci` label by hand does the same, for anyone whose permissions let them label a PR. This applies to everyone, including maintainers.

Starting CI applies to the commit that is current at that moment. Pushing new commits, rebasing, or merging `main` into your branch does **not** start a new run, so ask for `@flashinfer-bot run tests/...` again (with the same targets) once your PR is ready for a final check. Note that GitHub requires the checks to pass on the last commit before a PR can merge.

It is what applies the `run-ci` label that starts CI, not the label sitting on the PR, so the label stays behind after a run and adding it a second time does nothing. `@flashinfer-bot run` handles this for you by removing the label before re-adding it. If you would rather use the label directly, remove `run-ci` and add it again. Any other label leaves a running CI alone.

| Command | Who can use | Description |
|---------|-------------|-------------|
| `@flashinfer-bot run` | Can label the PR, or `ci-users` | AI recommends a scope; only a full-suite recommendation starts CI, while focused or uncertain decisions are posted for review |
| `@flashinfer-bot run all` | Can label the PR, or `ci-users` | Start the full suite on the current commit without AI; replaces `run full` |
| `@flashinfer-bot run tests/<dir-or-file> [tests/...]` | Can label the PR, or `ci-users` | Start CI on the explicitly named paths, without calling AI |
| `@flashinfer-bot rerun` | Can label the PR, or `ci-users` | Cancel and rerun all workflows |
| `@flashinfer-bot rerun failed` | Can label the PR, or `ci-users` | Rerun only failed/cancelled jobs |
| `@flashinfer-bot stop` | Can label the PR, or `ci-users` | Cancel all in-progress workflows |

Bare `run` asks NVIDIA Inference Hub to recommend a scope. It prefers changed
or existing tests that exercise the changed behavior, using an isolated merge of
the current target-branch tip and PR head, complete inspected test bodies, and
current CI routing. Source hooks and external Git configuration are disabled;
PR code is never imported, executed or collected during selection.

Focused suggestions (up to ten paths), no-pytest-change decisions, and uncertain
decisions produce a PR comment with the AI rationale and instructions to review
and run explicit targets. They do not change scope statuses or labels or start CI.
Only an explicit `full_suite` decision with a supporting explanation launches the
full suite, without a test-path scope. Missing evidence or an inference failure
never becomes an automatic full run. Missing configuration, conflicts, changed
head/base, or invalid AI responses start no CI. `run all` and explicit targets
bypass AI; the old `run full` spelling is rejected.

Automatic full-suite runs publish selected base/head/tree metadata and an empty-scope
fingerprint, using the existing `run-ci-focused` label for snapshot verification.
Administrators must create both `run-ci` and `run-ci-focused` labels. Explicit
paths and `run all` use `run-ci`. CI reconstructs the pinned base/head merge,
verifies the tree, and initializes submodules only afterward. GitHub's merge ref
need not be current. Missing or overwritten automatic metadata fails preparation.
Author-declared `experimental-tests` behavior remains unchanged.

Repository administrators enable automatic selection with an `INFERENCE_API_KEY`
Actions secret entitled to the selected NVIDIA Inference Hub model. Optional
Actions variables are `INFERENCE_BASE_URL` (default
`https://inference-api.nvidia.com/v1`), `CI_BOT_TARGET_MODEL` (default
`us/aws/anthropic/eccn-claude-opus-5`), and
`CI_BOT_TARGET_TIMEOUT_SECONDS` (default `240`, maximum `420`). The public
command job has a ten-minute limit; the internal daemon's timeout is independent.
Explicit paths and `run all` need no AI key.
The selector uses Git, Python's standard library and two bounded JSON model calls,
matching the Inference Hub integration used by the cuDNN frontend triage job.
Only the authorized command step receives the inference key. The endpoint must be
reachable from the GitHub-hosted command runner; it is never given to PR code.

> **Note:** Draft PRs work the same way. They never run CI on their own, but anyone who can use the commands above can start a run on one when you need it.

## NVIDIA Internal CI (GitLab)

Internal CI runs an extended test matrix across NVIDIA GPU architectures. Explicit `/bot run <paths>` and `/bot run all` requests mirror the PR to GitLab, run the pipeline, and post results back. Bare `/bot run` asks AI for a scope: focused or uncertain decisions only post advice, while a full-suite recommendation launches an unscoped run.

| Command | Who can use | Description |
|---------|-------------|-------------|
| `/bot run` | Allowed users | AI recommends a scope; focused or uncertain results only post advice, while a full-suite recommendation launches CI on the pinned merged source |
| `/bot run all` | Allowed users | Mirror PR to GitLab and run the full unit-test pipeline without AI selection |
| `/bot run tests/<dir-or-file> [tests/...]` | Allowed users | Same pipeline, scoped to one or more paths under `tests/` (whitespace-separated). Invalid tokens are rejected and do not start a pipeline. Unit jobs collect those trees. Multi-GPU and multi-node jobs run only their hardcoded files that fall under the same paths, and skip (exit 0) before package setup when none overlap. |
| `/bot status` | Allowed users | Check current pipeline status |
| `/bot stop` | Allowed users | Cancel a running pipeline |

> **Note:** Access to the NVIDIA internal CI is limited to NVIDIA employees and approved collaborators. To request access, please reach out to @yongwww, @dierksen, @yzh119, or @sricketts.

**Internal CI test matrix:**

| Test | GPU | CUDA | Notes |
|------|-----|------|-------|
| `unit_test_h100` | H100 | cu129, cu130 | |
| `unit_test_b200` | B200 | cu129, cu130 | |
| `unit_test_b300` | B300 | cu129, cu130 | |
| `unit_test_gb200` | GB200 | cu129, cu130 | |
| `unit_test_gb300` | GB300 | cu129, cu130 | |
| `unit_test_5090` | RTX 5090 | cu129, cu130 | |
| `unit_test_rtx_pro_6000` | RTX PRO 6000 Blackwell | cu129, cu130 | |
| `unit_test_spark` | Spark | cu129, cu130 | manual-trigger only |
| `unit_test_thor` | Thor | cu130 | manual-trigger only |
| `multi_gpu_test_b300` | B300 (multi-GPU) | cu129, cu130 | |
| `multi_node_test_b300` | B300 (multi-node) | cu129, cu130 | |
| `multi_node_test_gb200` | GB200 (multi-node) | cu129, cu130 | |
| `multi_node_test_gb300` | GB300 (multi-node) | cu129, cu130 | |

# Claiming Issues

Want to work on an issue? Use these commands in the issue comments:

| Command | Who can use | Description |
|---------|-------------|-------------|
| `!claim` | Anyone | Self-assign an unassigned issue |
| `!assign @username` | Admins/Maintainers | Assign a specific user to an issue |

**`!claim`** — Comment `!claim` on any open, unassigned issue to assign yourself. If the issue is already assigned, you'll be asked to contact a maintainer.

**`!assign @username`** — Maintainers can comment `!assign @username` to assign someone. If the user is not yet a collaborator, a triage invitation is sent automatically and they will be assigned once they accept.

# Release Versioning

When incrementing a version and creating a release, follow a "right-shifted" versioning scheme similar to [vLLM Release Versioning](https://github.com/vllm-project/vllm/blob/main/RELEASE.md) (`major.minor.patch[.post1]`) [^1]. In particular:

* _major_ increment signals architectural milestone and/or when incompatible API changes are made, similar to PyTorch 2.0.
* _minor_ increment signals significant backwards-compatible new features
* _patch_ increment signals small backwards-compatible features (e.g. new kernels, new SM support, etc) and backwards-compatible bug fixes
* _post1_ is an optional suffix for a quick follow up release with just backwards-compatible bug fixes

Like the vLLM scheme, this versioning scheme is similar to [SemVer](https://semver.org/) for compatibility purposes, except that backwards compatibility is only guaranteed for a limited number of minor releases (see the [vLLM deprecation policy](https://docs.vllm.ai/en/latest/contributing/deprecation_policy) for details).

To reduce disruption during deprecation and removal, we prefer "keyword only" (after an `*`, see [PEP-3102](https://peps.python.org/pep-3102/)) for parameters that are likely to come and go (e.g. perf parameters).

[^1]: We have not followed this strictly through v0.4.0. But after v0.4.0, the versioning should follow this "right-shifted" versioning scheme.
