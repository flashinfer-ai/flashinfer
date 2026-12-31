.. _autotuning:

Autotuning
==========

FlashInfer includes an autotuner that selects the best kernel implementation
(runner and tactic) for each operation and input shape by profiling at runtime.

What Is Autotuning?
-------------------

Several FlashInfer operations -- GEMM and MoE -- support multiple backend
implementations (runners).  Each runner may also expose several low-level
tactics (e.g. tile sizes, pipeline stages).  The best choice depends on the
hardware, data types, and input shapes of your workload.

Without autotuning, FlashInfer picks a default (fallback) tactic.  With
autotuning enabled, the default search profiles every candidate for a given shape and
automatically selects the fastest one.

Enabling Autotuning
-------------------

Wrap the portion of your code that you want to tune inside the
``flashinfer.autotune`` context manager:

.. code-block:: python

    import flashinfer

    with flashinfer.autotune():
        # All FlashInfer ops executed here will be profiled.
        output = flashinfer.gemm.bmm_fp8(A, B, A_scale, B_scale, dtype=out_dtype)

If no matching cached or loaded config exists, the first time an operation
runs inside the context, the autotuner benchmarks all available runners and
tactics for that ``(operation, backend, shape)`` combination. Subsequent calls
with the same shape reuse the cached result without re-profiling.

You can also pass ``tune_mode=True`` explicitly (the default):

.. code-block:: python

    with flashinfer.autotune(True):
        output = flashinfer.gemm.bmm_fp8(A, B, A_scale, B_scale, dtype=out_dtype)

Note that ``flashinfer.autotune()``, ``flashinfer.autotune(True)``, and ``flashinfer.autotune(tune_mode=True)`` are all equivalent.

When ``tune_mode=False``, the context manager enters a no-profiling mode that
only uses previously cached or loaded configs. This is equivalent to ``flashinfer.autotune(False)``:

.. code-block:: python

    with flashinfer.autotune(False):
        # No profiling -- uses default/fallback tactic if nothing is cached.
        model(inputs)

Factorized MoE search
^^^^^^^^^^^^^^^^^^^^^

Ordinary TRT-LLM MoE calls use a factorized search by default. To profile
every legal pair of GEMM configurations instead, set
``FLASHINFER_MOE_SEARCH_STRATEGY=exhaustive`` or pass the strategy explicitly:

.. code-block:: python

    with flashinfer.autotune(moe_search_strategy="exhaustive"):
        model(inputs)

For each tile size, this strategy uses the runner's native factorization to
alternate between the first and second GEMM configurations for up to two
sweeps. It profiles each visited tactic once, using the same warmups, CUDA
graphs and timing policy as exhaustive search. This can reduce preparation
time, but it can miss a faster pair of configurations. Check the selected
kernel's latency on your workload before deploying it.

The default is ``"factorized"``, or the value of
``FLASHINFER_MOE_SEARCH_STRATEGY``. A nested context inherits its enclosing
strategy unless you supply one explicitly. The strategy only affects cache
misses; changing it does not invalidate a previously selected tactic.
Use a fresh cache when you want an exhaustive comparison, including when a
factorized winner was saved through ``autotune(cache=...)``.

The strategy applies to ``autotune()`` and ``autotune_v2``. ``autotune_v2``
also races the default tactic: it profiles that tactic on its own, then runs
the factorized search over the runner's legal tactics. Debug logs report
shortened searches and fallback.

Runners without complete factorization metadata use exhaustive search. A
filtered tactic list (for example a blocklist) is searched factorized when
every remaining tile keeps its anchor tactic, and exhaustively otherwise. If a
candidate fails during factorized search, the ordinary fallback reuses
measurements already taken.
The existing out-of-memory handling still applies.

With a distributed tuning group, every participant must use the same strategy
and enter the same tuning calls with compatible cache state. Before factorized
profiling, ranks compare the ordered legal tactics and factorization metadata.
A metadata rejection selects exhaustive search on all ranks. Inconsistent legal
tactics fail before profiling. This agreement does not recover an absent rank
or make mismatched cache hits safe.
Factorized search adds one metadata all-gather per uncached MoE
runner/profile. Runners without factorization metadata skip it.

Autotuning in the Benchmark Harness
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The FlashInfer benchmark harness supports autotuning via the ``--autotune``
flag:

.. code-block:: bash

    python3 flashinfer_benchmark.py \
        --routine mm_fp4 --m 4 --n 7168 --k 4608 \
        --out_dtype bfloat16 --backends cudnn cutlass trtllm \
        --use_128x4_sf_layout --use_nvfp4 \
        --autotune

Candidate Budget (``max_candidates``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Runners that implement :meth:`TunableRunner.rank_tactics_heuristic` (including
the cuDNN BF16/FP8 GEMM runners, whose vendor APIs return candidates
best-first; cuBLAS/cuBLASLt keep their full small heuristic list) honor the
per-``(shape, bucket)`` candidate budget. By default,
``FLASHINFER_AUTOTUNE_MAX_CANDIDATES`` sets a target budget of ``16``
candidates per call distributed across nonempty runners: each runner that opts
into heuristic ranking profiles up to ``ceil(max_candidates / active_runners)``
tactics, plus fallback ``-1`` when valid (so total profiled tactics can exceed
``max_candidates`` due to rounding, fallback inclusion, or unranked runners
that profile their full lists). Pass ``max_candidates`` to ``autotune()`` to
override the budget for a specific tuning region, or ``max_candidates=0`` to
remove the candidate budget (note that exhaustive MoE search also requires
``moe_search_strategy="exhaustive"``):

.. code-block:: python

    # Fast startup warmup: target 8 candidates per (shape, bucket) across
    # nonempty runners (ceil(8 / active_runners) per ranked runner, plus -1)
    with flashinfer.autotune(True, max_candidates=8):
        model(inputs)

    # Remove the candidate budget (retunes shortlisted cache entries; add
    # moe_search_strategy="exhaustive" for exhaustive MoE search)
    with flashinfer.autotune(True, max_candidates=0):
        model(inputs)

Declarative Tactic Overrides
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Serving engines can pin specific ``(op, runner[, profile])`` tactics from an
external JSON file without editing code or running profiling:

.. code-block:: python

    import flashinfer

    # Process-wide: set FLASHINFER_TACTIC_OVERRIDES=/path/to/overrides.json

    # Context-scoped (accepts a file path or an in-memory dict)
    with flashinfer.autotune(True, tactic_overrides="/path/to/overrides.json"):
        model(inputs)

Override files accept both exact ``save_configs()`` cache keys and a
declarative ``"overrides"`` list (omitting ``"profile"`` pins all shapes for
that ``(op, runner)`` pair):

.. code-block:: json

    {
      "_metadata": {"gpu": "*"},
      "overrides": [
        {
          "op": "bf16_gemm",
          "runner": "CublasltBf16GemmRunner",
          "tactic": -1
        }
      ]
    }

Overrides are never written to cache files, and any pinned tactic that is
blocklisted or fails runner revalidation falls back safely to the normal
cache/tuning path. Active override tables are searched innermost-first
(``autotune(tactic_overrides=...)`` before ``FLASHINFER_TACTIC_OVERRIDES``),
and within each table by descending specificity; an inner table's broad
``(op, runner)`` pin therefore overrides an outer table's exact-profile pin.
When ``"_metadata"`` is present, only explicitly listed metadata keys are
checked (``"*"`` acts as a wildcard; omitted keys are unconstrained), while a
full ``save_configs()`` file checks all environment fields. Note that GEMM
``"profile"`` tuples reflect ``AutoTuner``'s normalized keys, including
``(0,)`` placeholders for ``None``/scalar inputs and ``-1`` for constrained
output/workspace dimensions; omit ``"profile"`` to pin an ``(op, runner)``
pair across all shapes, or copy exact keys from ``save_configs()`` output. For
multi-stage compound operations (such as CUTLASS MoE), pin the outer op and
its compound tactic directly rather than internal ``rank_tactics()`` stage
ops; stage-level overrides are skipped with a one-time warning while an
enclosing compound op is tuning. In distributed tuning groups, all
participating ranks must configure identical tactic overrides.

Config Lookup Priority
----------------------

When a FlashInfer operation executes, the autotuner resolves the best
``(runner, tactic)`` by searching these sources in order:

1. **Declarative tactic overrides** — pinned via
   ``autotune(tactic_overrides=...)`` or ``FLASHINFER_TACTIC_OVERRIDES``
   (innermost context first, then by specificity within each table; skips
   profiling during tuning).
2. **In-memory profiling cache** — results from live autotuning in the current
   process.
3. **User-loaded file configs** — loaded via ``load_configs()`` or
   ``autotune(cache=...)``.
4. **Managed v2 store** — the FlashInfer-managed per-entry store attached by
   :func:`flashinfer.autotune_v2` (experimental), consulted when a store is
   active for the current context or attached to the process.
5. **Bundled package configs** — legacy ``.py`` config files shipped with
   FlashInfer (only when the ``FLASHINFER_AUTOTUNER_LOAD_FROM_FILE=1``
   environment variable is set and tuning mode is off).
6. **Fallback tactic (−1)** — a safe default that every runner must implement.

User-loaded file configs (level 3) are also consulted during tuning. A
multi-runner tune can re-profile a loaded winner whose recorded coverage omits
a current candidate. See `Cache Hit Behavior During Tuning`_.

Config Caching
--------------

.. note::

   The **v1 file cache** described here (the ``cache`` parameter and
   ``AutoTuner.save_configs()``) is **deprecated** and emits a
   ``DeprecationWarning``.  It is **single-writer**: only one process at a
   time may write a cache file, although any number may read it.  Concurrent
   writes can lose updates.

   Use the experimental :func:`flashinfer.autotune_v2` managed store instead.
   It writes one atomically-published file per entry — there is no shared
   file to race on, so all ranks can tune concurrently into one store.  See
   `Moving from a v1 Cache File to v2`_.

By default, autotuning results live only in memory and are lost when the
process exits.  The ``cache`` parameter on ``flashinfer.autotune`` lets you
persist results to a JSON file and load them back in future runs, avoiding
repeated profiling.

Moving from a v1 Cache File to v2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Replace the cache file with a managed store:

.. code-block:: python

    import flashinfer

    # Before
    with flashinfer.autotune(True, cache="/data/tuned/my_configs.json"):
        model(inputs)
    with flashinfer.autotune(False, cache="/data/tuned/my_configs.json"):
        model(inputs)

    # After
    with flashinfer.autotune_v2(cache_root="/data/tuned"):
        model(inputs)
    with flashinfer.autotune_v2(mode="replay", cache_root="/data/tuned"):
        model(inputs)

* ``cache_root`` is a directory, not a file name.  Without it, the store is in
  ``FLASHINFER_AUTOTUNE_CACHE_DIR`` or ``FLASHINFER_CACHE_DIR/autotune``.
* v2 does not import v1 files.  Tune once with ``autotune_v2`` to fill the
  store, then stop passing ``cache``.
* Winners are written as they are tuned, so no ``save_configs()`` call is
  needed.
* All ranks can tune into one store.  To make them use the same tactics
  afterwards, call :func:`flashinfer.autotune_v2_reload` on every rank after a
  barrier.
* The store stays attached after the context exits.  Pass
  ``cache_scope="context"`` to use it only inside the context.
* If you tune with a ``measurement_policy``, pass the same policy when you
  replay.
* Set options that ``autotune_v2`` does not take, such as ``tie_tolerance``,
  with an ``autotune(True, ...)`` context inside it, without ``cache``.
* The PCIe IPC all-reduce still keeps its tuned configurations in a v1 file.
  Its ``tune(cache=...)`` method works as before and does not warn.

Saving Tuned Configs
^^^^^^^^^^^^^^^^^^^^

Pass a file path to ``cache`` when tuning. On exit, profiled configs are
written to that file unless existing cache metadata definitely conflicts with the current environment:

.. code-block:: python

    import flashinfer

    with flashinfer.autotune(True, cache="my_configs.json"):
        model(inputs)
    # On exit, tuned configs are saved to my_configs.json.

Loading Cached Configs
^^^^^^^^^^^^^^^^^^^^^^

To reuse previously tuned configs without profiling, pass ``tune_mode=False``
with the same cache path:

.. code-block:: python

    import flashinfer

    with flashinfer.autotune(False, cache="my_configs.json"):
        # Configs are loaded on entry.  No profiling occurs.
        model(inputs)

Persisting Caches Across Restarts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A fresh machine or container starts with empty caches, so the first launch
pays for autotuning and for compiling or downloading kernels. On large MoE
models that cold start can take many minutes, while a restart that finds the
caches takes a small fraction of it. When autotuning starts with no tuned
configs, FlashInfer logs one ``INFO`` line naming the location it looked in.

To keep warm restarts, persist these locations (for example on a mounted
volume, or baked into the container image):

* The autotune cache: the ``cache`` file passed to ``flashinfer.autotune``,
  or the :func:`flashinfer.autotune_v2` store root (``FLASHINFER_CACHE_DIR/autotune``
  unless ``cache_root`` or ``FLASHINFER_AUTOTUNE_CACHE_DIR`` moves it). A
  serving engine may choose this path itself; its documentation names it.
* The FlashInfer cache directory, ``<base>/.cache/flashinfer`` where
  ``<base>`` is ``FLASHINFER_WORKSPACE_BASE`` or ``$HOME``. It holds JIT
  builds, downloaded cubins, and compiled CuTe DSL kernels.
* Caches the serving engine and its other libraries keep (for example their
  own JIT kernel and DeepGEMM caches). See the engine's documentation.

Tuned configs and compiled kernels depend on the GPU, driver, and library
versions; reuse them only on matching environments.

Custom Buckets and Round-Up
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``tuning_buckets`` and ``round_up`` change how runtime sizes map to tuned
buckets, and they apply only inside the ``autotune()`` context that sets them.
After the context exits, each operation maps runtime sizes with its own bucket
mapper again.

A cache entry is keyed by the bucket a runtime size maps to.  If you tune at
sizes that are not on an operation's own grid, for example 24 for an operation
that buckets by powers of two, the result is stored under 24.  Outside the
context, a batch of 20 maps to another bucket, so the tactic tuned for 24 is
not used: the lookup takes the entry of the other bucket if one exists,
otherwise the fallback tactic.  Run inference inside
``autotune(False, ...)`` with the same ``tuning_buckets`` and ``round_up``:

.. code-block:: python

    import flashinfer

    buckets = (8, 16, 24)

    # Tune at 8, 16 and 24 and save the results.
    with flashinfer.autotune(True, cache="my_configs.json",
                             tuning_buckets=buckets, round_up=True):
        model(inputs)

    # Use them: a batch of 20 rounds up to 24.
    with flashinfer.autotune(False, tuning_buckets=buckets, round_up=True):
        model(inputs)

The cache file does not record ``tuning_buckets`` or ``round_up``, and
loading it does not restore them.  When loading a cache that was tuned with
custom buckets, pass the same settings again:

.. code-block:: python

    with flashinfer.autotune(False, cache="my_configs.json",
                             tuning_buckets=(8, 16, 24), round_up=True):
        model(inputs)

Different bucket lists can contain the same size.  Such lists share the cache
entry for that size; they do not get separate entries.

Incremental Tuning
^^^^^^^^^^^^^^^^^^

Cache files support incremental updates.  When ``autotune(True, cache=path)``
exits, ``save_configs`` performs the following merge:

1. Previously loaded configs (from the file read on entry) are used as a base.
2. Newly profiled configs are overlaid (new results take priority for duplicate
   keys).
3. The file on disk is re-read and merged, so that configs saved by other
   sessions since entry are also preserved (in-memory results still win on
   overlap).
4. The merged result is atomically written back to the same file.

This means you can run multiple tuning sessions -- for example different batch
sizes or sequence lengths -- and accumulate all configs in a single file:

.. code-block:: python

    # Session 1: tune with batch_size=1
    with flashinfer.autotune(True, cache="configs.json"):
        run_model(batch_size=1)

    # Session 2: tune with batch_size=32 (configs.json now has both)
    with flashinfer.autotune(True, cache="configs.json"):
        run_model(batch_size=32)

Cache Hit Behavior During Tuning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

During tuning, ``AutoTuner.choose_one()`` can reuse the first eligible cached
winner for multiple runners if its record covers every candidate and the
measurement policy matches. Reordering or reducing candidates can reuse that
winner. If an earlier cached result would shadow it during inference, the
tuner profiles the candidates again and replaces the old selection.

A comparison that leaves a runner unmeasured because of a retryable failure
can serve the current call with the best available measurement and allows a
subsequent tune to retry. In single-process tuning it also preserves the
previous cached result.

Both JSON and managed v2 caches record this coverage on new multi-runner
results. Existing files remain usable for inference
and single-runner tuning, subject to the usual environment, policy, and
tactic checks. If a multi-runner tune encounters an older entry with no
coverage information, it profiles the eligible runners and saves the
result with coverage. The SM107 MXFP8 low-M CuTe-DSL runner uses a distinct
entry from the regular CuTe-DSL runner, so its first tune can miss an older
entry.

A runner whose tactic pool can change without changing its identity may
override ``TunableRunner.get_tactic_cache_key(inputs)``. Return a cheap,
hashable, cross-process-stable tuple, such as a catalog revision. It must
change when newly available tactics need comparison, and must be invariant
under profiling-input synthesis. Computing it must not build plans, enumerate
tactics, or invoke nested tuning.

``choose_one()`` checks this signature only during tuning, including for a
single runner. A changed or previously unrecorded signature triggers a new
comparison; an unchanged signature permits warm reuse without enumeration or
profiling. The signature is stored in the existing candidate-coverage metadata
in both JSON and managed caches. Frozensets in the signature are persisted in
a canonical order; other values need a process-stable ``str()``. The stored
signature is the one read before tactic enumeration, so a pool that changes
during preparation is compared again on the next tune.
Calls outside tuning, including CUDA Graph capture, remain lookup-only and can
use an older valid winner until retuning. A capture inside ``autotune(True)``
does check the signature, and a changed one fails there like any other tuning
miss, because profiling cannot start during capture. Runners returning ``None``
(the default) retain their existing behavior; this does not detect undeclared
tactic-pool changes.

``rank_tactics(k > 1)`` keeps its shortlists in memory for the process and
stores each one with the signature read before enumeration. A shortlist is
reused only when both the measurement policy and the signature match, so a
compound runner that ranks each stage re-ranks a stage whose pool changed.
The cached winner published by ``rank_tactics(k > 1)`` records the same
pre-enumeration signature and whether default tactic ``-1`` participated in its
candidate-coverage metadata. Outside ``autotune_v2()``, a subsequent
``choose_one()`` or ``rank_tactics(k=1)`` reuses that winner in memory and
across cache reloads while the pool is unchanged. Inside ``autotune_v2()``,
``choose_one()`` requires candidate coverage to confirm that tactic ``-1``
participated (including after reloading a saved v1 JSON cache or managed cache),
so a winner produced without ``-1`` still compares the default tactic before
being treated as covered (runners returning ``None`` do not use candidate
coverage and keep their existing single-runner reuse behavior).
As with ``choose_one()``, a shortlist miss during a CUDA Graph capture inside
``autotune(True)`` fails instead of falling back, because profiling cannot
start during capture; an unchanged shortlist is still returned.

Caching in the Benchmark Harness
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The benchmark harness supports config caching via the ``--autotune_cache`` flag.

**Tune and save during benchmarking:**

.. code-block:: bash

    python3 flashinfer_benchmark.py \
        --routine mm_fp4 --m 4 --n 7168 --k 4608 \
        --out_dtype bfloat16 --backends cudnn cutlass trtllm \
        --use_128x4_sf_layout --use_nvfp4 \
        --autotune --autotune_cache my_configs.json

**Run with cached configs (no profiling):**

.. code-block:: bash

    python3 flashinfer_benchmark.py \
        --routine mm_fp4 --m 4 --n 7168 --k 4608 \
        --out_dtype bfloat16 --backends cudnn cutlass trtllm \
        --use_128x4_sf_layout --use_nvfp4 \
        --autotune_cache my_configs.json

Cache File Format
^^^^^^^^^^^^^^^^^

The cache file is a plain JSON dictionary. Each tuning-entry key is a string representation
of ``(custom_op, runner_class_name, optimization_profile)``; its value starts with
``[runner_class_name, tactic]`` and may include a measurement policy, followed by a
record of how the tactic was chosen (see `Auditing Tuned Configs`_). The reserved
``_metadata``, ``_records``, and ``_generation`` keys contain cache bookkeeping:

.. code-block:: json

    {
      "_metadata": {
        "flashinfer_version": "0.6.3",
        "cuda_version": "13.0",
        "cublas_version": "13.2.1",
        "cudnn_version": "91900",
        "gpu": "NVIDIA B200"
      },
      "('fp4_gemm', 'CudnnFp4GemmRunner', ((4, 7168), (7168, 4608), ...))": [
        "CudnnFp4GemmRunner",
        3
      ],
      "('flashinfer::trtllm_fp4_block_scale_moe', 'MoERunner', ((1, 7168), (1, 256), (1, 8), (1, 8), (1, 3584), (1, 448)))": [
        "MoERunner",
        [
          8,
          34
        ]
      ]
    }

The ``_metadata`` key records the environment that created the cache file
(FlashInfer version, CUDA, cuBLAS, cuDNN, and GPU).

On load, ``_metadata`` is compared against the current environment.  If any
field differs (e.g. different GPU, FlashInfer version, or cuBLAS version),
the **entire cache is skipped** — no configs are loaded.  This prevents
silently using invalid tactics.  A warning is logged once per process with
the mismatch details; repeats for further cache files are logged at DEBUG.

What happens to the file on the next save depends on the kind of mismatch:

* The saved value is **definite** (e.g. ``"cudnn_version": "91900"`` vs
  current ``92101``): the file belongs to a different environment sharing
  this cache path.  It is never overwritten — the autotuner behaves as if
  ``cache=None`` — so configs tuned for that environment survive.  Use a
  different cache path for the current environment, or delete the file to
  re-prime it.
* The saved value is **indeterminate** (``"unknown"``, recorded when the
  writer could not detect e.g. its cuDNN version, or a field missing from
  files written by older FlashInfer versions): the file's configs cannot
  be attributed to any environment, so the next tuned save **replaces**
  the file with freshly tuned configs stamped with the current
  environment's metadata.  The cache heals itself instead of forcing a
  full re-tune on every startup forever.

Advanced users can bypass individual checks by manually editing the JSON file
and setting a metadata field to ``"*"``.  For example, setting
``"cudnn_version": "*"`` in ``_metadata`` will skip the cuDNN version check
while still enforcing all other fields.

Tactics are typically integers, but some runners use compound tactics (e.g.
``(tile_size, gemm1_tactic, gemm2_tactic)`` or cuDNN's
``(engine_id, sorted_unique_knobs)``).  These are serialized as nested
JSON arrays and restored to tuples on load.

.. note::

   cuDNN engine/knob GEMM runners validate tactics as
   ``(engine_id, sorted_unique_knobs)`` tuples on cache hits.  Legacy cuDNN
   cache files saved with integer plan indices from older FlashInfer versions
   are treated as invalid (falling back to ``-1`` during non-tuning replay)
   and must be re-tuned.

The file is human-readable but not portable. Config ordering is not guaranteed to be
stable across FlashInfer, CUDA, cuDNN, or cuBLAS versions.

Auditing Tuned Configs
^^^^^^^^^^^^^^^^^^^^^^

A cache file preserves the tactic chosen by the process that tunes an entry.
Later tuning can measure again when the measurement policy differs or the
recorded comparison lacks coverage for a current runner.
Tuning again into a fresh file is a new measurement, not a check; when several
tactics measure within timing noise of each other, separate runs can pick
different ones.

So that a file can be audited, each tuned entry ends with a record of how its
tactic was chosen, as in this ``trtllm_bf16_moe`` entry tuned on a GB300:

.. code-block:: json

    {
      "('flashinfer::trtllm_bf16_moe', 'MoERunner', ((16, 7168), (16, 256), ...), ...)": [
        "MoERunner",
        [8, 17],
        ["cuda_graph_profile_replays", 1, "l2_cache_policy", "cold"],
        {"time_ms": 1.25184, "runner_up_ms": 1.252848, "margin": 0.000805, "candidates": 352}
      ]
    }

``time_ms`` is the winner's measured time, ``runner_up_ms`` the fastest other
candidate's, and ``candidates`` the number of tactics that measured successfully.
``margin`` is ``runner_up_ms / time_ms - 1``; one within the run-to-run noise of the
measurement, like the 0.08% above, marks a near-tie that another tuning run may
resolve differently. ``runner_up_ms`` and ``margin`` are ``null`` when only one
tactic measured. These timing fields are for auditing. Multi-runner tuning
checks the optional ``candidate_keys`` field, which records the compared
runners. Entries without that field can still serve inference and compatible
single-runner tuning.

To make near-tied picks more consistent across processes, set a tie tolerance:
``autotune(True, tie_tolerance=0.005)`` treats tactics measured within 0.5% of the
fastest as tied with it. Those that the runners enumerate before the fastest (at
most four) are re-timed against it in that order, over two alternating rounds, and
the first whose mean stays within the tolerance is kept; otherwise the fastest is.
Their order in one measurement changes from process to process, but their
enumeration order does not. Re-timing is itself a measurement, so separate
processes can still keep different tactics; the ranks of a group passed to
``set_autotune_process_group`` see the same reduced times and always agree. The
kept tactic can measure up to the tolerance slower; the record keeps the first
measurement's times, not the re-timed means, so ``runner_up_ms`` is then below
``time_ms`` and ``margin`` negative. Tuning takes a few extra measurements per
shape. The default, ``0``, keeps the fastest. The tolerance is not part of the
cache identity, and ``AutoTuner.rank_tactics`` with ``k > 1`` and custom tuning
protocols ignore it.

The sample budget is ``AutoTuner.get().repeat``, the number of timed runs of each
tactic (default 10; some operations set their own through
``TuningConfig.profiling_repeat``). A larger budget makes each measurement less
noisy but does not make near-ties reproducible. It is not part of the cache
identity either, so set it before tuning into a fresh file.

TensorRT-LLM-gen MoE operations spend most of their tuning time running the
kernels being measured. They therefore use one untimed warmup per tactic
(``TuningConfig.profile_warmup``) instead of three, and stop sampling early
(``TuningConfig.early_stop_ratio``): after three samples, a tactic whose median
is more than 1.1 times the fastest time measured so far for the same shape
reports that median and skips its remaining samples. Tactics within that
margin always receive the full sample budget.

To keep compilation out of tuning, run the workload once with autotuning off
before entering ``autotune(True)``, so that each operation's modules are compiled
and loaded first (each tactic's own kernels still load in its untimed warmup
runs). This shortens tuning but does not make near-ties reproducible.

API Reference
-------------

``flashinfer.autotune``
^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    flashinfer.autotune(tune_mode: bool = True, cache: str | None = None,
                        tuning_buckets: tuple[int, ...] | None = None,
                        round_up: bool | None = None, ...)

Context manager for autotuning with optional file-based caching.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Type
     - Description
   * - ``tune_mode``
     - ``bool``
     - If ``True``, profile uncovered shapes during execution.
       If ``False``, only use cached/loaded configs (no profiling).
   * - ``cache``
     - ``str | None``
     - Deprecated, see `Moving from a v1 Cache File to v2`_.
       Optional path to a JSON config file.
       On entry, configs are loaded from this file if it exists and added
       to those already loaded in this process (for a key present in several
       files, the file loaded last wins; entries for the same workload under
       different runner classes are distinct keys, so between them the
       caller's runner order decides, as with ``load_configs()``).
       On exit, configs are saved back to this file when ``tune_mode=True``.
   * - ``tuning_buckets``
     - ``tuple[int, ...] | None``
     - Sizes to tune at and to map runtime sizes to, for every operation,
       while this context is active.  Not stored in the cache file.  See
       `Custom Buckets and Round-Up`_.
   * - ``round_up``
     - ``bool | None``
     - Map a runtime size to the next bucket up instead of down, while this
       context is active.  Not stored in the cache file.

**Behavior matrix:**

.. list-table::
   :header-rows: 1
   :widths: 15 10 20 20 35

   * - ``tune_mode``
     - ``cache``
     - Load on entry?
     - Save on exit?
     - Use case
   * - ``True``
     - path
     - Yes (if file exists)
     - Yes (incremental)
     - Cache hits skip profiling; misses are tuned and merged back
   * - ``True``
     - ``None``
     - No
     - No
     - Tune in-memory only (results lost on exit)
   * - ``False``
     - path
     - Yes (if file exists)
     - No
     - Inference with pre-tuned configs
   * - ``False``
     - ``None``
     - No
     - No
     - No-op

Multi-Thread / Multi-Process Considerations
--------------------------------------------

Quick Reference
^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Environment
     - Safe?
     - Notes
   * - Single process
     - Yes
     - Fully safe.
   * - Multi-threaded (single process)
     - Yes
     - All state is lock-protected.
   * - Multi-process, each with its own cache file
     - Yes
     - No shared state.
   * - Multi-process, shared file, **reading only**
     - Yes
     - Readers never see partial files.
   * - Multi-process, shared file, **all writing**
     - No
     - A v1 cache file is single-writer: a later writer can overwrite
       another's results. Use ``autotune_v2``, or one file per rank.
   * - Multi-process, one ``autotune_v2`` store, **all writing**
     - Yes
     - Each entry is a separate file.

Thread Safety
^^^^^^^^^^^^^

The ``AutoTuner`` singleton is protected by a reentrant lock
(``threading.RLock``).  All state-mutating operations -- ``search_cache``,
``choose_one``, ``save_configs``, ``load_configs``, ``clear_cache``, and the
mode-flag save/restore in ``autotune()`` -- acquire this lock, so multiple
threads can safely share the same autotuner instance.

During tuning mode, the lock also serializes GPU profiling per process, which is the
correct behavior since concurrent kernel measurements would interfere with each
other.

Multi-Process
^^^^^^^^^^^^^

Each process has its own ``AutoTuner`` singleton (separate address space), so
in-memory state is fully isolated.  The only shared resource is the cache
**file** on disk.

- **Reads are safe.**  Writes use ``os.replace`` (atomic on local filesystems),
  so a concurrent reader always sees either the old or new complete file, never
  a partial one.
- **A cache file is single-writer.**  Before writing, ``save_configs``
  re-reads the file from disk and merges the entries it finds there, so
  processes that save one after another keep each other's results.  The
  read-merge-write sequence is not atomic, so two simultaneous writers race::

      Process A                          Process B
      ─────────                          ─────────
      1. Read file {X, Y}
                                         2. Read file {X, Y}
      3. Merge → {X, Y, Z}
      4. Write {X, Y, Z}
                                         5. Merge → {X, Y, W}
                                            (stale: doesn't see Z)
                                         6. Write {X, Y, W}
                                            ← Z is lost

If you are tuning with multiple processes (e.g. multi-GPU with ``torchrun``),
use ``autotune_v2``. With v1, use separate output files per rank and merge them
afterwards:

.. code-block:: python

    import json

    merged = {}
    for path in ["configs_rank0.json", "configs_rank1.json"]:
        with open(path) as f:
            merged.update(json.load(f))

    with open("configs_merged.json", "w") as f:
        json.dump(merged, f, indent=2, sort_keys=True)

.. note::

   Atomic file writes rely on ``os.replace()``, which maps to the POSIX
   ``rename()`` syscall.  This is atomic on all local filesystems and is
   expected to be atomic on most network filesystems (NFS, Lustre) per POSIX
   semantics.  FlashInfer's cubin caching also relies on this guarantee.

Seeding a fresh worker without shared storage
---------------------------------------------

With the experimental managed cache, a worker can send the runner selections
it used during warmup to another worker. The framework supplies the transport.
Exchange these bytes only with trusted peers.

.. code-block:: python

    # Source process
    with flashinfer.autotune_v2(cache_root=source_dir):
        model(dummy_inputs)
    payload = flashinfer.export_autotune_cache()

    # Fresh destination process, after receiving payload
    try:
        flashinfer.install_autotune_cache(payload, cache_root=local_dir)
    except (ValueError, OSError):
        logger.warning("Could not seed the autotune cache", exc_info=True)
    with flashinfer.autotune_v2(cache_root=local_dir):
        model(dummy_inputs)

Pass the same optional ``measurement_policy`` to both warmups and to installation.
For ``cache_scope="context"``, export inside the source context. Export includes
the active identity's runner winners since the last clear or reload. It omits
entries merely preloaded from disk, hits found only through a read-only legacy
alias, and custom tuning protocols. The destination can tune those profiles
during its own warmup.

Install before first attaching the destination store. It returns the number
of new entries, leaving local files in place. An incompatible environment or
a damaged payload raises ``ValueError`` before publication. A filesystem error
(including unavailable hard links) can leave some entries installed. Always
run the usual warmup so missing or rejected selections are profiled locally.

Custom tuning protocols
-----------------------

Operations with their own tuning loop can implement ``TuningProtocol.run(context)``
and call ``AutoTuner.get().choose_with_protocol(namespace, protocol)``. This works
for single-device and distributed operations. AutoTuner holds its lock while
calling the protocol, supplies the current controls, and updates statistics from
the returned ``TuningResult``. The protocol owns candidate preparation,
measurement, cache selection and result installation.

The method always calls the protocol, including when tuning is disabled or the
operation is in ``skip_ops``. A disabled protocol can select a cached result or
use its fallback. When ``context.skipped`` is true, it must use the fallback
without cache selection. ``force_tune=True`` requests a fresh search regardless
of the ambient tuning mode or ``skip_ops``; the protocol must honor that flag.
It does not enable disk persistence.

``TuningContext`` provides ``lookup(key)``, ``records()`` and
``publish(key, value)`` for namespaced JSON records. The protocol defines its
keys and compatibility rules; ``records()`` returns a copy for lookups such as
capacity fallback. Returning a ``TuningResult`` does not publish a record.
``context.publish()`` keeps the record in memory and writes it to the active
managed store when ambient tuning is enabled and the operation is not in
``skip_ops``. ``force_tune`` does not override these write controls.
With ``autotune_v2()``, that store is
attached automatically and remains available after context exit.
``persistent_cache=False`` keeps records in memory. Protocols must also honor
``context.disk_cache_enabled`` for any compatibility-file I/O. Results use the
same managed entries and atomic writer as runner tactics, with a tagged key
identifying the protocol namespace and record. Each protocol defines its JSON
payload; adding another protocol does not require a new cache format.

Protocols must implement or reject ``context.measurement_policy`` and inherited
graph replay counts, ``context.tuning_buckets`` and ``context.round_up``. They
manage numerical checks, capture restrictions and
allocation lifetime. Distributed protocols must coordinate collective execution
and cache decisions, including which participants publish a shared result;
AutoTuner provides no cross-process synchronization.

``context.cache_identity`` changes when the active store, measurement policy or
skip state changes, or when caches are cleared or reloaded. Use it to invalidate
prepared selections. Protocol records are separate from v1 JSON import/export.
Existing ``autotune()`` controls can be nested as specified by v2; they do not
import or export protocol records.

Cake Backends as Autotuning Candidates
--------------------------------------

Some GEMM APIs append their Cake backend as the **last** runner of the
``backend="auto"`` candidate list: ``bmm_bf16``, ``mm_nvfp4_svdquant`` (SM100/SM103)
and the per-token-alpha path of ``mm_fp4``. The Cake runner is offered only for
inputs it serves. Being last, it never changes the untuned default or a cache-miss
fallback (``runners[0]``, tactic ``-1``); under ``flashinfer.autotune()`` it is
measured with the other runners and is used only when it is the fastest.
Tuning under an autotune process group
(:func:`flashinfer.autotuner.set_autotune_process_group`) does not measure Cake:
every rank of the group must list the same runners, and Cake is offered per
rank-local operands. Outside
tuning, the Cake runner is listed only while the autotuner can select it: it holds
a Cake result tuned in this process or loaded from a cache file, or an
``autotune_v2`` store is active (``AutoTuner.may_select_runner_class``). Untuned
calls therefore keep the runner list and host cost of the other backends. Explicit
``backend="cake"`` is unchanged. The per-token ``mm_fp4`` Cake backend is
experimental and additionally needs ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1``.
To remove all automatic Cake candidates, set:

.. code-block:: bash

    export FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1

cuTile Autotuning
-----------------

The cuTile (``backend="cutile"``) GEMM/BMM ops autotune their tile shape,
CTA count and occupancy on the first call for each problem shape and cache the
result per process. To disable this and always use the built-in default config
(e.g. for deterministic timing or to skip tuning overhead), set:

.. code-block:: bash

    export FLASHINFER_CUTILE_AUTOTUNE_DISABLED=1
