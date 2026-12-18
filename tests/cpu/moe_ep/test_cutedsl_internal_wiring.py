"""Check FlashInfer's use of the vendored ``kernels/cutedsl_internal`` snapshot.

A copy job replaces the snapshot as a whole. The code that connects FlashInfer
to it reads ``flashinfer/moe_ep/shims/cutedsl_internal_wiring.py``. These tests
compare that module with the snapshot's ``_exports`` and fail when a refresh
renames, moves, adds or removes an entry point. Each message names the entry
point and the file to edit.

The static tests use only the standard library. They load the wiring module by
file path and read the snapshot and the shims with ``ast``. The copy job runs
this file by path (``python tests/cpu/moe_ep/test_cutedsl_internal_wiring.py``)
with an interpreter that may have neither pytest nor PyTorch and reads the
``WIRING-RESULT`` line it prints. The registry and tuning-revision tests import
FlashInfer and are skipped where PyTorch is missing.
"""

import ast
import importlib.util
import inspect
import json
import sys
import tempfile
from pathlib import Path

try:
    import pytest
except ImportError:  # run by path on a host without pytest
    pytest = None

WIRING = "flashinfer/moe_ep/shims/cutedsl_internal_wiring.py"
LOADER = "flashinfer/moe_ep/shims/cutedsl_provider.py"
SNAPSHOT = "flashinfer/moe_ep/kernels/cutedsl_internal"
EXPORTS = f"{SNAPSHOT}/__init__.py"
SHIMS = {
    "sm100": "flashinfer/moe_ep/shims/sm100/cutedsl_megamoe/sources/block_scaled.py",
    "sm107": "flashinfer/moe_ep/shims/sm107/cutedsl_megamoe/block_scaled.py",
}
REGISTRATIONS = {
    "sm100": "flashinfer/moe_ep/backends/mega/kernel/sm100/standard_cutedsl.py",
    "sm107": "flashinfer/moe_ep/backends/mega/kernel/sm107/cutedsl_internal.py",
}
VARIANTS = ("inference", "genphase")

# Kernel names that have been released. A name never changes; removing one is an
# API change that a person decides, together with an edit to this tuple.
RELEASED_NAMES = (
    "sm100_nvfp4_nvfp4_bf16_cutedsl_internal",
    "sm100_mxfp8_mxfp8_bf16_cutedsl_internal",
    "sm100_mxfp8_mxfp4_bf16_cutedsl_internal",
    "sm107_mxfp4_mxfp4_bf16_cutedsl_internal",
    "sm107_mxfp8_mxfp4_bf16_cutedsl_internal",
    "sm107_mxfp8_mxfp8_bf16_cutedsl_internal",
    "sm107_nvfp4_nvfp4_bf16_cutedsl_internal",
)

for ROOT in Path(__file__).resolve().parents:
    if (ROOT / WIRING).is_file():
        break
else:
    raise ImportError("Could not locate the FlashInfer checkout for this test")


def _load_wiring():
    name = "_cutedsl_internal_wiring_under_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / WIRING)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


wiring = _load_wiring()


class WiringProblems(AssertionError):
    """Mismatches between the wiring and the snapshot.

    Each problem is a dict with the ``entry_point`` it concerns, the file to
    ``edit`` and a ``message``; the first two are None where they do not apply.
    """

    def __init__(self, problems):
        super().__init__("\n".join(problem["message"] for problem in problems))
        self.problems = problems


class _Skipped(Exception):
    pass


def _problem(entry_point, edit, message):
    return {"entry_point": entry_point, "edit": edit, "message": message}


def _report(problems):
    __tracebackhide__ = True
    problems = list(problems)
    if problems:
        raise WiringProblems(problems)


def _needs_torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        if pytest is not None:
            pytest.skip("PyTorch is not installed")
        raise _Skipped("PyTorch is not installed") from None


def _tree(path):
    return ast.parse((ROOT / path).read_text(), filename=path)


def _exports():
    """``_exports`` of the snapshot: entry point -> (module, symbol)."""
    for node in _tree(EXPORTS).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_exports"
            for target in node.targets
        ):
            try:
                exports = ast.literal_eval(node.value)
            except ValueError:
                break
            if isinstance(exports, dict) and all(
                isinstance(value, tuple) and len(value) == 2
                for value in exports.values()
            ):
                return exports
            break
    _report(
        [
            _problem(
                None,
                None,
                f"{EXPORTS} has no `_exports` dict literal of (module, symbol) "
                "pairs. The copy job writes that file; this test reads it",
            )
        ]
    )


def _module_file(module):
    """Path of a snapshot module given relative to the snapshot package, or None."""
    base = ROOT / SNAPSHOT / Path(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _defines(path, symbol):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == symbol:
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
            (alias.asname or alias.name) == symbol for alias in node.names
        ):
            return True
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == symbol
            for target in node.targets
        ):
            return True
    return False


def _used():
    """Entry point -> the registered names and variants that build it."""
    used = {}
    for kernel in wiring.INTERNAL_KERNELS:
        for variant in VARIANTS:
            used.setdefault(getattr(kernel, variant), []).append(
                f"{kernel.name} ({variant})"
            )
    return used


def test_rows_follow_the_naming_rule():
    names = [kernel.name for kernel in wiring.INTERNAL_KERNELS]
    problems = [
        _problem(
            None, WIRING, f"{WIRING}: INTERNAL_KERNELS lists {name!r} more than once"
        )
        for name in sorted(set(names))
        if names.count(name) > 1
    ]
    for kernel in wiring.INTERNAL_KERNELS:
        expected = (
            f"{kernel.arch}_{kernel.activation}_{kernel.weights}_bf16_cutedsl_internal"
        )
        if kernel.arch not in SHIMS or kernel.name != expected:
            problems.append(
                _problem(
                    None,
                    WIRING,
                    f"{WIRING}: row {kernel.name!r} must be named {expected!r} (the "
                    "cutedsl_megamoe kernel name with `_internal` appended) and "
                    f"use one of the architectures {sorted(SHIMS)}",
                )
            )
    _report(problems)


def test_released_names_are_kept():
    names = {kernel.name for kernel in wiring.INTERNAL_KERNELS}
    _report(
        _problem(
            None,
            WIRING,
            f"registered kernel {name!r} is missing from INTERNAL_KERNELS in "
            f"{WIRING}. Released names never change. If the snapshot no longer has "
            "its entry points, a person decides whether to drop the name and "
            "edits RELEASED_NAMES in this test",
        )
        for name in RELEASED_NAMES
        if name not in names
    )


def test_used_entry_points_are_exported():
    exports = _exports()
    _report(
        _problem(
            name,
            WIRING,
            f"entry point {name!r}, built by {', '.join(users)}, is not in "
            f"`_exports` of {EXPORTS} (exported: {sorted(exports)}). Edit {WIRING}: "
            "name the entry point the snapshot exports now in those rows of "
            "INTERNAL_KERNELS",
        )
        for name, users in sorted(_used().items())
        if name not in exports
    )


def test_exported_modules_and_symbols_exist():
    problems = []
    for name, (module, symbol) in sorted(_exports().items()):
        path = _module_file(module)
        if path is None:
            problems.append(
                _problem(
                    name,
                    None,
                    f"`_exports[{name!r}]` in {EXPORTS} names module {module!r}, "
                    "which is not a file in the snapshot. The copy is incomplete; "
                    "fix the export in the copy job, not in FlashInfer",
                )
            )
        elif not _defines(path, symbol):
            problems.append(
                _problem(
                    name,
                    None,
                    f"`_exports[{name!r}]` in {EXPORTS} names {symbol!r}, which "
                    f"{path.relative_to(ROOT)} does not define. The copy is "
                    "inconsistent; fix the export in the copy job, not in FlashInfer",
                )
            )
    _report(problems)


def test_loader_modules_exist():
    problems = [
        _problem(
            None,
            WIRING,
            f"the provider loader imports {key!r} from {module!r}, which is not a "
            f"module in {SNAPSHOT}. Edit {WIRING}: set PROVIDER_MODULES[{key!r}] "
            "to the module's new path",
        )
        for key, module in sorted(wiring.PROVIDER_MODULES.items())
        if _module_file(module) is None
    ]
    if set(wiring.PROVIDER_MODULES) != {"api", "quant_def", "symmetric_buffer"}:
        problems.append(
            _problem(
                None,
                WIRING,
                f"{LOADER} reads exactly the keys api, quant_def and "
                f"symmetric_buffer of PROVIDER_MODULES in {WIRING}",
            )
        )
    _report(problems)


def test_nothing_under_pre_unification_is_exposed():
    exports = _exports()
    problems = [
        _problem(
            name,
            WIRING,
            f"entry point {name!r}, built by {', '.join(users)}, is exported from "
            f"{exports[name][0]!r}. Only kernels under `sources` are exposed. Edit "
            f"{WIRING}: remove those rows from INTERNAL_KERNELS and list {name!r} "
            "in UNEXPOSED_ENTRY_POINTS",
        )
        for name, users in sorted(_used().items())
        if name in exports and not exports[name][0].startswith("sources.")
    ]
    problems += [
        _problem(
            None,
            WIRING,
            f"PROVIDER_MODULES[{key!r}] in {WIRING} is {module!r}; the loader may "
            "import only modules under `sources`",
        )
        for key, module in sorted(wiring.PROVIDER_MODULES.items())
        if not module.startswith("sources.")
    ]
    _report(problems)


def test_unexposed_entry_points_match_the_reviewed_list():
    exports = _exports()
    unexposed = set(exports) - set(_used())
    reviewed = set(wiring.UNEXPOSED_ENTRY_POINTS)
    problems = [
        _problem(
            name,
            WIRING,
            f"snapshot entry point {name!r} ({exports[name][0]}) has no registered "
            f"kernel and is not in the reviewed list. Edit {WIRING}: add a row to "
            "INTERNAL_KERNELS if a cutedsl_megamoe kernel matches it, otherwise "
            f"add {name!r} to UNEXPOSED_ENTRY_POINTS with the reason",
        )
        for name in sorted(unexposed - reviewed)
    ]
    problems += [
        _problem(
            name,
            WIRING,
            f"UNEXPOSED_ENTRY_POINTS in {WIRING} lists {name!r}, which "
            + (
                "a row of INTERNAL_KERNELS builds"
                if name in exports
                else f"is not in `_exports` of {EXPORTS}"
            )
            + f". Edit {WIRING}: remove {name!r} from UNEXPOSED_ENTRY_POINTS",
        )
        for name in sorted(reviewed - unexposed)
    ]
    _report(problems)


def _string_constants(tree):
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def _calls(tree, function):
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == function
    ]


def test_shims_and_loader_read_the_table():
    exports = _exports()
    problems = []
    for arch, path in SHIMS.items():
        tree = _tree(path)
        direct = sorted(
            {
                node.attr
                for node in ast.walk(tree)
                if isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "kernels"
            }
        )
        problems += [
            _problem(
                name,
                path,
                f"{path} reads {name!r} from the provider package directly. Edit "
                f"{path}: call kernel_entry_point(cfg.provider, {arch!r}, variant) "
                f"so that the name comes from {WIRING}",
            )
            for name in direct
        ]
        seen = set()
        for call in _calls(tree, "kernel_entry_point"):
            arguments = [
                arg.value if isinstance(arg, ast.Constant) else None
                for arg in call.args[1:3]
            ]
            if len(arguments) != 2 or arguments[0] != arch or arguments[1] is None:
                problems.append(
                    _problem(
                        None,
                        path,
                        f"{path}:{call.lineno}: kernel_entry_point needs the "
                        f"literal architecture {arch!r} and a literal variant",
                    )
                )
                continue
            seen.add(arguments[1])
            try:
                name = wiring.entry_point(arch, arguments[1])
            except (LookupError, AttributeError) as error:
                problems.append(_problem(None, WIRING, f"{WIRING}: {error}"))
                continue
            if name not in exports:
                problems.append(
                    _problem(
                        name,
                        WIRING,
                        f"{path}:{call.lineno} builds entry point {name!r}, which "
                        f"is not in `_exports` of {EXPORTS}. Edit {WIRING}: fix "
                        f"the {arguments[1]} entry point of the {arch} rows",
                    )
                )
        if seen != set(VARIANTS):
            problems.append(
                _problem(
                    None,
                    path,
                    f"{path} must build both variants {VARIANTS} through "
                    f"kernel_entry_point; found {sorted(seen)}",
                )
            )
    loader = (ROOT / LOADER).read_text()
    problems += [
        _problem(None, LOADER, f"{LOADER} must read `{expression}` from {WIRING}")
        for expression in (
            "cutedsl_internal_wiring.PROVIDER_MODULES",
            "cutedsl_internal_wiring.entry_point(",
        )
        if expression not in loader
    ]
    _report(problems)


def test_registration_files_cover_every_row():
    problems = []
    for arch, path in REGISTRATIONS.items():
        tree = _tree(path)
        constants = _string_constants(tree)
        if not any(
            call.args
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value == arch
            for call in _calls(tree, "internal_kernels")
        ):
            problems.append(
                _problem(
                    None,
                    path,
                    f"{path} must register the rows of internal_kernels({arch!r}) "
                    f"from {WIRING}",
                )
            )
        for kernel in wiring.internal_kernels(arch):
            # SM100 reuses the public backend class; SM107 has one subclass and
            # one config class per internal name.
            needed = kernel.public_name if arch == "sm100" else kernel.name
            if needed not in constants:
                problems.append(
                    _problem(
                        None,
                        path,
                        f"{kernel.name!r} is a row of INTERNAL_KERNELS in {WIRING}, "
                        f"but {path} has no backend named {needed!r}. Edit {path}: "
                        "add the backend"
                        + (" and its config class" if arch == "sm107" else "")
                        + f", or remove the row from {WIRING}",
                    )
                )
    _report(problems)


def test_snapshot_digest_follows_the_files(tmp_path):
    def tree(name, files):
        root = tmp_path / name
        for relative, text in files.items():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text(text)
        return root

    files = {"__init__.py": "_exports = {}\n", "sources/kernel.py": "VALUE = 1\n"}
    base = wiring.snapshot_digest(tree("base", files))
    assert base == wiring.snapshot_digest(tree("same", {**files, "notes.txt": "x"}))
    changed = {**files, "sources/kernel.py": "VALUE = 2\n"}
    moved = {"__init__.py": files["__init__.py"], "sources/moved.py": "VALUE = 1\n"}
    others = {
        wiring.snapshot_digest(tree(name, content))
        for name, content in (("changed", changed), ("moved", moved))
    }
    assert len(others) == 2 and base not in others
    revision = wiring.snapshot_revision()
    assert revision == wiring.snapshot_digest()[:16]
    assert len(revision) == 16 and int(revision, 16) >= 0


def test_registry_matches_the_table():
    _needs_torch()
    from flashinfer import moe_ep  # noqa: F401  (registers every backend)
    from flashinfer.moe_ep.backends.mega.kernel.sm107 import cutedsl_internal
    from flashinfer.moe_ep.core.kernel.registry import _MEGA_KERNEL_REGISTRY
    from flashinfer.moe_ep.shims import cutedsl_internal_wiring, cutedsl_provider

    assert cutedsl_internal_wiring.INTERNAL_KERNELS == wiring.INTERNAL_KERNELS
    registered = {name for name in _MEGA_KERNEL_REGISTRY if name.endswith("_internal")}
    table = {kernel.name for kernel in wiring.INTERNAL_KERNELS}
    assert registered == table, (
        f"registered internal kernels differ from INTERNAL_KERNELS in {WIRING}: "
        f"only registered {sorted(registered - table)}, only in the table "
        f"{sorted(table - registered)}"
    )
    config_names = {
        config_type.kernel_name
        for config_type in cutedsl_internal._CONFIG_TYPES.values()
    }
    for kernel in wiring.INTERNAL_KERNELS:
        backend = _MEGA_KERNEL_REGISTRY[kernel.name]
        assert kernel.public_name in _MEGA_KERNEL_REGISTRY, (
            f"{kernel.name!r} in {WIRING} has no cutedsl_megamoe kernel "
            f"{kernel.public_name!r} to match"
        )
        public = _MEGA_KERNEL_REGISTRY[kernel.public_name]
        assert (
            cutedsl_provider.provider_from_kernel_name(kernel.name)
            == "cutedsl_internal"
        )
        if kernel.arch == "sm100":
            assert backend is public
        else:
            assert issubclass(backend, public) and backend is not public
            assert backend.kernel_name() == kernel.name
            assert kernel.name in config_names, (
                f"{REGISTRATIONS['sm107']} has no config class for {kernel.name!r}"
            )


def test_tuning_revisions_carry_the_snapshot_digest():
    _needs_torch()
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import knob_cache

    revision = wiring.snapshot_revision()
    assert knob_cache.backend_revision("cutedsl_internal") == (
        f"sm107-cutedsl-internal-v1-{revision}"
    )
    assert knob_cache.backend_revision("cutedsl_megamoe") == knob_cache.BACKEND_REVISION
    assert revision not in knob_cache.BACKEND_REVISION


def test_runner_records_a_skip_raised_by_pytest():
    # Run by path where pytest is installed and PyTorch is not, a test skips
    # through pytest. The runner has to count that as a skip.
    if pytest is None:
        raise _Skipped("pytest is not installed")

    def skipping():
        pytest.skip("reason")

    def failing():
        _report([_problem("EntryPoint", WIRING, "message")])

    tests = [("failing", failing), ("passing", lambda: None), ("skipping", skipping)]
    try:
        passed, skipped, failed = _run(tests)
    except pytest.skip.Exception:
        # Left to propagate, the skip would mark this test as skipped.
        raise AssertionError("the runner let a pytest skip end the run") from None
    assert passed == ["passing"]
    assert skipped == {"skipping": "reason"}
    assert failed == {"failing": [_problem("EntryPoint", WIRING, "message")]}


def _run(tests):
    """Call each test and sort the names into passed, skipped and failed."""
    # pytest.skip raises pytest's own exception, which is not an Exception subclass.
    skips = (_Skipped,) if pytest is None else (_Skipped, pytest.skip.Exception)
    passed, skipped, failed = [], {}, {}
    for name, test in tests:
        try:
            if "tmp_path" in inspect.signature(test).parameters:
                with tempfile.TemporaryDirectory() as directory:
                    test(Path(directory))
            else:
                test()
        except skips as reason:
            skipped[name] = str(reason)
        except WiringProblems as error:
            failed[name] = error.problems
        except Exception as error:
            failed[name] = [_problem(None, None, f"{type(error).__name__}: {error}")]
        else:
            passed.append(name)
    return passed, skipped, failed


def _main():
    """Run the tests without pytest and print one machine-readable result line."""
    # The script's directory holds other tests; FlashInfer is imported from the checkout.
    sys.path[0] = str(ROOT)
    passed, skipped, failed = _run(
        sorted(
            (name, test)
            for name, test in globals().items()
            if name.startswith("test_") and callable(test)
        )
    )
    for name, problems in failed.items():
        print("FAILED", name)
        for problem in problems:
            print("  " + problem["message"])
    print(f"{len(passed)} passed, {len(failed)} failed, {len(skipped)} skipped")
    result = {"schema": 1, "passed": passed, "skipped": skipped, "failed": failed}
    print("WIRING-RESULT " + json.dumps(result, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
