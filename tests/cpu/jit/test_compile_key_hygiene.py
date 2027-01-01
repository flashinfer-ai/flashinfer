"""Lint: compile keys must not depend on memory-sized dimensions.

The number of KV pages, state-pool rows or slots comes from the GPU memory
budget, so it changes between deployments and between boots of the same one.
A kernel name or compile cache key that includes it never hits the disk cache
or a jit-cache provider: every boot recompiles. This scans key and kernel-name
constructions for such values and fails on new ones; intentional cases are
listed in ``ALLOWED`` with the terms they may use and the reason.
"""

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

PACKAGE = Path(__file__).resolve().parents[3] / "flashinfer"

MEMORY_SIZED = re.compile(
    r"(pool_size|pool_rows|num_slots|num_pages|max_num_pages|num_blocks|kv_cache_size)"
)
# Leading dim of a tensor named like a KV cache or state pool.
POOL_TENSOR = re.compile(r"(pool|h0_source|state_source|kv_cache|paged_kv|ssm_state)")
KEY_NAME = re.compile(r"(cache_key|compile_key|kernel_name|_key)$")
POOL_DIM = re.compile(
    POOL_TENSOR.pattern + r"\w*\s*\.\s*(shape\s*\[\s*0\s*\]|size\s*\(\s*0\s*\))"
)
KEY_TEXT = re.compile(r"(_key\b|kernel_name|build_and_load_cute_dsl_kernel|cache\b)")

# (file relative to flashinfer/, enclosing function, key or function) ->
# (memory-sized terms it may use, why). A new term in the same key still fails.
_BF16_STATE = "gdn_kernels/gdn_decode_bf16_state.py"
_CUTILE_BSR = "attention/kernels/cutile/fmha_prefill_bsr_cutile.py"
ALLOWED = {
    ("gdn_kernels/gdn_decode_mtp.py", "run_mtp_decode", "pool_strides_key"): (
        {"h0_source.shape[0]"},
        "4-D pool-indexing path only (SGLang --enable-unified-memory); the "
        "default contiguous path keys None. flashinfer-ai/flashinfer#11071",
    ),
    (_BF16_STATE, "gated_delta_rule_mtp", "pool_size_key"): (
        {"pool_size"},
        "strided/padded pools only; contiguous pools use a -1 sentinel",
    ),
    (_BF16_STATE, "gated_delta_rule_mtp", "cache_key"): (
        {"pool_size_key"},
        "the sentinel above",
    ),
    (_BF16_STATE, "gated_delta_rule_mtp_wide_vec", "pool_size_key"): (
        {"pool_size"},
        "strided/padded pools only; contiguous pools use a -1 sentinel",
    ),
    (_BF16_STATE, "gated_delta_rule_mtp_wide_vec", "cache_key"): (
        {"pool_size_key"},
        "the sentinel above",
    ),
    (_BF16_STATE, "gated_delta_rule_t1_wide_vec", "pool_size_key"): (
        {"pool_size"},
        "strided/padded pools only; contiguous pools use a -1 sentinel",
    ),
    (_BF16_STATE, "gated_delta_rule_t1_wide_vec", "cache_key"): (
        {"pool_size_key"},
        "the sentinel above",
    ),
    ("gdn_kernels/gdn_decode_bf16_state_rubin.py", "_build_t1_rubin", "cache_key"): (
        {"pool.shape[0]"},
        "strided/padded pools only; contiguous pools key None",
    ),
    (_CUTILE_BSR, "prefill_attention_kv_paged_cutile", "paged_lpt_cache_key"): (
        {"total_num_pages"},
        "in-process tune cache of the cuTile BSR prefill; not persisted",
    ),
    (_CUTILE_BSR, "prefill_attention_kv_paged_cutile", "paged_cache_key"): (
        {"total_num_pages"},
        "in-process tune cache of the cuTile BSR prefill; not persisted",
    ),
    ("mla/_core.py", "<module>", "_mla_decode_tuning_config"): (
        {"num_pages"},
        "memoizes the autotune config object; no kernel is compiled per value",
    ),
    ("msa_ops/cake_hopper_sm90.py", "<module>", "_proxy_decode_template"): (
        {"num_pages"},
        "host launch template memo; no kernel is compiled per value",
    ),
}


def _memory_sized_terms(node) -> set[str]:
    terms = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and MEMORY_SIZED.search(sub.id):
            terms.add(sub.id)
        elif isinstance(sub, ast.Attribute) and MEMORY_SIZED.search(sub.attr):
            terms.add(sub.attr)
        elif isinstance(sub, ast.arg) and MEMORY_SIZED.search(sub.arg):
            terms.add(sub.arg)
        elif (
            isinstance(sub, ast.Subscript)
            and isinstance(sub.value, ast.Attribute)
            and sub.value.attr == "shape"
            and isinstance(sub.value.value, ast.Name)
            and POOL_TENSOR.search(sub.value.value.id)
            and isinstance(sub.slice, ast.Constant)
            and sub.slice.value == 0
        ):
            terms.add(f"{sub.value.value.id}.shape[0]")
        elif (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "size"
            and isinstance(sub.func.value, ast.Name)
            and POOL_TENSOR.search(sub.func.value.id)
            and sub.args
            and isinstance(sub.args[0], ast.Constant)
            and sub.args[0].value == 0
        ):
            terms.add(f"{sub.func.value.id}.size(0)")
    return terms


def _is_memoized(func: ast.FunctionDef) -> bool:
    for decorator in func.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = getattr(target, "attr", getattr(target, "id", ""))
        if name in ("cache", "lru_cache"):
            return True
    return False


def _kernel_name_arg(call: ast.Call):
    if len(call.args) > 1:
        return call.args[1]
    return next((kw.value for kw in call.keywords if kw.arg == "kernel_name"), None)


def _key_constructions(tree, scope: str = "<module>"):
    """``(scope, label, node)`` for every key or kernel-name construction.

    ``scope`` is the innermost enclosing function.
    """
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and KEY_NAME.search(target.id):
                    yield scope, target.id, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target = node.target
            if isinstance(target, ast.Name) and KEY_NAME.search(target.id):
                yield scope, target.id, node.value
        elif isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "attr", getattr(func, "id", ""))
            if name == "build_and_load_cute_dsl_kernel":
                arg = _kernel_name_arg(node)
                if arg is not None:
                    yield scope, name, arg
            elif name and KEY_NAME.search(name):
                yield scope, name, node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_memoized(node):
                yield scope, node.name, node.args
            yield from _key_constructions(node, node.name)
        else:
            yield from _key_constructions(node, scope)


def _text_findings(relative: str, text: str) -> dict:
    found = {}
    # Text prefilter: the package is large and most files have no candidate.
    if not (MEMORY_SIZED.search(text) or POOL_DIM.search(text)):
        return found
    if not KEY_TEXT.search(text):
        return found
    for scope, label, node in _key_constructions(ast.parse(text, filename=relative)):
        terms = _memory_sized_terms(node)
        if terms:
            found.setdefault((relative, scope, label), set()).update(terms)
    return found


def _findings() -> dict:
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).as_posix()
        if not relative.startswith("experimental/"):
            found.update(_text_findings(relative, path.read_text()))
    return found


def _unallowed(found: dict, allowed: dict) -> dict:
    new = {
        key: terms - set(allowed.get(key, ((), ""))[0]) for key, terms in found.items()
    }
    return {key: sorted(terms) for key, terms in new.items() if terms}


def test_no_new_memory_sized_compile_keys():
    found = _findings()
    new = _unallowed(found, ALLOWED)
    assert not new, (
        "compile keys built from memory-sized values recompile on every boot; mark "
        "the dimension dynamic, or add the key to ALLOWED with the reason:\n"
        + "\n".join(
            f"  {path}: {label} in {scope}() uses {terms}"
            for (path, scope, label), terms in new.items()
        )
    )
    stale = sorted(set(ALLOWED) - set(found))
    assert not stale, f"ALLOWED entries no longer found, remove them: {stale}"


@pytest.mark.parametrize(
    "source",
    [
        "cache_key = (H, pool.shape[0], tile)",
        "kernel_name = f'k_{num_slots}'",
        "build_and_load_cute_dsl_kernel('m', make_name(h0_source.size(0)), fn)",
        "build_and_load_cute_dsl_kernel(module_name='m', kernel_name=f'k_{num_pages}')",
        "@functools.cache\ndef compile_for(num_pages, dtype):\n    pass",
        "cache_key: tuple = (num_pages,)",
        "def f(pool):\n    cache_key = (pool . shape[ 0 ],)",
        "cache_key = (h0_source.size(\n    0\n),)",
    ],
)
def test_detector_flags_memory_sized_keys(source):
    assert _text_findings("x.py", source)


@pytest.mark.parametrize(
    "source",
    [
        "cache_key = (H, HV, q.shape[0], tile)",
        "pool_size = pool.shape[0]\nlaunch(pool_size)",
        "kernel_name = f'k_{head_dim}_{page_size}'",
    ],
)
def test_detector_ignores_other_values(source):
    assert not _text_findings("x.py", source)


def test_allowed_key_rejects_a_new_term():
    source = (
        "def f(pool_size_key, pool_size):\n    cache_key = (pool_size_key, pool_size)"
    )
    found = _text_findings("x.py", source)
    allowed = {("x.py", "f", "cache_key"): ({"pool_size_key"}, "")}
    assert _unallowed(found, allowed) == {("x.py", "f", "cache_key"): ["pool_size"]}
