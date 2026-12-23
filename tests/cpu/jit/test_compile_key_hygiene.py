"""Lint: compile keys must not depend on memory-sized dimensions.

The number of KV pages, state-pool rows or slots comes from the GPU memory
budget, so it changes between deployments and between boots of the same one.
A kernel name or compile cache key that includes it never hits the disk cache
or a jit-cache provider: every boot recompiles. This scans key and kernel-name
constructions for such values and fails on new ones; intentional cases are
listed in ``ALLOWED`` with the reason.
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
POOL_DIM = re.compile(POOL_TENSOR.pattern + r"\w*\.(shape\[0\]|size\(0\))")
KEY_TEXT = re.compile(r"(_key\b|kernel_name|build_and_load_cute_dsl_kernel|cache\b)")

# (file relative to flashinfer/, key or function) -> why it is allowed.
ALLOWED = {
    (
        "gdn_kernels/gdn_decode_mtp.py",
        "pool_strides_key",
    ): "4-D pool-indexing path only (SGLang --enable-unified-memory); the default "
    "contiguous path keys None. flashinfer-ai/flashinfer#11071",
    (
        "gdn_kernels/gdn_decode_bf16_state.py",
        "pool_size_key",
    ): "strided/padded pools only; contiguous pools use a -1 sentinel",
    (
        "gdn_kernels/gdn_decode_bf16_state.py",
        "cache_key",
    ): "carries pool_size_key above",
    (
        "gdn_kernels/gdn_decode_bf16_state_rubin.py",
        "cache_key",
    ): "strided/padded pools only; contiguous pools key None",
    (
        "attention/kernels/cutile/fmha_prefill_bsr_cutile.py",
        "paged_lpt_cache_key",
    ): "in-process tune cache of the cuTile BSR prefill; not persisted",
    (
        "attention/kernels/cutile/fmha_prefill_bsr_cutile.py",
        "paged_cache_key",
    ): "in-process tune cache of the cuTile BSR prefill; not persisted",
    (
        "mla/_core.py",
        "_mla_decode_tuning_config",
    ): "memoizes the autotune config object; no kernel is compiled per value",
    (
        "msa_ops/cake_hopper_sm90.py",
        "_proxy_decode_template",
    ): "host launch template memo; no kernel is compiled per value",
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


def _key_constructions(tree):
    """``(label, node)`` for every key or kernel-name construction in a module."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and KEY_NAME.search(target.id):
                    yield target.id, node.value
        elif isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "attr", getattr(func, "id", ""))
            if name == "build_and_load_cute_dsl_kernel" and len(node.args) > 1:
                yield name, node.args[1]
            elif name and KEY_NAME.search(name):
                yield name, node
        elif isinstance(node, ast.FunctionDef) and _is_memoized(node):
            yield node.name, node.args


def _findings() -> dict:
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative.startswith("experimental/"):
            continue
        text = path.read_text()
        # Text prefilter: the package is large and most files have no candidate.
        if not (MEMORY_SIZED.search(text) or POOL_DIM.search(text)):
            continue
        if not KEY_TEXT.search(text):
            continue
        tree = ast.parse(text, filename=str(path))
        for label, node in _key_constructions(tree):
            terms = _memory_sized_terms(node)
            if terms:
                found.setdefault((relative, label), set()).update(terms)
    return found


def test_no_new_memory_sized_compile_keys():
    found = _findings()
    new = {key: sorted(terms) for key, terms in found.items() if key not in ALLOWED}
    assert not new, (
        "compile keys built from memory-sized values recompile on every boot; mark "
        "the dimension dynamic, or add the key to ALLOWED with the reason:\n"
        + "\n".join(
            f"  {path}: {label} uses {terms}" for (path, label), terms in new.items()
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
        "@functools.cache\ndef compile_for(num_pages, dtype):\n    pass",
    ],
)
def test_detector_flags_memory_sized_keys(source):
    keys = list(_key_constructions(ast.parse(source)))
    assert any(_memory_sized_terms(node) for _, node in keys)


@pytest.mark.parametrize(
    "source",
    [
        "cache_key = (H, HV, q.shape[0], tile)",
        "pool_size = pool.shape[0]\nlaunch(pool_size)",
        "kernel_name = f'k_{head_dim}_{page_size}'",
    ],
)
def test_detector_ignores_other_values(source):
    keys = list(_key_constructions(ast.parse(source)))
    assert not any(_memory_sized_terms(node) for _, node in keys)
