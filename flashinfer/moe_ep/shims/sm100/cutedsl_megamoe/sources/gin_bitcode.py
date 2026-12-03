# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Finish NCCL device inlining for Blackwell warpgroup register repartition.

The shared rewrite eliminates indirect calls, but Coop function-address
comparisons still keep address-taken device functions in PTX. Use private
data identities for those comparisons so inlined functions can be removed.
Only the cached copy used by the GIN opt-in changes; installed NCCL/provider
files stay intact.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import re
import sys
import tempfile
import warnings


def tag_coop_function_addresses(text: str) -> str:
    """Use private data identities for functions the shared rewrite calls directly.

    Its dispatchers compare the incoming function address and then call a
    known target. Keeping code addresses solely for those comparisons makes
    ptxas retain address-taken functions and disable register repartition.
    Rewrite both sides of the comparison to distinct data addresses. Direct
    call targets keep their original symbols and still inline normally.
    """
    names = re.findall(r"^define[^\n]*@(_ZN11ncclCoopAny[\w.$]*)\(", text, re.M)
    tags = []
    for index, name in enumerate(names):
        symbol = re.escape(name) + r"(?![\w.$])"
        tag = f"fi.nccl.coop.identity.{index}"
        table_uses = 0

        def replace_table(match: re.Match[str]) -> str:
            nonlocal table_uses
            value, count = re.subn(r"\bptr @" + symbol, f"ptr @{tag}", match.group())
            table_uses += count
            return value

        text = re.sub(
            r"^@_ZZN11ncclCoopAny10get_vtable[^\n]*", replace_table, text, flags=re.M
        )

        def replace_comparison(match: re.Match[str], *, identity: str = tag) -> str:
            return match.group(1) + "@" + identity

        text, comparisons = re.subn(
            r"(\bicmp (?:eq|ne) ptr [^,\n]+,\s*)@" + symbol,
            replace_comparison,
            text,
        )
        if table_uses or comparisons:
            tags.append(f"@{tag} = private constant i32 {index}, align 4")
        for reference in re.finditer("@" + symbol, text):
            start = text.rfind("\n", 0, reference.start()) + 1
            end = text.find("\n", reference.end())
            line = text[start : end if end >= 0 else len(text)]
            if line.startswith("define") or re.search(
                r"\bcall\b.*@" + symbol + r"\(", line
            ):
                continue
            raise ValueError(
                f"Unsupported NCCL Coop function-address use: {line.strip()}"
            )
    return text + "\n" + "\n".join(tags) + "\n"


def rewrite_blackwell_nccl_bitcode(data: bytes) -> bytes:
    """Remove code-address identities without changing the NCCL entry ABI."""
    import llvmlite.binding as llvm

    module = llvm.parse_bitcode(data)
    for function in module.functions:
        if function.name.startswith("_ZN11ncclCoopAny") and not function.is_declaration:
            function.linkage = "internal"
    for value in module.global_variables:
        if value.name.startswith("_ZZN11ncclCoopAny10get_vtable"):
            value.linkage = "internal"
    rewritten = llvm.parse_assembly(tag_coop_function_addresses(str(module)))
    rewritten.verify()
    return rewritten.as_bitcode()


@functools.cache
def use_blackwell_inline_nccl_device_bitcode() -> bool:
    """Refine FI's existing NCCL rewrite before tracing any Blackwell GIN code."""
    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.nccl_bitcode import (
        _cache_dir,
        use_inline_nccl_device_bitcode,
    )

    if not use_inline_nccl_device_bitcode():
        return False
    try:
        import llvmlite.binding as llvm
        from cutlass.cute import BitCode
        from nccl.core.device.cute import _bindings

        old = _bindings._BC
        with open(old.path, "rb") as source:
            data = source.read()
        key = hashlib.sha256(
            data + f"blackwell-coop-v2-llvm{llvm.llvm_version_info}".encode()
        ).hexdigest()[:16]
        destination = os.path.join(_cache_dir(), f"libnccl_device_blackwell_{key}.bc")
        if not os.access(destination, os.R_OK):
            output = rewrite_blackwell_nccl_bitcode(data)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            fd, temporary = tempfile.mkstemp(
                dir=os.path.dirname(destination), prefix=".nccl_bc."
            )
            try:
                with os.fdopen(fd, "wb") as target:
                    target.write(output)
                os.replace(temporary, destination)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(temporary)
                raise
        new = BitCode(destination)
        for name, module in list(sys.modules.items()):
            if not name.startswith("nccl.core.device.cute") or module is None:
                continue
            for value in vars(module).values():
                if getattr(value, "source", None) == old:
                    value.source = new
                    for ffi in getattr(value, "ffis", {}).values():
                        ffi.source = new
        _bindings._BC = new
    except Exception as exc:
        warnings.warn(
            f"Blackwell NCCL device inlining unavailable: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    return True
