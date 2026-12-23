# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Host-only cross-check of the Cake DDTree round's workspace sizes against
the generated kernels.

``flashinfer.cake_ddtree_round`` spells the cross-CTA scratch of the draft and
the verify (``_SCRATCH``: float32 partial sums, tile counters, attention
partial outputs and row statistics), the barrier words (``DRAFT_BAR``,
``VERIFY_BAR``) and the draft's top-k partials per CTA.  These tests read every
store, atomic and reduction the kernel sources form on those buffers, bound
its index by interval evaluation over the source's loop bounds, thread ranges
and guards, and require the bound tensor to end exactly where the last write
ends.  A regenerated kernel whose tiling or barrier count changes fails here,
before it writes out of bounds on a device.  This is a drift check of the
generated text, not a proof: loads whose index depends on device data (the
attention merge reads up to the run-time split count) are not bounded.

The phase buffers the bindings encode as TMA descriptors are checked against
the extents each binding requires.  The other phase buffers are indexed
through raw pointers whose row bounds hang on correlated guards; interval
evaluation does not bound them tightly, so they are not asserted here."""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass
from unittest import mock

import pytest
import torch

from flashinfer import cake_ddtree_round as host

pytestmark = pytest.mark.cpu_only

TARGETS = ("sm_110a", "sm_120a", "sm_121a")
CAPABILITY = {"sm_110a": (11, 0), "sm_120a": (12, 0), "sm_121a": (12, 1)}
CUDA_ARCH = {"sm_110a": 1100, "sm_120a": 1200, "sm_121a": 1210}
# The workspace each stage's kernel indexes with build-time constants.
SCRATCH = {
    "draft": ("partials", "counters", "o_part", "ml_part", "tk_partials", "bar"),
    "verify": ("partials", "counters", "o_part", "ml_part", "bar"),
}
INF = math.inf
UNKNOWN = (-INF, INF)

_SIZES = {
    "char": 1, "int8_t": 1, "uint8_t": 1, "unsigned char": 1, "void": 1, "__half": 2,
    "__nv_bfloat16": 2, "int16_t": 2, "uint16_t": 2, "float": 4, "int": 4, "unsigned": 4,
    "unsigned int": 4, "int32_t": 4, "uint32_t": 4, "__half2": 4, "__nv_bfloat162": 4,
    "double": 8, "long long": 8, "unsigned long long": 8, "int64_t": 8, "uint64_t": 8,
    "float2": 8, "int2": 8, "uint2": 8, "float4": 16, "int4": 16, "uint4": 16,
}  # fmt: skip


def _size(ctype: str) -> int | None:
    ctype = re.sub(r"\b(const|volatile|__restrict__)\b", " ", ctype)
    return _SIZES.get(" ".join(ctype.split()))


# --- interval evaluation of C integer expressions ------------------------------

_TOKEN = re.compile(
    r"\s*(?:(?P<num>0[xX][0-9a-fA-F]+|\d+)[uUlL]*\b|(?P<id>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
    r"|(?P<op><<|>>|<=|>=|==|!=|&&|\|\||[-+*/%()<>?:!&|^~\[\],]))"
)
_LEVELS = (
    ("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="), ("<", ">", "<=", ">="),
    ("<<", ">>"), ("+", "-"), ("*", "/", "%"),
)  # fmt: skip
_CAST_WORDS = {
    "int",
    "unsigned",
    "uint32_t",
    "int32_t",
    "int64_t",
    "uint64_t",
    "long",
    "const",
}


def _mul(a, b):
    p = [0 if x == 0 or y == 0 else x * y for x in a for y in b]
    return (min(p), max(p))


def _div(a, c):
    def one(v):
        if v in (INF, -INF):
            return v
        return v // c if v >= 0 else -((-v) // c)

    return (one(a[0]), one(a[1]))


def _binary(op, a, b):
    const = b[0] == b[1] and b[0] not in (INF, -INF)
    if op == "+":
        return (a[0] + b[0], a[1] + b[1])
    if op == "-":
        return (a[0] - b[1], a[1] - b[0])
    if op == "*":
        return _mul(a, b)
    if op == "/" and const and b[0] > 0:
        return _div(a, b[0])
    if op == "%" and const and b[0] > 0:
        if a[0] >= 0:
            return a if a[1] < b[0] else (0, b[0] - 1)
        return (1 - b[0], b[0] - 1)
    if op == "&" and const and b[0] >= 0 and a[0] >= 0:
        return (0, min(a[1], b[0]))
    if op == "<<" and const and 0 <= b[0] < 63:
        return _mul(a, (2 ** b[0], 2 ** b[0]))
    if op == ">>" and const and 0 <= b[0] < 63:
        return _div(a, 2 ** b[0])
    if op in ("<", ">", "<=", ">=", "==", "!=", "&&", "||"):
        return (0, 1)
    return UNKNOWN


class _Expr:
    """A recursive-descent interval evaluator: unknown names, calls and
    loads are unbounded; ``c ? a : b`` joins its arms."""

    def __init__(self, tokens, env):
        self.t, self.i, self.env = tokens, 0, env

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else ("end", None)

    def take(self, op=None):
        tok = self.peek()
        if op is not None and tok != ("op", op):
            raise SyntaxError(f"expected {op}, got {tok}")
        self.i += 1
        return tok

    def expr(self):
        c = self.level(0)
        if self.peek() != ("op", "?"):
            return c
        self.take()
        a = self.expr()
        self.take(":")
        b = self.expr()
        return (min(a[0], b[0]), max(a[1], b[1]))

    def level(self, n):
        if n == len(_LEVELS):
            return self.unary()
        a = self.level(n + 1)
        while self.peek()[0] == "op" and self.peek()[1] in _LEVELS[n]:
            op = self.take()[1]
            a = _binary(op, a, self.level(n + 1))
        return a

    def unary(self):
        tok = self.peek()
        if tok == ("op", "-"):
            self.take()
            lo, hi = self.unary()
            return (-hi, -lo)
        if tok == ("op", "+"):
            self.take()
            return self.unary()
        if tok in (("op", "!"), ("op", "~")):
            self.take()
            self.unary()
            return (0, 1) if tok[1] == "!" else UNKNOWN
        if (
            tok == ("op", "(")
            and self.peek(1)[0] == "id"
            and self.peek(1)[1] in _CAST_WORDS
        ):
            j = 1
            while self.peek(j)[0] == "id" and self.peek(j)[1] in _CAST_WORDS:
                j += 1
            if self.peek(j) == ("op", ")"):  # a C cast
                self.i += j + 1
                return self.unary()
        return self.primary()

    def primary(self):
        tok = self.take()
        if tok[0] == "num":
            return (tok[1], tok[1])
        if tok == ("op", "("):
            v = self.expr()
            self.take(")")
            return v
        if tok[0] != "id":
            raise SyntaxError(f"unexpected {tok}")
        name = tok[1]
        if name in ("static_cast", "reinterpret_cast"):
            self.take("<")
            while self.take() != ("op", ">"):
                pass
            self.take("(")
            v = self.expr()
            self.take(")")
            return v
        if self.peek() == ("op", "("):
            self.take()
            args = []
            while self.peek() != ("op", ")"):
                args.append(self.expr())
                if self.peek() == ("op", ","):
                    self.take()
            self.take(")")
            if name == "make_warp_uniform" and len(args) == 1:
                return args[0]
            return UNKNOWN
        if self.peek() == ("op", "["):
            self.take()
            self.expr()
            self.take("]")
            return UNKNOWN
        return self.env.get(name, UNKNOWN)


def _eval(text: str, env) -> tuple[float, float]:
    tokens, pos, text = [], 0, text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            return UNKNOWN
        pos = m.end()
        if m.group("num"):
            tokens.append(("num", int(m.group("num"), 0)))
        elif m.group("id"):
            tokens.append(("id", m.group("id")))
        else:
            tokens.append(("op", m.group("op")))
    if not tokens:
        return UNKNOWN
    parser = _Expr(tokens, env)
    try:
        value = parser.expr()
    except (SyntaxError, TypeError):
        return UNKNOWN
    return value if parser.i == len(tokens) else UNKNOWN


# --- the kernel source -----------------------------------------------------------


def _target_lines(text: str, target: str) -> list[tuple[int, str]]:
    """The lines compiled for ``target`` with their numbers: the
    ``#if __CUDA_ARCH__ == N`` branches resolved, comments removed."""
    arch = CUDA_ARCH[target]
    text = re.sub(
        r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S
    )
    out, stack = [], []  # stack: [is an architecture condition, branch taken]
    for no, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if m := re.match(r"#\s*if\s+(.*)$", s):
            arch_cond = re.fullmatch(r"__CUDA_ARCH__\s*==\s*(\d+)", m.group(1).strip())
            assert arch_cond or "__CUDA_ARCH__" not in s, (
                f"line {no}: unsupported {s!r}"
            )
            stack.append(
                [bool(arch_cond), not arch_cond or int(arch_cond.group(1)) == arch]
            )
        elif re.match(r"#\s*(ifdef|ifndef)\b", s):
            stack.append([False, True])
        elif re.match(r"#\s*elif\b", s):
            assert not stack[-1][0], f"line {no}: #elif on an architecture condition"
        elif re.match(r"#\s*else\b", s):
            if stack[-1][0]:
                stack[-1][1] = not stack[-1][1]
        elif re.match(r"#\s*endif\b", s):
            stack.pop()
        elif all(taken for _, taken in stack):
            out.append((no, re.sub(r"//.*$", "", line)))
    return out


def _split_args(text: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return [*out, cur.strip()] if cur.strip() else out


def _pointer_params(signature: str) -> dict[str, int]:
    """Pointer parameters of a signature and their element sizes."""
    out = {}
    for param in _split_args(signature):
        m = re.fullmatch(
            r"(?:const\s+)?([\w ]+?)\s*\*\s*(?:const\s+)?(?:__restrict__\s+)?(\w+)",
            param,
        )
        if m:
            out[m.group(2)] = _size(m.group(1)) or 1
    return out


def _delimits(code: str, i: int) -> bool:
    """Whether ``code[i]``, outside brackets, ends an index expression: a
    comma, a semicolon, ``?``, ``:`` (not ``::``) or an assignment."""
    ch, nxt, prev = code[i], code[i + 1 : i + 2], code[i - 1 : i]
    if ch in ",;?":
        return True
    if ch == ":":
        return nxt != ":"
    return ch == "=" and nxt != "=" and prev not in "<>=!"


def _expr_end(code: str, start: int) -> int:
    depth, i = 0, start
    while i < len(code):
        ch = code[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and _delimits(code, i):
            break
        i += 1
    return i


def _access_bytes(line: str, elem: int) -> int:
    """Bytes one access of the statement moves: a vector or scalar PTX
    load, store, atomic or reduction, or a vector-typed C++ access."""
    sizes = [
        int(n) * int(b) // 8 for n, b in re.findall(r"\.v(\d)\.[bfus](\d+)\b", line)
    ]
    sizes += [
        int(b) // 8
        for b in re.findall(r"\b(?:ld|st|atom|red)(?:\.\w+)*?\.[bfus](\d+)\b", line)
    ]
    sizes += [_SIZES[t] for t in re.findall(r"reinterpret_cast<\s*(?:const\s+)?(float[24]|u?int[24]|__half2|__nv_bfloat162)\s*\*", line)]  # fmt: skip
    return max(sizes, default=elem)


@dataclass(frozen=True)
class _Access:
    line: int
    index: str
    end: float  # one past the last byte the access may touch
    write: bool


_DECL = re.compile(r"^\s*(?:const\s+)?(?:unsigned int|unsigned|int|uint32_t|int32_t|int64_t)\s+(\w+)\s*=\s*(.+);\s*$")  # fmt: skip
_FOR = re.compile(r"\bfor\s*\(\s*(?:unsigned int|unsigned|int|uint32_t)\s+(\w+)\s*=\s*([^;]+);\s*\1\s*(<=|<|>=|>)\s*([^;]+);")  # fmt: skip
_ASSIGN = re.compile(r"^\s*(\w+)\s*([-+*/%]?=)\s*([^=].*);\s*$")
_ALIAS = re.compile(r"^\s*(?:const\s+)?(?:auto|[\w ]+?\s*\*)\s*(?:const\s+)?(?:__restrict__\s+)?(\w+)\s*=\s*(.+);\s*$")  # fmt: skip
_GUARD = re.compile(r"\bif\s*\((.*)\)\s*\{\s*$")
_STORE_ASM = re.compile(r"\b(?:st|red|atom)\.")


def _kernel_accesses(text: str, target: str, kernel: str, block: int, grid: int, names):
    """Every access the kernel forms on each of ``names`` (pointer
    parameters), directly, through a cast or a local alias, or through a
    device-function parameter bound to it at every call site; and every use
    of those pointers that is none of these."""
    lines = _target_lines(text, target)
    joined = "\n".join(line for _, line in lines)
    signatures, starts = {}, {}
    for m in re.finditer(r"(?:__device__|__global__)[^;{]*?\b(\w+)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*\{", joined):  # fmt: skip
        signatures[m.group(1)] = m.group(2)
        starts[joined.count("\n", 0, m.start(1))] = m.group(1)
    missing = set(names) - set(_pointer_params(signatures[kernel]))
    assert not missing, f"{kernel} takes no pointer {sorted(missing)}"
    bound = {}  # device function -> {parameter: buffer}
    for fn, signature in signatures.items():
        if fn == kernel:
            continue
        pnames = [re.split(r"[\s*&]+", p)[-1] for p in _split_args(signature)]
        seen: dict[str, set] = {}
        for call in re.finditer(rf"(?<![\w.]){fn}\s*\(", joined):
            if (
                "__device__"
                in joined[joined.rfind("\n", 0, call.start()) + 1 : call.start()]
            ):
                continue
            end, depth = call.end(), 1
            while depth:
                depth += {"(": 1, ")": -1}.get(joined[end], 0)
                end += 1
            for k, arg in enumerate(_split_args(joined[call.end() : end - 1])):
                core = re.sub(r"^reinterpret_cast<[^<>]*>\s*\((\w+)\)$", r"\1", arg)
                if core in names and k < len(pnames):
                    seen.setdefault(pnames[k], set()).add(core)
        bound[fn] = {p: next(iter(b)) for p, b in seen.items() if len(b) == 1}
    accesses = {n: [] for n in names}
    escapes = {n: [] for n in names}
    builtins = {
        "threadIdx.x": (0, block - 1), "blockIdx.x": (0, grid - 1),
        "gridDim.x": (grid, grid), "blockDim.x": (block, block),
    }  # fmt: skip
    func, env, parents, ptrs, guards, depth, asm = None, {}, {}, {}, [], 0, ""
    for row, (no, raw) in enumerate(lines):
        code = re.sub(r'"(?:\\.|[^"\\])*"', '""', raw)  # string literals dropped
        # An inline-assembly statement spans lines: its instruction text
        # (the access width, store or load) belongs to its operand lines.
        asm = (asm + " " + raw) if asm else (raw if re.search(r"\basm\b", code) else "")
        stmt = asm or raw
        if code.rstrip().endswith(";"):
            asm = ""
        if row in starts:
            func = starts[row]
            env, parents, guards = dict(builtins), {}, []
            elems = _pointer_params(signatures[func])
            pairs = {n: n for n in names} if func == kernel else bound.get(func, {})
            ptrs = {p: (buf, (0, 0), elems.get(p, 1)) for p, buf in pairs.items()}
            continue
        if func is None:
            continue
        if m := _FOR.search(code):
            var, first, op, last = m.groups()
            a, b = _eval(first, env), _eval(last, env)
            if op in ("<", "<="):
                env[var] = (max(a[0], 0) if a[0] > -INF else 0, b[1] - (op == "<"))
            else:
                env[var] = (b[0] + (op == ">"), a[1])
        elif m := _DECL.match(code):
            env[m.group(1)] = _eval(m.group(2), env)
            if p := re.fullmatch(r"(?:make_warp_uniform\()?\s*(\w+)\s*/\s*(\d+)\s*\)?", m.group(2).strip()):  # fmt: skip
                parents[m.group(1)] = (p.group(1), int(p.group(2)))
        elif (m := _ALIAS.match(code)) and not _ASSIGN.match(code):
            name, rhs = m.groups()
            a = re.fullmatch(r"(?:reinterpret_cast<\s*(?:const\s+)?([\w ]+?)\s*\*\s*>\s*\(\s*(\w+)\s*\)|(\w+))\s*(?:\+\s*(.+))?", rhs.strip())  # fmt: skip
            src = a and (a.group(2) or a.group(3))
            if src in ptrs:
                buf, off, elem = ptrs[src]
                step = (_size(a.group(1)) or elem) if a.group(1) else elem
                idx = _eval(a.group(4), env) if a.group(4) else (0, 0)
                ptrs[name] = (
                    buf,
                    (off[0] + idx[0] * step, off[1] + idx[1] * step),
                    step,
                )
        elif (m := _ASSIGN.match(code)) and m.group(1) in env:
            name, op, rhs = m.groups()
            new = _eval(rhs if op == "=" else f"{name} {op[0]} ({rhs})", env)
            old = env[name]
            if op != "=" or re.search(rf"\b{name}\b", rhs):  # grows in a loop: widen
                env[name] = (old[0] if new[0] >= old[0] else -INF, old[1] if new[1] <= old[1] else INF)  # fmt: skip
            else:
                env[name] = (min(old[0], new[0]), max(old[1], new[1]))
        calls = [fn for fn in bound if re.search(rf"(?<![\w.]){fn}\s*\(", code)]
        for name, (buf, off, elem0) in list(ptrs.items()):
            for mm in re.finditer(rf"(?<![\w.]){name}\b", code):
                pre, end, elem = code[: mm.start()], mm.end(), elem0
                cast = re.search(
                    r"reinterpret_cast<\s*(?:const\s+)?([\w ]+?)\s*\*\s*>\s*\(\s*$", pre
                )
                if cast and code[end:].lstrip().startswith(")"):
                    elem = _size(cast.group(1)) or elem0
                    pre = pre[: cast.start()]
                    end += code[end:].index(")") + 1
                rest = code[end:].lstrip()
                start = len(code) - len(rest) + 1
                if rest.startswith("["):
                    stop = _expr_end(code, start)
                    width = elem
                    write = bool(
                        re.match(r"\]\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)", code[stop:])
                    ) or (pre.rstrip().endswith("&") and bool(_STORE_ASM.search(stmt)))
                elif rest.startswith("+") and rest[1:2] not in "+=":
                    stop = _expr_end(code, start)
                    width = _access_bytes(stmt, elem)
                    store = re.search(r"\*\s*(?:reinterpret_cast<[^<>]*>\s*)?\(\s*$", pre) and re.match(r"\s*\)\s*=(?!=)", code[stop:])  # fmt: skip
                    write = bool(store or _STORE_ASM.search(stmt))
                elif re.search(r'(?:""\(|__isGlobal\()\s*$', pre) or (
                    (alias := _ALIAS.match(code))
                    and (pre.rstrip().endswith("=") or alias.group(1) == name)
                ):
                    continue  # the pointer's register hint, or a tracked alias
                elif any(name in bound[fn].values() for fn in calls):
                    continue  # read through the device function's parameter
                else:
                    escapes[buf].append((no, raw.strip()))
                    continue
                idx = _eval(code[start:stop], env)
                hi = off[1] + idx[1] * elem + width
                accesses[buf].append(_Access(no, code[start:stop].strip(), hi, write))
        for ch in code:
            if ch == "{":
                depth += 1
            elif ch == "}":
                while guards and guards[-1][0] >= depth:
                    _, var, old = guards.pop()
                    env[var] = old
                depth -= 1
        if g := _GUARD.search(code):
            for term in g.group(1).split("&&"):
                c = re.fullmatch(r"\s*\(?\s*(\w+)\s*(<|<=|==)\s*(.+?)\s*\)?\s*", term)
                if not c or c.group(1) not in env or "|" in term:
                    continue
                bound_v = _eval(c.group(3), env)
                if bound_v[1] == INF:
                    continue
                var = c.group(1)
                hi = bound_v[1] - 1 if c.group(2) == "<" else bound_v[1]
                lo = bound_v[0] if c.group(2) == "==" else env[var][0]
                narrowed = [(var, lo, hi)]
                if var in parents:  # warp = tid / 32 narrows tid too
                    src, k = parents[var]
                    narrowed.append((src, lo * k, hi * k + k - 1))
                for v, lo_v, hi_v in narrowed:
                    if v in env:
                        old = env[v]
                        guards.append((depth, v, old))
                        env[v] = (max(old[0], lo_v), min(old[1], hi_v))
    return accesses, escapes


@functools.cache
def _analysis(program, target: str, grid: int, names: tuple[str, ...]):
    (path,) = [p for p in program.source_paths() if p.name.endswith("_kernel.cu")]
    return _kernel_accesses(path.read_text(), target, program.kernel, program.block[0], grid, names)  # fmt: skip


def _bind(target: str, n_tree: int, sm_count: int):
    """The four launches ``prepare`` binds on ``target`` (meta tensors, no
    device): their programs and their bound arguments by name."""
    patches = (
        mock.patch.object(host, "_capability", lambda _i: CAPABILITY[target]),
        mock.patch.object(host, "_sm_count", lambda _i: sm_count),
        mock.patch.object(host, "_index", lambda _d: 0),
        mock.patch.object(host, "_check", lambda *a, **k: None),
        mock.patch.object(host, "_entry", lambda program, target: None),
    )
    for patch in patches:
        patch.start()
    try:

        def meta(spec):
            return {
                k: torch.empty(s, dtype=d, device="meta") for k, (s, d) in spec.items()
            }

        capacity, vocab = 9216, 248320
        rnd = host.prepare(
            meta(host.draft_spec(vocab, capacity)),
            meta(host.base_spec(vocab, capacity)),
            meta(host.codebook_spec()),
            meta(host.state_spec(capacity)),
            meta(host.workspace_spec(n_tree, sm_count, target)),
            n_tree=n_tree,
            vocab=vocab,
            mask_token=248070,
        )
    finally:
        for patch in patches:
            patch.stop()
    return {
        stage: (
            launch.program,
            dict(zip(host._PARAMS[stage], launch.args, strict=False)),
            launch.args[-3],
        )  # fmt: skip
        for stage, launch in rnd._launches.items()
    }


def _written(target: str, n_tree: int, sm_count: int):
    """(stage, buffer) -> (bytes bound, end of the last write) on ``target``."""
    out = {}
    for stage, (program, args, grid) in _bind(target, n_tree, sm_count).items():
        if stage not in SCRATCH:
            continue
        names = SCRATCH[stage]
        accesses, escapes = _analysis(program, target, grid, names)
        for name in names:
            where = f"{program.name} {target} {name}"
            assert not escapes[name], f"{where}: uses not analyzed {escapes[name][:3]}"
            writes = [a for a in accesses[name] if a.write]
            assert writes, f"{where}: no write found"
            unbounded = [a for a in writes if a.end == INF]
            assert not unbounded, f"{where}: writes with no bound {unbounded[:3]}"
            t = args[name]
            out[stage, name] = (
                t.numel() * t.element_size(),
                max(a.end for a in writes),
            )
    return out


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("sm_count", [48, 170])
def test_workspace_ends_where_the_kernel_writes_end(target, sm_count):
    """Each scratch buffer, the barrier words and the top-k partials end
    exactly where the last write of the kernel ends.  The host sizes a
    buffer once for both tree sizes when the larger tree's write is the
    larger (the verify's counters); then the smaller tree's write ends
    inside it."""
    found = {n: _written(target, n, sm_count) for n in host.TREE_SIZES}
    for n in host.TREE_SIZES:
        (other,) = set(host.TREE_SIZES) - {n}
        for key, (size, end) in found[n].items():
            assert end <= size, (target, n, key, size, end)
            shared = size == found[other][key][0] == found[other][key][1]
            assert end == size or (shared and end < size), (target, n, key, size, end)


def test_the_barrier_and_counter_words():
    """The documented counts, spelled out: 17 barrier sites per draft layer
    and 2 more, 8 per base layer and 1 more; the largest tile counter of the
    draft and the verify + 1."""
    assert host.DRAFT_BAR == 17 * host.DRAFT_LAYERS + 2 == 87
    assert host.VERIFY_BAR == 8 * host.BASE_LAYERS + 1 == 513
    for target in TARGETS:
        words = {
            (stage, n): end // 4
            for n in host.TREE_SIZES
            for (stage, name), (_, end) in _written(target, n, 48).items()
            if name == "counters"
        }
        plan = host._SCRATCH[target]
        assert words["draft", 32] == words["draft", 64] == plan["draft_counters"]
        assert max(words["verify", 32], words["verify", 64]) == plan["verify_counters"]


def _tma_requirements(program):
    """Each TMA descriptor of ``program``'s binding: the tensor it encodes,
    its least rank and the trailing extents it requires (``-k -> value``)."""
    (path,) = [p for p in program.source_paths() if p.name.endswith("_binding.cu")]
    text = path.read_text()
    encoders = {
        m.group(1): m.group(2)
        for m in re.finditer(
            r"^CUtensorMap EncodeTma_(\w+)\(const TensorView& t\) \{\n(.*?)^\}",
            text,
            re.S | re.M,
        )
    }
    out = []
    for desc, name in re.findall(r"= EncodeTma_(\w+)\(a_(\w+)\);", text):
        body = encoders[desc]
        rank = int(re.search(r"t\.ndim\(\) >= (\d+)", body).group(1))
        extents = {
            -int(k): int(v)
            for k, v in re.findall(r"TVM_FFI_CHECK\(\(d(\d+) == (\d+)LL\)", body)
        }
        out.append((desc, name, rank, extents))
    return out


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n_tree", host.TREE_SIZES)
def test_tma_extents_match_the_host_shapes(target, n_tree):
    """The tensors the bindings encode as TMA descriptors (the weights and
    the draft's and verify's phase buffers) have the extents the generated
    binding requires, as the host's specifications and workspace give them."""
    for stage, (program, args, _) in _bind(target, n_tree, 48).items():
        descriptors = _tma_requirements(program)
        if stage in SCRATCH:
            assert len(descriptors) >= 20, (stage, program.name, len(descriptors))
        for desc, name, rank, extents in descriptors:
            t = args[name]
            assert t.dim() >= rank, (program.name, desc, name, tuple(t.shape))
            for axis, value in extents.items():
                assert t.shape[axis] == value, (
                    program.name,
                    desc,
                    name,
                    axis,
                    tuple(t.shape),
                    value,
                )
