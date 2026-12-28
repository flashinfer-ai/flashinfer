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

"""Ranked PrimsTS chain offers keyed by prepared workload bands.

The package stores a single shortlists list. Each entry has a named key
and ordered offers, whose stage blocks may inherit a named template and store
only their overrides. The first legal offer is the cold default, and the
autotuner profiles every legal K1 x K2 pairing of a band's offers for the exact
workload before capture.
Page sizes share offers and winners. Each offer binds its launch geometry to
the actual page table and workspace.
"""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from contextvars import ContextVar
import json
from functools import lru_cache
from importlib import resources
from typing import Tuple, get_type_hints

from .attn_score_config import (
    AttnScoreArchitectures,
    AttnScoreBindingEnvelope,
    is_sm100_family,
    score_config_dict,
)
from .attn_score_tactics import AttnScoreTactic

# NOTE: Do NOT add global constants here.


@dataclasses.dataclass(frozen=True, kw_only=True)
class OfflineKey:
    """The exact scoring ABI used in launch fixtures and winner keys."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Shortlist architecture family; device compilation keeps its exact target.
    arch: str
    # FP8 query/key head dimension.
    head_dim: int
    # Named reduction contract used by the scorer.
    math_mode: str
    # Indexer heads reduced into one score per query/key position.
    num_heads: int
    # Scorer kind identifying the candidate kernel family.
    scorer: str
    # Requested selection count per query row.
    top_k: int

    def __post_init__(self):
        if self.scorer != "candidate":
            raise ValueError(f"unknown attention-score scorer {self.scorer!r}")
        if type(self.top_k) is not int or self.top_k <= 0:
            raise ValueError("shortlist top_k must be a positive integer")

    def as_tuple(self) -> Tuple[object, ...]:
        return (
            self.scorer,
            self.num_heads,
            self.head_dim,
            self.math_mode,
            self.arch,
            self.top_k,
        )


def candidate_shortlist_key(*, num_heads, head_dim, math_mode, arch, top_k):
    """The candidate lookup identity shared by planning and provenance."""
    return OfflineKey(
        scorer="candidate",
        num_heads=num_heads,
        head_dim=head_dim,
        math_mode=math_mode,
        arch=arch,
        top_k=top_k,
    )


SHORTLIST_FIELDS = {
    "decode": {
        "k2_candidate": ("tile_q", "tile_kv", "kv_per_work_item"),
        "k1_sample": ("implementation", "proposal", "allow_serial_accumulator"),
    },
    "prefill": {
        "k2_candidate": (
            "tile_q",
            "tile_kv",
            "kv_per_work_item",
            "tmem_ld_wait",
            "skip_popc",
            "epi_wg_kv",
            "epi_wg_q",
            "store_warpgroup",
        ),
    },
}


@dataclasses.dataclass(frozen=True, order=True, kw_only=True)
class ShortlistKey:
    """Serving bands in the public wrapper's units.

    max_keys is compressed-key capacity and max_chunk_size is total query
    rows. next_n divides decode into single-row and MTP bindings. Contiguous
    prefill uses the single-request band. Page size affects binding only.
    """

    phase: str
    arch: str
    qkv_dtype: str
    logits_dtype: str
    num_heads: int
    head_dim: int
    math_mode: str
    next_n: str
    max_keys: str
    max_chunk_size: str
    uniform_query_weight: bool = False


def shortlist_key_dict(key: ShortlistKey) -> dict[str, object]:
    """Serialize a ShortlistKey, omitting the default uniform_query_weight=False ABI."""
    return score_config_dict(key)


def _row_bands():
    """Row bands in increasing order, indexed by shortlist_row_band."""
    return ("1", "<=SMs", "<=2xSMs", "more")


def serving_key(
    arch,
    num_heads,
    head_dim,
    max_keys,
    *,
    rows,
    sms,
    top_k,
    math_mode,
    next_n=None,
    qkv_dtype="fp8",
    logits_dtype="fp32",
    uniform_query_weight=False,
    allow_outside=False,
):
    """Map a prepared binding to a shortlist band."""
    bound = AttnScoreBindingEnvelope
    prefill = next_n is None
    try:
        bound.validate_context(max_keys)
    except ValueError:
        if allow_outside:
            return None
        raise
    if (
        arch not in (*AttnScoreArchitectures.targets, "sm_100a")
        or (qkv_dtype, logits_dtype, head_dim) != ("fp8", "fp32", 128)
        or num_heads not in (4, 8, 32, 64)
        or not 0 < top_k <= 2048
        or rows < 1
        or (
            rows > bound.prefill_query_rows
            if prefill
            else not 1 <= next_n <= bound.decode_query_rows
            or rows % next_n
            or rows // next_n > bound.decode_batch
        )
    ):
        if allow_outside:
            return None
        raise ValueError("binding is outside the FP8/FP32 serving envelope")

    row_band = 0 if rows == 1 else 1 if rows <= sms else 2 if rows <= 2 * sms else 3
    return ShortlistKey(
        phase="prefill" if prefill else "decode",
        arch="sm_100f" if is_sm100_family(arch) or arch == "sm_100a" else arch,
        qkv_dtype=qkv_dtype,
        logits_dtype=logits_dtype,
        num_heads=num_heads,
        head_dim=head_dim,
        math_mode=math_mode,
        next_n="1" if prefill or next_n == 1 else ">1",
        max_keys=next(b for b, limit in _max_keys_bands() if max_keys <= limit),
        max_chunk_size=_row_bands()[row_band],
        uniform_query_weight=bool(uniform_query_weight),
    )


def _max_keys_bands():
    """Context bands in increasing order, each with its inclusive key limit."""
    return (*((f"<={k}K", k * 1024) for k in (2, 8, 32, 128)), (">128K", 1 << 62))


def expand_templates(document):
    """Return the table with every stage block's template resolved.

    ``templates`` maps a name to a partial stage block. A tactic's k1_sample or
    k2_candidate block may name one with ``_template`` and store only the
    fields it overrides; a template may name another template.
    """
    templates = document.get("templates", {})
    if not isinstance(templates, dict) or not all(
        isinstance(value, dict) for value in templates.values()
    ):
        raise ValueError("shortlist templates must map names to objects")

    def resolve(block, stack=()):
        if not isinstance(block, dict) or "_template" not in block:
            return block
        name = block["_template"]
        if not isinstance(name, str) or name not in templates:
            raise ValueError(f"unknown shortlist template {name!r}")
        if name in stack:
            raise ValueError(f"shortlist template cycle: {' -> '.join((*stack, name))}")
        inherited = resolve(templates[name], (*stack, name))
        return {**inherited, **{k: v for k, v in block.items() if k != "_template"}}

    plain = {k: v for k, v in document.items() if k != "templates"}
    entries = plain.get("shortlists")
    if not isinstance(entries, list):
        return plain
    expanded = []
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("tactics"), list):
            tactics = [
                {stage: resolve(block) for stage, block in tactic.items()}
                if isinstance(tactic, dict)
                else tactic
                for tactic in entry["tactics"]
            ]
            entry = dict(entry, tactics=tactics)
        expanded.append(entry)
    return dict(plain, shortlists=expanded)


def parse_shortlists(document):
    """Validate stored offers, including the decode-only `inline_meta` choice."""
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        GATHER_DEPTH_REMOVED,
        SamplerTactic,
    )

    allowed = {"shortlists", "templates", "_comment"}
    if unknown := document.keys() - allowed:
        raise ValueError(f"unsupported shortlist fields: {sorted(unknown)}")
    document = expand_templates(document)
    if not isinstance(entries := document.get("shortlists"), list):
        raise ValueError("shortlists must be a list")

    key_types = get_type_hints(ShortlistKey)
    required_key_fields = key_types.keys() - {"uniform_query_weight"}
    tactic_fields = {
        "k2_candidate": {
            field.name
            for field in dataclasses.fields(AttnScoreTactic)
            if not field.name.startswith("fallback_max_")
        },
        "k1_sample": {field.name for field in dataclasses.fields(SamplerTactic)}
        - {"backend"},
    }
    table = {}
    for entry in entries:
        if not isinstance(entry, dict) or entry.keys() != {"key", "tactics"}:
            raise ValueError("each shortlist entry must contain key and tactics")
        raw_key = entry["key"]
        if not isinstance(raw_key, dict):
            raise ValueError("shortlist key must be an object with named fields")
        if unknown := raw_key.keys() - key_types.keys():
            raise ValueError(f"unknown shortlist key fields: {sorted(unknown)}")
        if missing := required_key_fields - raw_key.keys():
            raise ValueError(f"missing shortlist key fields: {sorted(missing)}")
        for name, value in raw_key.items():
            expected = key_types[name]
            if type(value) is not expected:
                raise ValueError(f"shortlist key {name} must be {expected.__name__}")
        key = ShortlistKey(**raw_key)
        if key in table:
            raise ValueError(f"duplicate shortlist key {key}")
        if key.phase not in ("prefill", "decode"):
            raise ValueError(f"invalid shortlist key phase {key.phase!r}")
        tactics = entry["tactics"]
        if not isinstance(tactics, list) or not tactics:
            raise ValueError(f"{raw_key}: tactics must be a nonempty list")
        for tactic in tactics:
            if not isinstance(tactic, dict):
                raise ValueError(f"{raw_key}: tactic must be an object")
            if renamed := tactic.keys() & {"sampler", "k2"}:
                raise ValueError(
                    f"{raw_key}: {sorted(renamed)} are not tactic blocks; use "
                    "k1_sample and k2_candidate"
                )
            if unknown := tactic.keys() - {"route", "inline_meta", *tactic_fields}:
                raise ValueError(f"{raw_key}: unknown tactic fields {sorted(unknown)}")
            if tactic.get("route") not in ("auto", "sampled"):
                raise ValueError(f"{raw_key}: invalid tactic route")
            if "inline_meta" in tactic and (
                key.phase != "decode" or tactic["inline_meta"] is not False
            ):
                raise ValueError(
                    f"{raw_key}: only decode offers can store inline_meta=false"
                )
            for stage, allowed in tactic_fields.items():
                options = tactic.get(stage, {})
                if not isinstance(options, dict):
                    raise ValueError(f"{raw_key}: {stage} must be an object")
                if stage == "k1_sample" and "gather_depth" in options:
                    raise ValueError(f"{raw_key}: {GATHER_DEPTH_REMOVED}")
                if stage == "k2_candidate" and "inline_balanced" in options:
                    raise ValueError(
                        f"{raw_key}: use top-level inline_meta=false instead of "
                        "k2_candidate.inline_balanced"
                    )
                if unknown := options.keys() - allowed:
                    raise ValueError(
                        f"{raw_key}: unknown {stage} fields {sorted(unknown)}"
                    )
        table[key] = tuple(tactics)
    return table


def resolved_kernel_names(
    *, k1=None, k2=None, metadata=None, launches=(), activities=None
):
    """Report compiled symbols or the variant exposed by the bound kernel."""
    observed = (activities or {}).get("summary", {}).get("kernels", ())
    names = {}
    for stage, variant in (("K1", k1), ("K2", k2), ("METADATA", metadata)):
        symbols = [item["name"] for item in observed if item["stage"] == stage]
        for name, launch, *_ in launches:
            if name == stage and not symbols and variant is None:
                function = getattr(launch, "compiled_fn", launch)
                compiled = getattr(function, "function", function)
                symbols = list(getattr(compiled, "kernel_info", None) or ())
                variant = getattr(function, "variant_name", None)
        if symbols:
            names[stage] = symbols
        elif variant is not None:
            names[stage] = [getattr(variant, "variant_name", variant)]
    return names


def _packaged_document():
    config = resources.files(__package__).joinpath("prims_ts_attn_score_configs.json")
    return json.loads(config.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _shortlists():
    return parse_shortlists(_packaged_document())


_PROBE_TABLE = ContextVar("prims_ts_probe_table", default=None)


@contextmanager
def use_probe_table(table):
    """Scope a tuner probe to this context without replacing packaged offers."""
    token = _PROBE_TABLE.set(table)
    try:
        yield
    finally:
        _PROBE_TABLE.reset(token)


def offer_key(record):
    """Key the stored choices, including any explicit METADATA selection."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


# Offer fields of each chain stage: the K1 sampler with its route, and the K2
# scorer with its METADATA choice.
SAMPLER_FIELDS = ("route", "k1_sample")
SCORER_FIELDS = ("k2_candidate", "inline_meta")


def append_variants(offers, sources, variant):
    """``offers``, then ``variant(source)`` for each source it does not list yet."""
    seen = {offer_key(offer) for offer in offers}
    added = []
    for source in sources:
        offer = variant(source)
        if (key := offer_key(offer)) not in seen:
            seen.add(key)
            added.append(offer)
    return (*offers, *added)


def chain_product(tactics, *, fallback=()):
    """Return the stored tactics, then every K1 x K2 pairing they do not list.

    Each K1 block, with its route, meets each K2 block and its METADATA choice,
    so autotune profiles every stage combination. Stored tactics keep their
    order and duplicates so tactic indices into the table hold. Binding rejects
    pairings a shape cannot run.
    """
    stages = {SAMPLER_FIELDS: {}, SCORER_FIELDS: {}}
    offers = list(append_variants(tactics, fallback, lambda tactic: tactic))
    seen = {offer_key(tactic) for tactic in offers}
    for tactic in offers:
        for names, pins in stages.items():
            block = {name: tactic[name] for name in names if name in tactic}
            pins.setdefault(offer_key(block), block)
    samplers, candidates = (pins.values() for pins in stages.values())
    for k1 in samplers:
        for k2 in candidates:
            tactic = {**k1, **k2}
            if (key := offer_key(tactic)) not in seen:
                seen.add(key)
                offers.append(tactic)
    return tuple(offers)


def _lookup_band(band, table):
    offers = table.get(band)
    if offers is None and band.math_mode != "relu_fast":
        offers = table.get(dataclasses.replace(band, math_mode="relu_fast"))
    return offers


def shortlist(key, table=None, *, stored=False):
    """Return a supported band's tactics in table order; tactic 0 serves first.

    Serving offers the band's stored tactics followed by their missing K1 x K2
    pairings (``chain_product``); ``stored=True`` returns the table's tactics
    alone, as table tools rewrite them.
    When ``key.uniform_query_weight`` is True, explicit ``uniform_query_weight=True`` tactics
    for the resolved band lead (preserving their table indices) and are
    followed by the band's generic tactics promoted to ``uniform_query_weight=True``,
    so serving and autotune consider both kinds under one rule.
    A band without its own entry borrows the nearest covered band: the same
    row band at the next larger context band, then the next larger row band
    from the same context band upward, each also through its relu_fast band.
    Past the largest row band the walk continues with the next smaller one, as
    devices with fewer SMs place the same rows in larger row bands.
    Binding keeps the band's math mode, rows and context, rejects tactics it
    cannot run and resolves the remaining fields. Every band inside the
    serving envelope must resolve to a table tactic.
    """
    if table is None:
        table = _PROBE_TABLE.get()
    # Untuned targets use the planner until a serving table is available.
    if key is None or (table is None and key.arch == "sm_107a"):
        return ()
    table = _shortlists() if table is None else table
    contexts = [band for band, _ in _max_keys_bands()]
    rows = _row_bands()
    own = rows.index(key.max_chunk_size)
    for max_chunk_size in (*rows[own:], *reversed(rows[:own])):
        for max_keys in contexts[contexts.index(key.max_keys) :]:
            band = dataclasses.replace(
                key, max_keys=max_keys, max_chunk_size=max_chunk_size
            )
            offers = _lookup_band(band, table)
            if key.uniform_query_weight and (offers is None or not stored):
                generic = _lookup_band(
                    dataclasses.replace(band, uniform_query_weight=False), table
                )
                if offers is None:
                    offers = generic
                elif generic:
                    return chain_product(offers, fallback=generic)
            if offers is not None:
                return offers if stored else chain_product(offers)
    raise ValueError(f"no shortlist tactic covers {key}")
