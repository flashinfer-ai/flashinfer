"""Locality domains (dies) for the grouped GEMMs: sm_107a, and SM100 / SM103 where the driver reports two.

A Rubin GPU has two dies, each with its own memory. An SM reads its own die's memory at more than twice the bandwidth
of the other die's. Measured with bulk TMA reads of 256 KB blocks into shared memory, as the GEMMs load their weights:
one die's SMs stream 9.3 TB/s from their own memory and 3.9 TB/s from the other's; both dies at once, each from its own
memory, 18.4-18.5 TB/s (96.5% of the DRAM peak), against 13.0 TB/s from ordinary allocations, which interleave both
dies' memory at a fine grain. A die reaches its own memory's limit with about 52 SMs, so the dies' SM counts (they
differ on some GPUs) do not change it. The short batches' weight-major GEMMs are bound by the weights' DRAM traffic, so
they run faster when every SM reads weights from its own die (``schedule_die.die_schedule``):

- ``localize_weights``: the weights in the split layout ``[2, E, N / 2, ...]`` (each expert's first N / 2 rows, then
  the second halves of all experts; with their block scales), the first half in die 0's memory and the second in die
  1's, in one virtual address range (``split_empty``). Every path reads this layout (a 128-row weight tile's index is
  remapped, ``split_tile``), so a localized weight set is the only copy. Its memory is released by
  ``release_deferred`` once its tensors are gone (by the next ``split_empty`` or weight preparation on its device, or
  an explicit call outside any CUDA graph capture), not by their finalizers;
- ``sm_table``: the die of each SM, probed once per device by the latency of dependent loads from each die's memory
  after an L2 flush (one CTA per SM; its own die's memory answers in about 0.65x the time of the other's). The kernels take it as
  compile-time constants (``SmTable.mask``).

The split allocation, its placement check and release (``split_empty``, ``pointer_domain``, ``release_deferred``) and
the SM probe (``sm_die_map``) are ``flashinfer.locality_domain``'s, shared with the other kernels that place data by
die; this module adds the weights' split layout and the SM table's form the GEMMs take.

SM100 / SM103 GPUs whose driver reports two locality domains (B300: 80 and 72 SMs) take the same split layout and SM
table. There an SM's own die's memory answers in about 0.62x the time of the other's but streams no faster, so the
short batches gain nothing by die; the long batches by die save the traffic between the dies' L2 caches (energy at
the power limit; ``schedule_die.long_by_die``).

Without two locality domains (other GPUs, or an SM table that cannot be probed) the weights keep their ordinary layout
and nothing here is used. The die only orders the GEMMs' tiles: the output bits do not depend on it.
"""

from typing import NamedTuple, Optional

import torch

# sm_100a, sm_103a, sm_107a: where two locality domains are used
ARCHS = ((10, 0), (10, 3), (10, 7))
DOMAINS = 2
SM_IDS = 256  # SM ids covered by SmTable.mask (flashinfer.locality_domain.SM_ID_LIMIT)


def _ld():
    """``flashinfer.locality_domain`` (imported on first use: this package is also imported on its own)."""
    import flashinfer.locality_domain as ld

    return ld


def _index(device) -> int:
    d = torch.device(device) if device is not None else torch.device("cuda")
    return d.index if d.index is not None else torch.cuda.current_device()


def domain_count(device=None) -> int:
    """The number of locality domains of ``device`` (``flashinfer.green_ctx.get_locality_domain_count``): 2 on Rubin
    and B300, 1 when the device, driver or cuda-python (before cuda-bindings 13.4) does not expose them."""
    try:
        from flashinfer.green_ctx import get_locality_domain_count

        return int(get_locality_domain_count(torch.device("cuda", _index(device))))
    except Exception:  # noqa: BLE001 - no driver support: one domain
        return 1


def supported(device=None) -> bool:
    """Whether ``device`` is an sm_100a / sm_103a / sm_107a GPU with two locality domains."""
    try:
        idx = _index(device)
        return (
            torch.cuda.get_device_capability(idx) in ARCHS
            and domain_count(idx) == DOMAINS
        )
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------------- domain memory


def pointer_domain(ptr: int) -> int:
    """The locality domain of the memory at address ``ptr`` (``flashinfer.locality_domain.pointer_domain``): -1 for
    memory not homed on one domain (ordinary allocations), or when the attribute cannot be read."""
    return _ld().pointer_domain(ptr)


def release_deferred(device=None):
    """Release the memory of split allocations whose tensors are gone (``flashinfer.locality_domain.release_deferred``)
    on ``device`` (None: every device). Call it where no CUDA graph capture is underway on that device: it synchronizes
    the device. ``split_empty`` (``localize_weights``, ``sm_table``) and ``weights.prepare_view`` call it for their
    device first; otherwise the memory of freed localized weights stays mapped until this is called. Never raises."""
    _ld().release_deferred(device)


def split_empty(first: int, second: int, device=None) -> Optional[torch.Tensor]:
    """An uninitialized uint8 tensor of ``first + second`` bytes whose bytes [0, first) are in die 0's memory and
    [first, first + second) in die 1's, in one virtual address range (``flashinfer.locality_domain.split_empty``), or
    None where that cannot be allocated or the placement reads back otherwise. Once the last tensor over it is freed,
    queued for ``release_deferred``."""
    return _ld().split_empty(first, second, device)


def is_split(t: torch.Tensor) -> bool:
    """Whether ``t`` (a ``localize_tensor`` result) has its first half in die 0's memory and its second in die 1's."""
    n = t.numel() * t.element_size()
    if t.dim() != 4 or n == 0 or n % 2:
        return False
    p = t.data_ptr()
    return (
        pointer_domain(p) == 0
        and pointer_domain(p + n // 2 - 1) == 0
        and pointer_domain(p + n // 2) == 1
        and pointer_domain(p + n - 1) == 1
    )


# ------------------------------------------------------------------------------------------- SM table


class SmTable(NamedTuple):
    """The die of each SM of a device: ``mask[i]`` bit b set when SM ``32 i + b`` is on die 1; ``counts``: the SMs of
    die 0 and die 1."""

    mask: tuple
    counts: tuple

    def die(self, sm: int) -> int:
        return (self.mask[sm // 32] >> (sm % 32)) & 1


_TABLES: dict = {}


def sm_table(device=None) -> Optional[SmTable]:
    """The ``SmTable`` of ``device`` (``flashinfer.locality_domain.sm_die_map``, probed once per process and device);
    None where it is not a two-domain GPU (``supported``), while the device's current stream captures a CUDA graph
    (nothing is cached then), or where the probe does not classify every SM."""
    idx = _index(device)
    if idx in _TABLES:
        return _TABLES[idx]
    if not supported(idx):
        _TABLES[idx] = None
        return None
    m = _ld().sm_die_map(idx)
    if m is None:  # (not cached here: under a capture the next call probes)
        return None
    _TABLES[idx] = SmTable(m.mask(), m.counts)
    return _TABLES[idx]


# ------------------------------------------------------------------------------------------- split layout


def split_ok(t: torch.Tensor) -> bool:
    """Whether a weight or block-scale tensor ``[E, N, X]`` can take the split layout: N a multiple of 512, so that each
    half holds whole 256-row tiles (the CTA pairs' weight tiles)."""
    return t.dim() == 3 and t.shape[1] % 512 == 0


def localize_tensor(t: torch.Tensor) -> Optional[torch.Tensor]:
    """``t`` ``[E, N, X]`` in the split layout ``[2, E, N / 2, X]``, the first half in die 0's memory and the second in
    die 1's (``split_empty``); None where ``split_ok`` or the allocation fails. A block-scale tensor ``[E, N, K / 16]``
    in the 128x4 layout takes the same layout: its 128-row blocks are contiguous."""
    if not split_ok(t):
        return None
    t = t.contiguous()
    e, n, x = t.shape
    nbytes = t.numel() * t.element_size()
    buf = split_empty(nbytes // 2, nbytes // 2, t.device)
    if buf is None:
        return None
    out = buf.view(t.dtype).view(2, e, n // 2, x)
    out.copy_(t.view(e, 2, n // 2, x).transpose(0, 1))
    return out


def split_tile(w, nt: int, e: int):
    """Weight tile ``w`` (of tiles of 128 or 256 rows, ``nt`` per expert, ``e`` experts) of the ordinary layout -> its
    tile in the split layout: expert x, tile n -> (n // (nt / 2)) * e * nt / 2 + x * nt / 2 + n % (nt / 2). Plain
    integers or DSL values."""
    h = nt // 2
    x = w // nt
    n = w % nt
    return ((n // h) * e + x) * h + n % h
