# SM120 MXFP4 x MXFP8 Split MegaMoE

This package splits the SM120 MXFP4-weight/MXFP8-activation MegaMoE path into
three device phases:

1. `kernel_dispatch_fc1.py`: dispatch, mixed W4A8 FC1, SwiGLU, amax, and
   MXFP8 output quantization.
2. `kernel_fc2_combine.py`: FC2 and direct token-back to the source rank.
3. `kernel_combine_reduce.py`: top-k reduction into the final BF16 output.

K1 publishes the existing HBM FC1-output ready counters with GPU-scope release
semantics. K2 consumes those counters with acquire polling and can start FC2
bundle-by-bundle before K1 finishes all down-projection columns. K2 executes a
cross-rank completion barrier after its peer stores, so K3 cannot observe a
partially written remote combine buffer.

Weights use packed E2M1 storage (`torch.float4_e2m1fn_x2`) with two logical K
elements per byte. Activations and the FC1-to-FC2 handoff use E4M3, while both
weight and activation scales use E8M0 with K32 block scaling. FC1 and FC2 emit
SM120 mixed `E2M1 x E4M3` block-scaled QMMA instructions; communication payloads
and the BF16 token-back contract are unchanged from the W8A8 split path.

## Validated Environment

The current SM120 path is validated with:

- public `nvidia-cutlass-dsl==4.6.0`;
- CUDA Toolkit 13.3;
- NCCL 2.30.7 with the device API (LSA symmetric memory and GIN); and
- Python 3.12 on RTX Pro 5000-class SM120 GPUs.

NVSHMEM is not used. P2P buffers live in NCCL symmetric windows, and
cross-NUMA EP peers are reached through NCCL GIN.

## Launch Modes

`mega_runner.py` provides two launch modes:

- `green_graph` (default): captures K1, K2, and K3 into one native CUDA Graph on
  ordinary streams, rebinds the K1 and K2 kernel nodes to disjoint driver
  Green Contexts, instantiates the graph once, and replays it from the caller
  stream. K3 remains on the primary context and depends on both K1 and K2.
- `sequential`: runs K1, host synchronization, K2, then K3. This mode is kept
  only for bring-up and debugging.

`heuristic.py` resolves explicit K1/K2/TX/RX SM counts before JIT compilation.
The benchmark runner can override them with `--k1_sms`, `--k2_sms`,
`--tx_sms`, and `--rx_sms`; all four counts must cover the physical device's
SMs. The runtime queries the Green Context minimum partition and co-schedule
alignment, then scales the measured 110-SM presets proportionally for other
SM120 devices. The FlashInfer-facing path performs no online candidate
compilation or timing.

The prefill selector uses expected routed rows per local expert,
`tokens_per_rank * EP * topk / total_experts`, as its tile key: N32 below 30
rows, N64 for 30--63 rows, and N128 from 64 rows onward. Same-NUMA EP4 decode
buckets 7/16/32/64 instead use K1 N32 plus K2 N16. Full-width production
shapes use the dual-N8 K2 implementation, while an explicit `k2_warps=8`
override keeps the single-group diagnostic baseline. On a 110-SM RTX Pro
5000, same-NUMA P2P uses K1/K2 `80/30` for N64 and `72/38` otherwise;
cross-NUMA EP uses hybrid P2P + IBGDA with K1/TX/RX/K2 `48/16/16/30`.
Other SM120 devices preserve these ratios after Green Context alignment.

`dispatch_chunk_tokens` describes only the standalone staged transport used
by the cross-NUMA hybrid path; it is not the direct-P2P dispatch granularity.
The hybrid selector uses 32- or 64-token chunks. It chooses 32 tokens for the
512--1024-token latency band and when a 64-token wide-hidden IBGDA payload
would exceed the configured chunk-byte limit; otherwise it uses 64. Hybrid
dispatch uses two channels and two slots. Hybrid combine uses 16-row chunks,
two channels, and normally two slots (four slots for the small cross-NUMA
window at 128 tokens/rank or below). IBGDA uses one RC per PE with warp RC
mapping.

The same-NUMA `p2p_direct` path does not packetize dispatch into those staged
chunks. Its persistent K1 dispatch group uses token-strided pull: one dispatch
warp pulls one routed token's E4M3 activation with one 1-D TMA transaction,
loads that token's E8M0 scale words and selected top-k weight, stores the row
in the local expert pool, and then advances to another routed token. K1 work
is published only when the selected FC1 N tile is complete, so the visible
ready-work granularity is N32, N64, or N128 according to the tile heuristic,
not a fixed 64 tokens. DP and model names are deliberately absent from the
selector; identical EP shape and topology produce the same specialization.

PCIe peer *reads* are slow on these hosts (a pulled row took 15--30 us under
load), so decode sizes use push dispatch (`MegaMoEKernelConfig.push_dispatch`,
on for `p2p_direct` worlds up to `heuristic.PUSH_DISPATCH_MAX_TOKENS` tokens
per rank). Right after the reset barrier every source K1 writes the
activation, scale and top-k weight rows of each token routed to a same-NUMA
peer into that peer's local shadow of the source's inputs (posted 8-byte peer
stores), and the owner's token-strided pull then reads its shadows instead of
the peers. The reset barrier orders a source's writes after the owner's pull
of the previous call; the dispatch barrier orders them before this call's
pull. Callers allocate the shadows: `world * stride` symmetric bytes placed
directly after the input span (activation, scales, top-k ids, top-k weights,
each page-aligned), where `stride` is that span's size, so source `s`'s
shadow starts at `activation + (s + 1) * stride` on every rank; then set
`k1.token_comm.push = PushDispatchConfig(stride, peers, peer_mask)` before
compiling K1 (`peers`: the same-NUMA ranks of the dispatch barrier).
For `p2p_split` the cross-NUMA forwarder joins the compute graph after the
K2 finalizer, so the finalizer's same-NUMA barrier no longer waits for the
slowest rank's last cross-NUMA return (`MEGA_SPLIT_LATE_FORWARDER_JOIN=0`
restores the old order).

`p2p_split` sends its inputs to network (GIN) peers in the sender kernel that
precedes K1. By default it puts the whole input span to every cross owner,
which at EP16 (12 network peers per rank) is NIC-bandwidth bound: phase
stamps show K1 waiting 35--50 us (T=16) to ~400 us (T=256) for the cross
dispatch while only `1 - (1 - 1/ep)^topk` of the tokens (32 % for top-6,
40 % for top-8 at EP16) reach a given owner. Packed dispatch
(`XnumaLayout.pack`; `--xnuma_pack` / `MEGAMOE_XNUMA_PACK=0|1`, default
`heuristic.select_xnuma_pack`: EP16 from `XNUMA_PACK_MIN_TOKENS[16]` tokens
per rank) makes each sender CTA find the tokens routed to its owner (a ballot
scan in token order), copy their activation rows into a staging region
(`pstage`) and put only those rows, followed by one block holding
`map[token] -> packed row`, the top-k weights and the scale rows by packed
row; it lands at the scale base of the owner's shadow-of-source. The owner's
token-strided pull reads the map for cross sources and addresses the packed
rows; records, the return path and same-NUMA sources are unchanged. At EP8
(4 network peers on one host) packing measured neutral to slower and stays
off. `MEGAMOE_XNUMA_FSPLIT=1|2|4` (diagnostic) sets the forwarder CTAs per
cross source; 2 (default) measured best at EP16.
Chunked dispatch ("scheme A"; `XnumaLayout.chunks` = G, `--xnuma_chunks` /
`MEGAMOE_XNUMA_CHUNKS=G` with 0 = off, default
`heuristic.select_xnuma_chunks`: EP8 from 128 to 256 tokens per rank with
G = 8, EP16 from 16 with G = 4; it replaces pack) splits the sender into one
record CTA and G chunk CTAs per cross owner. The record CTA puts the record, a
`map[token] -> packed row | chunk << 24`, the rows per chunk and one aux row
(scales | top-k weights) per routed row with its own commit (`dsig`), so K1's
dispatch barrier waits only for the records. Each chunk CTA stages the rows
routed to the owner whose smallest owner-local expert lies in its expert range
(rows ordered by chunk, then token) and puts them with a commit per chunk
(`csig`); chunk CTAs issue after their owner's record put (bounded wait,
`MEGAMOE_XNUMA_RECORD_FIRST_US`, default 30). The token-strided pull, which
is expert-major, reads the map from the inbox and waits (once per warp and
chunk) for the chunk of each cross row, so same-NUMA rows and early chunks
are pulled while later chunks are in flight. Phase stamps `sender_rec_out`,
`k1_xchunk_last` and the per-row `pull_xwait_ns` show the record put and the
chunk waits; `sender_rec_built` / `sender_rec_put` / `sender_chunk_put` the
sender steps, and `k1_xwait_in` / `x_arrive_first` / `x_arrive_last` when K1
CTA 0 starts waiting and sees the first / last cross record commit.
`MEGAMOE_XNUMA_DIAG_ARRIVAL=1` (diagnostic, with stamps) makes each record
CTA also wait for its peer's record (`sender_arr_first` / `sender_arr_last`),
so arrivals are observed before K1 starts (it delays K1).
Below 128 tokens per rank at EP8 the cross dispatch is not on
the critical path (the commits land within a few us of the dispatch barrier)
and the chunked sender measured 0.3-1.5 % slower, so it stays off there.
Above 256 tokens per rank at EP8 (`heuristic.XNUMA_CHUNKS_MAX_TOKENS`) the
span dispatch is kept: the chunked sender puts each cross owner only its
routed rows, so skewed routes (power-law hot experts, or DSv4.1 top-6
balanced routes that leave two owners without rows) offer the hot owners'
NICs up to 2 x a line rate, while the span dispatch puts the same span to
every cross owner (one line rate per receiving NIC). On the RoCE fabric the
switch then ECN-marks and DCQCN cuts the senders' QP rates, which recover
slowly: single EP8 calls stalled for 10-100 ms from 512 tokens per rank
(K1 spinning on the chunk / record commits). 128 and 256 tokens per rank
did not stall and keep their 2-6 % chunk gain; from 512 the span dispatch
gives up 1.5-4 % on random routes.
Flagged records (`XnumaLayout.rflags`; `MEGAMOE_XNUMA_RECORD_FLAGS=0|1`,
default `heuristic.select_xnuma_record_flags`: on with the chunked dispatch
at EP8 128..192 and EP16 64..128 tokens per rank) send the record with a
plain put and no commit: the strong
commit signal is an RDMA atomic executed after the write and cost ~8 us
one way. Every 8-byte word is `epoch_lo32 << 32 | payload` (the NIC places
an aligned 8-byte word atomically, but the words of one put land in any
order); the record is `offs[E + 1] | lists[R] (entry | expert << 24) |
map[T] | rows per chunk | aux rows`, compact, so it is smaller than the
unflagged E x T record. K1 CTA 0 polls offs and lists, installs them and
writes the plain counts + lists into the inbox for the forwarder; the pull
polls the map and aux words it reads. Every 2^31 calls the sender rewrites
its whole flagged region, so the 32-bit tag cannot alias. DSv4.1 EP8 T128:
the NUMA0 owners' dispatch barrier moves from ~77 to ~54 us after t0; EP8
T128 -2.6 % (DSv4.1) / -2.0 % (GLM-5.3) geomean over balanced and power-law
routes, T256 -0.5 / -0.0 % (off). With the span dispatch (no chunks, not
pack) the record is only `offs[E + 1] | lists[R]` (the pull reads scales and
weights from the span) and the span put carries the dispatch commit, which
K1 CTA 0 waits for next to the record words; it measured -0.1..-0.4 % at
EP8 T16 / T64 and is opt-in only.
From 512 tokens per rank the forwarder and the scatter keep four BF16
rows in flight per 128-thread CTA (all loads before the stores;
`MEGAMOE_XNUMA_COPY_ROWS` overrides): one 10 KB row at a time left both
copies latency bound (DSv4.1 EP8 T2048: scatter copy 222 -> 130 us).
Decode sizes keep one row.

The forwarder used to be forked only once K1 retired (it polls, so it must
not take an SM before the persistent workers are resident). All cross-NUMA
returns (one BF16 hidden row per cross route: 63 MB per owner at DSv4.1
EP8 T2048, ~44 GB/s per GPU over GIN) were then issued after K1 and landed
~1 ms after K2. With K2 tail reclaim and an N128 tile
(`heuristic.select_xnuma_early_forwarder`; diagnostic override
`MEGAMOE_XNUMA_FWD_CTX=k2|after_k1`) the forwarder is forked at graph start
and bound to K2's Green Context, where it co-resides with the K2 workers
and returns each finished expert while K1 still runs (first return put at
~0.5 ms instead of after K1). Without tail reclaim the K2 workers end with
their own grid tail and a co-resident forwarder serializes K2 (measured
1.4x slower); at decode sizes the polling CTAs cost ~2 %, so both keep the
late fork. Phase stamps `fwd_first_put` / `fwd_last_put` show the return
window. The 110-SM DSv4.1 EP8 T2048 anchor therefore runs K2 tail reclaim
with a 64/46 split (80/30 without).

Decode front path (default on; `MEGA_SPLIT_FUSED_RESET=0` /
`MEGA_SPLIT_FENCED_PUBLISH=0` restore the old forms): the graph-owned replay
reset is one fill kernel instead of a chain of fill nodes, and a K1 ready tile
is published with one fence and relaxed stores. t=0 FC1 weight prefetch
(`MegaMoEKernelConfig.k1_t0_prefetch`, K tiles; heuristic default: the whole
tile for EP <= 8 up to `PUSH_DISPATCH_MAX_TOKENS` tokens per rank; table knob
and `--k1_t0_prefetch`): the dispatch publishes each (expert, token tile)
block at its static expert-major position in the K1 ready queue instead of in
publish order, so the position a K1 scheduler warp claims at kernel entry
tells which weight tile it will most likely run first (assuming every local
expert holds one token tile); the warp prefetches that tile and its scales
into L2 while the reset barrier, push and dispatch barrier run.
`MEGA_SPLIT_K1_STATIC_ORDER=1` (diagnostic) gives the static order without
the prefetch. DSv4.1 ABBA (all three vs none): EP8 T16/32/64 -1.5/-1.3/-1.4 %,
EP4 -0.6/-0.5/-1.0 %. Diagnostics: `MEGA_SPLIT_PHASE_STAMPS=1` records per-call
`%globaltimer` phase stamps (sender, K1 barriers/push/pull, K2, forwarder,
scatter) that the runner prints after a `--pr_timing` run, and
`MEGA_SPLIT_DIAG_JITTER_US=N` injects per-call 0..N us delays in K1 before the
reset barrier and before the pull to exercise cross-rank buffer reuse.

Reset-barrier elision (`MEGA_SPLIT_ELIDE_RESET_BARRIER=1|0`, default on;
`=0` keeps the barrier; ported from the NVFP4 package): K1's replay-entry
peer barrier orders a source's peer writes of call n+1 (push shadows,
dispatch counts) after every owner's reads of call n and after the owner's
replay reset. Where a K2 finalizer is built (K2 tail reclaim, dual-N8 K2 or
rank-local combine) its barriers already provide both: the first is reached
only after K1 and K2 of the call drained on every rank, the finalizer clears
the shared dispatch counts itself before its last barrier, and the replay
reset then clears only rank-local regions (the dispatch rank cache is
owner-local). The barrier is therefore elided for `p2p_direct` without
rank-local combine or xnuma and with a barrier mask covering the whole world
(`token_comm.reset_barrier_elided`), on K1 grids of at most
`heuristic.RESET_BARRIER_ELISION_MAX_K1_CTAS` (128) resident CTAs; everything
else, including the finalizer-less GLM-5.3 EP4 T128 preset, keeps it.
`[reset barrier] elided=...` is printed at setup. EP4 ABBA (elided vs kept):
GLM-5.3 T16/T64 -0.46/-0.67/-0.62/-0.48 % (balanced/power-law), DSv4.1
T64/T128 -0.53/-0.61/-0.28/-0.19 %; the DSv4.1 T7-T32 preset (80 SMs x 2 K1
CTAs) was +0.28/+0.72 %: without the barrier every K1 CTA pushes while the
t=0 weight prefetch burst (one ~160 KB weight tile per CTA) is in flight,
which the barrier used to overlap, and the dispatch barrier lands 4-6 us
later. Hence the CTA bound.

The regular K2 path uses the compact eight-warp CTA: four compute warps, two
TMA producer warps, one scheduler warp, and one FC2-ready auxiliary warp. The
small decode heuristic selects the 12-warp dual-N8 path, where two compute
groups share A/TMA work and can run two CTAs per SM. After K1 retires, the
tail-reclaim launch reuses its SM partition to drain the same K2 queue; one
finalizer owns epoch reset and cross-rank completion. The N16/N32/N64/N128
paths use exact compact SFB selection from the fixed N128 scale staging tile.

Same-NUMA P2P may also cache one dispatched activation/scale row per
`(source token, destination rank)` when the estimated duplicate traffic is
large enough. At 8192 tokens/rank or above, the heuristic may use owner-local
BF16 combine before the final K3 reduction. On the validated 110-SM EP4
DSV4-flash shape (H4096/I4096/E256/topk6), that threshold is 4096. DSV4
(H7168/I6144/E384/topk6) retains the 8192 threshold. Through 24576 rows/rank,
these local-combine paths use one dispatch warp; Flash also keeps K2 N128
at stage3. Other shapes and explicit overrides retain their existing policy.
The 110-SM EP4 tuned table may also set it per anchor (knob
`rank_local_combine`, only where the reference check passed): DSv4.1-Flash
(H5120/I4608/E384/topk6) uses it with the FC1 utility overlay from the T2048
anchor up (from 1025 tokens/rank), where the static K1/K2 split otherwise
leaves K1 SMs idle while K2's per-row remote writes drain.
The owner-local reduction rounds BF16 partial sums per owner, so its numerical
contract differs slightly from direct top-k reduction. Both choices are part
of the compile spec and therefore part of the graph/JIT cache key.

## Prefill N128 Main-Loop Options

`Sm120JitConfig.mainloop_opt` (benchmark env `MEGA_SPLIT_MAINLOOP_OPT`)
is a bitmask for the N128 (prefill) K1/K2 main loops; it is part of the
compile spec and cache key. Unset (`None`), the heuristic chooses
(`heuristic.select_mainloop_opt`): 61 when the K1 or the K2 token tile is
N128 with one K1 CTA per SM on a p2p_direct world of at most 4 EP ranks or
on a p2p_split world (`ep_numa_split`: same-NUMA P2P plus cross-NUMA
shadows) of at most 8 EP ranks, else 0. Every bit acts only on a kernel
whose own tile is N128, so N16/N32/N64 kernels (decode, the DSv4.1
T628..1024 N64/N32 anchor) keep the original code; EP8 as one P2P domain,
EP16 and the network (hybrid) backends are not yet qualified and keep 0.
An explicit value (including the env var) always wins.

- Bit 1: partial token tiles skip their empty 32-token chunks. Balanced
  routing at ~128 rows per expert spills a few rows of ~40 % of the experts
  into a second N128 tile; without this bit those tiles cost a full tile.
  Single-warp-group kernels run N32/N64/N128 variants of the K loop with
  mutually exclusive trip counts (B ldmatrix copy index `c` covers SMEM
  rows `32c..32c+31`, i.e. MMA groups `4c..4c+3`); with bits 4/8 a token
  half with no valid rows only waits on and releases the stages.
- Bit 2: K1 without setmaxnreg (ptxas cap 224 instead of 168 registers).
- Bit 4: K1 dual-N64 compute groups. Eight compute warps (two per SMSP):
  warp `w` owns weight rows `16*(w%4)` and tokens `64*(w/4)..+63` of the
  shared M64 x N128 A/B stages and runs the N64 main loop on its half
  (packed SFB with slot = half). TMA A/B, scheduler and aux move to warps
  8-11, dispatch warps to 12+; natural registers. The FC1 epilogue offsets
  tokens by the half, uses amax column `m_warp + 4*half` and STSM row
  block `ng_pair + 4*half`. Requires `k1_ctas_per_sm=1`.
- Bit 8: the same dual-N64 split for the compact 8-warp K2 (12 warps,
  packed SFB words per half).
- Bit 16: K1 weight (A + SFA) pipeline deeper than the token (B + SFB)
  pipeline. A and B already use separate TMA warps and mbarriers; the A
  stage (8.7 KB) is a third of an AB stage, so the selected B depth is kept
  and A gets the remaining SMEM (at most 5): AB3 -> A4/B3, and A4/B2 with
  rank-local combine (whose dispatch scratch leaves AB2). This removes the
  K1 weight-TMA waits that dominate once the main loop is faster. The
  dispatch pull buffers (one hidden row per dispatch warp) come first: with
  four warps at H5120 (DSv4.1 above 192 rows per expert) rank-local combine
  leaves A2/B2 and the TMA-A waits stay at ~23 % of the K1 main loop. The
  tuned DSv4.1 EP4 T4096 anchor therefore runs one dispatch warp (table knob
  `dispatch_warps`; A4/B2, K1 -11 %) with the split re-tuned to 64/46.

- Bit 32: K2 stages its M64 x N128 BF16 output tile in SMEM (18 KB,
  144-byte rows, budgeted with the stages) and writes whole 128-byte token
  rows with 16-byte stores (8 threads per row) to the same destination rows
  as the per-thread path (peer-mapped source row, or the local pool row for
  rank-local combine / token-back-by-dispatch). Not used with IBGDA direct
  staging.
- Bit 64 (opt-in for prefill; the decode default, see below): grouped K1
  ready queue for weight
  reuse in L2. The dispatch normally publishes the M tiles of an (expert,
  token tile) as soon as its last token arrives, so the tiles of one expert
  are far apart in the queue whenever its token tiles complete at different
  times (DSv4.1: the 1-6-token tail tile finishes first; at T4096 the reuse
  distance of a weight tile is ~380 MB at p50, so every token tile re-reads
  the expert's 25 MB of FC1 weights from DRAM). With the bit, the lane that
  completes a token tile counts it in a group counter (one slot per task
  tile appended to `l1_arrival_count`) and the lane completing the group
  publishes all its tiles M-tile major / token-tile minor, so concurrent CTAs
  read each weight tile together. Groups are 4 token tiles of an expert
  (the trailing partial group merged: 4..7); gating a whole expert starved
  K1 under power-law routing (+28 % at DSv4.1 T4096: hot experts held all
  their tiles back). EP1 ncu (K1 alone, 256 rows per expert): L2 hit rate
  81 -> 90 %, K1 -4 %, K2 -4.5 %. In EP4 it does not pay once the weight
  pipeline is deep enough (p50 vs the default, seed 9341): DSv4.1 T2048
  -0.3/+1.6 %, T4096 -0.1/+0.7 %, T8192 +0.5/+0.2 % (balanced/power-law),
  GLM5.3 T4096 +1.2/+0.9 %. `MEGA_SPLIT_DUMP_QUEUE=<dir>` saves the final
  replay's K1/K2 ready-queue descriptors (claim order) per rank.
  Unlike the other bits, bit 64 acts on any K1 ready-queue tile. An expert
  with a single token tile keeps the per-tile publish; with the t=0 weight
  prefetch's static queue order a group takes the static positions of its
  token tiles. Decode default (`heuristic.select_mainloop_opt`, 64 for
  p2p_direct EP <= 4 up to 128 tokens per rank without an N128 tile): under
  power-law routing a hot rank's hot experts own several N16/N32 token tiles
  (GLM-5.3 T128: 100 K1 tiles instead of the balanced 72, the top expert 396
  rows), which complete at different times during the pull, so each token
  tile re-streamed the expert's whole FC1 weight set from DRAM and the K1
  time grew with the tile count (+30 %). Grouped, the four token tiles'
  CTAs read each weight tile together. Under `weight_eviction_policy=
  evict_first` (GLM-5.3 decode) the weight tiles of such experts are loaded
  with the normal L2 policy in K1 and K2 (`hot_weight_normal_eviction`,
  diagnostic `MEGA_SPLIT_HOT_WEIGHT_NORMAL=0`): evict_first lines were
  dropped before the group's other token tiles re-read them; single-tile
  experts keep evict_first. Group sizes 8/16 were 5 % slower than 4 at
  GLM-5.3 T128 power-law, 2 was mixed.

The default 61 = 1|4|8|16|32. DSv4.1 EP4 ABBA on a 110-SM RTX Pro 5000
(p50, vs the unmodified kernels): T2048 -11.2 % (best static knobs
-8.5 %), T4096 -9.1 % (best -2.2 %), T1024 +0.1 % (not compute bound);
GLM5.3 T2048/T4096 -2.7/-2.3 %. Bit 1 alone costs ~3 % on tiles that are
always full (ptxas register shuffles between loop variants). With the
tuned EP4 anchors (geomean of balanced and power-law routing vs the
previous table without the options): DSv4.1 T2048/T4096/T8192
-11.0/-4.8/-4.6 %, GLM5.3 -5.1/-3.7/-3.9 %. The faster K2 did not move the
best K1/K2 SM split (64/46 resp. 72/38; 80/30 and 56/54 lose); at T8192
weight prefetch (DSv4.1) and K2 tail reclaim with the owner-rank combine
(GLM5.3) add ~1 %. One dispatch warp plus 64/46 at the DSv4.1 T4096 anchor:
-6.0 % geomean vs the 72/38 four-warp entry (balanced -6.4 %, power-law
-5.7 %); at T8192 it measured -0.4 % and is not used.

EP8 p2p_split (2 x 4 GPUs, 110-SM RTX Pro 5000, current table selections;
gate order new/incumbent/default x2, balanced and power-law, seeds
9341/6197): DSv4.1 T512 -12.1 % (geomean vs incumbent), T1024 -8.8 %,
T2048 -4.9 %; GLM5.3 T512 -7.3 %, T1024 -8.2 %; every route at least
8 % below the table-free default. The faster K2 shifts the T2048 bottleneck
to the cross-NUMA return, which the forwarder starts only after K1.

## Framework API and JIT Cache

Framework integrations import `api.py`; they do not import `mega_runner.py`.
The production flow is:

1. Describe the local EP-rank problem with `MegaMoEProblemSpec`.
2. Call `select_compile_spec(...)` with topology and device SM properties.
3. Cache the resulting kernel set by `MegaMoECompileSpec.cache_key`.
4. On a miss, call `build_split_kernels(spec)` and allocate the returned
   local and symmetric workspace byte counts.

The cache key is a canonical SHA-256 digest over model dimensions, DP/TP/EP
semantics, transport/Green Context heuristic, tile/stage/warp choices, host
build options, and `Sm120JitConfig`. The cache ABI constant in `api.py` must be
bumped when generated device ABI or opaque workspace layout changes. Legacy
benchmark environment variables are parsed once by
`Sm120JitConfig.from_environment()`; production callers should construct the
dataclass explicitly.

Public CuTeDSL 4.6 CUDA-dialect executors do not expose their `CUfunction`
handles. For the current `cluster_shape_mnk=1,1,1` persistent path,
`green_graph` identifies K1 and K2 graph nodes by their distinct captured
grid volumes, which equal the two Green Context SM allocations. Other
cluster shapes are rejected until the executor exposes stable function
identity.

## Configurable DP / TP / EP

The one-node runner exposes `--data_parallel_size` and
`--tensor_parallel_size`; EP is derived as:

```text
EP = WORLD_SIZE / (DP * TP)
```

Global ranks are laid out as contiguous EP worlds:

```text
global_rank = ((dp_rank * TP + tp_rank) * EP) + ep_rank
```

The commands below use the DSV4-flash shape and 8192 input tokens per rank.
They assume an eight-GPU host whose `CUDA_VISIBLE_DEVICES` order places GPUs
0--3 on one NUMA node and GPUs 4--7 on the other. Every GPU pair within one
NUMA node must support CUDA peer access (`cuDeviceCanAccessPeer == 1`) and a
usable NCCL LSA peer mapping. Cross-NUMA pairs use NCCL GIN.

The runtime does not infer NUMA membership from ordinal ranges: it gathers
each selected GPU's PCI BDF and `/sys/bus/pci/devices/<BDF>/numa_node`, then
builds the per-EP same-NUMA/cross-NUMA mask. The ordinal ordering above is
still required for these DP/TP examples to form the intended NUMA-local EP
groups. The current selector does not independently validate every
same-NUMA pair with `cuDeviceCanAccessPeer`, so deployments with a different
topology must validate peer access before launch.

```bash
# DP1 x TP1 x EP8 (original path)
torchrun --standalone --nproc_per_node=8 \
  -m moe_sm120_mxfp4mxfp8_split.mega_runner \
  --num_tokens_per_rank 8192 \
  --num_topk 6 \
  --num_total_experts 256 \
  --hidden 4096 \
  --intermediate 4096 \
  --data_parallel_size 1 \
  --tensor_parallel_size 1 \
  --route_distribution balanced \
  --enable_static_expert_shape

# DP2 x TP1 x EP4: two complete expert replicas
torchrun --standalone --nproc_per_node=8 \
  -m moe_sm120_mxfp4mxfp8_split.mega_runner \
  --num_tokens_per_rank 8192 \
  --num_topk 6 \
  --num_total_experts 256 \
  --hidden 4096 \
  --intermediate 4096 \
  --data_parallel_size 2 \
  --tensor_parallel_size 1 \
  --route_distribution balanced \
  --enable_static_expert_shape

# DP1 x TP2 x EP4: NUMA-local dispatch/combine plus TP all-reduce
torchrun --standalone --nproc_per_node=8 \
  -m moe_sm120_mxfp4mxfp8_split.mega_runner \
  --num_tokens_per_rank 8192 \
  --num_topk 6 \
  --num_total_experts 256 \
  --hidden 4096 \
  --intermediate 4096 \
  --data_parallel_size 1 \
  --tensor_parallel_size 2 \
  --route_distribution balanced \
  --enable_static_expert_shape
```

TP partitions the configured full intermediate dimension. FC1 output
channels and the matching FC2 input channels are sharded, K3 runs locally,
then matching EP ranks sum their `(tokens, hidden)` BF16 partial output over
the TP group. With TP2 x EP4, TP pairs are `(GPU0,GPU4)`, `(GPU1,GPU5)`,
`(GPU2,GPU6)`, and `(GPU3,GPU7)`.

`--intermediate` is the full pre-TP gate+up width (4096 for the DSV4-flash
commands above), so TP2 runs a 2048-wide shard on each GPU. TP currently supports the separate
form-A K3 path; the in-kernel form-B top-k reduce is rejected until it has a
TP-aware accumulation-order reference.

The package-local process-group and NCCL memory bootstrap lives in
`runtime/parallelism.py`; public `src/` is unchanged.
