/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The PLAN CHOOSER of the Cake GDP Blackwell prefill (flashinfer/cake_gdp_backend/cake_jit.py) in
// native code: the launch of one batch and the int32 words of its item table, for the eager call's
// host time.  It is a line-by-line port of the Python chooser, which stays the reference
// (``prefill_v6_plan_reference``): the same integer model, the same candidates in the same order,
// the same placement (the bulk LPT of ``lpt_rounds`` / ``lpt_counts``), the same robustness rule
// and tie breaks, so both give the same plan bit for bit (tests/cpu/gdp checks it on random
// batches). Every constant comes from the caller (the Python constants of the split rules and of
// the chooser), so the rules keep one text.  No device code, no CUDA call: a pure host function of
// its arguments.  ``v6_hybrid_pair`` binds the two launches of a HYBRID ROWS call into one host
// call (the programs' own ffi entries, called in order with the call's arguments), and
// ``v6_upload`` copies an item table to the device (the one CUDA call of this file).

#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/string.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

// A per-call bump arena (thread local): every container of the chooser allocates from it and
// nothing is freed until the next call resets it, which keeps one block (the last, largest) unless
// the call grew it past 64 MiB.  Kept, a large batch's block is not mapped again (and its pages
// faulted in again) on every call.
class Arena {
 public:
  void* Get(size_t n, size_t align) {
    size_t at = (used_ + align - 1) & ~(align - 1);
    if (cur_ == nullptr || at + n > cap_) {
      NewBlock(n + align);
      at = 0;
    }
    used_ = at + n;
    return cur_ + at;
  }
  void Reset() {
    used_ = 0;
    if (blocks_.empty()) return;
    if (total_ > (size_t{64} << 20)) {
      blocks_.clear();
      cur_ = nullptr;
      cap_ = total_ = 0;
      return;
    }
    std::unique_ptr<char[]> last = std::move(blocks_.back());
    blocks_.clear();
    blocks_.push_back(std::move(last));
    cur_ = blocks_.back().get();
    total_ = cap_;
  }

 private:
  void NewBlock(size_t need) {
    size_t size = std::max<size_t>(need, cap_ ? 2 * cap_ : size_t{64} << 10);
    blocks_.emplace_back(new char[size]);
    cur_ = blocks_.back().get();
    cap_ = size;
    used_ = 0;
    total_ += size;
  }
  std::vector<std::unique_ptr<char[]>> blocks_;
  char* cur_ = nullptr;
  size_t used_ = 0, cap_ = 0, total_ = 0;
};

thread_local Arena tls_arena;

template <class T>
struct ArenaAlloc {
  using value_type = T;
  ArenaAlloc() = default;
  template <class U>
  ArenaAlloc(const ArenaAlloc<U>&) {}  // NOLINT(google-explicit-constructor)
  T* allocate(size_t n) { return static_cast<T*>(tls_arena.Get(n * sizeof(T), alignof(T))); }
  void deallocate(T*, size_t) {}
  template <class U>
  bool operator==(const ArenaAlloc<U>&) const {
    return true;
  }
  template <class U>
  bool operator!=(const ArenaAlloc<U>&) const {
    return false;
  }
};
template <class T>
using Vec = std::vector<T, ArenaAlloc<T>>;
template <class K, class V, class C = std::less<K>>
using Map = std::map<K, V, C, ArenaAlloc<std::pair<const K, V>>>;

using i64 = int64_t;
using Row = std::array<i64, 4>;  // (seq, head, cut, span)

// Python floor division and ceiling division (``-(-a // b)``)
i64 FloorDiv(i64 a, i64 b) {
  i64 q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}
i64 CeilDiv(i64 a, i64 b) { return -FloorDiv(-a, b); }

// The parameter words (``_v6_native_params`` in cake_jit.py; one layout, checked by its length).
enum Param : int {
  kChunk,
  kWarmup,
  kItem,
  kDecode,
  kFixed,
  kBlockChunk,
  kBlockItem,
  kBlockDecode,
  kBlockFixed,
  kMargin,
  kRobust,
  kWarmupCap,
  kNearChunks,
  kMinChunks,
  kSplitMax,
  kCostChunk,
  kCostItem,
  kBalMinSlot,
  kBalSlots,
  kInfItemCost,
  kInfWarmupCost,
  kSpanMinRecord,
  kNumSpecs,
  kSpecs,  // then per spec: floor (-1: exact), V8-BAL flag
};

struct Params {
  Vec<i64> w;
  i64 operator[](int i) const { return w[i]; }
  i64 num_specs() const { return w[kNumSpecs]; }
  i64 spec_floor(i64 s) const { return w[kSpecs + 2 * s]; }
  bool spec_bal(i64 s) const { return w[kSpecs + 2 * s + 1] != 0; }
};

struct Decision {
  i64 p;     // 0: V8-BAL (span = slot); 1: no cut; else the uniform cut count
  i64 span;  // the span, or the slot
  bool operator==(const Decision& o) const { return p == o.p && span == o.span; }
  bool operator<(const Decision& o) const { return p < o.p || (p == o.p && span < o.span); }
};

struct Batch {
  i64 H, n, sm, total, arch_slots;
  Vec<i64> lens, chunks;
  Map<i64, Vec<i64>> by_len;  // length -> sequences, ascending
  Map<i64, i64> chunk_of;     // length -> chunks
  Vec<i64> distinct;          // the distinct chunk counts, ascending
  bool empty = false;
};

i64 SplitChunks(i64 len, i64 n) { return 2 * CeilDiv(len * n, 128); }
i64 SplitAlign(i64 n) { return n % 2 == 0 ? n : 2 * n; }
i64 SplitSpan(i64 chunks, i64 p, i64 n) {
  i64 a = SplitAlign(n);
  return a * CeilDiv(CeilDiv(chunks, p), a);
}

struct ScanEntry {
  i64 span, p_eff, cost;
};

Vec<ScanEntry> CountScan(const Params& P, i64 chunks, i64 H, i64 n, i64 sm, i64 span_min) {
  Vec<ScanEntry> out;
  for (i64 p = 1; p <= P[kSplitMax]; ++p) {
    i64 span = p == 1 ? chunks : SplitSpan(chunks, p, n);
    if (p > 1 && span < span_min) break;
    i64 p_eff = CeilDiv(chunks, span);
    out.push_back(
        {span, p_eff, CeilDiv(H * p_eff, sm) * ((span + 1) * P[kCostChunk] + P[kCostItem])});
  }
  return out;
}

Decision ScanBest(const Vec<ScanEntry>& scan, i64 span_min) {
  const ScanEntry* best = nullptr;
  for (size_t at = 0; at < scan.size(); ++at) {
    if (at && scan[at].span < span_min) break;
    if (best == nullptr || scan[at].cost < best->cost) best = &scan[at];
  }
  return {best->p_eff, best->span};
}

// ``_v6_decisions``: the cut of a sequence of ``chunks`` chunks under every split spec.
Vec<Decision> Decisions(const Params& P, const Batch& bt, i64 chunks) {
  i64 S = P.num_specs();
  if (chunks < P[kMinChunks]) return Vec<Decision>(S, Decision{1, chunks > 0 ? chunks : 0});
  i64 record = P[kSpanMinRecord], least = record;
  for (i64 s = 0; s < S; ++s)
    if (P.spec_floor(s) >= 0) least = std::min(least, P.spec_floor(s));
  auto scan = CountScan(P, chunks, bt.H, bt.n, bt.sm, least);
  i64 slot = 0, slots = P[kBalSlots];
  if (slots > 0) {
    i64 align = SplitAlign(bt.n);
    i64 padded = align * CeilDiv(chunks, align);
    slot = align * CeilDiv(CeilDiv(bt.H * padded, slots), align);
    if (!(P[kBalMinSlot] <= slot && slot < padded && padded <= (P[kSplitMax] - 1) * slot)) slot = 0;
  }
  Vec<ScanEntry> bal_scan;
  if (slot) bal_scan = bt.sm == slots ? scan : CountScan(P, chunks, bt.H, bt.n, slots, least);
  Vec<Decision> out;
  for (i64 s = 0; s < S; ++s) {
    i64 floor = P.spec_floor(s);
    if (floor < 0) {
      out.push_back({1, chunks});
      continue;
    }
    i64 span_min = std::min(floor, record);
    if (P.spec_bal(s) && slot && 2 * slots <= bt.H * ScanBest(bal_scan, span_min).p) {
      out.push_back({0, slot});
      continue;
    }
    out.push_back(ScanBest(scan, span_min));
  }
  return out;
}

// ``_v6_cut_shape``: the rows of a sequence (index 0) cut by ``d``, per row its chunk count and
// kind (0: cut 0, 1: cut > 0, -1: a pad row).
struct CutShape {
  Vec<Row> rows;
  Vec<i64> ks, kinds;
  Vec<i64> costs[2];                // calibrated / record row costs, filled on first use
  std::array<i64, 2> nosat{-1, 0};  // (total, largest) row cost when no cut saturates, on first use
};

CutShape MakeCutShape(const Params& P, i64 chunks, Decision d, i64 H, i64 n) {
  CutShape cs;
  if (d.p == 0) {
    i64 slot = d.span, align = SplitAlign(n);
    i64 padded = align * CeilDiv(chunks, align), top = H * padded;
    i64 slots = P[kBalSlots];
    Vec<std::pair<Row, i64>> first, second;
    first.reserve(slots);
    second.reserve(slots);
    Vec<std::pair<Row, i64>> pieces;  // reused: a slot spans at most two heads (slot < padded)
    for (i64 k = 0; k < slots; ++k) {
      i64 lo = k * slot, hi = std::min((k + 1) * slot, top);
      pieces.clear();
      while (lo < hi) {
        i64 head = lo / padded, cut = lo % padded;
        i64 end = std::min(hi, (head + 1) * padded);
        if (cut < chunks)
          pieces.push_back({Row{0, head, cut, -slot}, std::min(end - head * padded, chunks) - cut});
        lo = end;
      }
      std::pair<Row, i64> pad{Row{0, std::min(k * slot / padded, H - 1), chunks, -slot}, 0};
      if (pieces.size() == 2 && pieces[1].first[2] == 0) std::swap(pieces[0], pieces[1]);
      first.push_back(pieces.empty() ? pad : pieces[0]);
      second.push_back(pieces.size() > 1 ? pieces[1] : pad);
    }
    cs.rows.reserve(2 * slots);
    cs.ks.reserve(2 * slots);
    cs.kinds.reserve(2 * slots);
    for (auto* half : {&first, &second})
      for (auto& [row, k] : *half) {
        cs.rows.push_back(row);
        cs.ks.push_back(k);
        cs.kinds.push_back(row[2] >= chunks ? -1 : (row[2] ? 1 : 0));
      }
    return cs;
  }
  cs.rows.reserve(d.p * H);
  cs.ks.reserve(d.p * H);
  cs.kinds.reserve(d.p * H);
  for (i64 j = 0; j < d.p; ++j)
    for (i64 head = 0; head < H; ++head) {
      cs.rows.push_back(Row{0, head, j * d.span, d.span});
      cs.ks.push_back(std::max<i64>(std::min(d.span, chunks - j * d.span), 0));
      cs.kinds.push_back(j ? 1 : 0);
    }
  return cs;
}

struct Model {
  const Params& P;
  const Batch& bt;
  Map<std::pair<i64, Decision>, CutShape> own;
  // the cut shapes in use: ``own``, or those of another batch of the same heads and n (a shape
  // reads nothing else of the batch; std::map keeps its elements in place)
  Map<std::pair<i64, Decision>, CutShape>* shapes = &own;

  const CutShape& Shape(i64 chunks, Decision d) {
    auto key = std::make_pair(chunks, d);
    auto it = shapes->find(key);
    if (it == shapes->end())
      it = shapes->emplace(key, MakeCutShape(P, chunks, d, bt.H, bt.n)).first;
    return it->second;
  }
  // ``_v6_cut_costs``: calibrated (or, ``record``, the record) costs of the rows of a cut
  const Vec<i64>& CutCosts(i64 chunks, Decision d, bool record) {
    CutShape& cs = const_cast<CutShape&>(Shape(chunks, d));
    Vec<i64>& out = cs.costs[record ? 1 : 0];
    if (out.size() == cs.ks.size() && !cs.ks.empty()) return out;
    i64 a = record ? 1 : P[kChunk], item = record ? P[kInfItemCost] : P[kItem];
    i64 warm = record ? P[kInfWarmupCost] : P[kWarmup];
    out.resize(cs.ks.size());
    for (size_t i = 0; i < out.size(); ++i)
      out[i] = cs.kinds[i] < 0 ? 0 : cs.ks[i] * a + item + (cs.kinds[i] ? warm : 0);
    return out;
  }
  // ``_v6_cut_stats``: (rows, total, largest) calibrated cost of the rows of a cut sequence
  std::array<i64, 3> CutStats(i64 chunks, Decision d) {
    if (d.p == 0) {
      const auto& c = CutCosts(chunks, d, false);
      return {static_cast<i64>(c.size()), std::accumulate(c.begin(), c.end(), i64{0}),
              *std::max_element(c.begin(), c.end())};
    }
    i64 sum = 0, top = 0;
    for (i64 j = 0; j < d.p; ++j) {
      i64 e = std::max<i64>(std::min(d.span, chunks - j * d.span), 0) * P[kChunk] + P[kItem] +
              (j ? P[kWarmup] : 0);
      sum += e;
      top = j ? std::max(top, e) : e;
    }
    return {bt.H * d.p, bt.H * sum, top};
  }
};

// ``lpt_rounds``
struct Rounds {
  Vec<i64> head, phase, tail;
  i64 full = 0;
};

i64 ArgMinLoad(const Vec<i64>& loads) {
  i64 best = 0;
  for (i64 b = 1; b < static_cast<i64>(loads.size()); ++b)
    if (loads[b] < loads[best]) best = b;
  return best;
}

bool IdleShortcut(const Vec<i64>& loads, i64 k, Vec<i64>* idle) {
  i64 G = loads.size();
  if (k > G) return false;
  i64 low = *std::min_element(loads.begin(), loads.end());
  idle->clear();
  for (i64 b = 0; b < G; ++b)
    if (loads[b] == low) idle->push_back(b);
  if (static_cast<i64>(idle->size()) < k) return false;
  idle->resize(k);
  return true;
}

Rounds LptRounds(const Vec<i64>& loads, i64 cost, i64 k) {
  Rounds r;
  i64 G = loads.size();
  if (k <= 0) return r;
  if (cost <= 0) {
    r.head.assign(k, ArgMinLoad(loads));
    return r;
  }
  Vec<i64> idle;
  if (IdleShortcut(loads, k, &idle)) {
    r.head = idle;
    return r;
  }
  Vec<i64> q(G);
  for (i64 b = 0; b < G; ++b) q[b] = FloorDiv(loads[b], cost);
  Vec<i64> wake(G);
  std::iota(wake.begin(), wake.end(), 0);
  std::stable_sort(wake.begin(), wake.end(), [&](i64 a, i64 b) { return q[a] < q[b]; });
  Vec<i64> keys, order;
  i64 at = 0, placed = 0, rnd = q[wake[0]];
  while (at < G) {
    Vec<i64> woke;
    while (at < G && q[wake[at]] <= rnd) {
      i64 b = wake[at];
      woke.push_back((loads[b] - q[b] * cost) * G + b);
      ++at;
    }
    if (!woke.empty()) {
      std::sort(woke.begin(), woke.end());
      size_t mid = keys.size();
      keys.insert(keys.end(), woke.begin(), woke.end());
      std::inplace_merge(keys.begin(), keys.begin() + mid, keys.end());
      order.resize(keys.size());
      for (size_t i = 0; i < keys.size(); ++i) order[i] = keys[i] % G;
    }
    if (at == G) break;
    i64 len = order.size();
    i64 rounds = std::min(q[wake[at]] - rnd, (k - placed) / len);
    for (i64 i = 0; i < rounds; ++i) r.head.insert(r.head.end(), order.begin(), order.end());
    placed += rounds * len;
    rnd += rounds;
    if (rnd < q[wake[at]]) {
      r.head.insert(r.head.end(), order.begin(), order.begin() + (k - placed));
      return r;
    }
  }
  i64 rest = (k - placed) % G;
  r.full = (k - placed) / G;
  r.phase = order;
  r.tail.assign(order.begin(), order.begin() + rest);
  return r;
}

void LptCounts(const Vec<i64>& loads, i64 cost, i64 k, Vec<i64>& counts, Vec<i64>& idle) {
  i64 G = loads.size();
  counts.assign(G, 0);
  if (k <= 0) return;
  if (cost <= 0) {
    counts[ArgMinLoad(loads)] = k;
    return;
  }
  if (IdleShortcut(loads, k, &idle)) {
    for (i64 b : idle) counts[b] = 1;
    return;
  }
  Vec<i64> q(G);
  for (i64 b = 0; b < G; ++b) q[b] = FloorDiv(loads[b], cost);
  Vec<i64> ordered(q);
  std::sort(ordered.begin(), ordered.end());
  i64 total = 0, t = 0;
  for (i64 i = 1; i <= G; ++i) {
    total += ordered[i - 1];
    t = FloorDiv(k + total, i);
    if (i == G || t < ordered[i]) break;
  }
  i64 sum = 0;
  for (i64 b = 0; b < G; ++b) {
    counts[b] = q[b] < t ? t - q[b] : 0;
    sum += counts[b];
  }
  i64 rest = k - sum;
  if (rest) {
    Vec<i64> keys;
    for (i64 b = 0; b < G; ++b)
      if (q[b] <= t) keys.push_back((loads[b] - q[b] * cost) * G + b);
    std::sort(keys.begin(), keys.end());
    for (i64 i = 0; i < rest; ++i) counts[keys[i] % G] += 1;
  }
}

// A CTA's rows in the table: its long cut-0 rows, its long later-cut rows, its short rows
// (``inference_lists``), each in placement order.  Rows are collected as (3 * CTA + part, row) and
// laid out by a stable counting sort.
using Placed = Vec<std::pair<i64, Row>>;

// ``also`` (when given): each placed row adds ``also_cost`` to its CTA there as well.
void LptPlace(Vec<i64>& loads, i64 cost, const Vec<Row>& rows, Placed& placed,
              Vec<i64>* also = nullptr, i64 also_cost = 0) {
  i64 G = loads.size();
  Rounds r = LptRounds(loads, cost, rows.size());
  size_t at = 0;
  for (; at < r.head.size() && at < rows.size(); ++at) {
    placed.push_back({3 * r.head[at] + 2, rows[at]});
    loads[r.head[at]] += cost;
    if (also != nullptr) (*also)[r.head[at]] += also_cost;
  }
  at = r.head.size();
  if (r.full) {
    size_t end = at + r.full * G;
    for (size_t j = 0; j < r.phase.size(); ++j) {
      i64 b = r.phase[j];
      for (size_t i = at + j; i < end; i += G) placed.push_back({3 * b + 2, rows[i]});
      loads[b] += r.full * cost;
      if (also != nullptr) (*also)[b] += r.full * also_cost;
    }
    at = end;
  }
  for (size_t i = 0; i < r.tail.size() && at + i < rows.size(); ++i) {
    placed.push_back({3 * r.tail[i] + 2, rows[at + i]});
    loads[r.tail[i]] += cost;
    if (also != nullptr) (*also)[r.tail[i]] += also_cost;
  }
}

// The plan rows of ``placed`` grouped by CTA (stable), and the CTAs' row offsets.
void LayOut(const Placed& placed, i64 G, Vec<i64>& count, Vec<Row>* rows, Vec<i64>* offsets) {
  count.assign(3 * G + 1, 0);
  for (const auto& pr : placed) ++count[pr.first + 1];
  for (i64 b = 0; b < 3 * G; ++b) count[b + 1] += count[b];
  offsets->resize(G + 1);
  for (i64 b = 0; b <= G; ++b) (*offsets)[b] = count[3 * b];
  rows->resize(placed.size());
  for (const auto& pr : placed) (*rows)[count[pr.first]++] = pr.second;
}

// A launch: the rows in table order, the build, the grid, the CTAs' row offsets (split build);
// ``fixed``: per CTA, the summed cost of its rows of uncut sequences (``Build`` of a judged batch,
// for ``RecordCuts``).
struct Plan {
  Vec<Row> rows;
  bool split = false;
  i64 grid = 1;
  Vec<i64> offsets;
  Vec<i64> fixed;
};

// ``_V6Split``
struct SplitCand {
  i64 name;
  bool record;
  Map<i64, Decision> dec;
  Vec<i64> longs;
  // placement cost -> [(sequences, calibrated cost)], iterated by placement cost descending
  Map<i64, Vec<std::pair<Vec<i64>, i64>>, std::greater<i64>> shorts;
  i64 items = 0, grid = 1, bound = 0, total = 0, top = 0;
};

// ``_V6Block``
struct BlockCand {
  i64 name;
  bool balanced;
  Vec<i64> order;
  Vec<std::pair<i64, i64>> runs;  // (rows, cost) in row order
  i64 items = 0, grid = 1, bound = 0, total = 0, top = 0;
  bool ok = true;
  // balanced placement
  Vec<i64> cap, assign;
  i64 least = 0;
};

i64 BlockRowCost(const Params& P, i64 tokens, i64 n) {
  if (tokens == 1) return P[kBlockDecode];
  return n * CeilDiv(tokens, 64) * P[kBlockChunk] + P[kBlockItem];
}

i64 SplitRowCost(const Params& P, const Row& row, i64 chunks, i64 tokens, i64 n) {
  i64 head = row[1], cut = row[2], span = row[3];
  if (span == 0) return P[kItem];
  i64 end;
  if (span < 0) {
    if (cut >= chunks) return 0;
    i64 align = SplitAlign(n), padded = align * CeilDiv(chunks, align);
    i64 at = head * padded + cut;
    end = std::min((FloorDiv(at, -span) + 1) * -span - head * padded, chunks);
  } else {
    end = std::min(cut + span, chunks);
  }
  if (tokens == 1) return P[kDecode];
  return std::max<i64>(end - cut, 0) * P[kChunk] + P[kItem] + (cut > 0 ? P[kWarmup] : 0);
}

struct Chooser {
  const Params& P;
  const Batch& bt;
  Model model;
  // scratch buffers reused across candidates
  Vec<i64> cloads_, ploads_, counts_, idle_, loads_, count_, costs_;
  Vec<Row> rows_;
  Placed placed_;

  // ``judge``: the launch's cut rules are wanted (``RecordCuts``); they are computed only where a
  // sequence is longer than kNearChunks chunks
  Chooser(const Params& p, const Batch& b, bool judge = false)
      : P(p),
        bt(b),
        model{p, b, {}},
        judge_(judge && !b.distinct.empty() && b.distinct.back() > p[kNearChunks]) {}
  const bool judge_;

  // The summed and the largest cost of the rows of a sequence cut by ``d`` under the warm-up need
  // "no cut saturates" of ``ScenarioTime``: a row of a (sequence, head) of two scenario rows or
  // more costs its scan (``item``), the cut-0 one the whole sequence; any other row its fixed cost
  // (``SplitRowCost``).
  std::array<i64, 2> NoSatStats(i64 chunks, Decision d) {
    CutShape& cs = const_cast<CutShape&>(model.Shape(chunks, d));
    if (cs.nosat[0] >= 0) return cs.nosat;
    auto scen = [&](const Row& r) {
      return r[3] != 0 && r[2] < chunks && !(r[2] == 0 && r[3] >= chunks);
    };
    Vec<i64> per(bt.H, 0);
    for (const Row& r : cs.rows)
      if (scen(r)) ++per[r[1]];
    i64 sum = 0, top = 0;
    for (const Row& r : cs.rows) {
      // a cut sequence has more than one token (the ``tokens`` of SplitRowCost only tells a 1-token
      // row)
      i64 e = scen(r) && per[r[1]] >= 2 ? (r[2] ? P[kItem] : chunks * P[kChunk] + P[kItem])
                                        : SplitRowCost(P, r, chunks, 2, bt.n);
      sum += e;
      top = std::max(top, e);
    }
    cs.nosat = {sum, top};
    return cs.nosat;
  }

  // A lower bound of ``ScenarioTime(-1)`` of the plan ``Build(c)``: its rows' costs when no cut
  // saturates, spread over its grid, or its largest row.
  i64 NoSatBound(const SplitCand& c) {
    i64 total = 0, top = 0;
    for (i64 q : c.longs) {
      i64 chunks = bt.chunks[q];
      auto st = NoSatStats(chunks, c.dec.at(chunks));
      total += st[0];
      top = std::max(top, st[1]);
    }
    for (const auto& [pc, groups] : c.shorts)
      for (const auto& g : groups) {
        total += bt.H * static_cast<i64>(g.first.size()) * g.second;
        top = std::max(top, g.second);
      }
    return P[kFixed] + std::max(top, CeilDiv(total, c.grid));
  }

  SplitCand MakeSplit(i64 name, const Map<i64, Decision>& dec, bool record) {
    SplitCand c;
    c.name = name;
    c.record = record;
    c.dec = dec;
    i64 rows = 0, total = 0, top = 0;
    for (const auto& [length, seqs] : bt.by_len) {
      i64 chunks = bt.chunk_of.at(length);
      Decision d = dec.at(chunks);
      i64 count = seqs.size();
      if (d.p != 1) {
        c.longs.insert(c.longs.end(), seqs.begin(), seqs.end());
        auto st = model.CutStats(chunks, d);
        rows += st[0] * count;
        total += st[1] * count;
        top = std::max(top, st[2]);
        continue;
      }
      i64 cc = length == 0 ? P[kItem] : length == 1 ? P[kDecode] : chunks * P[kChunk] + P[kItem];
      i64 pc = record ? chunks + P[kInfItemCost] : cc;
      c.shorts[pc].push_back({seqs, cc});
      rows += bt.H * count;
      total += bt.H * count * cc;
      top = std::max(top, cc);
    }
    std::sort(c.longs.begin(), c.longs.end());
    c.items = rows;
    c.grid = std::max<i64>(1, std::min(bt.sm, rows));
    c.bound = P[kFixed] + std::max(top, CeilDiv(total, c.grid));
    c.total = total;
    c.top = top;
    return c;
  }

  // the loads of a cut's rows dealt round-robin over G CTAs from CTA ``shift`` on
  void AddCutLoads(Vec<i64>& loads, i64 chunks, Decision d, i64 shift, bool record) {
    const auto& costs = model.CutCosts(chunks, d, record);
    i64 G = loads.size(), b = shift % G;
    for (size_t i = 0; i < costs.size(); ++i) {
      loads[b] += costs[i];
      if (++b == G) b = 0;
    }
  }

  i64 Cost(const SplitCand& c) {
    i64 G = c.grid, H = bt.H;
    Vec<i64>& cloads = cloads_;
    Vec<i64>& ploads = ploads_;
    cloads.assign(G, 0);
    ploads.assign(G, 0);
    i64 at = 0;
    for (i64 q : c.longs) {
      i64 chunks = bt.chunks[q];
      Decision d = c.dec.at(chunks);
      i64 shift = at % G;
      AddCutLoads(cloads, chunks, d, shift, false);
      if (c.record) AddCutLoads(ploads, chunks, d, shift, true);
      at += d.p == 0 ? static_cast<i64>(model.Shape(chunks, d).ks.size()) : bt.H * d.p;
    }
    if (!c.record) ploads.assign(cloads.begin(), cloads.end());
    for (const auto& [pc, groups] : c.shorts) {
      i64 seqs = 0;
      bool one = true;
      for (const auto& g : groups) {
        seqs += g.first.size();
        one = one && g.second == groups[0].second;
      }
      i64 k = H * seqs;
      if (one) {
        i64 cc = groups[0].second;
        Vec<i64>& counts = counts_;
        LptCounts(ploads, pc, k, counts, idle_);
        for (i64 b = 0; b < G; ++b) {
          if (c.record) {
            ploads[b] += counts[b] * pc;
            cloads[b] += counts[b] * cc;
          } else {
            cloads[b] += counts[b] * cc;
          }
        }
        if (!c.record) ploads.assign(cloads.begin(), cloads.end());
        continue;
      }
      Vec<std::pair<i64, i64>> per_seq;
      for (const auto& g : groups)
        for (i64 q : g.first) per_seq.push_back({q, g.second});
      std::sort(per_seq.begin(), per_seq.end());
      Rounds r = LptRounds(ploads, pc, k);
      Vec<i64> slots(r.head);
      for (i64 f = 0; f < r.full; ++f) slots.insert(slots.end(), r.phase.begin(), r.phase.end());
      slots.insert(slots.end(), r.tail.begin(), r.tail.end());
      size_t i = 0;
      for (const auto& [q, cc] : per_seq)
        for (i64 h = 0; h < H && i < slots.size(); ++h, ++i) {
          cloads[slots[i]] += cc;
          ploads[slots[i]] += pc;
        }
    }
    return P[kFixed] + *std::max_element(cloads.begin(), cloads.end());
  }

  Plan Build(const SplitCand& c) {
    i64 G = c.grid, H = bt.H;
    i64 count = 0;
    for (i64 q : c.longs) {
      i64 chunks = bt.chunks[q];
      count += static_cast<i64>(model.Shape(chunks, c.dec.at(chunks)).rows.size());
    }
    // ``inference_lists``: the long rows dealt round-robin, each CTA's cut-0 rows first when a CTA
    // holds several
    Placed& placed = placed_;
    placed.clear();
    Vec<i64>& loads = loads_;
    loads.assign(G, 0);
    i64 i = 0;
    for (i64 q : c.longs) {
      i64 chunks = bt.chunks[q];
      Decision d = c.dec.at(chunks);
      const CutShape& cs = model.Shape(chunks, d);
      const auto& costs = model.CutCosts(chunks, d, c.record);
      for (size_t j = 0; j < cs.rows.size(); ++j, ++i) {
        const Row& r = cs.rows[j];
        i64 b = count <= G ? i : i % G;
        placed.push_back({3 * b + (count > G && r[2] != 0 ? 1 : 0), Row{q, r[1], r[2], r[3]}});
        loads[b] += costs[j];
      }
    }
    Vec<Row>& rows = rows_;
    Plan plan;
    // a judged batch's plan: per CTA, the summed cost of its uncut sequences' rows (``RecordCuts``)
    Vec<i64>* fixed = judge_ ? &plan.fixed : nullptr;
    if (judge_) plan.fixed.assign(G, 0);
    for (const auto& [pc, groups] : c.shorts) {
      Vec<i64> seqs;
      bool one = true;  // the groups' rows cost alike
      for (const auto& g : groups) {
        seqs.insert(seqs.end(), g.first.begin(), g.first.end());
        one = one && g.second == groups[0].second;
      }
      if (groups.size() > 1) std::sort(seqs.begin(), seqs.end());
      rows.clear();
      rows.reserve(seqs.size() * H);
      for (i64 q : seqs)
        for (i64 h = 0; h < H; ++h) rows.push_back(Row{q, h, 0, bt.chunks[q]});
      size_t from = placed.size();
      LptPlace(loads, pc, rows, placed, one ? fixed : nullptr, groups[0].second);
      if (fixed != nullptr && !one)
        for (size_t i = from; i < placed.size(); ++i) {
          i64 q = placed[i].second[0], len = bt.lens[q];
          i64 cost = len == 0   ? P[kItem]
                     : len == 1 ? P[kDecode]
                                : bt.chunks[q] * P[kChunk] + P[kItem];
          (*fixed)[placed[i].first / 3] += cost;
        }
    }
    plan.split = true;
    plan.grid = G;
    LayOut(placed, G, count_, &plan.rows, &plan.offsets);
    return plan;
  }

  BlockCand MakeBlock(i64 name, bool balanced) {
    BlockCand c;
    c.name = name;
    c.balanced = balanced;
    Map<i64, Vec<std::pair<i64, i64>>, std::greater<i64>> by_blocks;
    for (const auto& [length, seqs] : bt.by_len)
      if (length > 0)
        for (i64 q : seqs) by_blocks[CeilDiv(length, 64)].push_back({q, length});
    i64 total = 0, top = 0;
    for (auto& [blocks, group] : by_blocks) {
      std::sort(group.begin(), group.end());
      for (const auto& [q, length] : group) {
        c.order.push_back(q);
        i64 cost = BlockRowCost(P, length, bt.n);
        if (!c.runs.empty() && c.runs.back().second == cost)
          c.runs.back().first += bt.H;
        else
          c.runs.push_back({bt.H, cost});
        total += bt.H * cost;
        top = std::max(top, cost);
      }
    }
    c.items = static_cast<i64>(c.order.size()) * bt.H;
    c.grid = std::max<i64>(1, std::min(bt.sm, c.items));
    c.bound = P[kBlockFixed] + std::max(top, CeilDiv(total, c.grid));
    c.total = total;
    c.top = top;
    if (balanced) {
      i64 least = 0, big = 0;
      bool first = true;
      for (const auto& rc : c.runs) {
        least = first ? rc.second : std::min(least, rc.second);
        first = false;
      }
      for (const auto& rc : c.runs)
        if (rc.second > least) big += rc.first;
      c.ok = 0 < big && big <= 4 * c.grid;
    }
    return c;
  }

  i64 Cost(BlockCand& c) {
    i64 G = c.grid;
    if (!c.balanced) {
      Vec<i64> loads(G, 0);
      i64 pos = 0;
      for (const auto& [rows, cost] : c.runs)
        for (i64 i = 0; i < rows; ++i, ++pos) loads[pos % G] += cost;
      return P[kBlockFixed] + *std::max_element(loads.begin(), loads.end());
    }
    i64 R = c.items;
    i64 least = c.runs[0].second;
    for (const auto& rc : c.runs) least = std::min(least, rc.second);
    c.cap.assign(G, 0);
    for (i64 b = 0; b < G; ++b) c.cap[b] = R / G + (b < R % G ? 1 : 0);
    Vec<i64> used(G, 0), loads(G, 0);
    using Key = std::pair<i64, i64>;
    std::priority_queue<Key, Vec<Key>, std::greater<Key>> heap;
    for (i64 b = 0; b < G; ++b) heap.push({c.cap[b] * least, b});
    Vec<std::pair<i64, i64>> big;
    for (const auto& rc : c.runs)
      if (rc.second > least) big.push_back(rc);
    std::stable_sort(big.begin(), big.end(),
                     [](const auto& a, const auto& b) { return a.second > b.second; });
    c.assign.clear();
    for (const auto& [rows, cost] : big)
      for (i64 i = 0; i < rows; ++i) {
        auto [key, b] = heap.top();
        heap.pop();
        used[b] += 1;
        loads[b] += cost;
        c.assign.push_back(b);
        if (used[b] < c.cap[b]) heap.push({loads[b] + (c.cap[b] - used[b]) * least, b});
      }
    i64 top = 0;
    for (i64 b = 0; b < G; ++b) top = std::max(top, loads[b] + (c.cap[b] - used[b]) * least);
    c.least = least;
    return P[kBlockFixed] + top;
  }

  Plan Build(BlockCand& c) {
    i64 G = c.grid, H = bt.H;
    Vec<Row> rows;
    rows.reserve(c.items);
    for (i64 q : c.order)
      for (i64 h = 0; h < H; ++h) rows.push_back(Row{q, h, 0, CeilDiv(bt.lens[q], 64)});
    Plan plan;
    plan.split = false;
    plan.grid = G;
    if (!c.balanced) {
      plan.rows = std::move(rows);
      return plan;
    }
    if (c.assign.empty()) Cost(c);
    Vec<i64> cost_of(rows.size());
    for (size_t i = 0; i < rows.size(); ++i)
      cost_of[i] = BlockRowCost(P, bt.lens[rows[i][0]], bt.n);
    Vec<i64> big;
    for (size_t i = 0; i < rows.size(); ++i)
      if (cost_of[i] > c.least) big.push_back(i);
    std::stable_sort(big.begin(), big.end(), [&](i64 a, i64 b) { return cost_of[a] > cost_of[b]; });
    // per CTA: its big rows in assignment order, then the next cheapest rows up to its capacity;
    // the table takes the CTAs' r-th rows for r = 0, 1, ...
    Vec<i64> start(G + 1, 0), fill(G, 0);
    for (i64 b = 0; b < G; ++b) start[b + 1] = start[b] + c.cap[b];
    Vec<Row> flat(start[G]);
    for (size_t i = 0; i < big.size(); ++i) {
      i64 b = c.assign[i];
      flat[start[b] + fill[b]++] = rows[big[i]];
    }
    size_t rest = 0;
    i64 rounds = 0;
    for (i64 b = 0; b < G; ++b) {
      while (fill[b] < c.cap[b]) {
        while (cost_of[rest] > c.least) ++rest;
        flat[start[b] + fill[b]++] = rows[rest++];
      }
      rounds = std::max(rounds, c.cap[b]);
    }
    plan.rows.reserve(flat.size());
    for (i64 r = 0; r < rounds; ++r)
      for (i64 b = 0; b < G; ++b)
        if (r < c.cap[b]) plan.rows.push_back(flat[start[b] + r]);
    return plan;
  }

  // ``_v6_scenario_time`` over a plan prepared once: per CTA the cost of its rows that no warm-up
  // need changes (a row of no cut sequence-head, or alone in its sequence-head), and its other
  // rows: per row of a cut (sequence, head) its cut, the next cut of that (sequence, head) (else
  // the chunk count) and the range of its ascending cuts in ``cuts``.
  struct RowInfo {
    i64 cut, next, chunks;
    i64 lo, hi;  // its (sequence, head)'s cuts: cuts[lo, hi); lo < 0: a row of a fixed cost
  };
  struct Prepared {
    bool split = false;
    i64 grid = 1, block_time = 0;
    Vec<i64> fixed;     // per CTA: the summed cost of its fixed rows
    Vec<i64> start;     // per CTA: its other rows, ``rows[start[b], start[b + 1])``
    Vec<RowInfo> rows;  // the rows of cut (sequence, head)s, CTA by CTA in table order
    Vec<i64> cuts;
  };

  void Prepare(const Plan& plan, Prepared* out, Vec<i64>* needs) {
    out->split = plan.split;
    out->grid = plan.grid;
    if (!plan.split) {
      Vec<i64>& loads = loads_;
      loads.assign(plan.grid, 0);
      for (size_t i = 0; i < plan.rows.size(); ++i)
        loads[i % plan.grid] += BlockRowCost(P, bt.lens[plan.rows[i][0]], bt.n);
      out->block_time = P[kBlockFixed] + *std::max_element(loads.begin(), loads.end());
      return;
    }
    size_t R = plan.rows.size();
    Vec<RowInfo>& info = info_;
    info.assign(R, RowInfo{0, 0, 0, -1, -1});
    out->cuts.clear();
    out->cuts.reserve(R);
    // the rows of every (sequence, head) that are neither a state copy nor a pad, ordered by
    // (sequence, head, cut); a row of an uncut sequence (cut 0, its span the whole sequence) is the
    // only row of its (sequence, head), so it keeps its fixed cost unsorted
    Vec<std::array<i64, 3>>& keyed = keyed_;
    keyed.clear();
    keyed.reserve(R);
    for (size_t i = 0; i < R; ++i) {
      const Row& r = plan.rows[i];
      i64 chunks = bt.chunks[r[0]];
      if (r[3] != 0 && r[2] < chunks && !(r[2] == 0 && r[3] >= chunks))
        keyed.push_back({r[0] * bt.H + r[1], r[2], static_cast<i64>(i)});
    }
    // ordered by (sequence * H + head, cut, row): a counting sort by (sequence, head) then an
    // insertion sort of each group by (cut, row) when the groups are few, else one sort
    i64 groups = static_cast<i64>(bt.lens.size()) * bt.H;
    if (groups <= 4 * static_cast<i64>(keyed.size()) + 1024) {
      Vec<i64>& start = packed_;
      start.assign(groups + 1, 0);
      for (const auto& k : keyed) ++start[k[0] + 1];
      for (i64 g = 0; g < groups; ++g) start[g + 1] += start[g];
      Vec<std::array<i64, 3>>& sorted = sorted_;
      sorted.resize(keyed.size());
      for (const auto& k : keyed) sorted[start[k[0]]++] = k;
      for (size_t a = 0, b; a < sorted.size(); a = b) {
        for (b = a + 1; b < sorted.size() && sorted[b][0] == sorted[a][0];) ++b;
        for (size_t k = a + 1; k < b; ++k)
          for (size_t j = k;
               j > a && (sorted[j][1] < sorted[j - 1][1] ||
                         (sorted[j][1] == sorted[j - 1][1] && sorted[j][2] < sorted[j - 1][2]));
               --j)
            std::swap(sorted[j], sorted[j - 1]);
      }
      keyed.swap(sorted);
    } else {
      std::sort(keyed.begin(), keyed.end());
    }
    for (size_t a = 0, b; a < keyed.size(); a = b) {
      for (b = a + 1; b < keyed.size() && keyed[b][0] == keyed[a][0];) ++b;
      if (b - a < 2) continue;
      i64 lo = out->cuts.size(), hi = lo + static_cast<i64>(b - a);
      for (size_t k = a; k < b; ++k) {
        out->cuts.push_back(keyed[k][1]);
        if (keyed[k][1] > 0 && keyed[k][1] <= P[kWarmupCap]) needs->push_back(keyed[k][1]);
      }
      i64 chunks = bt.chunks[plan.rows[keyed[a][2]][0]];
      for (size_t k = a; k < b; ++k)
        info[keyed[k][2]] =
            RowInfo{keyed[k][1], k + 1 < b ? keyed[k + 1][1] : chunks, chunks, lo, hi};
    }
    // per CTA: the fixed rows' summed cost and the other rows
    i64 G = plan.grid;
    const Vec<i64>& off = plan.offsets;
    out->fixed.assign(G, 0);
    out->start.assign(G + 1, 0);
    out->rows.clear();
    out->rows.reserve(keyed.size());
    for (i64 b = 0; b < G; ++b) {
      out->start[b] = static_cast<i64>(out->rows.size());
      for (i64 i = off[b]; i < off[b + 1]; ++i) {
        if (info[i].lo >= 0) {
          out->rows.push_back(info[i]);
          continue;
        }
        const Row& r = plan.rows[i];
        out->fixed[b] += SplitRowCost(P, r, bt.chunks[r[0]], bt.lens[r[0]], bt.n);
      }
    }
    out->start[G] = static_cast<i64>(out->rows.size());
  }

  i64 ScenarioTime(const Prepared& pl, i64 W) {
    if (!pl.split) return pl.block_time;
    bool live = W >= 0 && W <= P[kWarmupCap];
    i64 warm = live ? std::max(P[kWarmup], W * P[kChunk]) : 0;
    i64 top = 0;
    const i64* cuts = pl.cuts.data();
    for (i64 b = 0; b < pl.grid; ++b) {
      i64 load = pl.fixed[b];
      for (i64 i = pl.start[b]; i < pl.start[b + 1]; ++i) {
        const RowInfo& r = pl.rows[i];
        if (r.cut && !(live && r.cut >= W)) {
          load += P[kItem];  // an unsaturated cut: its scan
          continue;
        }
        i64 end = r.chunks;
        if (live) {
          if (r.cut) {
            end = r.next;
          } else {
            const i64* nx = std::upper_bound(cuts + r.lo, cuts + r.hi, W - 1);
            if (nx != cuts + r.hi) end = *nx;
          }
        }
        load += (end - r.cut) * P[kChunk] + P[kItem] + (r.cut ? warm : 0);
      }
      top = std::max(top, load);
    }
    return P[kFixed] + top;
  }

  // ``ref`` prepared once (with its cuts in ``ref_needs``); its scenario times memoized by W in
  // ``ref_times``.  The scenario "no cut saturates", the one a cut candidate most often loses, is
  // checked first (every scenario must hold, so the order leaves the verdict unchanged).
  bool Robust(const Plan& cand, const Prepared& ref, const Vec<i64>& ref_needs,
              Vec<std::pair<i64, i64>>* ref_times) {
    cand_needs_.clear();
    Prepare(cand, &cand_, &cand_needs_);
    Vec<i64> needs(ref_needs);
    needs.insert(needs.end(), cand_needs_.begin(), cand_needs_.end());
    std::sort(needs.begin(), needs.end());
    needs.erase(std::unique(needs.begin(), needs.end()), needs.end());
    needs.insert(needs.begin(), -1);  // no cut saturates
    for (i64 W : needs)
      if (100 * ScenarioTime(cand_, W) > (100 + P[kRobust]) * RefTime(ref, W, ref_times))
        return false;
    return true;
  }
  // ``ScenarioTime(ref, W)`` memoized by W in ``times``
  i64 RefTime(const Prepared& ref, i64 W, Vec<std::pair<i64, i64>>* times) {
    for (const auto& [w, t] : *times)
      if (w == W) return t;
    i64 t = ScenarioTime(ref, W);
    times->push_back({W, t});
    return t;
  }
  Prepared cand_;
  Vec<i64> cand_needs_;
  Vec<RowInfo> info_;
  Vec<std::array<i64, 3>> keyed_, sorted_;
  Vec<i64> packed_;
  Vec<i64> acc_;  // RecordCuts' per-CTA sums
};

// ``_v6_record_cuts``: whether the launch of ``plan`` (``ch.Build(*cand)`` of a judged batch, see
// ``Chooser``) takes the cuts of record: over the warm-up needs W = kNearChunks / 2^k (k = 5 .. 0),
// the record rules' largest ratio of the modeled time (``ScenarioTime``) to the lesser of the two
// rules' is below the near-start rule's, under which a row of a sequence of more than kNearChunks
// chunks takes its cut whatever W and warms up ``max(warmup, min(cut, W) chunk)``.  The rows of the
// uncut sequences cost alike under both rules and every W: their per-CTA sum is the build's
// ``plan.fixed``.  The cut sequences' rows are their cut shapes' rows, dealt round-robin over the
// CTAs from CTA 0 in ``cand.longs`` order (``Build``); a shape row runs ``ks`` chunks to its next
// cut, and the cut-0 row of a (sequence, head) finds its first cut at or past W from that next cut
// in steps of the span (a uniform cut every ``span`` chunks, a V8-BAL cut every ``slot``).  So one
// pass over the cut shapes' rows and one over the CTAs: no plan row is read, no division made.
constexpr int kRecordNeeds = 6;
bool RecordCuts(Chooser& ch, const SplitCand* cand, const Plan& plan) {
  if (!ch.judge_ || cand == nullptr || !plan.split) return false;
  const Params& P = ch.P;
  const Batch& bt = ch.bt;
  constexpr int K = kRecordNeeds;
  const i64 chunk = P[kChunk], item = P[kItem], warmup = P[kWarmup];
  i64 Ws[K], warm[K], near[K] = {}, record[K] = {};
  bool live[K];
  int lives = 0;  // the live needs (at most the cap) are the first ``lives`` (W ascending)
  for (int k = 0; k < K; ++k) {
    Ws[k] = P[kNearChunks] >> (K - 1 - k);
    live[k] = Ws[k] <= P[kWarmupCap];
    warm[k] = live[k] ? std::max(warmup, Ws[k] * chunk) : 0;
    lives += live[k];
  }
  // a cut at least ``sat`` chunks in saturates under every live need, where both rules give its row
  // ``run + warm``: summed per CTA (``runs``, ``count``)
  const i64 sat = lives ? Ws[lives - 1] : 0;
  // per CTA: runs, count, then the near-start and the record rules' sums per need
  constexpr int S = 2 + 2 * K;
  const i64 G = plan.grid;
  Vec<i64>& acc = ch.acc_;
  acc.assign(G * S, 0);
  i64 b = 0;  // the CTA of the next cut row (round-robin)
  for (i64 q : cand->longs) {
    const i64 chunks = bt.chunks[q];
    const CutShape& cs = ch.model.Shape(chunks, cand->dec.at(chunks));
    const bool longer = chunks > P[kNearChunks];
    const size_t R = cs.rows.size();
    for (size_t j = 0; j < R; ++j, b = b + 1 == G ? 0 : b + 1) {
      if (cs.kinds[j] < 0) continue;  // a pad row (its cut at the sequence end): no cost
      i64* a = &acc[b * S];
      i64* ln = a + 2;
      i64* lr = a + 2 + K;
      const Row& r = cs.rows[j];
      const i64 cut = r[2], next = cut + cs.ks[j];
      if (cut == 0) {
        // the (sequence, head)'s cuts past 0: ``next``, then every span or slot (below ``chunks``)
        const i64 step = r[3] > 0 ? r[3] : -r[3];
        i64 past = next;
        for (int k = 0; k < K; ++k) {
          i64 end = chunks;  // the first cut at or past W
          if (live[k] && next < chunks) {
            while (past < Ws[k]) past += step;
            end = std::min(past, chunks);
          }
          lr[k] += end * chunk + item;
          ln[k] += (longer ? next : end) * chunk + item;
        }
        continue;
      }
      const i64 run = (next - cut) * chunk + item;
      if (cut >= sat) {
        a[0] += run;
        ++a[1];
        for (int k = lives; k < K; ++k) {  // no cut saturates: its scan
          lr[k] += item;
          ln[k] += longer ? run + std::max(warmup, std::min(cut, Ws[k]) * chunk) : item;
        }
        continue;
      }
      for (int k = 0; k < K; ++k) {
        i64 add = live[k] && cut >= Ws[k] ? run + warm[k] : item;  // else unsaturated: its scan
        lr[k] += add;
        ln[k] += longer ? run + std::max(warmup, std::min(cut, Ws[k]) * chunk) : add;
      }
    }
  }
  for (i64 c = 0; c < G; ++c) {
    const i64* a = &acc[c * S];
    for (int k = 0; k < K; ++k) {
      i64 shared = plan.fixed[c] + (k < lives ? a[0] + a[1] * warm[k] : 0);
      near[k] = std::max(near[k], shared + a[2 + k]);
      record[k] = std::max(record[k], shared + a[2 + K + k]);
    }
  }
  i64 nn = 1, nd = 1, rn = 1, rd = 1;  // each rules' largest ratio (numerator, denominator)
  for (int k = 0; k < K; ++k) {
    i64 n = near[k] + P[kFixed], r = record[k] + P[kFixed], least = std::min(n, r);
    if (n * nd > nn * least) nn = n, nd = least;
    if (r * rd > rn * least) rn = r, rd = least;
  }
  return rn * nd < nn * rd;
}

// The SLOW-GATE LAYOUT of a split launch (``_e2_apply`` in cake_jit.py, the reference) in native
// code, a pass of ``V6Launch`` / ``V6HybridLaunch`` after the pick (flags bit 5): the same layouts
// in the same order, the same placement, the same regret and band rules, so both give the same
// table bit for bit (tests/cpu/gdp checks it on random batches).
enum E2Param : int {
  kE2WSlow,
  kE2Band,
  kE2WswMin,
  kE2Kept,
  kE2KindShift,
  kE2LeadShift,
  kE2KindFast,
  kE2KindSlow,
  kE2NumNeeds,
  kE2Needs,  // then the needs, the switch needs' count and the switch needs
};

// ``_e2_row_cost``: a slow-gate row's modeled cost under the warm-up need ``W``
i64 E2RowCost(const Params& P, i64 chunks, i64 cut, i64 span, i64 W) {
  i64 cost = (std::min(cut + span, chunks) - cut) * P[kChunk] + P[kItem];
  if (cut) cost += std::max(P[kWarmup], std::min(W, cut) * P[kChunk]);
  return cost;
}

// ``_e2_cuts``: the (cut, span) rows of one (sequence, head) of ``chunks`` chunks
void E2Cuts(i64 chunks, i64 S, i64 lead, Vec<std::array<i64, 2>>& out) {
  out.clear();
  if (lead >= chunks) {
    out.push_back({0, chunks});
    return;
  }
  out.push_back({0, lead});
  for (i64 cut = lead; cut < chunks; cut += S) out.push_back({cut, S});
}

// The word of the E2Param words where the whole-sequence words start (after the switch needs):
// E2_WHOLE_WSW, the class count, then (heads, length, least and most 1-token sequences) per class.
i64 E2WholeAt(const Vec<i64>& E) {
  return kE2Needs + E[kE2NumNeeds] + 1 + E[kE2Needs + E[kE2NumNeeds]];
}

// ``_e2_whole``: the sequence of the whole-sequence slow-gate layout (E2_WHOLE) of a batch of one
// sequence of more than one token and 1-token ones, of a class's heads, length and 1-token count;
// -1 outside the classes.  O(1): the batch's sequences by length.
i64 E2Whole(const Vec<i64>& E, const Batch& bt) {
  if (bt.empty || bt.by_len.size() > 2) return -1;
  const i64 at = E2WholeAt(E);
  bool heads = false;  // a class of the batch's heads (before the batch's sequences are read)
  for (i64 c = 0; c < E[at + 1] && !heads; ++c) heads = E[at + 2 + 4 * c] == bt.H;
  if (!heads) return -1;
  i64 q = -1, len = 0, ones = 0;
  for (const auto& [l, seqs] : bt.by_len) {
    if (l == 1) {
      ones = static_cast<i64>(seqs.size());
    } else if (seqs.size() == 1) {
      q = seqs[0], len = l;
    } else {
      return -1;
    }
  }
  if (q < 0) return -1;
  for (i64 c = 0; c < E[at + 1]; ++c) {
    const i64* k = &E[at + 2 + 4 * c];
    if (bt.H == k[0] && len == k[1] && ones >= k[2] && ones <= k[3]) return q;
  }
  return -1;
}

// One slow-gate layout placed by ``_e2_place``.  Its rows are its pieces (sequence, cut, span)
// times the heads, piece-major (row ``piece * H + head``); every row of a piece has the piece's
// cost, so the rows by (-cost, index) are the pieces by (-cost, index), each with its heads in
// order, and the k-th of them goes to ``ctas[k]``.  A layout has at most ``sm`` rows
// (``H * pieces <= sm``): each CTA takes at most one, so ``_e2_alt_time`` is the larger of the
// most loaded CTA without a row and the CTAs with one.
struct E2Layout {
  i64 S, lead;
  Vec<std::array<i64, 3>> pieces;  // (sequence, cut, span), in row order
  Vec<i64> sorted;                 // the pieces by (-cost at E2_W_SLOW, index)
  Vec<i64> times;                  // ``_e2_alt_time`` at each need
};

// The slow-gate pass's pick of a split launch: its CTAs by (load, index), its layout and its switch
// need ``wsw`` (0 under "force").
struct E2Pick {
  Vec<i64> ctas;
  E2Layout best;
  i64 wsw = 0;
};

// The candidate names in V6_PLAN_CANDIDATES order: the split specs, then main, block, blockbal;
// ``cost`` is the pick's modeled time (``cost()`` of the Python candidate).
struct Choice {
  Plan plan;
  i64 name;
  i64 cost;
  const SplitCand* cand = nullptr;  // the split candidate of ``plan`` (in its ``Cands``), if any
  bool record_cuts = false;         // the launch's cut rules (``RecordCuts``)
  bool seq_slots = false;  // ``plan`` is the SEQUENCE SLOTS plan of the pick (``SeqSlots``)
  // the slow-gate pass (``E2FromPlan``): 1 its pick ``e2pick``, 0 none, -1 not decided here
  int e2 = -1;
  E2Pick e2pick;
};

// ``_v6_candidates``: the distinct candidates of a batch in V6_PLAN_CANDIDATES order and, per name,
// the candidate of its plan (``alias``; -1 when the name does not apply).
struct Cands {
  struct Cand {
    int kind;  // 0 split, 1 block
    size_t at;
  };
  Vec<SplitCand> splits;
  Vec<BlockCand> blocks;
  Vec<Cand> cands;
  Vec<i64> alias;  // name -> index in ``cands``
  size_t ref_at = 0;
  i64 bound(const Cand& c) const { return c.kind == 0 ? splits[c.at].bound : blocks[c.at].bound; }
  i64 name(const Cand& c) const { return c.kind == 0 ? splits[c.at].name : blocks[c.at].name; }
  const SplitCand* split(const Cand& c) const { return c.kind == 0 ? &splits[c.at] : nullptr; }
  i64 cost(Chooser& ch, const Cand& c) {
    return c.kind == 0 ? ch.Cost(splits[c.at]) : ch.Cost(blocks[c.at]);
  }
  Plan build(Chooser& ch, const Cand& c) {
    return c.kind == 0 ? ch.Build(splits[c.at]) : ch.Build(blocks[c.at]);
  }
};

// ``memo``: the decisions per chunk count of batches of the same heads, n and SM count (Decisions
// reads nothing else of the batch), shared by the whole batch and the other sequences of a hybrid.
Cands MakeCands(const Params& P, const Batch& bt, Chooser& ch,
                Map<i64, Vec<Decision>>* memo = nullptr) {
  Cands cs;
  i64 S = P.num_specs();
  i64 kMain = S, kBlock = S + 1, kBlockBal = S + 2;
  cs.alias.assign(S + 3, -1);
  Vec<Vec<Decision>> per;
  for (i64 c : bt.distinct) {
    if (memo == nullptr) {
      per.push_back(Decisions(P, bt, c));
      continue;
    }
    auto it = memo->find(c);
    if (it == memo->end()) it = memo->emplace(c, Decisions(P, bt, c)).first;
    per.push_back(it->second);
  }
  // distinct split candidates, first name wins
  Vec<Vec<Decision>> keys;
  i64 f48 = -1;  // the split spec of the record decisions (floor 48 with V8-BAL)
  for (i64 s = 0; s < S; ++s)
    if (P.spec_floor(s) == 48 && P.spec_bal(s)) {
      f48 = s;
      break;
    }
  TVM_FFI_ICHECK(f48 >= 0) << "the split specs hold no f48";
  Map<i64, Decision> record;
  for (i64 s = 0; s < S; ++s) {
    Vec<Decision> key;
    for (const auto& d : per) key.push_back(d[s]);
    auto seen = std::find(keys.begin(), keys.end(), key);
    Map<i64, Decision> dec;
    for (size_t i = 0; i < bt.distinct.size(); ++i) dec[bt.distinct[i]] = key[i];
    if (s == f48) record = dec;
    if (seen != keys.end()) {
      cs.alias[s] = seen - keys.begin();
      continue;
    }
    cs.alias[s] = keys.size();
    keys.push_back(key);
    cs.splits.push_back(ch.MakeSplit(s, dec, false));
  }
  bool record_split = bt.empty;
  for (const auto& [c, d] : record) record_split = record_split || d.p != 1;
  // candidates in order: splits, main (split of record) or none, block, blockbal
  for (size_t i = 0; i < cs.splits.size(); ++i) cs.cands.push_back({0, i});
  if (record_split) {
    cs.splits.push_back(ch.MakeSplit(kMain, record, true));
    cs.alias[kMain] = cs.cands.size();
    cs.cands.push_back({0, cs.splits.size() - 1});
  }
  if (!bt.empty) {
    cs.blocks.push_back(ch.MakeBlock(kBlock, false));
    BlockCand bal = ch.MakeBlock(kBlockBal, true);
    bal.order = cs.blocks[0].order;
    bal.runs = cs.blocks[0].runs;
    if (bal.ok) cs.blocks.push_back(bal);
    i64 block_at = cs.cands.size();
    for (size_t i = 0; i < cs.blocks.size(); ++i) cs.cands.push_back({1, i});
    cs.alias[kBlock] = block_at;
    cs.alias[kBlockBal] = bal.ok ? block_at + 1 : block_at;
    if (!record_split) cs.alias[kMain] = block_at;
  }
  // the plan of record: main, else the block candidate
  cs.ref_at = cs.alias[kMain];
  return cs;
}

// The pick of ``ChooseIn`` as the robustness rule prepared it, when it did (a hybrid reads it
// again): ``prep`` with its own cuts ``needs`` and its scenario times memoized by W.
struct PickPrep {
  bool have = false;
  Chooser::Prepared prep;
  Vec<i64> needs;
  Vec<std::pair<i64, i64>> times;
};

Choice ChooseIn(Chooser& ch, Cands& cs, PickPrep* keep = nullptr) {
  const Params& P = ch.P;
  const auto& cands = cs.cands;
  size_t ref_at = cs.ref_at;
  i64 ref_cost = cs.cost(ch, cands[ref_at]);
  i64 limit = (100 - P[kMargin]) * ref_cost;
  Vec<std::pair<i64, size_t>> fast;
  for (size_t i = 0; i < cands.size(); ++i) {
    if (i == ref_at || 100 * cs.bound(cands[i]) >= limit) continue;
    i64 c = cs.cost(ch, cands[i]);
    if (100 * c < limit) fast.push_back({c, i});
  }
  std::sort(fast.begin(), fast.end());
  Plan ref_plan;
  bool have_ref = false;
  Chooser::Prepared ref_prep;
  Vec<i64> ref_needs;
  Vec<std::pair<i64, i64>> ref_times;
  for (const auto& [c, i] : fast) {
    if (!have_ref) {
      ref_plan = cs.build(ch, cands[ref_at]);
      ch.Prepare(ref_plan, &ref_prep, &ref_needs);
      have_ref = true;
    }
    Plan plan = cs.build(ch, cands[i]);
    if (ch.Robust(plan, ref_prep, ref_needs, &ref_times)) {
      if (keep != nullptr) {
        keep->have = true;
        keep->prep = std::move(ch.cand_);
        keep->needs = std::move(ch.cand_needs_);
        keep->times.clear();
      }
      return {std::move(plan), cs.name(cands[i]), c, cs.split(cands[i])};
    }
  }
  if (!have_ref) {
    ref_plan = cs.build(ch, cands[ref_at]);
  } else if (keep != nullptr) {
    keep->have = true;
    keep->prep = std::move(ref_prep);
    keep->needs = std::move(ref_needs);
    keep->times = std::move(ref_times);
  }
  return {std::move(ref_plan), cs.name(cands[ref_at]), ref_cost, cs.split(cands[ref_at])};
}

// ``judge``: with the launch's cut rules (``RecordCuts``)
int E2FromPlan(Chooser& ch, const SplitCand& cand, const Plan& plan, bool record, const Vec<i64>& E,
               bool force, bool few, E2Pick& pick);

// ``_v6_seq_slots`` (SEQUENCE SLOTS): the plan of a pick that cuts every sequence of a batch of at
// least two (V8-BAL slots or spans): one slot size for all sequences, CTA b one full slot of one
// sequence (its cut-0 pieces first), the last CTA the slots' remainders.  False (``plan``
// untouched) when the rule does not apply (a sequence the pick does not cut: one piece per head).
bool SeqSlots(const Params& P, const Batch& bt, const SplitCand& cand, Plan& plan) {
  const i64 H = bt.H, n = bt.n, sm = bt.sm, N = static_cast<i64>(bt.lens.size());
  if (N < 2 || bt.empty) return false;
  for (i64 c : bt.chunks) {
    auto it = cand.dec.find(c);
    if (it == cand.dec.end() || it->second.p == 1) return false;
  }
  const i64 align = SplitAlign(n);
  Vec<i64> padded, tops;
  i64 sum = 0, most = 0;
  for (i64 c : bt.chunks) {
    padded.push_back(align * CeilDiv(c, align));
    tops.push_back(H * padded.back());
    sum += tops.back();
    most = std::max(most, padded.back());
  }
  i64 slot = align * CeilDiv(CeilDiv(sum, sm), align);
  for (;; slot += align) {
    i64 full = 0, rem = 0;
    for (i64 t : tops) full += t / slot, rem += t % slot;
    if (full + (rem ? 1 : 0) <= sm && rem <= slot) break;
  }
  if (slot < P[kBalMinSlot] || most > (P[kSplitMax] - 1) * slot) return false;
  Vec<Row> rows, rest, pieces;
  Vec<i64> offsets{0};
  auto cut0_first = [](const Row& a, const Row& b) {
    return std::make_tuple(a[2] != 0, a[0], a[1]) < std::make_tuple(b[2] != 0, b[0], b[1]);
  };
  for (i64 q = 0; q < N; ++q) {
    const i64 top = tops[q], pq = padded[q], chunks = bt.chunks[q];
    for (i64 k = 0; k * slot < top; ++k) {
      i64 lo = k * slot, hi = std::min((k + 1) * slot, top);
      const bool full = hi - k * slot == slot;
      pieces.clear();
      while (lo < hi) {
        i64 head = lo / pq, cut = lo % pq, end = std::min(hi, (head + 1) * pq);
        if (cut < chunks) pieces.push_back(Row{q, head, cut, -slot});
        lo = end;
      }
      if (!full) {
        rest.insert(rest.end(), pieces.begin(), pieces.end());
        continue;
      }
      std::stable_sort(pieces.begin(), pieces.end(), cut0_first);
      rows.insert(rows.end(), pieces.begin(), pieces.end());
      offsets.push_back(static_cast<i64>(rows.size()));
    }
  }
  if (!rest.empty()) {
    std::stable_sort(rest.begin(), rest.end(), cut0_first);
    rows.insert(rows.end(), rest.begin(), rest.end());
    offsets.push_back(static_cast<i64>(rows.size()));
  }
  plan.rows = std::move(rows);
  plan.split = true;
  plan.grid = static_cast<i64>(offsets.size()) - 1;
  plan.offsets = std::move(offsets);
  plan.fixed.clear();
  return true;
}

// The pick of a batch; with ``e2`` (the E2Param words, on the slow-gate search and few-long routes)
// the slow-gate pass of a split pick too (``force``: E2_MODE "force"; ``few``: the few-long route).
Choice Choose(const Params& P, const Batch& bt, bool judge, const Vec<i64>* e2 = nullptr,
              bool force = false, bool few = false, bool seq_slots = false) {
  Chooser ch(P, bt, judge);
  Cands cs = MakeCands(P, bt, ch);
  Choice choice = ChooseIn(ch, cs);
  // SEQUENCE SLOTS: the near-start rule and no slow-gate pass
  if (seq_slots && choice.cand != nullptr && choice.plan.split &&
      SeqSlots(P, bt, *choice.cand, choice.plan)) {
    choice.seq_slots = true;
    choice.e2 = 0;
    choice.cand = nullptr;
    return choice;
  }
  choice.record_cuts = RecordCuts(ch, choice.cand, choice.plan);
  // ``e2`` on the search and few-long routes only (``RouteE2``)
  if (e2 != nullptr && choice.cand != nullptr && choice.plan.split)
    choice.e2 = E2FromPlan(ch, *choice.cand, choice.plan, choice.record_cuts, *e2, force, few,
                           choice.e2pick);
  choice.cand = nullptr;  // ``cs`` ends here
  return choice;
}

Vec<i64> ReadInts(const tvm::ffi::Bytes& b, int64_t width, const char* what) {
  TVM_FFI_ICHECK(width == 4 || width == 8) << what << ": element width 4 or 8, got " << width;
  TVM_FFI_ICHECK(b.size() % width == 0)
      << what << ": " << b.size() << " bytes is not a multiple of " << width;
  Vec<i64> out(b.size() / width);
  for (size_t i = 0; i < out.size(); ++i) {
    if (width == 8) {
      std::memcpy(&out[i], b.data() + 8 * i, 8);
    } else {
      int32_t v;
      std::memcpy(&v, b.data() + 4 * i, 4);
      out[i] = v;
    }
  }
  return out;
}

// The parameter words of ``params``; with ``rest`` (flags bit 5, the slow-gate pass) the words
// after them go to ``rest``, else there are none.
Params ReadParams(const tvm::ffi::Bytes& params, Vec<i64>* rest = nullptr) {
  Params P{ReadInts(params, 8, "params")};
  const size_t size = static_cast<i64>(P.w.size()) >= kSpecs && P[kNumSpecs] >= 0
                          ? static_cast<size_t>(kSpecs + 2 * P[kNumSpecs])
                          : 0;
  TVM_FFI_ICHECK(size != 0 && (rest ? P.w.size() >= size : P.w.size() == size))
      << "cake_gdp_v6_plan: " << P.w.size() << " parameter words do not match the layout";
  if (rest != nullptr) {
    rest->assign(P.w.begin() + size, P.w.end());
    P.w.resize(size);
  }
  return P;
}

// ``_V6Batch``: the clamped lengths, the sequences of each length and their chunk counts.
Batch MakeBatch(const Vec<i64>& cu, i64 H, i64 n, i64 sm, i64 total) {
  Batch bt;
  bt.H = H;
  bt.n = n;
  bt.sm = sm;
  bt.total = total;
  i64 N = cu.size() - 1;
  i64 start = std::min(std::max<i64>(cu[0], 0), total);
  for (i64 q = 0; q < N; ++q) {
    i64 raw = cu[q + 1];
    i64 end = std::min(std::max(raw, start), total);
    i64 len = end - start;
    bt.lens.push_back(len);
    bt.by_len[len].push_back(q);
    start = std::min(std::max<i64>(raw, 0), total);
  }
  for (const auto& [len, seqs] : bt.by_len) {
    i64 c = SplitChunks(len, bt.n);
    bt.chunk_of[len] = c;
    bt.distinct.push_back(c);
  }
  std::sort(bt.distinct.begin(), bt.distinct.end());
  bt.distinct.erase(std::unique(bt.distinct.begin(), bt.distinct.end()), bt.distinct.end());
  for (i64 len : bt.lens) bt.chunks.push_back(bt.chunk_of[len]);
  bt.empty = bt.by_len.count(0) > 0;
  return bt;
}

// The header words 0-4 of ``choice`` (candidate, split, grid, rows, words; ``split`` bit 1: the
// launch takes the cuts of record) into ``words`` and its item words (``v6_item_words``: the rows,
// the csr offsets, the planned offsets ``cu``) after them.
void AppendItems(const Choice& choice, const Vec<i64>& cu, i64 sm_count, int64_t flags,
                 Vec<int32_t>& words) {
  const Plan& plan = choice.plan;
  TVM_FFI_ICHECK(plan.grid >= 1 && plan.grid <= sm_count)
      << "cake_gdp_v6_plan: grid " << plan.grid << " outside 1.." << sm_count;
  bool csr = flags & (plan.split ? 1 : 4), guard = flags & (plan.split ? 2 : 8);
  const size_t head = words.size();
  TVM_FFI_ICHECK(!csr || !plan.offsets.empty())
      << "cake_gdp_v6_plan: the csr build runs a plan with row offsets";
  // sized once, then written in place: the rows (one zero row when none), the csr offsets and
  // the guard
  words.resize(head + 4 * std::max<size_t>(plan.rows.size(), 1) + (csr ? plan.offsets.size() : 0) +
               (guard ? cu.size() + 1 : 0));
  int32_t* d = words.data() + head;
  if (plan.rows.empty()) d += 4;
  for (const Row& r : plan.rows) {
    d[0] = static_cast<int32_t>(r[0]), d[1] = static_cast<int32_t>(r[1]);
    d[2] = static_cast<int32_t>(r[2]), d[3] = static_cast<int32_t>(r[3]);
    d += 4;
  }
  if (csr)
    for (i64 o : plan.offsets) *d++ = static_cast<int32_t>(o);
  if (guard) {
    *d++ = static_cast<int32_t>(cu.size() - 1);
    for (i64 c : cu) *d++ = static_cast<int32_t>(c);
  }
  words[0] = static_cast<int32_t>(choice.name);
  words[1] = (plan.split ? 1 : 0) | (choice.record_cuts ? 2 : 0) | (choice.seq_slots ? 8 : 0);
  words[2] = static_cast<int32_t>(plan.grid);
  words[3] = static_cast<int32_t>(plan.rows.size());
  words[4] = static_cast<int32_t>(words.size() - head);
}

// ``V6Launch`` flags bit 4: the caller reads the plan alone (``prefill_v6_plan``), so no launch's
// cut rules are computed
constexpr int64_t kPlanOnly = 16;

tvm::ffi::Bytes Words(const Vec<int32_t>& words) {
  return tvm::ffi::Bytes(reinterpret_cast<const char*>(words.data()),
                         words.size() * sizeof(int32_t));
}

// ``V6Launch`` / ``V6HybridLaunch`` flags bit 5: the slow-gate pass after the pick of a split
// launch, its E2Param words after the parameter words; bit 6: E2_MODE "force".  The result's split
// word bit 2: the launch is the slow-gate one (the ``alt`` program's item table).
constexpr int64_t kE2 = 32, kE2Force = 64;
// ``V6Launch`` / ``V6HybridLaunch`` flags bit 7: the SEQUENCE SLOTS rule (``SeqSlots``); the
// result's split word bit 3: the launch runs its plan
constexpr int64_t kSeqSlots = 128;

// ``_e2_alt_time`` of the layout ``L`` placed on ``ctas`` at the need W, ``load0`` the CTAs' load
// of the rows of the other sequences
i64 E2AltTime(const Params& P, const Batch& bt, const Vec<i64>& load0, const Vec<i64>& ctas,
              const E2Layout& L, i64 W) {
  const i64 H = bt.H, sm = bt.sm;
  const i64 R = H * static_cast<i64>(L.pieces.size());
  i64 top = R < sm ? load0[ctas[sm - 1]] : 0;
  // the j-th piece's heads go to ctas[j H .. j H + H - 1], the last of them the most loaded
  for (i64 j = 0; j < static_cast<i64>(L.sorted.size()); ++j) {
    const auto& pc = L.pieces[L.sorted[j]];
    top =
        std::max(top, load0[ctas[j * H + H - 1]] + E2RowCost(P, bt.chunks[pc[0]], pc[1], pc[2], W));
  }
  return P[kFixed] + top;
}

// ``_e2_place``'s CTAs by (load, index) of the ``sm`` CTAs' loads ``load0``: the distinct loads
// (few: the other sequences' rows cost alike) counted, then the CTAs in index order per load; by a
// stable sort when they are many
void E2Ctas(const Vec<i64>& load0, i64 sm, Vec<i64>& ctas) {
  ctas.resize(sm);
  // each CTA's distinct load, one pass (at most 16 values)
  i64 vals[16];
  int nv = 0;
  Vec<uint8_t> idx(sm);
  i64 b = 0;
  for (; b < sm; ++b) {
    int v = 0;
    while (v < nv && vals[v] != load0[b]) ++v;
    if (v == nv) {
      if (nv == 16) break;
      vals[nv++] = load0[b];
    }
    idx[b] = static_cast<uint8_t>(v);
  }
  if (b < sm) {  // more distinct loads: a stable sort
    std::iota(ctas.begin(), ctas.end(), 0);
    std::stable_sort(ctas.begin(), ctas.end(), [&](i64 a, i64 c) { return load0[a] < load0[c]; });
    return;
  }
  // the CTAs counted by the rank of their load, in index order per load
  int rank[16], at[17] = {0};
  for (int v = 0; v < nv; ++v) {
    rank[v] = 0;
    for (int u = 0; u < nv; ++u) rank[v] += vals[u] < vals[v];
  }
  for (b = 0; b < sm; ++b) ++at[rank[idx[b]] + 1];
  for (int v = 0; v < nv; ++v) at[v + 1] += at[v];
  for (b = 0; b < sm; ++b) ctas[at[rank[idx[b]]]++] = b;
}

// ``lead`` of the form ``k`` of the span S (``_e2_layouts``): kind 0 one span (``lead = S``), kind
// 1 a lead row (``lead = min(cap, S + W)``, W E2_W_SLOW aligned down)
i64 E2Lead(const Params& P, const Vec<i64>& E, i64 align, i64 S, int k) {
  return k == 0 ? S : std::min(P[kNearChunks] / align * align, S + E[kE2WSlow] / align * align);
}

// ``_e2_layouts``: the candidate spans ``kinds[k]`` (ascending) of each form ``k`` of the long
// sequences ``longs``; false when no layout fits.  Of each form the E2_LAYOUTS_KEPT least spans of
// the candidate set that fit.  A form's row count only falls as S grows, so the spans that fit are
// those from the least one that fits, ``fit[k]`` (a bisection), and the candidates below the lesser
// of the two are never read (each candidate stream falls as its piece count grows).
bool E2Spans(const Params& P, const Vec<i64>& E, const Batch& bt, const Vec<i64>& longs,
             Vec<i64> (&kinds)[2]) {
  const i64 H = bt.H, sm = bt.sm;
  const i64 Wslow = E[kE2WSlow], align = SplitAlign(bt.n), cap = P[kNearChunks] / align * align;
  const i64 kept = E[kE2Kept], smax_p = P[kSplitMax];
  if (kept <= 0 || longs.empty()) return false;
  auto up = [&](i64 x) { return std::max(align, CeilDiv(x, align) * align); };
  auto fits = [&](i64 S, int k) {
    const i64 lead = E2Lead(P, E, align, S, k);
    i64 top = 0, sum = 0;
    for (i64 q : longs) {
      const i64 chunks = bt.chunks[q];
      const i64 ps = lead >= chunks ? 1 : 1 + CeilDiv(chunks - lead, S);
      top = std::max(top, ps);
      sum += ps;
    }
    return top <= smax_p && H * sum <= sm;
  };
  i64 smax = align;  // the largest candidate: ``up(chunks)`` of the longest sequence (p = 1)
  for (i64 q : longs) smax = std::max(smax, up(bt.chunks[q]));
  constexpr i64 kNone = std::numeric_limits<i64>::max();
  i64 fit[2] = {kNone, kNone};
  for (int k = 0; k < 2; ++k) {
    if (!fits(smax, k)) continue;
    i64 lo = 1, hi = smax;
    while (lo < hi) {
      const i64 mid = lo + (hi - lo) / 2;
      if (fits(mid, k)) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    fit[k] = lo;
  }
  const i64 floor_s = std::min(fit[0], fit[1]);
  if (floor_s == kNone) return false;
  kinds[0].reserve(kept);
  kinds[1].reserve(kept);
  auto offer = [&](i64 S) {
    for (int k = 0; k < 2; ++k) {
      if (S < fit[k] || (k == 1 && E2Lead(P, E, align, S, 1) == S)) continue;
      Vec<i64>& v = kinds[k];
      const size_t at = std::lower_bound(v.begin(), v.end(), S) - v.begin();
      if (at < v.size() && v[at] == S) continue;
      if (static_cast<i64>(v.size()) >= kept) {
        if (at == v.size()) continue;
        v.pop_back();
      }
      v.insert(v.begin() + at, S);
    }
  };
  for (i64 q : longs) {
    const i64 chunks = bt.chunks[q];
    for (i64 p = 1; p <= smax_p; ++p) {
      const i64 S = up(CeilDiv(chunks, p));
      if (S < floor_s) break;
      offer(S);
    }
    for (i64 p = 1; p <= smax_p; ++p) {
      const i64 S = up(CeilDiv(chunks - Wslow, p));
      if (S < floor_s) break;
      offer(S);
    }
    for (i64 p = 2; p <= smax_p; ++p) {
      const i64 S = up(CeilDiv(chunks - cap, p - 1));
      if (S < floor_s) break;
      offer(S);
    }
  }
  return !(kinds[0].empty() && kinds[1].empty());
}

// The costliest row of the layout ``(S, lead)`` of the long sequences ``longs`` at the need W
// (``_e2_row_cost`` of its pieces, ``_e2_cuts``): ``_e2_alt_time`` of the layout at W, whatever
// its placement, is at least ``fixed`` plus this (a CTA's load of the other rows is not negative)
i64 E2TopRow(const Params& P, const Batch& bt, const Vec<i64>& longs, i64 S, i64 lead, i64 W) {
  i64 top = 0;
  for (i64 q : longs) {
    const i64 chunks = bt.chunks[q];
    if (lead >= chunks) {
      top = std::max(top, E2RowCost(P, chunks, 0, chunks, W));
      continue;
    }
    top = std::max(top, E2RowCost(P, chunks, 0, lead, W));
    for (i64 cut = lead; cut < chunks; cut += S)
      top = std::max(top, E2RowCost(P, chunks, cut, S, W));
  }
  return top;
}

// The pick of ``_e2_apply`` among the candidate spans ``kinds`` (``E2Spans``): the layout of least
// worst regret over the needs, placed on the CTAs by ``load0`` (the CTAs' load of the rows of the
// other sequences).
void E2PickLayout(const Params& P, const Vec<i64>& E, const Batch& bt, const Vec<i64>& longs,
                  const Vec<i64> (&kinds)[2], const Vec<i64>& load0, E2Pick& pick) {
  const i64 H = bt.H, sm = bt.sm;
  const i64 nneeds = E[kE2NumNeeds];
  const i64* needs = &E[kE2Needs];
  const i64 Wslow = E[kE2WSlow], align = SplitAlign(bt.n);
  // ``_e2_place``: the CTAs by (load, index)
  Vec<i64>& ctas = pick.ctas;
  E2Ctas(load0, sm, ctas);
  // the candidates, the rows of each by (-cost at E2_W_SLOW, index)
  Vec<E2Layout> cands;
  cands.reserve(kinds[0].size() + kinds[1].size());
  Vec<i64> pcost;
  for (int k = 0; k < 2; ++k)
    for (i64 S : kinds[k]) {
      E2Layout c{S, E2Lead(P, E, align, S, k), {}, {}, {}};
      i64 np = 0;
      for (i64 q : longs) np += c.lead >= bt.chunks[q] ? 1 : 1 + CeilDiv(bt.chunks[q] - c.lead, S);
      TVM_FFI_ICHECK(H * np <= sm) << "cake_gdp_v6_plan: a slow-gate layout of more rows than CTAs";
      c.pieces.reserve(np);
      for (i64 q : longs) {  // ``_e2_cuts``
        const i64 chunks = bt.chunks[q];
        if (c.lead >= chunks) {
          c.pieces.push_back({q, 0, chunks});
          continue;
        }
        c.pieces.push_back({q, 0, c.lead});
        for (i64 cut = c.lead; cut < chunks; cut += S) c.pieces.push_back({q, cut, S});
      }
      pcost.resize(np);
      for (i64 p = 0; p < np; ++p)
        pcost[p] = E2RowCost(P, bt.chunks[c.pieces[p][0]], c.pieces[p][1], c.pieces[p][2], Wslow);
      c.sorted.resize(np);
      for (i64 a = 0; a < np; ++a) {  // insertion by (-cost, index): stable
        i64 b = a;
        for (; b > 0 && pcost[c.sorted[b - 1]] < pcost[a]; --b) c.sorted[b] = c.sorted[b - 1];
        c.sorted[b] = a;
      }
      // ``E2AltTime`` at every need in one pass over the rows: the j-th piece's heads go to
      // ctas[j H .. j H + H - 1], the last of them the most loaded; a row's cost is its span part
      // plus, past cut 0, the warm-up of the need
      c.times.assign(nneeds, H * np < sm ? load0[ctas[sm - 1]] : 0);
      for (i64 j = 0; j < np; ++j) {
        const auto& pc = c.pieces[c.sorted[j]];
        const i64 at = load0[ctas[j * H + H - 1]];
        const i64 chunks = bt.chunks[pc[0]], cut = pc[1];
        const i64 span = (std::min(cut + pc[2], chunks) - cut) * P[kChunk] + P[kItem];
        for (i64 k = 0; k < nneeds; ++k) {
          const i64 cost =
              cut ? span + std::max(P[kWarmup], std::min(needs[k], cut) * P[kChunk]) : span;
          c.times[k] = std::max(c.times[k], at + cost);
        }
      }
      for (i64 k = 0; k < nneeds; ++k) c.times[k] += P[kFixed];
      cands.push_back(std::move(c));
    }
  Vec<i64> least(nneeds);
  for (i64 j = 0; j < nneeds; ++j) {
    least[j] = cands[0].times[j];
    for (const E2Layout& c : cands) least[j] = std::min(least[j], c.times[j]);
  }
  E2Layout* best = nullptr;
  std::array<i64, 3> best_key{};
  for (E2Layout& c : cands) {
    i64 worst = 0;
    for (i64 j = 0; j < nneeds; ++j) worst = std::max(worst, FloorDiv(c.times[j] * 1000, least[j]));
    std::array<i64, 3> key{worst, -c.S, -c.lead};
    if (best == nullptr || key < best_key) best = &c, best_key = key;
  }
  pick.best = std::move(*best);
}

// The band rule and the switch need of ``_e2_apply``: false when the picked layout is not
// E2_BAND_PERCENT faster than the plan (``scen(W)``: its scenario time) at E2_W_SLOW, else
// ``pick.wsw`` the least switch need from which it is modeled faster (at least E2_WSW_MIN)
template <class Scen>
bool E2Switch(const Params& P, const Vec<i64>& E, const Batch& bt, const Vec<i64>& load0,
              E2Pick& pick, Scen&& scen) {
  const i64 nneeds = E[kE2NumNeeds];
  const i64 nsw = E[kE2Needs + nneeds];
  const i64* sw = &E[kE2Needs + nneeds + 1];
  const i64 Wslow = E[kE2WSlow];
  auto faster = [&](i64 W, i64 percent) {
    return E2AltTime(P, bt, load0, pick.ctas, pick.best, W) * (100 + percent) <= 100 * scen(W);
  };
  // the band rule at E2_W_SLOW: the picked layout's time there when it is one of the needs
  const i64* need = std::find(&E[kE2Needs], &E[kE2Needs] + nneeds, Wslow);
  const i64 at_slow = need - &E[kE2Needs];
  const i64 alt_slow = at_slow < nneeds ? pick.best.times[at_slow]
                                        : E2AltTime(P, bt, load0, pick.ctas, pick.best, Wslow);
  if (alt_slow * (100 + E[kE2Band]) > 100 * scen(Wslow)) return false;
  i64 lo = 0, hi = std::find(sw, sw + nsw, Wslow) - sw;
  TVM_FFI_ICHECK(hi < nsw) << "cake_gdp_v6_plan: the switch needs hold no " << Wslow;
  // once every need left in [lo, hi] is at most E2_WSW_MIN the switch need is E2_WSW_MIN, so the
  // search stops there (the same need as the full bisection)
  while (lo < hi && sw[hi] > E[kE2WswMin]) {
    i64 mid = (lo + hi) / 2;
    if (faster(sw[mid], 0)) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  pick.wsw = std::max(sw[lo], E[kE2WswMin]);
  return true;
}

// THE FEW-LONG ROUTE (``kE2Few`` of ``RouteE2``): a batch of at most kE2FewLongs long sequences
// takes the layout search in closed form, with the same pick, switch need and band verdict as
// ``E2Spans`` + ``E2PickLayout`` + ``E2Switch`` and nothing on the heap but the pick: each form's
// candidate spans are the least ones of the three candidate streams from the least span that fits
// (each stream read from its least span up, so a few terms), each candidate's times at the needs
// come from its rows' costs as they are enumerated (no row list, no placement unless the CTAs of
// its rows carry load of the other sequences), and only the pick's rows are listed and ordered.
constexpr int kE2FewLongs = 4, kE2FewKept = 8, kE2FewPieces = 256;

// ``E2Spans`` of the long sequences ``longs[0 .. nl)`` into ``kinds[k][0 .. nk[k])``, ascending.
// A candidate stream ``up(ceil(X / p))`` falls as p grows, so the spans it offers at or past the
// least span that fits are its terms from p = 1 up to the first one below it; E2Spans keeps of
// each form the E2_LAYOUTS_KEPT least of all offered spans that fit the form, whatever their
// order, so each stream is read from its largest p down, its terms growing, until no form takes
// a term (both forms full with lesser spans, or the term below the form's least fitting span).
bool E2FewSpans(const Params& P, const Vec<i64>& E, const Batch& bt, const i64* longs, int nl,
                i64 (&kinds)[2][kE2FewKept], int (&nk)[2]) {
  const i64 H = bt.H, sm = bt.sm;
  const i64 Wslow = E[kE2WSlow], align = SplitAlign(bt.n), cap = P[kNearChunks] / align * align;
  const i64 kept = E[kE2Kept], smax_p = P[kSplitMax];
  nk[0] = nk[1] = 0;
  if (kept <= 0 || nl == 0) return false;
  auto up = [&](i64 x) { return std::max(align, CeilDiv(x, align) * align); };
  auto fits = [&](i64 S, int k) {
    const i64 lead = E2Lead(P, E, align, S, k);
    i64 top = 0, sum = 0;
    for (int i = 0; i < nl; ++i) {
      const i64 chunks = bt.chunks[longs[i]];
      const i64 ps = lead >= chunks ? 1 : 1 + CeilDiv(chunks - lead, S);
      top = std::max(top, ps);
      sum += ps;
    }
    return top <= smax_p && H * sum <= sm;
  };
  i64 smax = align;
  for (int i = 0; i < nl; ++i) smax = std::max(smax, up(bt.chunks[longs[i]]));
  constexpr i64 kNone = std::numeric_limits<i64>::max();
  i64 fit[2] = {kNone, kNone};
  for (int k = 0; k < 2; ++k) {
    if (!fits(smax, k)) continue;
    i64 lo = 1, hi = smax;
    while (lo < hi) {
      const i64 mid = lo + (hi - lo) / 2;
      if (fits(mid, k)) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    fit[k] = lo;
  }
  const i64 floor_s = std::min(fit[0], fit[1]);
  if (floor_s == kNone) return false;
  // whether a form takes S, and the offer of S (``offer`` of E2Spans)
  auto takes = [&](i64 S, int k) {
    if (S < fit[k] || (k == 1 && E2Lead(P, E, align, S, 1) == S)) return false;
    return nk[k] < kept || S < kinds[k][nk[k] - 1];
  };
  auto offer = [&](i64 S) {
    for (int k = 0; k < 2; ++k) {
      if (!takes(S, k)) continue;
      i64* v = kinds[k];
      int at = 0;
      while (at < nk[k] && v[at] < S) ++at;
      if (at < nk[k] && v[at] == S) continue;
      if (nk[k] >= kept) --nk[k];
      for (int j = nk[k]; j > at; --j) v[j] = v[j - 1];
      v[at] = S;
      ++nk[k];
    }
  };
  auto closed = [&](i64 S, int k) {
    return fit[k] == kNone || (nk[k] >= kept && S >= kinds[k][nk[k] - 1]);
  };
  // one stream ``up(ceil(X / (p - d)))`` for p in [p0, smax_p], from p = smax_p down
  auto stream = [&](i64 X, i64 p0, i64 d) {
    for (i64 p = smax_p; p >= p0; --p) {
      const i64 S = up(CeilDiv(X, p - d));
      if (S < floor_s) continue;
      // a term at or past both forms' kept spans when both are full (or fit nothing): every later
      // term is larger still
      if (closed(S, 0) && closed(S, 1)) break;
      offer(S);
    }
  };
  for (int i = 0; i < nl; ++i) {
    const i64 chunks = bt.chunks[longs[i]];
    stream(chunks, 1, 0);
    stream(chunks - Wslow, 1, 0);
    stream(chunks - cap, 2, 1);
  }
  return nk[0] + nk[1] > 0;
}

// The pick of ``_e2_apply`` among the candidate spans ``kinds`` (``E2FewSpans``) of the long
// sequences ``longs[0 .. nl)``, as ``E2PickLayout`` makes it: each candidate's time at each need is
// its costliest row on the CTA it would take (the k-th row by (-cost at E2_W_SLOW, index) on
// ``ctas[k H + H - 1]`` for its heads) or the most loaded CTA without a row; when the CTAs its rows
// would take carry no load of the other sequences, their order does not matter and no row is
// ordered.  False when a candidate has more rows than kE2FewPieces (the general search takes it).
bool E2FewPick(const Params& P, const Vec<i64>& E, const Batch& bt, const i64* longs, int nl,
               const i64 (&kinds)[2][kE2FewKept], const int (&nk)[2], const Vec<i64>& load0,
               E2Pick& pick) {
  const i64 H = bt.H, sm = bt.sm;
  const i64 nneeds = E[kE2NumNeeds];
  const i64* needs = &E[kE2Needs];
  const i64 Wslow = E[kE2WSlow], align = SplitAlign(bt.n);
  const i64 C = P[kChunk], I = P[kItem], Wu = P[kWarmup];
  Vec<i64>& ctas = pick.ctas;
  E2Ctas(load0, sm, ctas);
  // a candidate's rows: per long sequence its pieces (sequence, cut, span), ``_e2_cuts``
  i64 pq[kE2FewPieces], pcut[kE2FewPieces], pspan[kE2FewPieces], pcost[kE2FewPieces];
  i64 order[kE2FewPieces];
  auto rows_of = [&](i64 S, i64 lead) {
    i64 np = 0;
    for (int i = 0; i < nl; ++i) {
      const i64 q = longs[i], chunks = bt.chunks[q];
      const i64 count = lead >= chunks ? 1 : 1 + CeilDiv(chunks - lead, S);
      if (np + count > kE2FewPieces) return i64{-1};
      if (lead >= chunks) {
        pq[np] = q, pcut[np] = 0, pspan[np++] = chunks;
        continue;
      }
      pq[np] = q, pcut[np] = 0, pspan[np++] = lead;
      for (i64 cut = lead; cut < chunks; cut += S) pq[np] = q, pcut[np] = cut, pspan[np++] = S;
    }
    return np;
  };
  // the rows by (-cost at E2_W_SLOW, index): a stable insertion
  auto order_rows = [&](i64 np) {
    for (i64 a = 0; a < np; ++a) {
      pcost[a] = E2RowCost(P, bt.chunks[pq[a]], pcut[a], pspan[a], Wslow);
      i64 b = a;
      for (; b > 0 && pcost[order[b - 1]] < pcost[a]; --b) order[b] = order[b - 1];
      order[b] = a;
    }
  };
  constexpr int kMaxNeeds = 16;
  if (nneeds > kMaxNeeds) return false;
  struct Cand {
    i64 S, lead;
    i64 times[kMaxNeeds];
  };
  Cand cands[2 * kE2FewKept];
  int nc = 0;
  for (int k = 0; k < 2; ++k)
    for (int j = 0; j < nk[k]; ++j) {
      Cand& c = cands[nc++];
      c.S = kinds[k][j];
      c.lead = E2Lead(P, E, align, c.S, k);
      const i64 np = rows_of(c.S, c.lead);
      if (np < 0) return false;
      TVM_FFI_ICHECK(H * np <= sm) << "cake_gdp_v6_plan: a slow-gate layout of more rows than CTAs";
      const i64 rest = H * np < sm ? load0[ctas[sm - 1]] : 0;
      for (i64 w = 0; w < nneeds; ++w) c.times[w] = rest;
      const bool unloaded = load0[ctas[H * np - 1]] == 0;
      if (!unloaded) order_rows(np);
      for (i64 j2 = 0; j2 < np; ++j2) {
        const i64 r = unloaded ? j2 : order[j2];
        const i64 at = unloaded ? 0 : load0[ctas[j2 * H + H - 1]];
        const i64 chunks = bt.chunks[pq[r]], cut = pcut[r];
        const i64 span = (std::min(cut + pspan[r], chunks) - cut) * C + I;
        for (i64 w = 0; w < nneeds; ++w) {
          const i64 cost = cut ? span + std::max(Wu, std::min(needs[w], cut) * C) : span;
          c.times[w] = std::max(c.times[w], at + cost);
        }
      }
      for (i64 w = 0; w < nneeds; ++w) c.times[w] += P[kFixed];
    }
  i64 least[kMaxNeeds];
  for (i64 w = 0; w < nneeds; ++w) {
    least[w] = cands[0].times[w];
    for (int c = 1; c < nc; ++c) least[w] = std::min(least[w], cands[c].times[w]);
  }
  int best = -1;
  std::array<i64, 3> best_key{};
  for (int c = 0; c < nc; ++c) {
    i64 worst = 0;
    for (i64 w = 0; w < nneeds; ++w)
      worst = std::max(worst, FloorDiv(cands[c].times[w] * 1000, least[w]));
    std::array<i64, 3> key{worst, -cands[c].S, -cands[c].lead};
    if (best < 0 || key < best_key) best = c, best_key = key;
  }
  // the pick's rows, ordered, as E2PickLayout leaves them
  const Cand& b = cands[best];
  const i64 np = rows_of(b.S, b.lead);
  order_rows(np);
  E2Layout& L = pick.best;
  L.S = b.S;
  L.lead = b.lead;
  L.pieces.resize(np);
  L.sorted.resize(np);
  for (i64 j = 0; j < np; ++j) L.pieces[j] = {pq[j], pcut[j], pspan[j]}, L.sorted[j] = order[j];
  L.times.assign(b.times, b.times + nneeds);
  return true;
}

// The slow-gate pass of a split launch of the chooser (``_e2_apply``) from the chooser's own
// structures, as ``RecordCuts`` reads them: the rows of the uncut sequences cost ``plan.fixed`` per
// CTA, the cut sequences' rows are their cut shapes' rows dealt round-robin from CTA 0 in
// ``cand.longs`` order, a shape row runs ``ks`` chunks to its next cut and the cut-0 row of a
// (sequence, head) finds its first cut at or past W from that next cut in steps of the span (or
// slot).  So no item word is read and nothing is sorted.  Returns 1 with the pick, 0 outside the
// band (or when no layout fits), -1 when a long sequence is uncut (its rows then lie among the
// placed rows: the pass over the item words, ``E2Decide``, takes it).
int E2FromPlan(Chooser& ch, const SplitCand& cand, const Plan& plan, bool record, const Vec<i64>& E,
               bool force, bool few, E2Pick& pick) {
  const Params& P = ch.P;
  const Batch& bt = ch.bt;
  const i64 G = plan.grid;
  if (!ch.judge_ || !plan.split || static_cast<i64>(plan.fixed.size()) != G) return -1;
  const i64 H = bt.H, sm = bt.sm, near = P[kNearChunks];
  if (bt.distinct.empty() || bt.distinct.back() <= near) return 0;
  const i64 N = bt.chunks.size();
  Vec<i64> longs;
  for (i64 q = 0; q < N; ++q)
    if (bt.chunks[q] > near) longs.push_back(q);
  if (H * static_cast<i64>(longs.size()) > sm) return 0;
  Vec<char> cut_seq(N, 0);
  for (i64 q : cand.longs) cut_seq[q] = 1;
  for (i64 q : longs)
    if (!cut_seq[q]) return -1;
  // the few-long route's spans (``E2FewSpans``), else E2Spans's
  i64 few_kinds[2][kE2FewKept];
  int few_nk[2] = {0, 0};
  few = few && static_cast<i64>(longs.size()) <= kE2FewLongs && E[kE2Kept] <= kE2FewKept;
  Vec<i64> kinds[2];
  if (few ? !E2FewSpans(P, E, bt, longs.data(), static_cast<int>(longs.size()), few_kinds, few_nk)
          : !E2Spans(P, E, bt, longs, kinds))
    return 0;
  // ``_v6_scenario_time`` of the plan at W (the near-start rule unless ``record``)
  const i64 C = P[kChunk], I = P[kItem], Wu = P[kWarmup];
  Vec<i64> loads;
  i64 memo_w = -1, memo_t = 0;  // the last need's time (the band rule reads E2_W_SLOW twice)
  auto scen = [&](i64 W) {
    if (W == memo_w) return memo_t;
    const bool live = W <= P[kWarmupCap];
    const i64 warm = live ? std::max(Wu, W * C) : 0;
    loads.assign(plan.fixed.begin(), plan.fixed.end());
    i64 c = 0;  // the CTA of the next cut row (round-robin)
    for (i64 q : cand.longs) {
      const i64 chunks = bt.chunks[q];
      const Decision d = cand.dec.at(chunks);
      const CutShape& cs = ch.model.Shape(chunks, d);
      const bool longer = !record && chunks > near;
      const i64 R = static_cast<i64>(cs.rows.size());
      // the cost of the shape's row j at W
      auto cost = [&](i64 j) {
        const Row& r = cs.rows[j];
        const i64 cut = r[2], next = cut + cs.ks[j];
        if (cut == 0) {
          i64 end = longer ? next : chunks;
          if (!longer && live && next < chunks) {
            // the first cut at or past W from ``next`` in steps of the span (or slot)
            const i64 step = r[3] > 0 ? r[3] : -r[3];
            const i64 past = next < W ? next + CeilDiv(W - next, step) * step : next;
            end = std::min(past, chunks);
          }
          return end * C + I;
        }
        if (longer) return (next - cut) * C + I + std::max(Wu, std::min(cut, W) * C);
        return live && cut >= W ? (next - cut) * C + I + warm : I;
      };
      if (d.p > 0 && R == d.p * H) {
        // ``MakeCutShape``'s rows of d.p cuts: cut-major, the H heads of a cut alike
        for (i64 j = 0; j < R; j += H) {
          const i64 v = cost(j);
          for (i64 h = 0; h < H; ++h, c = c + 1 == G ? 0 : c + 1) loads[c] += v;
        }
        continue;
      }
      for (i64 j = 0; j < R; ++j, c = c + 1 == G ? 0 : c + 1)
        if (cs.kinds[j] >= 0) loads[c] += cost(j);  // a pad row (kind -1): no cost
    }
    i64 top = 0;
    for (i64 v : loads) top = std::max(top, v);
    memo_w = W;
    memo_t = P[kFixed] + top;
    return memo_t;
  };
  if (!force) {
    // the band rule before any placement: a layout's ``_e2_alt_time`` at E2_W_SLOW is at least
    // ``fixed`` plus its costliest row (``E2TopRow``), so when the least of these over the
    // candidates is not E2_BAND_PERCENT faster than the plan, the band rejects the pick (as
    // ``E2Switch`` would) without the placement
    const i64 align = SplitAlign(bt.n), Wslow = E[kE2WSlow];
    i64 least = std::numeric_limits<i64>::max();
    for (int k = 0; k < 2; ++k) {
      const i64 nS = few ? few_nk[k] : static_cast<i64>(kinds[k].size());
      for (i64 j = 0; j < nS; ++j) {
        const i64 S = few ? few_kinds[k][j] : kinds[k][j];
        least = std::min(least, E2TopRow(P, bt, longs, S, E2Lead(P, E, align, S, k), Wslow));
      }
    }
    if ((P[kFixed] + least) * (100 + E[kE2Band]) > 100 * scen(Wslow)) return 0;
  }
  // the CTAs' load of the other sequences' rows: the uncut rows, then the cut rows of the cut
  // sequences that are not long (their calibrated costs, ``SplitRowCost``)
  Vec<i64> load0(sm, 0);
  std::copy(plan.fixed.begin(), plan.fixed.end(), load0.begin());
  i64 b = 0;
  for (i64 q : cand.longs) {
    const i64 chunks = bt.chunks[q];
    const Decision d = cand.dec.at(chunks);
    const i64 R = static_cast<i64>(ch.model.Shape(chunks, d).rows.size());
    if (chunks > near) {
      b = (b + R) % G;
      continue;
    }
    const Vec<i64>& costs = ch.model.CutCosts(chunks, d, false);
    for (i64 j = 0; j < R; ++j, b = b + 1 == G ? 0 : b + 1) load0[b] += costs[j];
  }
  if (!few || !E2FewPick(P, E, bt, longs.data(), static_cast<int>(longs.size()), few_kinds, few_nk,
                         load0, pick)) {
    if (few && !E2Spans(P, E, bt, longs, kinds)) return 0;
    E2PickLayout(P, E, bt, longs, kinds, load0, pick);
  }
  if (force) {
    pick.wsw = 0;
    return 1;
  }
  return E2Switch(P, E, bt, load0, pick, scen) ? 1 : 0;
}

// The slow-gate pass over a split launch's item words (``_e2_apply``): ``w`` its ``nw`` int32
// item words (``count`` rows, the csr offsets of ``grid`` CTAs, the plan guard), ``record`` its
// kernel flags take the cuts of record, ``E`` the int64 words of E2Param, ``force`` E2_MODE
// "force".  True with the pick, false outside the band.
bool E2Decide(const Params& P, const Vec<i64>& E, const Batch& bt, const int32_t* w, i64 nw,
              i64 grid, i64 count, bool record, bool force, E2Pick& pick) {
  const i64 H = bt.H, n = bt.n, sm = bt.sm;
  const i64 near = P[kNearChunks];
  // no long sequence, or more long sequences than one row per CTA of each head: no layout fits
  // (every layout runs at least one row per (long sequence, head), at most one per CTA)
  if (bt.distinct.empty() || bt.distinct.back() <= near) return false;
  const i64 N = bt.chunks.size();
  Vec<i64> longs;
  Vec<char> is_long(N, 0);
  for (i64 q = 0; q < N; ++q)
    if (bt.chunks[q] > near) longs.push_back(q), is_long[q] = 1;
  if (H * static_cast<i64>(longs.size()) > sm) return false;
  TVM_FFI_ICHECK(nw >= 4 * count + grid + 1) << "cake_gdp_v6_plan: " << nw << " item words for "
                                             << count << " rows and " << grid << " CTAs";
  auto row_at = [&](i64 i) { return Row{w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]}; };
  const int32_t* off = &w[4 * count];
  // one pass over the rows: per sequence, its rows that ``_v6_cut_map`` counts (a span, a cut
  // inside; the chooser's rows name heads, never a tagged head word)
  auto counted = [&](i64 i) { return w[4 * i + 3] != 0 && w[4 * i + 2] < bt.chunks[w[4 * i]]; };
  Vec<i64> load0(sm, 0);
  Vec<int32_t> per_seq(N, 0);
  for (i64 i = 0; i < count; ++i) {
    TVM_FFI_ICHECK(w[4 * i] >= 0 && w[4 * i] < N)
        << "cake_gdp_v6_plan: row " << i << " names no sequence of the batch";
    if (counted(i)) {
      ++per_seq[w[4 * i]];
      TVM_FFI_ICHECK(w[4 * i + 1] >= 0 && w[4 * i + 1] < H)
          << "cake_gdp_v6_plan: row " << i << " names no head of the batch";
    }
  }
  for (i64 b = 0; b < grid; ++b)
    for (i64 i = off[b]; i < off[b + 1]; ++i) {
      Row r = row_at(i);
      if (!is_long[r[0]]) load0[b] += SplitRowCost(P, r, bt.chunks[r[0]], bt.lens[r[0]], n);
    }
  Vec<i64> kinds[2];
  if (!E2Spans(P, E, bt, longs, kinds)) return false;
  E2PickLayout(P, E, bt, longs, kinds, load0, pick);
  if (force) {
    pick.wsw = 0;
    return true;
  }
  // ``_v6_cut_map``: the ascending cuts of every (sequence, head) of more than one row, as groups
  // of a counting sort by (sequence, head) over the sequences with at least two such rows:
  // ``key[i]`` the group of row i (-1: a row the map does not count), ``order`` the rows of each
  // group from ``start[g]`` on, by cut
  Vec<int32_t> start, key(count, -1), order;
  i64 K = 0;
  auto cut_of = [&](int32_t i) { return w[4 * i + 2]; };
  Vec<i64> base_of(N, -1);
  for (i64 q = 0; q < N; ++q)
    if (per_seq[q] > 1) base_of[q] = K, K += H;
  start.assign(K + 1, 0);
  for (i64 i = 0; i < count; ++i) {
    const i64 q = w[4 * i];
    if (base_of[q] >= 0 && counted(i)) {
      key[i] = static_cast<int32_t>(base_of[q] + w[4 * i + 1]);
      ++start[key[i] + 1];
    }
  }
  for (i64 k = 0; k < K; ++k) start[k + 1] += start[k];
  order.resize(start[K]);
  Vec<int32_t> fill(start.begin(), start.end() - 1);
  for (i64 i = 0; i < count; ++i)
    if (key[i] >= 0) order[fill[key[i]]++] = static_cast<int32_t>(i);
  for (i64 k = 0; k < K; ++k)
    std::sort(order.begin() + start[k], order.begin() + start[k + 1],
              [&](int32_t a, int32_t b) { return cut_of(a) < cut_of(b); });
  // ``_v6_scenario_time`` of the split plan: per CTA the rows outside the groups (a fixed cost)
  // and the rows of the groups, each with its next cut of record (W-free) and its group
  const bool nearrule = !record;
  struct GRow {
    i64 b, cut, chunks, next, g;
  };
  Vec<i64> fixed_load(grid, 0);
  Vec<GRow> grows;
  grows.reserve(count);
  for (i64 b = 0; b < grid; ++b)
    for (i64 i = off[b]; i < off[b + 1]; ++i) {
      Row r = row_at(i);
      const i64 seq = r[0], chunks = bt.chunks[seq], g = key[i];
      if (g < 0 || start[g + 1] - start[g] <= 1) {
        fixed_load[b] += SplitRowCost(P, r, chunks, bt.lens[seq], n);
        continue;
      }
      const int32_t* g0 = order.data() + start[g];
      const int32_t* g1 = order.data() + start[g + 1];
      auto nx = std::upper_bound(g0, g1, r[2], [&](i64 a, int32_t x) { return a < cut_of(x); });
      grows.push_back({b, r[2], chunks, nx != g1 ? cut_of(*nx) : chunks, g});
    }
  Vec<i64> loads;
  auto scen = [&](i64 W) {
    const bool live = W <= P[kWarmupCap];
    const i64 warm = live ? std::max(P[kWarmup], W * P[kChunk]) : 0;
    loads.assign(fixed_load.begin(), fixed_load.end());
    for (const GRow& x : grows) {
      const i64 cut = x.cut;
      if (nearrule && x.chunks > near) {
        i64 c = (x.next - cut) * P[kChunk] + P[kItem];
        if (cut) c += std::max(P[kWarmup], std::min(cut, W) * P[kChunk]);
        loads[x.b] += c;
        continue;
      }
      if (cut && !(live && cut >= W)) {
        loads[x.b] += P[kItem];
        continue;
      }
      i64 end = x.chunks;
      if (live) {
        if (cut) {
          end = x.next;  // cut >= W: the first cut past max(cut, W - 1) is the one past cut
        } else {
          const int32_t* g0 = order.data() + start[x.g];
          const int32_t* g1 = order.data() + start[x.g + 1];
          const i64 v = std::max<i64>(0, W - 1);
          auto nx = std::upper_bound(g0, g1, v, [&](i64 a, int32_t y) { return a < cut_of(y); });
          if (nx != g1) end = cut_of(*nx);
        }
      }
      loads[x.b] += (end - cut) * P[kChunk] + P[kItem] + (cut ? warm : 0);
    }
    i64 top = 0;
    for (i64 v : loads) top = std::max(top, v);
    return P[kFixed] + top;
  };
  return E2Switch(P, E, bt, load0, pick, scen);
}

// The SLOW-GATE PROBE's window (``E2_PROBE`` in cake_jit.py), words 3 - 4 after ``wsw`` of a dual
// table: the first token of the batch's longest sequence (the first of them) and the tokens of its
// mode window (``E2_PROBE_CHUNKS`` chunks at most, as the alt program's rows scan theirs, within
// the sequence).  ``cu`` the planned offsets (``N + 1``), ``n`` the householder count.
constexpr i64 kE2ProbeChunks = 12;
void E2Window(const int32_t* cu, i64 N, i64 n, int32_t wsw, int32_t* out) {
  i64 q = 0, best = -1;
  for (i64 i = 0; i < N; ++i) {
    const i64 len = static_cast<i64>(cu[i + 1]) - cu[i];
    if (len > best) best = len, q = i;
  }
  const i64 pm = std::min<i64>(std::max<i64>(wsw, 0), kE2ProbeChunks);
  out[0] = N > 0 ? cu[q] : 0;
  out[1] = static_cast<int32_t>(std::max<i64>(std::min((pm * 64 + n - 1) / n, best), 0));
}

// THE TABLE'S TAIL: the words after a dual table's ``wsw`` (``_e2_tail`` in cake_jit.py).  A
// table whose ALT_SLOW rows all start their sequence (the WHOLE-SEQUENCE layout and the like),
// not forced, with a switch need, whose load model can force for some slow-head set
// (``E2CanForce``), carries the SLOW-GATE PROBE's words and sets the split word's bit
// 4 (V6_FLAG_E2_PROBE for the prefill launch): ``K`` (the most layout rows of a CTA), the forced
// layout's modeled time (per CTA its ALT_ANY and ALT_SLOW rows) times (100 + E2_FORCE_PERCENT) /
// 100, the probe's window (``E2Window``), then per CTA the modeled cost of its ALT_ANY rows (the
// plan's split-row cost), then per CTA ``K`` entries, one per ALT_FAST row (its split-row cost,
// counted when its head is fast) or ALT_SLOW row (its cost at the need E2_W_SLOW, counted when its
// head is slow): ``cost << 8 | slow << 7 | head``, 0 the padding.  The alt program's CTAs (the
// probe in the grid) force the slow-gate rows when every head is slow, or when some head is slow
// and the per-head layout of this call's heads is modeled above that time on some CTA.  Any other
// table carries ``kE2ProbeHead`` zero words (no window: no probe).  The words are written with the
// rows, in the emitter's own loop (``E2ProbeWords``).
constexpr i64 kE2ForcePercent = 5, kE2CostMax = (i64{1} << 23) - 1, kE2ProbeHead = 4;

// The probe's words of a dual table as its emitter writes its rows: ``tail`` the words after
// ``wsw`` (``kE2ProbeHead + G2 (K + 1)``), ``Fast`` / ``Any`` / ``Slow`` per written row of CTA
// ``b`` (rows of a CTA consecutive, CTAs in order), ``Cta`` after each CTA, ``Finish`` the head.
struct E2ProbeWords {
  const Params& P;
  const Vec<i64>& E;
  const Batch& bt;
  int32_t* tail;
  i64 G2, K, top = 0, base = 0, forced = 0, k = 0;
  void Entry(i64 b, i64 c, bool slow, i64 head) {
    tail[kE2ProbeHead + G2 + b * K + k++] =
        static_cast<int32_t>(std::min(c, kE2CostMax) << 8 | (slow ? 1 : 0) << 7 | (head & 127));
  }
  i64 Split(const int32_t* r) const {
    const i64 q = r[0];
    return SplitRowCost(P, Row{q, r[1] & 0xFFFF, r[2], r[3]}, bt.chunks[q], bt.lens[q], bt.n);
  }
  void Any(const int32_t* r) { base += Split(r); }
  void Fast(i64 b, const int32_t* r) { Entry(b, Split(r), false, r[1] & 0xFFFF); }
  void Slow(i64 b, const int32_t* r) {
    const i64 c = E2RowCost(P, bt.chunks[r[0]], r[2], r[3], E[kE2WSlow]);
    forced += c;
    Entry(b, c, true, r[1] & 0xFFFF);
  }
  void Cta(i64 b) {
    tail[kE2ProbeHead + b] = static_cast<int32_t>(std::min<i64>(base, INT32_MAX));
    top = std::max(top, base + forced);
    base = forced = k = 0;
  }
  void Finish(const int32_t* cu, i64 N, int32_t wsw) {
    tail[0] = static_cast<int32_t>(K);
    tail[1] = static_cast<int32_t>(std::min<i64>(top * (100 + kE2ForcePercent) / 100, INT32_MAX));
    E2Window(cu, N, bt.n, wsw, tail + 2);
  }
};

// Minimum slow-gate rows for a split dual table to carry the grid-wide probe (amortizes the probe
// barrier inside the fast-gate budget); whole-sequence dual tables always carry the probe when not
// forced and wsw != 0.  Minimum sequence chunks for a non-E2 split launch to take the alt build's
// fast warm-up scan as a plain table (wsw = 0, no probe).
constexpr i64 kE2SplitProbeMinRows = 24, kE2PlainAltMinChunks = 1024;

// Whether a dual table of ``best`` is written with the probe's words (THE TABLE'S TAIL): not
// forced, a switch need, and either every ALT_SLOW row starts its sequence (whole-sequence layout)
// or the split slow-gate layout spans at least kE2SplitProbeMinRows rows (the emitter then keeps
// them only where ``E2CanForce``)
bool E2Probed(const E2Layout& best, i64 H, bool force, i64 wsw) {
  if (force || wsw == 0) return false;
  bool all_whole = true;
  for (const auto& pc : best.pieces)
    if (pc[1] != 0) all_whole = false;
  return all_whole || H * static_cast<i64>(best.pieces.size()) >= kE2SplitProbeMinRows;
}

// Whether the probe's LOAD MODEL can force the slow-gate rows of a table with THE TABLE'S TAIL
// ``tail`` (``G2`` CTAs): some CTA's per-head load over some slow-head set, at most its ALT_ANY
// cost plus, per head, the larger of the head's ALT_FAST and ALT_SLOW entries there, above the
// forced time ``tail[1]`` (the alt program's own test).  Otherwise the probe forces only a call
// whose every head is slow, where each head's own mode window already picks its slow-gate rows: no
// layout to gain, so the table keeps no probe (``_e2_can_force`` in cake_jit.py).
bool E2CanForce(const int32_t* tail, i64 G2) {
  const i64 K = tail[0], top = tail[1];
  const int32_t* ent = tail + kE2ProbeHead + G2;
  for (i64 b = 0; b < G2; ++b) {
    const int32_t* e = ent + b * K;
    i64 load = tail[kE2ProbeHead + b];
    for (i64 i = 0; i < K; ++i) {
      if (e[i] == 0) continue;
      const int32_t h = e[i] & 127;
      bool seen = false;
      for (i64 j = 0; j < i && !seen; ++j) seen = e[j] != 0 && (e[j] & 127) == h;
      if (seen) continue;
      i64 fast = 0, slow = 0;
      for (i64 j = i; j < K; ++j)
        if (e[j] != 0 && (e[j] & 127) == h) (e[j] >> 7 & 1 ? slow : fast) += e[j] >> 8;
      load += std::max(fast, slow);
    }
    if (load > top) return true;
  }
  return false;
}

// A probed table whose load model cannot force (``E2CanForce``) ends with the zero head instead:
// the probe's words of ``buf`` (from word ``at``) zeroed down to kE2ProbeHead words, the split
// word's bit 4 (word 1) cleared and the table's word count (word 4) shortened.
void E2DropProbe(std::string& buf, i64 at) {
  int32_t* d = reinterpret_cast<int32_t*>(&buf[0]);
  const i64 drop = static_cast<i64>(buf.size()) / 4 - at - kE2ProbeHead;
  std::memset(d + at, 0, 4 * kE2ProbeHead);
  d[1] &= ~16;
  d[4] -= static_cast<int32_t>(drop);
  buf.resize(4 * (at + kE2ProbeHead));
}

// The result of the ``alt`` program's launch for the pick, as ``V6Launch`` returns it: the header
// words of ``words`` (its first ``head``) with the split word's bit 2, the grid, the rows and the
// word count of the slow-gate table, then that table: per CTA the plan's rows (those of a sequence
// of the layout tagged ALT_FAST, or dropped under "force"), then its slow-gate row (the k-th row by
// (-cost, index) goes to ``ctas[k]``, so each CTA takes at most one); the csr offsets, the plan
// guard, ``wsw`` and THE TABLE'S TAIL (the probe's words with the split word's bit 4, else the zero
// head).  The plan's item words follow the header of ``words``.  Written once,
// into the returned bytes.
tvm::ffi::Bytes E2Emit(const Params& P, const Vec<i64>& E, const Batch& bt, const E2Pick& pick,
                       const Vec<int32_t>& words, size_t head, bool force) {
  const i64 H = bt.H;
  const int32_t* w = words.data() + head;
  const i64 nw = static_cast<i64>(words.size() - head), grid = words[2], count = words[3];
  const i64 guard_at = 4 * count + grid + 1;
  TVM_FFI_ICHECK(nw >= guard_at) << "cake_gdp_v6_plan: " << nw << " item words for " << count
                                 << " rows and " << grid << " CTAs";
  const int32_t* off = &w[4 * count];
  const E2Layout& best = pick.best;
  // the sequences of the layout (the long ones, or the whole-sequence layout's one)
  Vec<char> laid(bt.chunks.size(), 0);
  for (const auto& pc : best.pieces) laid[pc[0]] = 1;
  // the slow-gate row of each CTA (row index piece * H + head; -1 none)
  const i64 np = best.pieces.size(), R = H * np;
  i64 G2 = std::max<i64>(grid, 1);
  for (i64 k = 0; k < R; ++k) G2 = std::max(G2, pick.ctas[k] + 1);
  TVM_FFI_ICHECK(G2 <= bt.sm) << "cake_gdp_v6_plan: slow-gate grid " << G2 << " outside 1.."
                              << bt.sm;
  Vec<i64> slow(G2, -1);
  for (i64 j = 0, k = 0; j < np; ++j)
    for (i64 h = 0; h < H; ++h, ++k) slow[pick.ctas[k]] = best.sorted[j] * H + h;
  i64 dropped = 0;
  if (force)
    for (i64 i = 0; i < count; ++i) dropped += laid[w[4 * i]];
  const i64 nrows = count - dropped + R;
  TVM_FFI_ICHECK(nw - guard_at >= 2 && w[guard_at] == nw - guard_at - 2)
      << "cake_gdp_v6_plan: the slow-gate table needs the plan guard";
  // THE TABLE'S TAIL: the probe's words (``K`` the most layout rows of a CTA), or the zero head
  const bool probe = E2Probed(best, H, force, pick.wsw);
  i64 K = 0;
  if (probe)
    for (i64 b = 0; b < G2; ++b) {
      i64 k = slow[b] >= 0;
      if (b < grid)
        for (i64 i = off[b]; i < off[b + 1]; ++i) k += laid[w[4 * i]];
      K = std::max(K, k);
    }
  const i64 tail_words = probe ? kE2ProbeHead + G2 * (K + 1) : kE2ProbeHead;
  const i64 wsw_at = static_cast<i64>(head) + 4 * nrows + G2 + 1 + (nw - guard_at);
  const i64 total = wsw_at + 1 + tail_words;
  std::string buf(4 * total, '\0');
  char* d = &buf[0];
  auto put = [&](i64 at, const int32_t* v, i64 n) { std::memcpy(d + 4 * at, v, 4 * n); };
  put(0, words.data(), head);
  const int32_t hdr[4] = {words[1] | 4 | (probe ? 16 : 0), static_cast<int32_t>(G2),
                          static_cast<int32_t>(nrows),
                          static_cast<int32_t>(total - static_cast<i64>(head))};
  put(1, hdr, 4);
  const int32_t fast = static_cast<int32_t>(E[kE2KindFast] << E[kE2KindShift]);
  const i64 tag = E[kE2KindSlow] << E[kE2KindShift] | (best.lead != best.S ? best.lead : 0)
                                                          << E[kE2LeadShift];
  E2ProbeWords pw{P, E, bt, reinterpret_cast<int32_t*>(d) + wsw_at + 1, G2, K};
  i64 at = static_cast<i64>(head), csr_at = at + 4 * nrows, n = 0;
  const int32_t zero = 0;
  put(csr_at, &zero, 1);
  for (i64 b = 0; b < G2; ++b) {
    if (b < grid)
      for (i64 i = off[b]; i < off[b + 1]; ++i) {
        int32_t r[4] = {w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]};
        const bool lay = laid[r[0]];
        if (lay) {
          if (force) continue;
          r[1] |= fast;
        }
        put(at, r, 4);
        at += 4, ++n;
        if (probe) lay ? pw.Fast(b, r) : pw.Any(r);
      }
    if (slow[b] >= 0) {
      const auto& pc = best.pieces[slow[b] / H];
      const int32_t r[4] = {static_cast<int32_t>(pc[0]), static_cast<int32_t>(slow[b] % H | tag),
                            static_cast<int32_t>(pc[1]), static_cast<int32_t>(pc[2])};
      put(at, r, 4);
      at += 4, ++n;
      if (probe) pw.Slow(b, r);
    }
    if (probe) pw.Cta(b);
    const int32_t c = static_cast<int32_t>(n);
    put(csr_at + 1 + b, &c, 1);
  }
  put(csr_at + G2 + 1, w + guard_at, nw - guard_at);
  const int32_t wsw = static_cast<int32_t>(pick.wsw);
  put(wsw_at, &wsw, 1);
  if (probe) {
    pw.Finish(w + guard_at + 1, w[guard_at], wsw);
    if (!E2CanForce(pw.tail, G2)) E2DropProbe(buf, wsw_at + 1);
  }
  return tvm::ffi::Bytes(std::move(buf));
}

// ``E2Emit`` of the pick of ``choice`` (decided by its own pass, ``E2FromPlan``) written once from
// the plan (its rows by CTA, its csr offsets) and the offsets ``cu`` instead of from the item words
// ``AppendItems`` would write first: the same bytes, the header's first ``head`` words as
// ``AppendItems`` leaves them in ``words`` (the hybrid's ``ones`` word 0).  The split build reads
// the csr offsets (flags bit 0) and the plan has rows.
tvm::ffi::Bytes E2EmitPlan(const Params& P, const Vec<i64>& E, const Batch& bt,
                           const Choice& choice, const Vec<i64>& cu, int64_t sm_count,
                           int64_t flags, const Vec<int32_t>& words, size_t head, bool force) {
  const Plan& plan = choice.plan;
  const E2Pick& pick = choice.e2pick;
  TVM_FFI_ICHECK(plan.grid >= 1 && plan.grid <= sm_count)
      << "cake_gdp_v6_plan: grid " << plan.grid << " outside 1.." << sm_count;
  TVM_FFI_ICHECK(!plan.offsets.empty())
      << "cake_gdp_v6_plan: the csr build runs a plan with row offsets";
  const i64 H = bt.H, grid = plan.grid, count = static_cast<i64>(plan.rows.size());
  const i64 guard = flags & 2 ? static_cast<i64>(cu.size()) + 1 : 0;
  const E2Layout& best = pick.best;
  Vec<char> laid(bt.chunks.size(), 0);
  for (const auto& pc : best.pieces) laid[pc[0]] = 1;
  const i64 np = best.pieces.size(), R = H * np;
  i64 G2 = std::max<i64>(grid, 1);
  for (i64 k = 0; k < R; ++k) G2 = std::max(G2, pick.ctas[k] + 1);
  TVM_FFI_ICHECK(G2 <= bt.sm) << "cake_gdp_v6_plan: slow-gate grid " << G2 << " outside 1.."
                              << bt.sm;
  Vec<i64> slow(G2, -1);
  for (i64 j = 0, k = 0; j < np; ++j)
    for (i64 h = 0; h < H; ++h, ++k) slow[pick.ctas[k]] = best.sorted[j] * H + h;
  i64 dropped = 0;
  if (force)
    for (const Row& r : plan.rows) dropped += laid[r[0]];
  const i64 nrows = count - dropped + R;
  TVM_FFI_ICHECK(guard) << "cake_gdp_v6_plan: the slow-gate table needs the plan guard";
  // THE TABLE'S TAIL: the probe's words (``K`` the most layout rows of a CTA), or the zero head
  const bool probe = E2Probed(best, H, force, pick.wsw);
  i64 K = 0;
  if (probe)
    for (i64 b = 0; b < G2; ++b) {
      i64 k = slow[b] >= 0;
      if (b < grid)
        for (i64 i = plan.offsets[b]; i < plan.offsets[b + 1]; ++i) k += laid[plan.rows[i][0]];
      K = std::max(K, k);
    }
  const i64 tail_words = probe ? kE2ProbeHead + G2 * (K + 1) : kE2ProbeHead;
  const i64 total = static_cast<i64>(head) + 4 * nrows + G2 + 1 + guard + 1 + tail_words;
  std::string buf(4 * total, '\0');
  int32_t* d = reinterpret_cast<int32_t*>(&buf[0]);
  std::memcpy(d, words.data(), 4 * head);
  d[0] = static_cast<int32_t>(choice.name);
  d[1] = (plan.split ? 1 : 0) | (choice.record_cuts ? 2 : 0) | 4 | (probe ? 16 : 0);
  d[2] = static_cast<int32_t>(G2);
  d[3] = static_cast<int32_t>(nrows);
  d[4] = static_cast<int32_t>(total - static_cast<i64>(head));
  const int32_t fast = static_cast<int32_t>(E[kE2KindFast] << E[kE2KindShift]);
  const i64 tag = E[kE2KindSlow] << E[kE2KindShift] | (best.lead != best.S ? best.lead : 0)
                                                          << E[kE2LeadShift];
  int32_t* row = d + head;
  int32_t* csr = row + 4 * nrows;
  int32_t* g = csr + G2 + 1;
  E2ProbeWords pw{P, E, bt, g + guard + 1, G2, K};
  i64 n = 0;
  csr[0] = 0;
  for (i64 b = 0; b < G2; ++b) {
    if (b < grid)
      for (i64 i = plan.offsets[b]; i < plan.offsets[b + 1]; ++i) {
        const Row& r = plan.rows[i];
        int32_t h = static_cast<int32_t>(r[1]);
        const bool lay = laid[r[0]];
        if (lay) {
          if (force) continue;
          h |= fast;
        }
        row[0] = static_cast<int32_t>(r[0]), row[1] = h;
        row[2] = static_cast<int32_t>(r[2]), row[3] = static_cast<int32_t>(r[3]);
        if (probe) lay ? pw.Fast(b, row) : pw.Any(row);
        row += 4, ++n;
      }
    if (slow[b] >= 0) {
      const auto& pc = best.pieces[slow[b] / H];
      row[0] = static_cast<int32_t>(pc[0]), row[1] = static_cast<int32_t>(slow[b] % H | tag);
      row[2] = static_cast<int32_t>(pc[1]), row[3] = static_cast<int32_t>(pc[2]);
      if (probe) pw.Slow(b, row);
      row += 4, ++n;
    }
    if (probe) pw.Cta(b);
    csr[1 + b] = static_cast<int32_t>(n);
  }
  if (guard) {
    *g++ = static_cast<int32_t>(cu.size() - 1);
    for (i64 c : cu) *g++ = static_cast<int32_t>(c);
  }
  *g = static_cast<int32_t>(pick.wsw);
  if (probe) {
    pw.Finish(csr + G2 + 2, static_cast<i64>(cu.size()) - 1, *g);
    if (!E2CanForce(pw.tail, G2)) E2DropProbe(buf, g + 1 - d);
  }
  return tvm::ffi::Bytes(std::move(buf));
}

// The E2Param words of the ``params`` argument (after the parameter words), checked.
void CheckE2(const Vec<i64>& E) {
  const i64 size = static_cast<i64>(E.size());
  TVM_FFI_ICHECK(size > kE2NumNeeds && size > kE2Needs + E[kE2NumNeeds] &&
                 size >= E2WholeAt(E) + 2 && size == E2WholeAt(E) + 2 + 4 * E[E2WholeAt(E) + 1])
      << "cake_gdp_v6_plan: " << E.size() << " slow-gate words do not match the layout";
}

// The pick of the whole-sequence slow-gate layout (``_e2_apply`` of an E2_WHOLE batch) of the
// sequence ``q`` over a split launch's item words (``w``, ``nw``, ``grid``, ``count`` as
// ``E2Decide`` reads them): one row per head, cut 0 over the whole sequence, on the CTAs by (load
// of the other sequences' rows, index), the switch need E2_WHOLE_WSW (0 under "force").  No
// layout search: one pass over the rows.
void E2WholePick(const Params& P, const Vec<i64>& E, const Batch& bt, const int32_t* w, i64 nw,
                 i64 grid, i64 count, i64 q, bool force, E2Pick& pick) {
  TVM_FFI_ICHECK(nw >= 4 * count + grid + 1) << "cake_gdp_v6_plan: " << nw << " item words for "
                                             << count << " rows and " << grid << " CTAs";
  TVM_FFI_ICHECK(bt.H <= bt.sm)
      << "cake_gdp_v6_plan: a whole-sequence layout of more heads than CTAs";
  const int32_t* off = &w[4 * count];
  Vec<i64> load0(bt.sm, 0);
  for (i64 b = 0; b < grid; ++b)
    for (i64 i = off[b]; i < off[b + 1]; ++i) {
      const Row r{w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]};
      if (r[0] != q) load0[b] += SplitRowCost(P, r, bt.chunks[r[0]], bt.lens[r[0]], bt.n);
    }
  E2Ctas(load0, bt.sm, pick.ctas);
  const i64 chunks = bt.chunks[q];
  pick.best = E2Layout{chunks, chunks, {{q, 0, chunks}}, {0}, {}};
  pick.wsw = force ? 0 : E[E2WholeAt(E)];
}

// The slow-gate ROUTE of a batch (flags bit 5), decided from the batch's shape in O(1) before any
// layout search: ``kE2Whole`` a batch of the whole-sequence classes (``E2Whole``: its sequence
// ``q``, no search), ``kE2Few`` a batch of at most kE2FewLongs long sequences (more than
// V6_NEAR_START_CHUNKS chunks: the layout search in closed form, THE FEW-LONG ROUTE),
// ``kE2Search`` a batch of more long sequences (the layout search of ``E2FromPlan`` /
// ``E2Decide``), ``kE2None`` any other batch (the pass would leave its launch as it is, so none
// runs).  A closed-form route of a further batch class goes here, ahead of the search.
enum E2RouteKind : int { kE2None, kE2Whole, kE2Few, kE2Search };
struct E2Route {
  E2RouteKind kind = kE2None;
  i64 q = -1;
  // the routes whose pick runs the slow-gate pass (``E2FromPlan``)
  bool searched() const { return kind == kE2Few || kind == kE2Search; }
};

E2Route RouteE2(const Params& P, const Vec<i64>& E, const Batch& bt, int64_t flags) {
  E2Route r;
  if (!(flags & kE2)) return r;
  r.q = E2Whole(E, bt);
  if (r.q >= 0) {
    r.kind = kE2Whole;
    return r;
  }
  // the long sequences, from the longest length down (few distinct lengths are long)
  i64 longs = 0;
  for (auto it = bt.by_len.rbegin(); it != bt.by_len.rend(); ++it) {
    if (bt.chunk_of.at(it->first) <= P[kNearChunks]) break;
    longs += static_cast<i64>(it->second.size());
    if (longs > kE2FewLongs) break;
  }
  if (longs > 0)
    r.kind = longs <= kE2FewLongs && E[kE2Kept] <= kE2FewKept &&
                     kE2FewLongs * P[kSplitMax] <= kE2FewPieces
                 ? kE2Few
                 : kE2Search;
  return r;
}

// The slow-gate pass on the result ``words`` of ``V6Launch`` / ``V6HybridLaunch`` (header words 0-4
// as ``AppendItems`` writes them, the item words from ``head`` on) of the pick ``choice``: a split
// launch in the band takes the ``alt`` program's item table, its grid and rows, and the split
// word's bit 2.  A batch of the whole-sequence classes (``E2Whole``) always takes its layout;
// otherwise the pick's own pass (``E2FromPlan``) decides when it could, else ``E2Decide``.
bool PlainAlt(const Batch& bt, int64_t flags, const Vec<int32_t>& words, tvm::ffi::Bytes& result) {
  if (!(flags & kE2) || !(flags & 1) || !(words[1] & 1) || (flags & kE2Force)) return false;
  i64 max_c = 0;
  for (i64 c : bt.chunks) max_c = std::max(max_c, c);
  if (max_c < kE2PlainAltMinChunks) return false;
  Vec<int32_t> out = words;
  out[1] |= 4;
  out[4] += static_cast<int32_t>(1 + kE2ProbeHead);
  out.resize(out.size() + 1 + kE2ProbeHead, 0);
  result = Words(out);
  return true;
}

bool SlowGate(const Params& P, const Vec<i64>& E, const Batch& bt, int64_t flags,
              const E2Route& route, const Choice& choice, const Vec<int32_t>& words, size_t head,
              tvm::ffi::Bytes& result) {
  if (route.kind == kE2None || !(words[1] & 1)) return PlainAlt(bt, flags, words, result);
  const i64 whole = route.kind == kE2Whole ? route.q : -1;
  if (whole < 0 && choice.e2 == 0) return PlainAlt(bt, flags, words, result);
  TVM_FFI_ICHECK(flags & 1) << "cake_gdp_v6_plan: the slow-gate layout runs a csr split build";
  const int32_t* w = words.data() + head;
  const i64 nw = static_cast<i64>(words.size() - head), grid = words[2], count = words[3];
  const bool force = (flags & kE2Force) != 0;
  E2Pick local;
  const E2Pick* pick = &choice.e2pick;
  if (whole >= 0) {
    E2WholePick(P, E, bt, w, nw, grid, count, whole, force, local);
    pick = &local;
  } else if (choice.e2 < 0) {
    if (!E2Decide(P, E, bt, w, nw, grid, count, (words[1] & 2) != 0, force, local))
      return PlainAlt(bt, flags, words, result);
    pick = &local;
  }
  result = E2Emit(P, E, bt, *pick, words, head, force);
  return true;
}

// Whether ``choice``'s slow-gate launch is written straight from its plan (``E2EmitPlan``): its own
// pass took it (``SlowGate`` would emit its pick from the plan's item words), a csr split build.
bool EmitsFromPlan(const Choice& choice, int64_t flags) {
  return choice.e2 == 1 && choice.plan.split && (flags & 1) && !choice.plan.rows.empty();
}

// The launch of one batch: ``offsets`` the ``N + 1`` host offsets (``width``-byte integers),
// ``params`` the int64 parameter words, ``flags`` bit 0/1: the split build reads CTA offsets / the
// planned offsets (csr / plan_guard), bit 2/3 the same for the block build, bit 4 (kPlanOnly):
// the plan alone, without the launch's cut rules, bit 5 / 6 (kE2 / kE2Force): the slow-gate pass
// (``SlowGate``).  Returns int32 words: ``(candidate, split, grid, rows, words)`` (``split`` bit 1:
// the launch takes the cuts of record, ``RecordCuts``; bit 2: the slow-gate launch of the ``alt``
// program), then the ``words`` int32 words of the program's ``items`` formal (``v6_item_words``).
tvm::ffi::Bytes V6Launch(tvm::ffi::Bytes offsets, int64_t width, int64_t num_heads,
                         int64_t num_householder, int64_t sm_count, int64_t total_tokens,
                         tvm::ffi::Bytes params, int64_t flags) {
  tls_arena.Reset();
  Vec<i64> E;
  Params P = ReadParams(params, flags & kE2 ? &E : nullptr);
  if (flags & kE2) CheckE2(E);
  Vec<i64> cu = ReadInts(offsets, width, "offsets");
  TVM_FFI_ICHECK(cu.size() >= 2) << "cake_gdp_v6_plan: at least two offsets";
  TVM_FFI_ICHECK(sm_count > 0 && num_heads > 0 && num_householder > 0)
      << "cake_gdp_v6_plan: positive heads, householder steps and SM count";
  Batch bt = MakeBatch(cu, num_heads, num_householder, sm_count, total_tokens);
  const E2Route route = RouteE2(P, E, bt, flags);
  Choice choice = Choose(P, bt, !(flags & kPlanOnly), route.searched() ? &E : nullptr,
                         (flags & kE2Force) != 0, route.kind == kE2Few, (flags & kSeqSlots) != 0);
  Vec<int32_t> words(5);
  if (EmitsFromPlan(choice, flags))
    return E2EmitPlan(P, E, bt, choice, cu, sm_count, flags, words, 5, (flags & kE2Force) != 0);
  AppendItems(choice, cu, sm_count, flags, words);
  tvm::ffi::Bytes alt;
  if (SlowGate(P, E, bt, flags, route, choice, words, 5, alt)) return alt;
  return Words(words);
}

// The whole batch's pick as the hybrid's robustness rule reads it: prepared once (``wch``), its
// warm-up needs and its scenario times per need (memo), for every candidate of the other sequences.
struct HybridRef {
  Chooser& wch;
  Chooser::Prepared prep;
  Vec<i64> needs;
  Vec<std::pair<i64, i64>> times;
  // ``pick``: the whole batch's pick as ``ChooseIn`` prepared it, else prepared here
  HybridRef(Chooser& ch, const Plan& ref, PickPrep* pick) : wch(ch) {
    if (pick != nullptr && pick->have) {
      prep = std::move(pick->prep);
      needs = std::move(pick->needs);
      times = std::move(pick->times);
      return;
    }
    wch.Prepare(ref, &prep, &needs);
  }
  i64 Time(i64 W) { return wch.RefTime(prep, W, &times); }
};

// ``_v6_hybrid_robust``: whether ``plan`` (of the other sequences, prepared by ``kch``) plus the
// prefill-rows launch's ``decode`` takes ``permille`` per mille less than the whole batch's pick
// (``ref``) under every warm-up need of the robustness rule (``-1``: no cut saturates).
bool HybridRobust(Chooser& kch, const Plan& plan, HybridRef& ref, i64 decode, i64 permille) {
  Chooser::Prepared mine;
  Vec<i64> needs(ref.needs);
  kch.Prepare(plan, &mine, &needs);
  std::sort(needs.begin(), needs.end());
  needs.erase(std::unique(needs.begin(), needs.end()), needs.end());
  needs.insert(needs.begin(), -1);  // the scenario a cut plan most often loses first
  for (i64 W : needs)
    if (1000 * (kch.ScenarioTime(mine, W) + decode) > (1000 - permille) * ref.Time(W)) return false;
  return true;
}

// A lower bound of the modeled time of every candidate of the other sequences of a hybrid, from the
// whole batch's candidates ``cs`` (the same decisions per chunk count): each candidate's rows,
// total and largest row less the ``ones`` one-token sequences' rows (``H`` each), whose largest row
// only bounds the rest when it is above a one-token row's cost.  0 (no bound) when a one-token
// sequence's chunk count is cut by some candidate.
i64 HybridRestBound(const Params& P, const Batch& bt, const Cands& cs, i64 ones) {
  i64 rows = ones * bt.H, least = -1;
  auto at = bt.chunk_of.find(1);
  if (at == bt.chunk_of.end()) return 0;
  auto rest = [&](i64 fixed, i64 items, i64 total, i64 top, i64 per) {
    i64 r = items - rows, t = total - rows * per;
    i64 g = std::max<i64>(1, std::min(bt.sm, r));
    return fixed + std::max(top > per ? top : 0, CeilDiv(std::max<i64>(t, 0), g));
  };
  for (const auto& c : cs.cands) {
    i64 b;
    if (c.kind == 0) {
      const SplitCand& sc = cs.splits[c.at];
      auto d = sc.dec.find(at->second);
      if (d == sc.dec.end() || d->second.p != 1) return 0;
      b = rest(P[kFixed], sc.items, sc.total, sc.top, P[kDecode]);
    } else {
      const BlockCand& bc = cs.blocks[c.at];
      b = rest(P[kBlockFixed], bc.items, bc.total, bc.top, BlockRowCost(P, 1, bt.n));
    }
    least = least < 0 ? b : std::min(least, b);
  }
  return std::max<i64>(least, 0);
}

// The HYBRID ROWS rule of the registry (``_v6_hybrid_reference``): the launch of ``V6Launch`` and
// the one-token rows the prefill-rows program runs.  ``hybrid`` holds the int64 words ``fixed``,
// ``row_head_milli``, the margin (percent), the scenario margin (per mille), ``host``,
// ``row_heads`` and ``share`` (per mille) (``_v6_hybrid_params``).  Returns int32 words:
// ``(candidate, split, grid, rows, words, ones)``, the ``words`` item words of the prefill launch
// (none when ``grid`` is 0), then the ``ones`` sequences and their tokens; ``ones`` 0 is the
// whole-batch launch, candidate -1 a hybrid without a prefill launch.  The words after the header
// are the call's item table: the prefill launch reads its words, the prefill-rows launch the rows
// after them.  ``flags`` as ``V6Launch`` reads them; the slow-gate pass (bit 5) runs on the
// whole-batch launch only.
tvm::ffi::Bytes V6HybridLaunch(tvm::ffi::Bytes offsets, int64_t width, int64_t num_heads,
                               int64_t num_householder, int64_t sm_count, int64_t total_tokens,
                               tvm::ffi::Bytes params, int64_t flags, tvm::ffi::Bytes hybrid) {
  tls_arena.Reset();
  Vec<i64> E;
  Params P = ReadParams(params, flags & kE2 ? &E : nullptr);
  if (flags & kE2) CheckE2(E);
  Vec<i64> h = ReadInts(hybrid, 8, "hybrid");
  TVM_FFI_ICHECK(h.size() == 7) << "cake_gdp_v6_plan: " << h.size() << " hybrid words, not 7";
  Vec<i64> cu = ReadInts(offsets, width, "offsets");
  TVM_FFI_ICHECK(cu.size() >= 2) << "cake_gdp_v6_plan: at least two offsets";
  TVM_FFI_ICHECK(sm_count > 0 && num_heads > 0 && num_householder > 0)
      << "cake_gdp_v6_plan: positive heads, householder steps and SM count";
  i64 N = cu.size() - 1, total = total_tokens;
  Batch bt = MakeBatch(cu, num_heads, num_householder, sm_count, total);
  const E2Route route = RouteE2(P, E, bt, flags);
  Vec<i64> ones, keep;
  for (i64 s = 0; s < N; ++s) {
    if (0 <= cu[s] && cu[s + 1] == cu[s] + 1 && cu[s + 1] <= total)
      ones.push_back(s);
    else
      keep.push_back(s);
  }
  Vec<int32_t> words(6);
  if (ones.empty() || (!keep.empty() && static_cast<i64>(ones.size()) * num_heads < h[5])) {
    // no one-token sequence, or too few one-token row-heads for a search: the whole batch's pick,
    // as ``V6Launch`` makes it
    Choice choice = Choose(P, bt, true, route.searched() ? &E : nullptr, (flags & kE2Force) != 0,
                           route.kind == kE2Few, (flags & kSeqSlots) != 0);
    if (EmitsFromPlan(choice, flags))
      return E2EmitPlan(P, E, bt, choice, cu, sm_count, flags, words, 6, (flags & kE2Force) != 0);
    AppendItems(choice, cu, sm_count, flags, words);
    tvm::ffi::Bytes alt;
    if (SlowGate(P, E, bt, flags, route, choice, words, 6, alt)) return alt;
    return Words(words);
  }
  Chooser wch(P, bt, true);
  Map<i64, Vec<Decision>> memo;
  Cands wcs = MakeCands(P, bt, wch, &memo);
  i64 decode = h[0] + static_cast<i64>(ones.size()) * num_heads * h[1] / 1000;
  // the call's words after the prefill launch's: the one-token sequences, then their tokens
  auto with_ones = [&]() {
    words[5] = static_cast<int32_t>(ones.size());
    for (i64 s : ones) words.push_back(static_cast<int32_t>(s));
    for (i64 s : ones) words.push_back(static_cast<int32_t>(cu[s]));
    return Words(words);
  };
  // A batch of one-token sequences alone takes the prefill-rows launch alone whenever the margin
  // holds for the whole batch's pick (``take`` below).  The pick costs no less than the least of
  // the candidates' bounds, so when that bound already passes, the pick and its plan are not
  // built: for 1280 sequences of 80 heads that plan is a 3.2 MB row table, filled and dropped on
  // every call, whose stores took 0.3 to 0.5 ms more in some processes than in others.
  if (keep.empty() && h[2] <= 100 && !wcs.cands.empty()) {
    i64 least = wcs.bound(wcs.cands[0]);
    for (const auto& c : wcs.cands) least = std::min(least, wcs.bound(c));
    if (FloorDiv((100 - h[2]) * least, 100) >= decode) {
      words[0] = -1;  // no prefill launch, as ``take`` without ``have_alone``
      return with_ones();
    }
  }
  PickPrep pick;
  Choice whole = ChooseIn(wch, wcs, &pick);
  // the most the other sequences' launch may take: the margin, and with a prefill launch the
  // hybrid's host time, below the pick
  i64 most = FloorDiv((100 - h[2]) * whole.cost, 100) - decode;
  if (!keep.empty()) most = std::min(most, whole.cost - decode - h[4]);
  bool take = false, have_alone = false;
  Choice alone{};
  // a prefill-rows launch below its share of the pick, or no candidate of the other sequences can
  // pass the cost check: no hybrid search
  bool none = !keep.empty() && ((h[6] > 0 && 1000 * decode < h[6] * whole.cost) ||
                                HybridRestBound(P, bt, wcs, static_cast<i64>(ones.size())) > most);
  if (most >= 0 && !none) {
    if (keep.empty()) {
      take = true;
    } else {
      Vec<i64> sub{0};
      for (i64 s : keep) sub.push_back(sub.back() + bt.lens[s]);
      Batch kb = MakeBatch(sub, num_heads, num_householder, sm_count, sub.back());
      Chooser kch(P, kb, true);
      kch.model.shapes = wch.model.shapes;  // the whole batch's cut shapes (same heads and n)
      Cands cs = MakeCands(P, kb, kch, &memo);
      Vec<std::pair<i64, size_t>> fast;
      for (size_t i = 0; i < cs.cands.size(); ++i) {
        if (cs.bound(cs.cands[i]) > most) continue;
        i64 c = cs.cost(kch, cs.cands[i]);
        if (c <= most) fast.push_back({c, i});
      }
      std::sort(fast.begin(), fast.end());
      if (!fast.empty()) {
        HybridRef ref(wch, whole.plan, &pick);
        for (const auto& [c, i] : fast) {
          // rows that, when no cut saturates, already fail the scenario margin: no plan to build
          if (cs.cands[i].kind == 0 && 1000 * (kch.NoSatBound(cs.splits[cs.cands[i].at]) + decode) >
                                           (1000 - h[3]) * ref.Time(-1))
            continue;
          Plan plan = cs.build(kch, cs.cands[i]);
          if (HybridRobust(kch, plan, ref, decode, h[3])) {
            alone = {std::move(plan), cs.name(cs.cands[i]), c};
            alone.record_cuts = RecordCuts(kch, cs.split(cs.cands[i]), alone.plan);  // kb's rows
            take = have_alone = true;
            break;
          }
        }
      }
    }
  }
  if (take) {
    if (have_alone) {
      for (Row& r : alone.plan.rows) r[0] = keep[r[0]];
      AppendItems(alone, cu, sm_count, flags, words);
    } else {
      words[0] = -1;  // no prefill launch: split 0, grid 0, no rows, no words
    }
    return with_ones();
  }
  whole.record_cuts = RecordCuts(wch, whole.cand, whole.plan);
  if (route.searched() && whole.cand != nullptr && whole.plan.split)
    whole.e2 = E2FromPlan(wch, *whole.cand, whole.plan, whole.record_cuts, E,
                          (flags & kE2Force) != 0, route.kind == kE2Few, whole.e2pick);
  if (EmitsFromPlan(whole, flags))
    return E2EmitPlan(P, E, bt, whole, cu, sm_count, flags, words, 6, (flags & kE2Force) != 0);
  AppendItems(whole, cu, sm_count, flags, words);
  tvm::ffi::Bytes alt;
  if (SlowGate(P, E, bt, flags, route, whole, words, 6, alt)) return alt;
  return Words(words);
}

// One launch of a hybrid pair: ``fn`` called with the arguments ``codes`` name (``codes[0]`` the
// argument holding the int32 item table; then per formal ``k >= 0``: argument ``k``; ``-1`` /
// ``-2``: the ``row_seq`` / ``row_tok`` table, ``rows`` words of the item table from word ``at`` /
// ``at + rows``).
void LaunchOne(const tvm::ffi::Function& fn, const std::vector<int32_t>& codes,
               const tvm::ffi::PackedArgs& args, int64_t at, int64_t* rows) {
  constexpr size_t kMaxArgs = 64;
  TVM_FFI_ICHECK(codes.size() >= 1 && codes.size() - 1 <= kMaxArgs)
      << "cake_gdp hybrid pair: " << codes.size() << " argument codes";
  tvm::ffi::AnyView argv[kMaxArgs];
  DLTensor views[2];
  int32_t n = static_cast<int32_t>(codes.size() - 1);
  for (int32_t i = 0; i < n; ++i) {
    int32_t c = codes[i + 1];
    if (c >= 0) {
      TVM_FFI_ICHECK(c < args.size())
          << "cake_gdp hybrid pair: argument " << c << " of " << args.size();
      argv[i] = args[c];
      continue;
    }
    TVM_FFI_ICHECK(c == -1 || c == -2) << "cake_gdp hybrid pair: argument code " << c;
    tvm::ffi::TensorView items = args[codes[0]].cast<tvm::ffi::TensorView>();
    TVM_FFI_ICHECK(items.ndim() == 1 && items.dtype().code == kDLInt && items.dtype().bits == 32 &&
                   items.dtype().lanes == 1 && items.IsContiguous())
        << "cake_gdp hybrid pair: the item table is a contiguous int32 vector";
    TVM_FFI_ICHECK(at >= 0 && *rows > 0 && at + 2 * *rows <= items.size(0))
        << "cake_gdp hybrid pair: rows " << at << " + 2 x " << *rows
        << " outside the item table of " << items.size(0) << " words";
    DLTensor& v = views[c == -1 ? 0 : 1];
    v = DLTensor{};
    v.data = items.data_ptr();
    v.device = items.device();
    v.ndim = 1;
    v.dtype = items.dtype();
    v.shape = rows;
    v.strides = nullptr;
    v.byte_offset = items.byte_offset() + 4 * static_cast<uint64_t>(at + (c == -1 ? 0 : *rows));
    argv[i] = tvm::ffi::AnyView(&v);
  }
  tvm::ffi::Any ret;
  fn.CallPacked(argv, n, &ret);
}

std::vector<int32_t> Codes(const tvm::ffi::Bytes& b) {
  TVM_FFI_ICHECK(b.size() % 4 == 0) << "cake_gdp hybrid pair: " << b.size() << " code bytes";
  std::vector<int32_t> out(b.size() / 4);
  if (!out.empty()) std::memcpy(out.data(), b.data(), b.size());
  return out;
}

// The launcher of a HYBRID ROWS call (``_v6_hybrid_pair`` in cake_jit.py): a function of
// ``(rows_at, num_rows, *arguments)`` that calls ``first`` (the prefill-rows program's entry) and
// then, when ``second_map`` is not empty, ``second`` (the prefill program's entry), each with the
// arguments its codes name (``LaunchOne``), on the stream each entry reads (the caller's).
tvm::ffi::Function V6HybridPair(tvm::ffi::Function first, tvm::ffi::Bytes first_map,
                                tvm::ffi::Function second, tvm::ffi::Bytes second_map) {
  std::vector<int32_t> m1 = Codes(first_map), m2 = Codes(second_map);
  TVM_FFI_ICHECK(!m1.empty()) << "cake_gdp hybrid pair: the prefill-rows launch has no codes";
  return tvm::ffi::Function::FromPacked([first, m1, second, m2](tvm::ffi::PackedArgs args,
                                                                tvm::ffi::Any* rv) {
    TVM_FFI_ICHECK(args.size() >= 3) << "cake_gdp hybrid pair: rows_at, num_rows and the arguments";
    (void)rv;
    int64_t at = args[0].cast<int64_t>(), rows = args[1].cast<int64_t>();
    LaunchOne(first, m1, args, at, &rows);
    if (!m2.empty()) LaunchOne(second, m2, args, at, &rows);
  });
}

// The launcher of a ZX ROUTE call (``_v6_zx_launcher`` in cake_jit.py): a function of the call's
// arguments that calls ``probe`` (the probe's entry), ``first`` (the C program's entry) and
// ``second`` (the ZX program's entry) in that order, each with the arguments its codes name
// (``LaunchOne``; no code names a row table), on the stream each entry reads (the probe's from its
// arguments, the programs' the caller's). The combined program uses an empty second map.
tvm::ffi::Function V6ZxLauncher(tvm::ffi::Function probe, tvm::ffi::Bytes probe_map,
                                tvm::ffi::Function first, tvm::ffi::Bytes first_map,
                                tvm::ffi::Function second, tvm::ffi::Bytes second_map) {
  std::vector<int32_t> m0 = Codes(probe_map), m1 = Codes(first_map), m2 = Codes(second_map);
  for (const std::vector<int32_t>* m : {&m0, &m1, &m2}) {
    if (m == &m2 && m2.empty()) continue;
    TVM_FFI_ICHECK(!m->empty()) << "cake_gdp zx launcher: a launch without codes";
    for (size_t i = 1; i < m->size(); ++i)
      TVM_FFI_ICHECK((*m)[i] >= 0) << "cake_gdp zx launcher: argument code " << (*m)[i];
  }
  return tvm::ffi::Function::FromPacked(
      [probe, m0, first, m1, second, m2](tvm::ffi::PackedArgs args, tvm::ffi::Any* rv) {
        (void)rv;
        int64_t rows = 1;  // no row table: LaunchOne reads neither
        LaunchOne(probe, m0, args, 0, &rows);
        LaunchOne(first, m1, args, 0, &rows);
        if (!m2.empty()) LaunchOne(second, m2, args, 0, &rows);
      });
}

// The destructor of the CUDA user object with which a CUDA graph releases the split workspace
// it took (``_split_workspace`` in __init__.py): it sets the 32-bit word ``word`` to 1 and makes no
// CUDA call (CUDA may run it on an internal thread once the graph and every executable graph of it
// are destroyed).
void ReleaseWord(void* word) { __atomic_store_n(static_cast<int32_t*>(word), 1, __ATOMIC_RELEASE); }

// ZX ROUTE (``zx_launch`` in the registry): the ZX program's table of a routed call. ``offsets``
// the call's host offsets (``width`` bytes each), ``q`` its long sequence, ``cls`` the class words
// (heads, least / most length, least / most 1-token sequences, zx_ns, bal, sg, schedule, tau,
// sigma, run; milli where the registry says so), ``rates`` the arch's (B1, C1, B0, C0, M load, X
// publication) in milli-us. The result: [grid, rows, tcap, P, words] then the item words (rows, the
// planned offsets, the tail table), or no bytes when the class's layout does not fit. The
// arithmetic is the registry's, in the same order (doubles, no contraction into fused
// multiply-adds; the boundaries rounded half to even as Python's round).
#if defined(__clang__)
#define CAKE_ZX_NO_CONTRACT
#elif defined(__GNUC__)
#define CAKE_ZX_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define CAKE_ZX_NO_CONTRACT
#endif

constexpr i64 kZxSchedRR = 0, kZxSchedLS = 1, kZxSchedSG = 2;
// the multi-item layout's flag in the run word, its least ZI segment (blocks) and the model's share
// of a double CTA's second row before its first row is done (``ZX_MI``, ``ZX_MI_MIN_SPAN``,
// ``ZX_MI_PHI``)
constexpr i64 kZxMi = 256, kZxMiMinSpan = 4;
constexpr double kZxMiPhi = 0.45;
// the end time search's bracket (us) and bisection steps (``ZX_MI_BRACKET``, ``ZX_MI_BISECT``)
constexpr double kZxMiBracket = 32.0;
constexpr int kZxMiBisect = 16;

// The list schedule of the correction tile groups (``_zx_tiles`` sg / ls, ``_zx_table_mi``): group
// g (in this order: ready time rd[g], nbs[g] tiles) to the CTA that can start it first, the
// lowest-index CTA free by rd[g] (a bit set), else the earliest free one (then the lowest index);
// that CTA's time then its start plus tau nbs[g]. ``T``: the CTAs' first free times (updated);
// gcta[g] the group's CTA, cnt[c] += nbs[g]. The ready times never decrease along the groups. The
// waiting CTAs are in (time, index) order: the CTAs not yet given a group sorted once (queue run,
// taken from the front only) and per tile count nb a FIFO (queue nb - 1) of the CTAs that took a
// group of nb tiles (pushed in (time, index) order: a push that rounds onto an equal time with a
// lower index is sorted in place); each queue's head time and index are kept, so the earliest
// waiting CTA is the least of run + 1 kept heads.
CAKE_ZX_NO_CONTRACT void ZxListAssign(double* T, i64 grid, i64 run, double tau, const double* rd,
                                      const uint8_t* nbs, i64 ngroups, uint16_t* gcta,
                                      int32_t* cnt) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  TVM_FFI_ICHECK(grid > 0 && grid < 65536 && run >= 1 && run < 256) << "cake_gdp_v6_plan: zx grid";
  auto before = [T](uint16_t a, uint16_t b) { return T[a] < T[b] || (T[a] == T[b] && a < b); };
  const i64 nq = run + 1;
  // queue k < run: FIFO of nb = k + 1 (at most ngroups pushes); queue run: the sorted CTAs
  Vec<uint16_t> qs(static_cast<size_t>(run * ngroups + grid));
  Vec<i64> head(nq, 0), tail(nq, 0), base(nq, 0);
  for (i64 k = 0; k < run; ++k) base[k] = k * ngroups;
  base[run] = run * ngroups;
  uint16_t* init = qs.data() + base[run];
  for (i64 c = 0; c < grid; ++c) init[c] = static_cast<uint16_t>(c);
  std::sort(init, init + grid, before);
  tail[run] = grid;
  constexpr double kInf = std::numeric_limits<double>::infinity();
  Vec<double> hT(nq, kInf);
  Vec<uint16_t> hC(nq, 0xffff);
  hT[run] = T[init[0]];
  hC[run] = init[0];
  auto least = [&]() -> i64 {  // the queue of the earliest waiting CTA (an empty queue: +inf)
    i64 at = 0;
    for (i64 k = 1; k < nq; ++k)
      if (hT[k] < hT[at] || (hT[k] == hT[at] && hC[k] < hC[at])) at = k;
    return at;
  };
  auto advance = [&](i64 k) {  // pop queue k's head
    const i64 h = ++head[k];
    if (h < tail[k]) {
      hC[k] = qs[base[k] + h];
      hT[k] = T[hC[k]];
    } else {
      hC[k] = 0xffff;
      hT[k] = kInf;
    }
  };
  // a push of CTA c (its time set) to FIFO nb - 1: whether its head changed
  auto push = [&](i64 nb, uint16_t c) -> bool {
    const i64 k = nb - 1;
    uint16_t* f = qs.data() + base[k];
    const i64 h = head[k];
    i64 i = tail[k]++;
    TVM_FFI_ICHECK(i < ngroups) << "cake_gdp_v6_plan: zx queue";
    f[i] = c;
    for (; i > h && before(f[i], f[i - 1]); --i) std::swap(f[i], f[i - 1]);
    if (i != h) return false;
    hC[k] = f[h];
    hT[k] = T[f[h]];
    return true;
  };
  Vec<uint64_t> ready((grid + 63) / 64, 0);
  i64 nready = 0;
  i64 lat = least();
  for (i64 g = 0; g < ngroups; ++g) {
    const double r = rd[g];
    const i64 nb = nbs[g];
    while (hT[lat] <= r) {
      const uint16_t c = hC[lat];
      ready[c >> 6] |= uint64_t{1} << (c & 63);
      ++nready;
      advance(lat);
      lat = least();
    }
    uint16_t c;
    if (nready > 0) {
      size_t wi = 0;
      while (ready[wi] == 0) ++wi;
      c = static_cast<uint16_t>(wi * 64 + __builtin_ctzll(ready[wi]));
      ready[wi] &= ready[wi] - 1;
      --nready;
      T[c] = r + tau * nb;
      if (push(nb, c)) lat = least();
    } else {
      c = hC[lat];
      advance(lat);
      T[c] = T[c] + tau * nb;
      push(nb, c);
      lat = least();
    }
    gcta[g] = c;
    cnt[c] += static_cast<int32_t>(nb);
  }
}

// The list schedule of the correction tile groups (``_zx_tiles`` sg / ls, ``_zx_table_mi``) of a
// run word R: group g (in this order: ready time rd[g], nbs[g] tiles) to the CTA that can start it
// first, the lowest-index CTA free by rd[g] (a bit set), else the earliest free one (then the
// lowest index); that CTA's time then its start plus tau nbs[g]. ``T``: the CTAs' first free times
// (updated, all >= 0); gcta[g] the group's CTA, cnt[c] += nbs[g]. The ready times never decrease
// along the groups. The waiting CTAs are in (time, index) order: the CTAs not yet given a group
// sorted once (queue R, taken from the front only) and per tile count nb a FIFO (queue nb - 1) of
// the CTAs that took a group of nb tiles (pushed in (time, index) order: a push that rounds onto an
// equal time with a lower index is sorted in place). Each queue's head is kept as (time bits,
// index): a non-negative double's bits order as the double, so the earliest waiting CTA is an
// integer minimum of R + 1 keys, without branches. ``qs``: room for R ngroups + grid indices.
template <int R>
CAKE_ZX_NO_CONTRACT void ZxListAssignB(double* T, i64 grid, double tau, const double* rd,
                                       const uint8_t* nbs, i64 ngroups, uint16_t* gcta,
                                       int32_t* cnt, uint16_t* qs) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr int NQ = R + 1;
  auto bits = [](double v) {  // v + 0.0: a -0.0 keys as +0.0
    const double w = v + 0.0;
    uint64_t b;
    std::memcpy(&b, &w, sizeof b);
    return b;
  };
  auto before = [T](uint16_t a, uint16_t b) { return T[a] < T[b] || (T[a] == T[b] && a < b); };
  i64 head[NQ], tail[NQ], base[NQ];
  uint64_t hk[NQ];
  uint32_t hc[NQ];
  for (int k = 0; k < NQ; ++k) {
    head[k] = tail[k] = 0;
    base[k] = k * ngroups;
    hk[k] = ~uint64_t{0};
    hc[k] = 0xffff;
  }
  uint16_t* init = qs + base[R];
  for (i64 c = 0; c < grid; ++c) init[c] = static_cast<uint16_t>(c);
  std::sort(init, init + grid, before);
  tail[R] = grid;
  hk[R] = bits(T[init[0]]);
  hc[R] = init[0];
  auto least = [&]() -> int {
    int at = 0;
    uint64_t bk = hk[0];
    uint32_t bc = hc[0];
    for (int k = 1; k < NQ; ++k) {
      const bool lt = (hk[k] < bk) | ((hk[k] == bk) & (hc[k] < bc));
      at = lt ? k : at;
      bk = lt ? hk[k] : bk;
      bc = lt ? hc[k] : bc;
    }
    return at;
  };
  // pop queue k's head (its next index, else the empty key)
  auto advance = [&](int k) {
    const i64 h = ++head[k];
    const bool more = h < tail[k];
    const uint16_t n = qs[base[k] + (more ? h : 0)];
    hc[k] = more ? n : 0xffffu;
    hk[k] = more ? bits(T[n]) : ~uint64_t{0};
  };
  // a push of CTA c (its time set) to FIFO nb - 1
  auto push = [&](i64 nb, uint16_t c) {
    const int k = static_cast<int>(nb - 1);
    uint16_t* f = qs + base[k];
    const i64 h = head[k];
    i64 i = tail[k]++;
    f[i] = c;
    for (; i > h && before(f[i], f[i - 1]); --i) std::swap(f[i], f[i - 1]);
    if (i == h) {
      hc[k] = f[h];
      hk[k] = bits(T[f[h]]);
    }
  };
  uint64_t ready[16];
  const i64 nw = (grid + 63) / 64;
  for (i64 w = 0; w < nw; ++w) ready[w] = 0;
  i64 nready = 0;
  int lat = least();
  for (i64 g = 0; g < ngroups; ++g) {
    const double r = rd[g];
    const uint64_t rb = bits(r);
    const i64 nb = nbs[g];
    while (hk[lat] <= rb) {
      const uint16_t c = static_cast<uint16_t>(hc[lat]);
      ready[c >> 6] |= uint64_t{1} << (c & 63);
      ++nready;
      advance(lat);
      lat = least();
    }
    uint16_t c;
    if (nready > 0) {
      i64 wi = 0;
      while (ready[wi] == 0) ++wi;
      c = static_cast<uint16_t>(wi * 64 + __builtin_ctzll(ready[wi]));
      ready[wi] &= ready[wi] - 1;
      --nready;
      T[c] = r + tau * static_cast<double>(nb);
    } else {
      c = static_cast<uint16_t>(hc[lat]);
      advance(lat);
      T[c] = T[c] + tau * static_cast<double>(nb);
    }
    push(nb, c);
    lat = least();
    gcta[g] = c;
    cnt[c] += static_cast<int32_t>(nb);
  }
}

// ``ZxListAssignB`` for run words 1, 2 and 4; false for another run word (the caller's general
// schedule then runs).
CAKE_ZX_NO_CONTRACT bool ZxListAssignFast(double* T, i64 grid, i64 run, double tau,
                                          const double* rd, const uint8_t* nbs, i64 ngroups,
                                          uint16_t* gcta, int32_t* cnt) {
  if ((run != 1 && run != 2 && run != 4) || grid <= 0 || grid > 1024) return false;
  for (i64 c = 0; c < grid; ++c)
    if (!(T[c] >= 0.0)) return false;
  if (ngroups > 0 && !(rd[0] >= 0.0)) return false;  // the ready times never decrease
  Vec<uint16_t> qs(static_cast<size_t>(run * ngroups + grid));
  if (run == 1)
    ZxListAssignB<1>(T, grid, tau, rd, nbs, ngroups, gcta, cnt, qs.data());
  else if (run == 2)
    ZxListAssignB<2>(T, grid, tau, rd, nbs, ngroups, gcta, cnt, qs.data());
  else
    ZxListAssignB<4>(T, grid, tau, rd, nbs, ngroups, gcta, cnt, qs.data());
  return true;
}

// The registry's multi-item list schedules (``ZX_MI_SCHEDULES``, given once per class by
// ``zx_mi_schedule``): for a class at one SM count, per block count from b0, the ZI segments'
// readiness order (flat segment numbers: unit h's segments from 1 + m + its pieces' running sum)
// and each tile group's CTA of ``_zx_table_mi``'s list schedule. Both are functions of the block
// count only (the model's times and the schedule read the spans alone), so a call of such a block
// count reads them instead of running the model, the sort and the schedule. Key: the class's 12
// words, the arch's 6 rate words, the SM count, b0 and n; records: [u16 order length, u16 groups,
// order bytes, CTA bytes].
constexpr int kZxMiKey = 21;
struct ZxMiScheduleSet {
  int64_t key[kZxMiKey];
  std::vector<uint32_t> at;  // n + 1 record offsets
  std::string data;
};
std::mutex zx_mi_lock;
std::shared_ptr<const std::vector<ZxMiScheduleSet>> zx_mi_sets;

void ZxMiSchedule(tvm::ffi::Bytes key, tvm::ffi::Bytes records) {
  ZxMiScheduleSet e;
  TVM_FFI_ICHECK(key.size() == kZxMiKey * 8) << "cake_gdp_v6_plan: zx mi schedule key";
  std::memcpy(e.key, key.data(), sizeof e.key);
  const int64_t n = e.key[kZxMiKey - 1];
  TVM_FFI_ICHECK(n >= 0 && n < (int64_t{1} << 20)) << "cake_gdp_v6_plan: zx mi schedule count";
  e.data.assign(records.data(), records.size());
  size_t pos = 0;
  for (int64_t i = 0; i < n; ++i) {
    TVM_FFI_ICHECK(pos + 4 <= e.data.size()) << "cake_gdp_v6_plan: zx mi schedule record";
    uint16_t h[2];
    std::memcpy(h, e.data.data() + pos, 4);
    e.at.push_back(static_cast<uint32_t>(pos));
    pos += 4 + size_t{h[0]} + h[1];
  }
  TVM_FFI_ICHECK(pos == e.data.size()) << "cake_gdp_v6_plan: zx mi schedule size";
  e.at.push_back(static_cast<uint32_t>(pos));
  std::lock_guard<std::mutex> g(zx_mi_lock);
  auto next = std::make_shared<std::vector<ZxMiScheduleSet>>();
  if (auto cur = std::atomic_load(&zx_mi_sets))
    for (const auto& x : *cur)
      if (!std::equal(x.key, x.key + kZxMiKey - 2, e.key)) next->push_back(x);
  next->push_back(std::move(e));
  std::atomic_store(&zx_mi_sets,
                    std::shared_ptr<const std::vector<ZxMiScheduleSet>>(std::move(next)));
}

// A piece of the multi-item fill: its double CTA, start and end (us) and blocks.
struct ZxMiPiece {
  i64 cta;
  double start, end, take;
};

// The multi-item fill at end time E (``_zx_mi_fill``): per unit its seg0 span (s0) and its m single
// segments' spans (singles, m per unit, written when ``spans``) and its pieces in the D double
// CTAs; false when they do not fit. A unit's seg0 and single spans depend on E and its segment
// count m + pieces only (every unit has the sequence's blocks): each count's are computed once per
// call (the same arithmetic per unit as the registry's).
CAKE_ZX_NO_CONTRACT bool ZxMiFill(double E, i64 D, i64 H, i64 m, i64 blocks, double B1, double C1,
                                  double B0, double C0, double sg, bool spans, Vec<double>& s0,
                                  Vec<double>& singles, Vec<Vec<ZxMiPiece>>& pieces) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  // per piece count k (1 .. 2 D + 1: at most two pieces per double CTA): its unit's need, once
  const i64 nk = 2 * D + 2;
  Vec<double> needk(nk, 0.0);
  Vec<char> havek(nk, 0);
  auto need_of = [&](i64 k) {
    if (!havek[k]) {
      const i64 mh = m + k;
      double tot = std::max(0.0, (E - static_cast<double>(mh - 1) * sg - C0) / B0);
      for (i64 p = 1; p <= m; ++p)
        tot += std::max(0.0, (E - static_cast<double>(mh - p) * sg - C1) / B1);
      needk[k] = static_cast<double>(blocks) - tot;
      havek[k] = 1;
    }
    return needk[k];
  };
  Vec<i64> npieces(H, 1), counts(H);
  for (int it = 0; it < 4; ++it) {
    for (auto& pc : pieces) pc.clear();
    i64 j = 0;
    double t = 0.0;
    for (i64 h = 0; h < H; ++h) {
      double rem = need_of(npieces[h]);
      while (rem > 1e-9) {
        if (j >= D) return false;
        const double avail = E - t - C1;
        if (avail <= 0) {
          ++j;
          t = 0.0;
          continue;
        }
        const double take = std::min(rem, avail / B1);
        const double end = t + C1 + take * B1;
        pieces[h].push_back({j, t, end, take});
        rem -= take;
        const bool second = t > 0;
        t = end;
        // at most two rows per CTA: after a CTA's second piece the fill moves on
        if (second || E - t - C1 <= 1e-6) {
          ++j;
          t = 0.0;
        }
      }
    }
    bool same = true;
    for (i64 h = 0; h < H; ++h) {
      counts[h] = std::max<i64>(1, static_cast<i64>(pieces[h].size()));
      same = same && counts[h] == npieces[h];
    }
    if (same) break;
    if (it < 3) npieces = counts;
  }
  if (spans)  // the spans of the last pass's counts (npieces)
    for (i64 h = 0; h < H; ++h) {
      const i64 mh = m + npieces[h];
      s0[h] = std::max(0.0, (E - static_cast<double>(mh - 1) * sg - C0) / B0);
      for (i64 p = 1; p <= m; ++p)
        singles[h * m + p - 1] = std::max(0.0, (E - static_cast<double>(mh - p) * sg - C1) / B1);
    }
  return true;
}

// The multi-item layout of a call of one sequence (``_zx_table_mi``), written as ``ZxTableInto``
// does; false (``out`` unchanged) when it does not fit.
CAKE_ZX_NO_CONTRACT bool ZxTableMiInto(Vec<int32_t>& out, size_t prefix, const Vec<i64>& cu, i64 q,
                                       i64 H, i64 sm, i64 total, const i64* cls, const Vec<i64>& rt,
                                       size_t extra) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const i64 ns = cls[5];
  auto clamp = [&](i64 c) { return std::min(std::max<i64>(c, 0), total); };
  const i64 s0tok = clamp(cu[q]);
  const i64 length = std::max(clamp(cu[q + 1]), s0tok) - s0tok;
  const i64 blocks = (length + 63) / 64;
  const i64 K = sm - H;
  // Four singles leave 12 CTAs for 40 tails on a 212-SM grid. A CTA can run at
  // most two rows, so reserve three singles per head and share the other 52.
  const bool share_last = H == 40 && sm == 212;
  const i64 m = share_last ? 3 : K / H;
  i64 D = K - H * m;
  // Match _zx_table_mi. Both singles can own chain roles on the H40 grid.
  if (D == 0 || (m <= ns && !(H == 40 && (sm == 148 || sm == 152) && m == 2 && ns == 2)))
    return false;
  const double B1 = rt[0] / 1000.0, C1 = rt[1] / 1000.0, C0 = rt[3] / 1000.0;
  const double B0 = (rt[2] / 1000.0) * (cls[6] / 1000.0);
  const double sg = cls[7] / 1000.0;
  Vec<double> s0v(H), singles(H * m);
  Vec<Vec<ZxMiPiece>> pieces(H);
  // the least end time whose fill fits (``_zx_mi_end``): hi the end time of seg0 and m single
  // segments without double CTAs plus 1 us (raised by the bracket until the fill fits), lo a
  // bracket below (lowered while the fill fits), then kZxMiBisect bisection steps
  auto fits = [&](double E) {
    return ZxMiFill(E, D, H, m, blocks, B1, C1, B0, C0, sg, false, s0v, singles, pieces);
  };
  // the registry's end time of this block count (``ZX_MI_ENDS``, after the 6 rate words: per entry
  // [heads, least, most, ones, sm, first block count, n, n end times' float64 bits]), else the
  // search
  double hi = 0.0;
  bool known = false;
  for (size_t i = 6; i + 7 <= rt.size();) {
    const i64* e = rt.data() + i;
    const i64 n = e[6];
    TVM_FFI_ICHECK(n >= 0 && i + 7 + static_cast<size_t>(n) <= rt.size())
        << "cake_gdp_v6_plan: zx mi ends";
    if (!known && e[0] == H && e[1] == cls[1] && e[2] == cls[2] && e[3] == cls[3] && e[4] == sm &&
        blocks >= e[5] && blocks < e[5] + n) {
      std::memcpy(&hi, e + 7 + (blocks - e[5]), sizeof(double));
      known = true;
    }
    i += 7 + static_cast<size_t>(n);
  }
  if (!known) {
    double num = static_cast<double>(blocks) + (static_cast<double>(m) * sg + C0) / B0;
    for (i64 p = 1; p <= m; ++p) num += (static_cast<double>(m + 1 - p) * sg + C1) / B1;
    hi = num / (1.0 / B0 + static_cast<double>(m) / B1) + 1.0;
    for (int k = 0; !fits(hi); ++k) {
      if (k >= 64) return false;
      hi += kZxMiBracket;
    }
    double lo = hi - kZxMiBracket;
    while (lo > 1.0 && fits(lo)) {
      hi = lo;
      lo = lo - kZxMiBracket;
    }
    for (int it = 0; it < kZxMiBisect; ++it) {
      const double mid = (lo + hi) / 2;
      if (fits(mid))
        hi = mid;
      else
        lo = mid;
    }
  }
  // the fill at hi in flat arrays (``ZxMiFill``'s passes): per piece count k its unit's seg0 and
  // single spans (the need's terms, kept), the pieces of each unit in fill order
  const i64 nk = 2 * D + 2, cap = 2 * D + H;
  Vec<double> s0k(nk, 0.0), sgk(nk * m, 0.0), needk(nk, 0.0);
  Vec<char> havek(nk, 0);
  auto need_of = [&](i64 k) -> double {
    if (!havek[k]) {
      const i64 mh = m + k;
      double tot = std::max(0.0, (hi - static_cast<double>(mh - 1) * sg - C0) / B0);
      s0k[k] = tot;
      for (i64 p = 1; p <= m; ++p) {
        const double v = std::max(0.0, (hi - static_cast<double>(mh - p) * sg - C1) / B1);
        sgk[k * m + p - 1] = v;
        tot += v;
      }
      needk[k] = static_cast<double>(blocks) - tot;
      havek[k] = 1;
    }
    return needk[k];
  };
  Vec<i64> npc(H, 1), pbeg(H + 1, 0), pj(cap);
  Vec<double> pst(cap), ptake(cap);
  for (int it = 0; it < 4; ++it) {
    i64 j = 0, np = 0;
    double t = 0.0;
    for (i64 h = 0; h < H; ++h) {
      pbeg[h] = np;
      double rem = need_of(npc[h]);
      while (rem > 1e-9) {
        if (j >= D) return false;
        const double avail = hi - t - C1;
        if (avail <= 0) {
          ++j;
          t = 0.0;
          continue;
        }
        const double take = std::min(rem, avail / B1);
        const double end = t + C1 + take * B1;
        TVM_FFI_ICHECK(np < cap) << "cake_gdp_v6_plan: zx mi pieces";
        pj[np] = j, pst[np] = t, ptake[np] = take;
        ++np;
        rem -= take;
        const bool second = t > 0;
        t = end;
        if (second || hi - t - C1 <= 1e-6) {
          ++j;
          t = 0.0;
        }
      }
    }
    pbeg[H] = np;
    bool same = true;
    for (i64 h = 0; h < H; ++h) same = same && std::max<i64>(1, pbeg[h + 1] - pbeg[h]) == npc[h];
    if (same) break;
    if (it < 3)
      for (i64 h = 0; h < H; ++h) npc[h] = std::max<i64>(1, pbeg[h + 1] - pbeg[h]);
  }
  i64 maxcta = -1;
  for (i64 i = 0; i < pbeg[H]; ++i) maxcta = std::max(maxcta, pj[i]);
  if (maxcta < 0) return false;
  D = 1 + maxcta;
  const i64 grid = D + H + H * m;
  if (grid > sm) return false;
  TVM_FFI_ICHECK(grid < 65536) << "cake_gdp_v6_plan: zx grid";
  auto rnd = [](double v) { return static_cast<i64>(std::nearbyint(v)); };
  // per unit (flat, unit h's segments at off[h] ..): seg0, the singles, the pieces (first pieces,
  // then second pieces, each in CTA order: the fill's order is the CTA order); integer spans and
  // cuts
  Vec<i64> off(H + 1, 0), Ps(H);
  i64 P = 0;
  for (i64 h = 0; h < H; ++h) {
    Ps[h] = 1 + m + (pbeg[h + 1] - pbeg[h]);
    off[h + 1] = off[h] + Ps[h];
    P = std::max(P, Ps[h]);
  }
  const i64 nseg = off[H];
  Vec<i64> span(nseg), cut(nseg), pcta(nseg, -1);
  Vec<char> second(nseg, 0);
  for (i64 h = 0; h < H; ++h) {
    i64* sp = span.data() + off[h];
    const i64 k = npc[h];
    sp[0] = std::max<i64>(1, rnd(s0k[k]));
    for (i64 p = 0; p < m; ++p) sp[1 + p] = std::max<i64>(kZxMiMinSpan, rnd(sgk[k * m + p]));
    i64 x = off[h] + 1 + m;
    for (int pass = 0; pass < 2; ++pass)
      for (i64 i = pbeg[h]; i < pbeg[h + 1]; ++i)
        if ((pst[i] > 0) == (pass == 1)) {
          span[x] = std::max<i64>(kZxMiMinSpan, rnd(ptake[i]));
          pcta[x] = pj[i];
          second[x] = pass == 1;
          ++x;
        }
    i64 diff = blocks;
    for (i64 i = 0; i < Ps[h]; ++i) diff -= sp[i];
    i64 kk = 1;
    while (diff != 0) {
      const i64 i = 1 + (kk % m);
      const i64 step = diff > 0 ? 1 : -1;
      if (sp[i] + step >= kZxMiMinSpan) {
        sp[i] += step;
        diff -= step;
      }
      ++kk;
      if (kk > 64 * blocks) return false;
    }
    i64* ct = cut.data() + off[h];
    ct[0] = 0;
    for (i64 i = 1; i < Ps[h]; ++i) ct[i] = ct[i - 1] + sp[i - 1];
  }
  if (share_last) {
    // Row grid + c runs on CTA c. Put all two-row CTAs first, preserving
    // the established order of each head's segments on the recurrence.
    Vec<char> dual(D, 0);
    Vec<i64> slot(D);
    for (i64 s = 0; s < nseg; ++s)
      if (second[s]) dual[pcta[s]] = 1;
    i64 next = 0;
    for (int phase = 1; phase >= 0; --phase)
      for (i64 c = 0; c < D; ++c)
        if (dual[c] == phase) slot[c] = next++;
    for (i64 s = 0; s < nseg; ++s)
      if (pcta[s] >= 0) pcta[s] = slot[pcta[s]];
  }
  // rows: each (unit, segment)'s row (seg), each row's segment (key: off[h] + p) and unit
  const i64 nrow = grid + D;
  Vec<i64> seg(nseg, -1), key(nrow, -1), runit(nrow, 0);
  auto put_row = [&](i64 r, i64 h, i64 s) {
    if (key[r] >= 0) return false;
    key[r] = s, runit[r] = h, seg[s] = r;
    return true;
  };
  for (i64 h = 0; h < H; ++h) {
    put_row(D + h, h, off[h]);
    for (i64 p = 1; p <= m; ++p) put_row(D + H + h * m + p - 1, h, off[h] + p);
    for (i64 s = off[h] + 1 + m; s < off[h + 1]; ++s)
      if (!put_row(second[s] ? grid + pcta[s] : pcta[s], h, s)) return false;
  }
  for (i64 r = 0; r < grid; ++r)
    if (key[r] < 0) return false;
  i64 nd = 0;
  while (nd < D && key[grid + nd] >= 0) ++nd;
  for (i64 i = nd; i < D; ++i)
    if (key[grid + i] >= 0) return false;
  const i64 n_items = grid + nd;
  Vec<int32_t> roles(grid, -1);
  for (i64 h = 0; h < H; ++h)
    for (i64 js = 0; js < ns; ++js)
      roles[seg[off[h] + 1 + js]] = static_cast<int32_t>((h << 8) | js);
  const i64 run = std::max<i64>(1, cls[11] % kZxMi);
  Vec<int32_t> order, cnt(grid, 0);
  Vec<uint16_t> gcta;
  i64 ntiles = 0, ngroups = 0, mx = 0;
  // the registry's schedule of this block count, when it has one that fits this layout (a
  // permutation of the ZI segments, CTAs below the grid), else the model and the list schedule
  bool known_sched = false;
  if (auto sets = std::atomic_load(&zx_mi_sets)) {
    for (const auto& x : *sets) {
      const int64_t b0 = x.key[kZxMiKey - 2], nb = x.key[kZxMiKey - 1];
      if (!(std::equal(cls, cls + 12, x.key) &&
            std::equal(rt.begin(), rt.begin() + 6, x.key + 12) && x.key[18] == sm && blocks >= b0 &&
            blocks < b0 + nb && x.key[0] == H))
        continue;
      const uint8_t* r = reinterpret_cast<const uint8_t*>(x.data.data()) + x.at[blocks - b0];
      uint16_t hd[2];
      std::memcpy(hd, r, 4);
      if (hd[0] != nseg - H) break;
      Vec<int32_t> unit(nseg, -1);
      for (i64 h = 0; h < H; ++h)
        for (i64 t = off[h] + 1; t < off[h + 1]; ++t) unit[t] = static_cast<int32_t>(h);
      order.resize(hd[0]);
      bool ok = true;
      for (i64 i = 0; i < hd[0] && ok; ++i) {
        const i64 t = r[4 + i];
        ok = t < nseg && unit[t] >= 0;
        if (ok) unit[t] = -1;  // each ZI segment once
        order[i] = static_cast<int32_t>(t);
        if (ok) {
          const i64 ntile = (span[t] + 1) / 2;
          ntiles += ntile;
          ngroups += (ntile + run - 1) / run;
          mx = std::max(mx, span[t]);
        }
      }
      ok = ok && ngroups == hd[1];
      if (ok) {
        gcta.resize(ngroups);
        const uint8_t* gc = r + 4 + hd[0];
        i64 g = 0;
        for (int32_t t : order) {
          const i64 ntile = (span[t] + 1) / 2;
          for (i64 k = 0; k < ntile && ok; k += run, ++g) {
            ok = gc[g] < grid;
            gcta[g] = gc[g];
            cnt[gc[g] % grid] += static_cast<int32_t>(std::min(run, ntile - k));
          }
        }
      }
      if (!ok) {
        order.clear(), gcta.clear();
        std::fill(cnt.begin(), cnt.end(), 0);
        ntiles = ngroups = mx = 0;
      }
      known_sched = ok;
      break;
    }
  }
  if (!known_sched) {
    // the model: item done times (a double CTA's first row: its own time and phi of the second's),
    // the chain, each segment's X ready time, each CTA's first free time
    Vec<double> done(nseg);
    for (i64 h = 0; h < H; ++h) {
      done[off[h]] = C0 + static_cast<double>(span[off[h]]) * B0;
      for (i64 s = off[h] + 1; s < off[h + 1]; ++s)
        done[s] = C1 + static_cast<double>(span[s]) * B1;
    }
    for (i64 j = 0; j < nd; ++j) {
      const i64 a = key[j], b = key[grid + j];
      const double da = done[a], db = done[b];
      done[a] = da + kZxMiPhi * db;
      done[b] = da + db;
    }
    const double ml = rt[4] / 1000.0, pub = rt[5] / 1000.0;
    const double sig = cls[10] / 1000.0, tau = cls[9] / 1000.0;
    Vec<double> ready(nseg, 0.0), T(grid, 0.0);
    Vec<double> chain_end(H);
    for (i64 h = 0; h < H; ++h) {
      const i64 o = off[h], n = Ps[h];
      double a = std::max(done[o], done[o + 1]) + ml;
      for (i64 p = 1; p < n; ++p) {
        const double nxt = p + 1 < n ? done[o + p + 1] : 0.0;
        ready[o + p] = std::max(a, nxt) + pub;
        a = std::max(a, nxt) + sig;
      }
      chain_end[h] = a;
    }
    for (i64 r = 0; r < n_items; ++r) {
      const i64 c = r < grid ? r : r - grid;
      T[c] = std::max(T[c], done[key[r]]);
    }
    for (i64 c = 0; c < grid; ++c)
      if (roles[c] >= 0) T[c] = std::max(T[c], chain_end[roles[c] >> 8] + 1.0);
    // the ZI segments in readiness order (ready, segment, unit): built in (segment, unit) order,
    // then a stable insertion sort by the ready time (each unit's ready times increase with the
    // segment)
    for (i64 p = 1; p < P; ++p)
      for (i64 h = 0; h < H; ++h)
        if (p < Ps[h]) order.push_back(static_cast<int32_t>(off[h] + p));
    for (size_t i = 1; i < order.size(); ++i)
      for (size_t j = i; j > 0 && ready[order[j]] < ready[order[j - 1]]; --j)
        std::swap(order[j], order[j - 1]);
    // the groups (run tiles of one segment, in block order), each to its CTA (``ZxListAssign``)
    for (int32_t s : order) {
      const i64 ntile = (span[s] + 1) / 2;
      ntiles += ntile;
      ngroups += (ntile + run - 1) / run;
      mx = std::max(mx, span[s]);
    }
    Vec<double> grd(ngroups);
    Vec<uint8_t> gnb(ngroups);
    {
      i64 g = 0;
      for (int32_t s : order) {
        const i64 ntile = (span[s] + 1) / 2;
        for (i64 t = 0; t < ntile; t += run, ++g) {
          grd[g] = ready[s];
          gnb[g] = static_cast<uint8_t>(std::min(run, ntile - t));
        }
      }
    }
    gcta.resize(ngroups);
    if (!ZxListAssignFast(T.data(), grid, run, tau, grd.data(), gnb.data(), ngroups, gcta.data(),
                          cnt.data()))
      ZxListAssign(T.data(), grid, run, tau, grd.data(), gnb.data(), ngroups, gcta.data(),
                   cnt.data());
  }
  const i64 tcap = 3 * mx;
  const i64 ncu = static_cast<i64>(cu.size());
  const i64 total_words =
      5 + 4 * n_items + 1 + ncu + 4 + 3 * H + 4 * ntiles + (grid + 1) + grid + H * P;
  out.reserve(prefix + total_words + extra);
  out.resize(prefix + total_words);
  int32_t* o = out.data() + prefix;
  for (i64 v : {grid, n_items, tcap, P, total_words - 5}) *o++ = static_cast<int32_t>(v);
  for (i64 r = 0; r < n_items; ++r) {
    const i64 s = key[r], h = runit[r];
    const i64 bit = s == off[h] ? (int64_t{1} << 29) : (int64_t{1} << 30);
    *o++ = static_cast<int32_t>(q);
    *o++ = static_cast<int32_t>(h | bit);
    *o++ = static_cast<int32_t>(cut[s]);
    *o++ = static_cast<int32_t>(span[s]);
  }
  *o++ = static_cast<int32_t>(ncu - 1);
  for (i64 c : cu) *o++ = static_cast<int32_t>(c);
  for (i64 v : {H, ns, ntiles, P}) *o++ = static_cast<int32_t>(v);
  for (i64 h = 0; h < H; ++h) {
    *o++ = static_cast<int32_t>(seg[off[h]]);
    *o++ = static_cast<int32_t>(seg[off[h] + 1]);
    *o++ = static_cast<int32_t>(Ps[h]);
  }
  int32_t* const tiles = o;
  int32_t* const toff = tiles + 4 * ntiles;
  toff[0] = 0;
  for (i64 c = 0; c < grid; ++c) toff[c + 1] = toff[c] + cnt[c];
  TVM_FFI_ICHECK(toff[grid] == ntiles) << "cake_gdp_v6_plan: zx mi tile count";
  {
    // each CTA's tiles in assignment order (the groups again, in the order above)
    Vec<int32_t> at(toff, toff + grid);
    const uint16_t* gc = gcta.data();
    for (int32_t s : order) {
      const i64 u = runit[seg[s]], p = s - off[u];
      const i64 nblk = span[s];
      const i64 ntile = (nblk + 1) / 2;
      const i64 it = seg[s];
      const i64 tok0 = cut[s] * 64;
      for (i64 t = 0; t < ntile; t += run) {
        const i64 ng = std::min(run, ntile - t);
        const uint16_t c = *gc++;
        int32_t* d = tiles + 4 * at[c];
        at[c] += static_cast<int32_t>(ng);
        for (i64 k = 0; k < ng; ++k, d += 4) {
          const i64 bb = 2 * (t + k);
          const i64 nb = std::min<i64>(2, nblk - bb);
          const i64 tok = tok0 + bb * 64;
          const i64 nval = std::max<i64>(0, std::min<i64>(nb * 64, length - tok));
          d[0] = static_cast<int32_t>((u << 21) | ((nb - 1) << 20) | (p << 12) | bb);
          d[1] = static_cast<int32_t>(it * tcap + bb);
          d[2] = static_cast<int32_t>(s0tok + tok);
          d[3] = static_cast<int32_t>((nval << 8) | u);
        }
      }
    }
  }
  o = toff + grid + 1;
  for (i64 c = 0; c < grid; ++c) *o++ = roles[c];
  for (i64 h = 0; h < H; ++h)
    for (i64 p = 1; p <= P; ++p) *o++ = static_cast<int32_t>(p < Ps[h] ? seg[off[h] + p] : 0);
  TVM_FFI_ICHECK(o == out.data() + prefix + total_words) << "cake_gdp_v6_plan: zx mi table size";
  return true;
}

// The table of ``ZxTable`` from the read words (``cls`` the class's 12 words), written to ``out``
// from word ``prefix`` on (``out`` resized, with room for ``extra`` words more); false (``out``
// unchanged) when the layout does not fit.
CAKE_ZX_NO_CONTRACT bool ZxTableInto(Vec<int32_t>& out, size_t prefix, const Vec<i64>& cu, i64 q,
                                     i64 H, i64 sm, i64 total, const i64* cls, const Vec<i64>& rt,
                                     size_t extra = 0) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const i64 N = static_cast<i64>(cu.size()) - 1;
  TVM_FFI_ICHECK(q >= 0 && q < N) << "cake_gdp_v6_plan: zx q out of range";
  if ((cls[11] & kZxMi) && N == 1 &&
      ZxTableMiInto(out, prefix, cu, q, H, sm, total, cls, rt, extra))
    return true;
  auto clamp = [&](i64 c) { return std::min(std::max<i64>(c, 0), total); };
  const i64 s0 = clamp(cu[q]);
  const i64 length = std::max(clamp(cu[q + 1]), s0) - s0;
  const i64 ns = cls[5];
  const i64 d = N - 1;
  const i64 nbase = H * (1 + d);
  const i64 NB = std::max(H, (nbase + 1) / 2);
  i64 P = 1 + (sm - NB) / H;
  const i64 blocks = (length + 63) / 64;
  if (P < 2 || blocks < P) return false;
  const double bal = cls[6] / 1000.0, sg = cls[7] / 1000.0, tau = cls[9] / 1000.0,
               sig = cls[10] / 1000.0;
  const i64 sched = cls[8];
  const i64 run = std::max<i64>(1, cls[11] % kZxMi);
  const double B1 = rt[0] / 1000.0, C1 = rt[1] / 1000.0, C0 = rt[3] / 1000.0;
  const double B0 = (rt[2] / 1000.0) * bal;
  const double ml = rt[4] / 1000.0, pub = rt[5] / 1000.0;
  Vec<i64> cuts, spans;  // spans[0] seg0's, spans[p] / cuts[p] ZI segment p's
  if (cls[7] == 0) {
    // the even layout (``_zx_layout`` without a stagger)
    const double t0 = 1.408 * bal;
    const double s = (3 * blocks) / (3.39 / t0 + static_cast<double>(P) - 1);
    i64 sb = std::max<i64>(1, static_cast<i64>(std::ceil(s / 3)));
    i64 ab = blocks - sb * (P - 1);
    while (ab < 1 && sb > 1) {
      --sb;
      ab = blocks - sb * (P - 1);
    }
    if (ab < 1) return false;
    cuts.push_back(0);
    spans.push_back(ab);
    for (i64 p = 0; p < P - 1; ++p) {
      if (ab + p * sb >= blocks) continue;
      cuts.push_back(ab + p * sb);
      spans.push_back(std::min(sb, blocks - ab - p * sb));
    }
  } else {
    // the staggered layout (``_zx_layout``)
    const i64 m = P - 1;
    const double a0 = m / B1 + 1.0 / B0;
    double acc = 0.0;
    for (i64 p = 1; p <= m; ++p) acc += (m - p) * sg;
    const double b0 = (acc + m * C1) / B1 + ((m - 1) * sg + C0) / B0;
    const double E = (blocks + b0) / a0;
    Vec<double> nv;
    nv.push_back(std::max(0.5, (E - (m - 1) * sg - C0) / B0));
    for (i64 p = 1; p <= m; ++p) nv.push_back(std::max(0.5, (E - (m - p) * sg - C1) / B1));
    double tot = 0.0;
    for (double v : nv) tot += v;
    for (double& v : nv) v = v * blocks / tot;
    Vec<i64> bounds{0};
    acc = 0.0;
    for (size_t i = 0; i + 1 < nv.size(); ++i) {
      acc += nv[i];
      const i64 r = static_cast<i64>(std::nearbyint(acc));
      bounds.push_back(
          std::min<i64>(blocks - (static_cast<i64>(nv.size()) - static_cast<i64>(bounds.size())),
                        std::max(bounds.back() + 1, r)));
    }
    bounds.push_back(blocks);
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
      cuts.push_back(bounds[i]);
      spans.push_back(bounds[i + 1] - bounds[i]);
    }
    for (i64 v : spans)
      if (v < 1) return false;
  }
  const i64 ab = spans[0];
  P = static_cast<i64>(spans.size());
  if (P < 2 || ns > P - 1) return false;
  const i64 S = NB - H;
  const i64 nones = H * d;
  const i64 first_ones = std::min(S, nones);
  const i64 grid = H + first_ones + H * (P - 1);
  const i64 rest = nones - first_ones;
  if (grid > sm || rest > NB) return false;
  const i64 n_items = grid + rest;
  // one tile per two blocks of each (segment, unit): the counts are known before the schedule
  i64 ntiles = 0;
  for (i64 p = 1; p < P; ++p) ntiles += H * ((spans[p] + 1) / 2);
  const i64 tcap = 3 * *std::max_element(spans.begin() + 1, spans.end());
  // the item words, written in place: [grid, rows, tcap, P, words], the rows, the planned offsets,
  // the tail table (H, ns, tiles, P, the units, the tiles of four words, the CTAs' tile offsets,
  // the chain roles)
  const i64 nrows = 4 * n_items;
  const i64 ncu = static_cast<i64>(cu.size());
  const i64 total_words = 5 + nrows + 1 + ncu + 4 + 3 * H + 4 * ntiles + (grid + 1) + grid + H * P;
  out.reserve(prefix + total_words + extra);
  out.resize(prefix + total_words);
  int32_t* const base = out.data() + prefix;
  int32_t* o = base;
  for (i64 v : {grid, n_items, tcap, P, total_words - 5}) *o++ = static_cast<int32_t>(v);
  auto row = [&](i64 a, i64 b, i64 c, i64 e) {
    o[0] = static_cast<int32_t>(a), o[1] = static_cast<int32_t>(b);
    o[2] = static_cast<int32_t>(c), o[3] = static_cast<int32_t>(e);
    o += 4;
  };
  // the 1-token rows in sequence order, H per sequence
  auto one_row = [&](i64 k) {  // the k-th 1-token row
    i64 si = k / H, h = k % H;
    i64 s = si < q ? si : si + 1;
    row(s, h, 0, 1);
  };
  for (i64 h = 0; h < H; ++h) row(q, h | (int64_t{1} << 29), 0, ab);
  for (i64 k = 0; k < first_ones; ++k) one_row(k);
  for (i64 h = 0; h < H; ++h)
    for (i64 p = 1; p < P; ++p) row(q, h | (int64_t{1} << 30), cuts[p], spans[p]);
  for (i64 k = first_ones; k < nones; ++k) one_row(k);
  *o++ = static_cast<int32_t>(N);
  for (i64 c : cu) *o++ = static_cast<int32_t>(c);
  *o++ = static_cast<int32_t>(H);
  *o++ = static_cast<int32_t>(ns);
  *o++ = static_cast<int32_t>(ntiles);
  *o++ = static_cast<int32_t>(P);
  for (i64 h = 0; h < H; ++h) {
    *o++ = static_cast<int32_t>(h);
    *o++ = static_cast<int32_t>(NB + h * (P - 1));
    *o++ = static_cast<int32_t>(P);
  }
  int32_t* const tiles = o;
  int32_t* const toff = tiles + 4 * ntiles;  // grid + 1 words
  int32_t* const roles = toff + grid + 1;    // grid words
  int32_t* const list = roles + grid;        // H P words
  TVM_FFI_ICHECK(list + H * P == base + total_words) << "cake_gdp_v6_plan: zx table size";
  // the item list: unit h's segment p item at h P + p - 1 (consecutive rows here)
  for (i64 h = 0; h < H; ++h)
    for (i64 p = 1; p <= P; ++p)
      list[h * P + p - 1] = static_cast<int32_t>(p < P ? NB + h * (P - 1) + p - 1 : 0);
  // the chain roles
  std::fill(roles, roles + grid, -1);
  for (i64 h = 0; h < H; ++h)
    for (i64 js = 0; js < ns; ++js)
      roles[NB + h * (P - 1) + js] = static_cast<int32_t>((h << 8) | js);
  // the schedule: the correction tiles of each segment p (in the schedule's segment order) as
  // groups of one unit u's tiles t .. t + nb - 1 (blocks 2 t ..; round robin: one tile per group,
  // in segment order), each group's CTA in ``gcta`` in assignment order and each CTA's tile count
  // in ``cnt``; the tiles are written in a second pass over the same groups.
  Vec<i64> porder;
  for (i64 p = 1; p < P; ++p) porder.push_back(p);
  const i64 gstep =
      sched == kZxSchedRR ? 1 : run;  // tiles per group (the last of a unit may have fewer)
  i64 ngroups = 0;
  for (i64 p = 1; p < P; ++p) ngroups += H * (((spans[p] + 1) / 2 + gstep - 1) / gstep);
  Vec<uint16_t> gcta;
  gcta.reserve(ngroups);
  Vec<int32_t> cnt(grid, 0);
  TVM_FFI_ICHECK(grid <= 65535) << "cake_gdp_v6_plan: zx grid " << grid;
  if (sched == kZxSchedRR) {
    // round robin in (segment, unit) order over the CTAs without a chain role (``_zx_tiles``)
    Vec<i64> ctas;
    for (i64 c = 0; c < grid; ++c)
      if (roles[c] < 0) ctas.push_back(c);
    if (ctas.empty())
      for (i64 c = 0; c < grid; ++c) ctas.push_back(c);
    // tile i of that order to ctas[(i / run) % ctas.size()], counted without a division
    const i64 nc = static_cast<i64>(ctas.size());
    i64 k = 0, j = 0;
    for (i64 p = 1; p < P; ++p)
      for (i64 u = 0; u < H; ++u)
        for (i64 b = 0; b < spans[p]; b += 2) {
          gcta.push_back(static_cast<uint16_t>(ctas[k]));
          ++cnt[ctas[k]];
          if (++j == run) {
            j = 0;
            if (++k == nc) k = 0;
          }
        }
  } else {
    // each CTA's time: its first free time, then (while it waits) the end of its last group
    Vec<double> T(grid, 0.0), rv(P, 0.0);
    if (sched == kZxSchedSG) {
      // the model (``_zx_sg_model``)
      const i64 m = P - 1;
      Vec<double> f{C0 + ab * B0};
      for (i64 p = 1; p < P; ++p) f.push_back(C1 + spans[p] * B1);
      Vec<double> av(m + 2, 0.0);
      av[1] = std::max(f[0], f[1]) + ml;
      for (i64 p = 1; p <= m; ++p) av[p + 1] = std::max(av[p], p + 1 <= m ? f[p + 1] : 0.0) + sig;
      for (i64 p = 1; p <= m; ++p) rv[p] = std::max(av[p], p < m ? f[p + 1] : 0.0) + pub;
      for (i64 c = 0; c < grid; ++c) T[c] = 5.0;
      for (i64 h = 0; h < H; ++h) {
        T[h] = f[0];
        for (i64 p = 1; p < P; ++p) T[NB + h * (P - 1) + p - 1] = f[p];
      }
      for (i64 c = 0; c < grid; ++c)
        if (roles[c] >= 0) T[c] = av[P] + 1.0;
      // the segments in readiness order (a stable insertion sort of a few segments)
      for (size_t i = 1; i < porder.size(); ++i)
        for (size_t j = i; j > 0 && rv[porder[j]] < rv[porder[j - 1]]; --j)
          std::swap(porder[j], porder[j - 1]);
    } else {
      TVM_FFI_ICHECK(sched == kZxSchedLS) << "cake_gdp_v6_plan: zx schedule " << sched;
      for (i64 p = 1; p < P; ++p) rv[p] = static_cast<double>(p) * sig;
      for (i64 c = 0; c < grid; ++c) T[c] = roles[c] >= 0 ? static_cast<double>(P - 1) * sig : 0.0;
    }
    // each group to the CTA that can start it first: the lowest-index CTA free by its readiness (a
    // bit set), else the earliest free one (then the lowest index); readiness never decreases along
    // the groups. The CTAs wait in (time, index) order: the CTAs not yet given a group sorted once
    // (taken from the front only), and per tile count nb a FIFO (a ring of more than grid places: a
    // CTA waits in one place at a time) of the CTAs that took a group of nb tiles (free at the
    // group's start plus tau nb). The groups' starts never decrease, so each FIFO is pushed in
    // (time, index) order (a push that rounds onto an equal time with a lower index is sorted in
    // place), and the earliest waiting CTA is the least of the sorted CTAs' front and the FIFOs'
    // heads, in O(run) per group. Every place holds a CTA index; its time is T (unchanged while it
    // waits).
    auto before = [&T](uint16_t a, uint16_t b) { return T[a] < T[b] || (T[a] == T[b] && a < b); };
    Vec<uint16_t> init(grid);
    for (i64 c = 0; c < grid; ++c) init[c] = static_cast<uint16_t>(c);
    std::sort(init.begin(), init.end(), before);
    size_t ih = 0;  // init[ih ..] wait
    const size_t ninit = init.size();
    const i64 nq = run;
    i64 ring = 64;  // a power of two above grid (no division per place)
    while (ring <= grid) ring *= 2;
    const i64 rmask = ring - 1;
    Vec<uint16_t> fifo(static_cast<size_t>(nq * ring));
    Vec<i64> fhead(nq, 0), ftail(nq, 0);  // FIFO k holds places fhead[k] .. ftail[k] - 1 (mod ring)
    // the queue of the earliest waiting CTA (nq: the sorted CTAs), or -1 when none waits
    auto least = [&]() -> i64 {
      i64 at = ih == ninit ? -1 : nq;
      int best = ih == ninit ? -1 : init[ih];
      for (i64 k = 0; k < nq; ++k) {
        if (fhead[k] == ftail[k]) continue;
        const uint16_t h = fifo[k * ring + (fhead[k] & rmask)];
        if (best < 0 || before(h, static_cast<uint16_t>(best))) {
          best = h;
          at = k;
        }
      }
      return at;
    };
    auto top = [&](i64 at) -> uint16_t {
      return at == nq ? init[ih] : fifo[at * ring + (fhead[at] & rmask)];
    };
    auto pop = [&](i64 at) {
      if (at == nq)
        ++ih;
      else
        ++fhead[at];
    };
    // a push of CTA c (its time set) to FIFO nb: whether c is its head now (the earliest waiting
    // CTA may change)
    auto push = [&](i64 nb, uint16_t c) -> bool {
      uint16_t* f = fifo.data() + (nb - 1) * ring;
      const i64 h = fhead[nb - 1];
      i64 i = ftail[nb - 1]++;
      TVM_FFI_ICHECK(i - h < ring) << "cake_gdp_v6_plan: zx queue";
      f[i & rmask] = c;
      for (; i > h && before(f[i & rmask], f[(i - 1) & rmask]); --i)
        std::swap(f[i & rmask], f[(i - 1) & rmask]);
      return i == h;
    };
    Vec<uint64_t> ready((grid + 63) / 64, 0);
    i64 nready = 0;
    // the queue of the earliest waiting CTA, kept across groups: a pop or a push that becomes a
    // FIFO's head may change it, nothing else does (after a group's pop and push, one look)
    i64 lat = least();
    for (i64 p : porder) {
      const double rd = rv[p];
      const i64 ntile = (spans[p] + 1) / 2;
      for (i64 u = 0; u < H; ++u)
        for (i64 t = 0; t < ntile; t += run) {
          const i64 nb = std::min(run, ntile - t);
          while (lat >= 0 && T[top(lat)] <= rd) {
            const uint16_t c = top(lat);
            ready[c >> 6] |= uint64_t{1} << (c & 63);
            ++nready;
            pop(lat);
            lat = least();
          }
          uint16_t c;
          if (nready > 0) {
            size_t wi = 0;
            while (ready[wi] == 0) ++wi;
            c = static_cast<uint16_t>(wi * 64 + __builtin_ctzll(ready[wi]));
            ready[wi] &= ready[wi] - 1;
            --nready;
            T[c] = rd + tau * nb;
            if (push(nb, c)) lat = least();
          } else {
            c = top(lat);
            pop(lat);
            T[c] = T[c] + tau * nb;
            push(nb, c);
            lat = least();
          }
          gcta.push_back(c);
          cnt[c] += static_cast<int32_t>(nb);
        }
    }
  }
  // each CTA's tiles in assignment order: the CTAs' tile offsets, then the tiles at them (the
  // groups again, in the order above)
  TVM_FFI_ICHECK(static_cast<i64>(gcta.size()) == ngroups) << "cake_gdp_v6_plan: zx group count";
  toff[0] = 0;
  for (i64 c = 0; c < grid; ++c) toff[c + 1] = toff[c] + cnt[c];
  TVM_FFI_ICHECK(toff[grid] == ntiles) << "cake_gdp_v6_plan: zx tile count";
  Vec<int32_t> at(toff, toff + grid);
  const uint16_t* gc = gcta.data();
  for (i64 p : porder) {
    const i64 ntile = (spans[p] + 1) / 2;
    const i64 tok0 = cuts[p] * 64;
    for (i64 u = 0; u < H; ++u) {
      const i64 it = NB + u * (P - 1) + p - 1;
      for (i64 t = 0; t < ntile; t += gstep) {
        const i64 ng = std::min(gstep, ntile - t);
        const uint16_t c = *gc++;
        int32_t* dst = tiles + 4 * at[c];
        at[c] += static_cast<int32_t>(ng);
        for (i64 k = 0; k < ng; ++k, dst += 4) {
          const i64 b = 2 * (t + k);
          const i64 nb = std::min<i64>(2, spans[p] - b);
          const i64 tok = tok0 + b * 64;
          const i64 nval = std::max<i64>(0, std::min<i64>(nb * 64, length - tok));
          dst[0] = static_cast<int32_t>((u << 21) | ((nb - 1) << 20) | (p << 12) | b);
          dst[1] = static_cast<int32_t>(it * tcap + b);
          dst[2] = static_cast<int32_t>(s0 + tok);
          dst[3] = static_cast<int32_t>((nval << 8) | u);
        }
      }
    }
  }
  return true;
}

tvm::ffi::Bytes ZxTable(tvm::ffi::Bytes offsets, int64_t width, int64_t q, int64_t H, int64_t sm,
                        int64_t total, tvm::ffi::Bytes cls_words, tvm::ffi::Bytes rate_words) {
  tls_arena.Reset();
  const Vec<i64> cu = ReadInts(offsets, width, "offsets");
  const Vec<i64> cls = ReadInts(cls_words, 8, "zx class");
  const Vec<i64> rt = ReadInts(rate_words, 8, "zx rates");
  TVM_FFI_ICHECK(cls.size() == 12 && rt.size() >= 6) << "cake_gdp_v6_plan: zx words";
  Vec<int32_t> out;
  if (!ZxTableInto(out, 0, cu, q, H, sm, total, cls.data(), rt)) return tvm::ffi::Bytes();
  return Words(out);
}

// ZX ROUTE in one call (``prefill_v6_launch``): the class of a call (``_zx_match``: one sequence of
// more than one token beside 1-token ones, the first of ``classes`` (12 words each, the shipped
// classes of the arch in table order) whose heads, 1-token count and length range hold it) and its
// ZX table. The result: [q, class index] (q -1: no class), then ``ZxTable``'s words when the
// class's layout fits.
// The class of a call (``_zx_match``): ``(q, class index)`` of one sequence of more than one token
// beside 1-token ones in the first of ``cls`` (12 words each) whose heads, 1-token count and length
// range hold it, else ``(-1, -1)``.
std::pair<i64, i64> ZxClass(const Vec<i64>& cu, i64 H, i64 total, const Vec<i64>& cls) {
  const i64 N = static_cast<i64>(cu.size()) - 1;
  auto clamp = [&](i64 c) { return std::min(std::max<i64>(c, 0), total); };
  i64 start = N >= 0 ? clamp(cu[0]) : 0, q = -1, length = 0, ones = 0;
  for (i64 i = 1; i <= N; ++i) {
    const i64 raw = cu[i];
    const i64 ln = std::min(std::max(raw, start), total) - start;
    start = clamp(raw);
    if (ln == 1) {
      ++ones;
    } else if (q >= 0 || ln == 0) {
      return {-1, -1};
    } else {
      q = i - 1;
      length = ln;
    }
  }
  if (q < 0) return {-1, -1};
  const i64 ncls = static_cast<i64>(cls.size()) / 12;
  for (i64 k = 0; k < ncls; ++k) {
    const i64* c = cls.data() + 12 * k;
    if (c[0] == H && c[3] <= ones && ones <= c[4] && c[1] <= length && length <= c[2])
      return {q, k};
  }
  return {-1, -1};
}

// ZX ROUTE in one call: the class of a call (``ZxClass``) and its ZX table. The result: [q, class
// index] (q -1: no class), then ``ZxTable``'s words when the class's layout fits.
tvm::ffi::Bytes ZxRoute(tvm::ffi::Bytes offsets, int64_t width, int64_t H, int64_t sm,
                        int64_t total, tvm::ffi::Bytes class_words, tvm::ffi::Bytes rate_words) {
  tls_arena.Reset();
  const Vec<i64> cu = ReadInts(offsets, width, "offsets");
  const Vec<i64> cls = ReadInts(class_words, 8, "zx classes");
  const Vec<i64> rt = ReadInts(rate_words, 8, "zx rates");
  TVM_FFI_ICHECK(cls.size() % 12 == 0 && rt.size() >= 6) << "cake_gdp_v6_plan: zx words";
  Vec<int32_t> out(2, -1);
  const auto [q, k] = ZxClass(cu, H, total, cls);
  if (q < 0) return Words(out);
  out[0] = static_cast<int32_t>(q);
  out[1] = static_cast<int32_t>(k);
  ZxTableInto(out, 2, cu, q, H, sm, total, cls.data() + 12 * k, rt);
  return Words(out);
}

// A routed call's launch in one call (``prefill_v6_launch``): the class of the call
// (``ZxClass``), its ZX table and the launch of ``V6Launch`` under ``flags`` (which hold neither
// the slow-gate pass nor the plan-only bit: a routed batch takes neither the pass nor hybrid
// rows), as one item table. The result (int32 words): [q, class index] (q -1: no class, nothing
// else); when the class's layout fits, ``ZxTable``'s five header words, then the call's item table
// (the ZX table's words, zeros up to a multiple of ``align`` words, the C program's item words),
// then the five header words of ``V6Launch`` (candidate, split, grid, rows, words); else nothing
// more (the caller plans the C program alone).
tvm::ffi::Bytes V6ZxLaunch(tvm::ffi::Bytes offsets, int64_t width, int64_t num_heads,
                           int64_t num_householder, int64_t sm_count, int64_t total_tokens,
                           tvm::ffi::Bytes params, int64_t flags, tvm::ffi::Bytes class_words,
                           tvm::ffi::Bytes rate_words, int64_t align) {
  tls_arena.Reset();
  TVM_FFI_ICHECK(!(flags & (kPlanOnly | kE2 | kE2Force)))
      << "cake_gdp_v6_plan: a routed launch takes neither the plan-only bit nor the slow-gate pass";
  TVM_FFI_ICHECK(align > 0) << "cake_gdp_v6_plan: zx table alignment";
  const Vec<i64> cu = ReadInts(offsets, width, "offsets");
  TVM_FFI_ICHECK(cu.size() >= 2) << "cake_gdp_v6_plan: at least two offsets";
  TVM_FFI_ICHECK(sm_count > 0 && num_heads > 0 && num_householder > 0)
      << "cake_gdp_v6_plan: positive heads, householder steps and SM count";
  const Vec<i64> cls = ReadInts(class_words, 8, "zx classes");
  const Vec<i64> rt = ReadInts(rate_words, 8, "zx rates");
  TVM_FFI_ICHECK(cls.size() % 12 == 0 && rt.size() >= 6) << "cake_gdp_v6_plan: zx words";
  Vec<int32_t> out(2, -1);
  const auto [q, k] = ZxClass(cu, num_heads, total_tokens, cls);
  if (q < 0) return Words(out);
  out[0] = static_cast<int32_t>(q);
  out[1] = static_cast<int32_t>(k);
  // the C program's launch, as ``V6Launch`` plans it under these flags (planned first: the ZX table
  // is then written once into a result with room for the C program's words)
  Vec<i64> E;
  Params P = ReadParams(params, nullptr);
  Batch bt = MakeBatch(cu, num_heads, num_householder, sm_count, total_tokens);
  const E2Route route = RouteE2(P, E, bt, flags);
  Choice choice = Choose(P, bt, true, nullptr, false, route.kind == kE2Few);
  Vec<int32_t> words(5);
  AppendItems(choice, cu, sm_count, flags, words);
  if (!ZxTableInto(out, 2, cu, q, num_heads, sm_count, total_tokens, cls.data() + 12 * k, rt,
                   static_cast<size_t>(align) + words.size()))
    return Words(out);
  const size_t at = 7, nzx = out.size() - at;
  out.resize(at + (nzx + align - 1) / align * align, 0);
  out.insert(out.end(), words.begin() + 5, words.end());
  out.insert(out.end(), words.begin(), words.begin() + 5);
  return Words(out);
}

// The pinned host staging of item table uploads (``V6Upload``): one buffer of the process, grown on
// demand and kept (never freed at exit), used under its lock by one upload at a time.
struct UploadStaging {
  std::mutex mu;
  void* buf = nullptr;
  size_t cap = 0;
};

UploadStaging& Staging() {
  static UploadStaging* staging = new UploadStaging();
  return *staging;
}

// The upload of an item table (``_item_table`` in __init__.py): ``nbytes`` bytes of ``src`` from
// byte ``offset`` to the device address ``dst`` of device ``device``, on the raw stream ``stream``
// (the table cache's copy stream), complete when this returns (the stream is synchronized: any
// stream may read the table). One host call: the bytes into the pinned staging, its copy, the wait
// (a copy of the pageable bytes when no staging can be pinned).
void V6Upload(int64_t dst, tvm::ffi::Bytes src, int64_t offset, int64_t nbytes, int64_t device,
              int64_t stream) {
  TVM_FFI_ICHECK(dst != 0 && offset >= 0 && nbytes >= 0 &&
                 static_cast<uint64_t>(offset + nbytes) <= src.size())
      << "cake_gdp_v6_plan: an upload of " << nbytes << " bytes from byte " << offset << " of "
      << src.size();
  tvm::ffi::CUDADeviceGuard guard(static_cast<int>(device));
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const size_t n = static_cast<size_t>(nbytes);
  UploadStaging& st = Staging();
  std::lock_guard<std::mutex> lock(st.mu);
  if (st.cap < n) {
    // a larger buffer (the last upload through the old one has completed: each upload waits)
    const size_t cap = std::max(n, std::max<size_t>(2 * st.cap, size_t{64} << 10));
    void* buf = nullptr;
    if (cudaHostAlloc(&buf, cap, cudaHostAllocPortable) == cudaSuccess) {
      if (st.buf != nullptr) cudaFreeHost(st.buf);
      st.buf = buf;
      st.cap = cap;
    } else {
      (void)cudaGetLastError();
    }
  }
  const void* from = src.data() + offset;
  if (st.cap >= n && n > 0) {
    std::memcpy(st.buf, from, n);
    from = st.buf;
  }
  cudaError_t status =
      cudaMemcpyAsync(reinterpret_cast<void*>(dst), from, n, cudaMemcpyHostToDevice, s);
  if (status == cudaSuccess) status = cudaStreamSynchronize(s);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "cake_gdp_v6_plan: item table upload failed: " << cudaGetErrorString(status);
}

// The address of ``ReleaseWord`` (a ``cudaHostFn_t``).
int64_t V6ReleaseHook() { return static_cast<int64_t>(reinterpret_cast<intptr_t>(&ReleaseWord)); }

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(v6_launch, V6Launch);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(v6_hybrid_launch, V6HybridLaunch);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(v6_hybrid_pair, V6HybridPair);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(v6_zx_launcher, V6ZxLauncher);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(v6_release_hook, V6ReleaseHook);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(zx_table, ZxTable);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(zx_mi_schedule, ZxMiSchedule);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(zx_route, ZxRoute);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(v6_zx_launch, V6ZxLaunch);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(v6_upload, V6Upload);
