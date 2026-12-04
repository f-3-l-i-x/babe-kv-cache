// batch_allocr: port of llama_batch_allocr (src/llama-batch.cpp, llama.cpp
// 32da68d: init 49-590, ubatch_reserve 592-643, split_simple 690-722,
// split_equal 724-893, split_seq 895-935, ubatch_add 974-1119). Only the
// fields a memory needs are kept (no token ids, embeddings, spans, M-RoPE).
// Deviations are listed in docs/semantics.md (S-09 to S-12 and S-15).
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace babe::kv {

namespace {

constexpr size_t k_max_seq = static_cast<size_t>(max_seq);
using seq_set_t = std::bitset<k_max_seq>;

// a and b share a sequence but are different sets
bool partially_overlap(const seq_set_t& a, const seq_set_t& b) noexcept {
  return (a & b).any() && a != b;
}

[[noreturn]] void throw_batch(const std::string& msg) {
  throw error(errc::invalid_batch, "batch_allocr::init: " + msg);
}

}  // namespace

struct batch_allocr::impl {
  // Arena for all ubatch arrays. release() happens only in clear(), i.e. on
  // init() / ubatch_reserve(), which defines the ubatch lifetime.
  std::pmr::monotonic_buffer_resource arena;

  uint32_t n_seq_max = 0;
  uint32_t n_outputs = 0;
  uint32_t n_used = 0;
  bool has_cpl = false;  // some token belongs to more than one sequence

  // the validated input batch, one entry per token
  std::vector<pos_t> pos;
  std::vector<int32_t> n_seq_id;
  std::vector<uint32_t> seq_off;  // first seq id of token i in seq_data
  std::vector<seq_id_t> seq_data;
  std::vector<int8_t> output;
  std::vector<seq_set_t> seq_set;                                    // sequence set of token i
  std::unordered_map<seq_set_t, std::vector<uint32_t>> seq_set_map;  // set -> token indices

  std::vector<pos_t> seq_min;  // [n_seq_max], -1 = no token
  std::vector<pos_t> seq_max;

  std::vector<bool> used;
  std::vector<uint32_t> out_ids;

  // forwarding allocator (plugin side of the C ABI), see split_source
  split_source* remote = nullptr;

  // L2: bumped whenever the arena is released and on destruction; shared
  // with the epoch tokens of memory contexts so they survive the allocator
  std::shared_ptr<uint64_t> epoch = std::make_shared<uint64_t>(0);

  impl() = default;
  impl(const impl&) = delete;
  impl& operator=(const impl&) = delete;
  impl(impl&&) = delete;
  impl& operator=(impl&&) = delete;
  ~impl() { ++*epoch; }

  [[nodiscard]] uint32_t n_tokens() const noexcept { return static_cast<uint32_t>(pos.size()); }
  [[nodiscard]] const seq_id_t* seqs(uint32_t i) const noexcept {
    return seq_data.data() + seq_off[i];
  }

  void clear() noexcept {
    ++*epoch;
    n_seq_max = 0;
    n_outputs = 0;
    n_used = 0;
    has_cpl = false;
    pos.clear();
    n_seq_id.clear();
    seq_off.clear();
    seq_data.clear();
    output.clear();
    seq_set.clear();
    seq_set_map.clear();
    seq_min.clear();
    seq_max.clear();
    used.clear();
    out_ids.clear();
    arena.release();
  }

  // Does not allocate: init() sizes `used` (one flag per token).
  void split_reset() noexcept {
    out_ids.clear();
    n_used = 0;
    std::fill(used.begin(), used.end(), false);
  }

  // Array of n value-initialised T in the arena (nullptr for n == 0).
  template <class T>
  T* alloc(size_t n) {
    if (n == 0) {
      return nullptr;
    }
    T* p = static_cast<T*>(arena.allocate(n * sizeof(T), alignof(T)));
    std::uninitialized_value_construct_n(p, n);
    return p;
  }

  void init(const batch_view& b, const memory_i* mem, uint32_t n_seq_max_in, bool output_all);
  ubatch add(const std::vector<uint32_t>& idxs, uint32_t n_seqs, bool equal_seqs);
  ubatch split_simple(uint32_t n_ubatch);
  ubatch split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail);
  ubatch split_seq(uint32_t n_ubatch);
  ubatch reserve(uint32_t n_seq_tokens, uint32_t n_seqs);
};

void batch_allocr::impl::init(const batch_view& b, const memory_i* mem, uint32_t n_seq_max_in,
                              bool output_all) {
  if (n_seq_max_in == 0 || n_seq_max_in > k_max_seq) {
    throw error(errc::invalid_arg,
                "batch_allocr::init: n_seq_max = " + std::to_string(n_seq_max_in) +
                    " is outside [1, " + std::to_string(max_seq) + "]");
  }
  if (b.n_tokens == 0) {
    throw_batch("the batch is empty (n_tokens == 0)");
  }
  const uint32_t n = b.n_tokens;
  n_seq_max = n_seq_max_in;
  const bool multi_stream = mem != nullptr && mem->info().n_stream > 1;

  // --- sequence ids (llama: seq_ids is a set per token; babe keeps the
  //     given order and drops repeated ids, see S-09)
  n_seq_id.resize(n);
  seq_off.resize(n);
  seq_set.reserve(n);
  seq_data.reserve(n);
  for (uint32_t i = 0; i < n; ++i) {
    const int32_t cnt = b.n_seq_id != nullptr ? b.n_seq_id[i] : 1;
    if (cnt < 1) {
      throw_batch("token " + std::to_string(i) + " has n_seq_id = " + std::to_string(cnt) +
                  " (must be >= 1)");
    }
    if (b.seq_id == nullptr && cnt != 1) {
      throw_batch("token " + std::to_string(i) + " has n_seq_id = " + std::to_string(cnt) +
                  " but seq_id is nullptr");
    }
    if (b.seq_id != nullptr && b.seq_id[i] == nullptr) {
      throw_batch("seq_id[" + std::to_string(i) + "] is nullptr");
    }
    seq_set_t set;
    seq_off[i] = static_cast<uint32_t>(seq_data.size());
    for (int32_t k = 0; k < cnt; ++k) {
      const seq_id_t sid = b.seq_id != nullptr ? b.seq_id[i][k] : 0;
      if (sid < 0 || static_cast<uint32_t>(sid) >= n_seq_max) {
        throw_batch("invalid seq_id[" + std::to_string(i) + "][" + std::to_string(k) + "] = " +
                    std::to_string(sid) + " (must be in [0, " + std::to_string(n_seq_max) + "))");
      }
      const auto bit = static_cast<size_t>(sid);
      if (set.test(bit)) {
        continue;  // repeated id: dropped, as in llama's std::unordered_set
      }
      set.set(bit);
      seq_data.push_back(sid);
    }
    n_seq_id[i] = static_cast<int32_t>(seq_data.size() - seq_off[i]);
    if (multi_stream && n_seq_id[i] > 1) {
      throw_batch("token " + std::to_string(i) +
                  " belongs to several sequences, but the memory keeps one stream per "
                  "sequence (non-unified); use a unified memory for shared tokens");
    }
    seq_set.push_back(set);
    seq_set_map[set].push_back(i);
  }

  // --- positions (explicit, or continuing at seq_pos_max(seq)+1 per first
  //     seq id, like llama_batch_compat::init)
  pos.resize(n);
  if (b.pos != nullptr) {
    for (uint32_t i = 0; i < n; ++i) {
      if (b.pos[i] < 0) {
        throw_batch("pos[" + std::to_string(i) + "] = " + std::to_string(b.pos[i]) +
                    " is negative");
      }
      if (b.pos[i] > max_pos) {  // INT32_MAX is reserved (S-28)
        throw_batch("pos[" + std::to_string(i) + "] = " + std::to_string(b.pos[i]) +
                    " exceeds the largest storable position " + std::to_string(max_pos));
      }
      pos[i] = b.pos[i];
    }
  } else {
    std::vector<int64_t> next(n_seq_max, -1);  // -1: not yet queried
    for (uint32_t i = 0; i < n; ++i) {
      const auto s0 = static_cast<size_t>(seqs(i)[0]);
      if (next[s0] < 0) {
        const pos_t x = mem != nullptr ? mem->seq_pos_max(seqs(i)[0]) : -1;
        next[s0] = static_cast<int64_t>(std::max<pos_t>(x, -1)) + 1;
      }
      if (next[s0] > max_pos) {
        throw_batch("automatic position of token " + std::to_string(i) + " overflows");
      }
      pos[i] = static_cast<pos_t>(next[s0]++);
    }
  }

  // --- outputs
  output.resize(n);
  for (uint32_t i = 0; i < n; ++i) {
    const bool out = b.output != nullptr ? b.output[i] != 0 : i == n - 1;
    output[i] = static_cast<int8_t>(output_all || out ? 1 : 0);
  }
  n_outputs = static_cast<uint32_t>(std::count(output.begin(), output.end(), int8_t{1}));

  // --- per-sequence positions and coupled sequences
  std::vector<std::vector<pos_t>> seq_pos(n_seq_max);
  std::vector<seq_set_t> seq_cpl(n_seq_max);  // seq_cpl[s1][s0]: s1 coupled to s0
  for (uint32_t i = 0; i < n; ++i) {
    const seq_id_t s0 = seqs(i)[0];
    for (int32_t k = 0; k < n_seq_id[i]; ++k) {
      const seq_id_t s1 = seqs(i)[k];
      seq_pos[static_cast<size_t>(s1)].push_back(pos[i]);
      if (k > 0) {
        seq_cpl[static_cast<size_t>(s1)].set(static_cast<size_t>(s0));
        has_cpl = true;
      }
    }
  }
  seq_min.assign(n_seq_max, -1);
  seq_max.assign(n_seq_max, -1);
  for (uint32_t s = 0; s < n_seq_max; ++s) {
    if (!seq_pos[s].empty()) {
      const auto [mn, mx] = std::minmax_element(seq_pos[s].begin(), seq_pos[s].end());
      seq_min[s] = *mn;
      seq_max[s] = *mx;
    }
  }

  // --- consistency checks, in llama's order
  for (uint32_t s = 0; s < n_seq_max; ++s) {
    if (seq_pos[s].empty()) {
      continue;
    }
    const auto sid = static_cast<seq_id_t>(s);
    const pos_t x = mem != nullptr ? mem->seq_pos_max(sid) : -1;
    if (x >= 0 && static_cast<int64_t>(seq_min[s]) != static_cast<int64_t>(x) + 1) {
      throw_batch("the tokens of sequence " + std::to_string(s) +
                  " have inconsistent positions: the memory ends at X = " + std::to_string(x) +
                  ", the batch starts at Y = " + std::to_string(seq_min[s]) +
                  "; it is required that Y = X + 1");
    }
    std::vector<pos_t> distinct = seq_pos[s];
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    if (static_cast<int64_t>(seq_max[s]) - seq_min[s] + 1 > static_cast<int64_t>(distinct.size())) {
      throw_batch("the positions of sequence " + std::to_string(s) + " are not continuous");
    }
  }
  if (mem != nullptr && has_cpl) {
    for (uint32_t s1 = 0; s1 < n_seq_max; ++s1) {
      for (uint32_t s0 = 0; s0 < n_seq_max; ++s0) {
        if (!seq_cpl[s1].test(s0)) {
          continue;
        }
        const auto a = static_cast<seq_id_t>(s0);
        const auto c = static_cast<seq_id_t>(s1);
        if (mem->seq_pos_min(a) != mem->seq_pos_min(c) ||
            mem->seq_pos_max(a) != mem->seq_pos_max(c)) {
          throw_batch("sequence " + std::to_string(s1) + " is coupled to " + std::to_string(s0) +
                      " in the batch, but they have diverged in the memory");
        }
      }
    }
  }
  // llama.cpp's "incompatible sequence sets" check cannot fire (the running
  // intersection always contains the sequence itself) and is not ported (S-10).
  {
    std::vector<int64_t> cur(n_seq_max, -1);
    for (uint32_t i = 0; i < n; ++i) {
      for (int32_t k = 0; k < n_seq_id[i]; ++k) {
        const auto s = static_cast<size_t>(seqs(i)[k]);
        if (pos[i] < cur[s]) {
          throw_batch("the positions of sequence " + std::to_string(s) + " are decreasing (token " +
                      std::to_string(i) + ")");
        }
        if (pos[i] == cur[s]) {
          throw_batch("sequence " + std::to_string(s) + " has position " + std::to_string(pos[i]) +
                      " twice (token " + std::to_string(i) + ")");
        }
        cur[s] = pos[i];
      }
    }
  }

  used.assign(n, false);  // the only allocation of split_reset() happens here
  split_reset();
}

ubatch batch_allocr::impl::add(const std::vector<uint32_t>& idxs, uint32_t n_seqs,
                               bool equal_seqs) {
  const auto n = static_cast<uint32_t>(idxs.size());
  if (n == 0) {
    return {};
  }
  size_t n_ids = 0;
  for (const uint32_t idx : idxs) {
    n_ids += static_cast<size_t>(n_seq_id[idx]);
  }

  auto* u_pos = alloc<pos_t>(n);
  auto* u_n_seq_id = alloc<int32_t>(n);
  auto* u_seq_id = alloc<const seq_id_t*>(n);
  auto* u_seq_data = alloc<seq_id_t>(n_ids);
  auto* u_output = alloc<int8_t>(n);
  auto* u_batch_idx = alloc<uint32_t>(n);
  auto* u_seq_idx = alloc<int32_t>(k_max_seq);
  std::fill_n(u_seq_idx, k_max_seq, -1);

  seq_set_t unq;
  size_t off = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t idx = idxs[i];
    u_pos[i] = pos[idx];
    u_n_seq_id[i] = n_seq_id[idx];
    u_output[i] = output[idx];
    u_batch_idx[i] = idx;
    u_seq_id[i] = u_seq_data + off;
    for (int32_t k = 0; k < n_seq_id[idx]; ++k) {
      u_seq_data[off++] = seqs(idx)[k];
      unq.set(static_cast<size_t>(seqs(idx)[k]));
    }
    if (output[idx] != 0) {
      out_ids.push_back(idx);
    }
  }

  const auto n_unq = static_cast<uint32_t>(unq.count());
  auto* u_unq = alloc<seq_id_t>(n_unq);
  uint32_t k = 0;
  for (size_t s = 0; s < k_max_seq; ++s) {
    if (unq.test(s)) {
      u_seq_idx[s] = static_cast<int32_t>(k);
      u_unq[k++] = static_cast<seq_id_t>(s);
    }
  }

  ubatch u;
  u.n_tokens = n;
  u.n_seq_tokens = n / n_seqs;
  u.n_seqs = n_seqs;
  u.n_seqs_unq = n_unq;
  u.equal_seqs = equal_seqs;
  u.pos = {u_pos, n};
  u.n_seq_id = {u_n_seq_id, n};
  u.seq_id = {u_seq_id, n};
  u.seq_id_unq = {u_unq, n_unq};
  u.seq_idx = {u_seq_idx, k_max_seq};
  u.output = {u_output, n};
  u.batch_idx = {u_batch_idx, n};
  return u;
}

ubatch batch_allocr::impl::split_simple(uint32_t n_ubatch) {
  uint32_t cur = 0;
  while (cur < used.size() && used[cur]) {
    ++cur;
  }
  std::vector<uint32_t> idxs;
  while (cur < used.size() && idxs.size() < n_ubatch) {
    // the used tokens are always a prefix (split_simple is not mixed with
    // the other splits), but skip used ones anyway
    if (!used[cur]) {
      idxs.push_back(cur);
      used[cur] = true;
      ++n_used;
    }
    ++cur;
  }
  return add(idxs, static_cast<uint32_t>(idxs.size()), false);
}

ubatch batch_allocr::impl::split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail) {
  if (sequential && has_cpl) {
    // llama.cpp logs "sequential split is not supported when there are
    // coupled sequences in the input batch (you may need to use the -kvu flag)"
    return {};
  }

  // determine the disjoint sequence sets of this ubatch
  std::vector<seq_set_t> cur_set;
  std::vector<seq_set_t> rejected;  // sets of skipped tokens (only tracked with has_cpl)
  seq_id_t last_seq = -1;
  for (uint32_t i = 0; i < n_tokens(); ++i) {
    if (used[i]) {
      continue;
    }
    bool add_set = true;
    bool same_as_chosen = false;
    for (const auto& s : cur_set) {
      if ((s & seq_set[i]).any()) {
        add_set = false;
        same_as_chosen = s == seq_set[i];
        break;
      }
    }
    // babe (S-12): a set must not partially overlap the set of an earlier
    // skipped token, otherwise a sequence would see a later position first
    for (size_t r = 0; add_set && r < rejected.size(); ++r) {
      add_set = !partially_overlap(rejected[r], seq_set[i]);
    }
    if (sequential) {
      add_set = add_set && (cur_set.empty() || seqs(i)[0] == last_seq + 1);
    }
    if (add_set) {
      cur_set.push_back(seq_set[i]);
      last_seq = seqs(i)[0];
      // llama.cpp breaks only at size > n_ubatch (n_ubatch + 1 sets, S-11)
      if (cur_set.size() >= n_ubatch) {
        break;
      }
    } else if (has_cpl && !same_as_chosen &&
               std::find(rejected.begin(), rejected.end(), seq_set[i]) == rejected.end()) {
      rejected.push_back(seq_set[i]);
    }
  }

  auto n_seqs = static_cast<uint32_t>(cur_set.size());
  if (n_seqs == 0) {
    return {};
  }

  std::vector<const std::vector<uint32_t>*> set_idxs(n_seqs);
  std::vector<size_t> cur_idx(n_seqs, 0);
  // limit[s]: first unused token whose set partially overlaps set s; tokens
  // of set s behind it must wait for a later ubatch (S-12)
  std::vector<uint32_t> limit(n_seqs, n_tokens());
  for (uint32_t s = 0; s < n_seqs; ++s) {
    set_idxs[s] = &seq_set_map.at(cur_set[s]);
    while (used[(*set_idxs[s])[cur_idx[s]]]) {
      ++cur_idx[s];
    }
    if (has_cpl) {
      for (uint32_t i = 0; i < n_tokens(); ++i) {
        if (!used[i] && partially_overlap(seq_set[i], cur_set[s])) {
          limit[s] = i;
          break;
        }
      }
    }
  }

  // add one token per set per round while every set has an unused token and
  // the next round still fits into n_ubatch
  std::vector<std::vector<uint32_t>> idxs_per_set(n_seqs);
  while (true) {
    bool can_expand = true;
    for (uint32_t s = 0; s < n_seqs; ++s) {
      if (cur_idx[s] >= set_idxs[s]->size() || (*set_idxs[s])[cur_idx[s]] > limit[s]) {
        can_expand = false;
        break;
      }
    }
    if (!can_expand) {
      break;
    }
    for (uint32_t s = 0; s < n_seqs; ++s) {
      const uint32_t idx = (*set_idxs[s])[cur_idx[s]];
      idxs_per_set[s].push_back(idx);
      used[idx] = true;
      ++n_used;
      ++cur_idx[s];
    }
    if ((idxs_per_set[0].size() + 1) * n_seqs > n_ubatch) {
      break;
    }
  }

  // n_keep_tail: keep the trailing n_keep_tail tokens of a set together
  if (n_keep_tail > 0) {
    auto n_remaining = [&](uint32_t s) { return set_idxs[s]->size() - cur_idx[s]; };
    // tokens of set s that may still join this ubatch: those before limit[s]
    // (S-12). A set blocked by its limit is never complete in this ubatch.
    auto n_available = [&](uint32_t s) {
      const auto& v = *set_idxs[s];
      const auto first = v.begin() + static_cast<std::ptrdiff_t>(cur_idx[s]);
      return static_cast<size_t>(std::lower_bound(first, v.end(), limit[s]) - first);
    };

    uint32_t n_keep = 0;
    while (n_keep < n_seqs) {
      const size_t remaining = n_remaining(n_keep);
      if (remaining != 0 && remaining < n_keep_tail) {
        break;
      }
      ++n_keep;
    }

    if (n_keep == 0) {
      // every set violates the constraint: resolve the first one alone
      auto& idxs = idxs_per_set[0];
      const size_t n_avail = n_available(0);
      if (idxs.size() + n_avail <= n_ubatch) {
        // extend the set to completion; llama.cpp ignores limit[0] here and
        // would hand out tokens behind a partially overlapping one (S-12)
        for (size_t k = 0; k < n_avail; ++k) {
          const uint32_t idx = (*set_idxs[0])[cur_idx[0]];
          idxs.push_back(idx);
          used[idx] = true;
          ++n_used;
          ++cur_idx[0];
        }
      } else {
        while (n_remaining(0) < n_keep_tail) {  // leave >= n_keep_tail tokens
          used[idxs.back()] = false;
          --n_used;
          idxs.pop_back();
          --cur_idx[0];
        }
      }
      n_keep = 1;
    }

    for (uint32_t s = n_keep; s < n_seqs; ++s) {  // defer the other sets
      for (const uint32_t idx : idxs_per_set[s]) {
        used[idx] = false;
        --n_used;
      }
    }
    n_seqs = n_keep;
  }

  std::vector<uint32_t> idxs;
  for (uint32_t s = 0; s < n_seqs; ++s) {
    idxs.insert(idxs.end(), idxs_per_set[s].begin(), idxs_per_set[s].end());
  }
  return add(idxs, n_seqs, true);
}

ubatch batch_allocr::impl::split_seq(uint32_t n_ubatch) {
  uint32_t cur = 0;
  while (cur < used.size() && used[cur]) {
    ++cur;
  }
  if (cur >= used.size()) {
    return {};
  }

  // tokens may join only if their sequence set is a subset of the current
  // one and (babe, S-12) shares no sequence with a skipped unused token
  seq_set_t cur_set = seq_set[cur];
  seq_set_t blocked;
  std::vector<uint32_t> idxs;
  while (true) {
    idxs.push_back(cur);
    used[cur] = true;
    ++n_used;
    if (idxs.size() >= n_ubatch) {
      break;
    }
    while (++cur < n_tokens()) {
      if (used[cur]) {
        continue;
      }
      const seq_set_t& s = seq_set[cur];
      if ((cur_set & s) == s && (s & blocked).none()) {
        break;
      }
      blocked |= s;
    }
    if (cur >= n_tokens()) {
      break;
    }
    cur_set = seq_set[cur];
  }
  return add(idxs, 1, true);
}

ubatch batch_allocr::impl::reserve(uint32_t n_seq_tokens, uint32_t n_seqs) {
  if (n_seq_tokens == 0 || n_seqs == 0 || n_seqs > k_max_seq) {
    throw error(errc::invalid_arg,
                "batch_allocr::ubatch_reserve: n_seq_tokens = " + std::to_string(n_seq_tokens) +
                    ", n_seqs = " + std::to_string(n_seqs) +
                    " (need >= 1 and n_seqs <= " + std::to_string(max_seq) + ")");
  }
  const uint64_t n64 = static_cast<uint64_t>(n_seq_tokens) * n_seqs;
  if (n64 > std::numeric_limits<uint32_t>::max() ||
      n_seq_tokens > static_cast<uint32_t>(std::numeric_limits<pos_t>::max())) {
    throw error(errc::invalid_arg, "batch_allocr::ubatch_reserve: too many tokens");
  }
  const auto n = static_cast<uint32_t>(n64);

  auto* u_pos = alloc<pos_t>(n);
  auto* u_n_seq_id = alloc<int32_t>(n);
  auto* u_seq_id = alloc<const seq_id_t*>(n);
  auto* u_output = alloc<int8_t>(n);
  auto* u_batch_idx = alloc<uint32_t>(n);
  auto* u_unq = alloc<seq_id_t>(n_seqs);
  auto* u_seq_idx = alloc<int32_t>(k_max_seq);
  std::fill_n(u_seq_idx, k_max_seq, -1);
  for (uint32_t s = 0; s < n_seqs; ++s) {
    u_unq[s] = static_cast<seq_id_t>(s);
    u_seq_idx[s] = static_cast<int32_t>(s);
  }
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t s = i / n_seq_tokens;
    u_pos[i] = static_cast<pos_t>(i % n_seq_tokens);
    u_n_seq_id[i] = 1;
    u_seq_id[i] = u_unq + s;  // points at the value s (defined fields, S-15)
    u_batch_idx[i] = i;
  }

  ubatch u;
  u.n_tokens = n;
  u.n_seq_tokens = n_seq_tokens;
  u.n_seqs = n_seqs;
  u.n_seqs_unq = n_seqs;
  u.equal_seqs = true;
  u.pos = {u_pos, n};
  u.n_seq_id = {u_n_seq_id, n};
  u.seq_id = {u_seq_id, n};
  u.seq_id_unq = {u_unq, n_seqs};
  u.seq_idx = {u_seq_idx, k_max_seq};
  u.output = {u_output, n};
  u.batch_idx = {u_batch_idx, n};
  return u;
}

// --------------------------------------------------------------------------

namespace {
void check_n_ubatch(uint32_t n_ubatch, const char* fn) {
  if (n_ubatch == 0) {
    throw error(errc::invalid_arg, std::string("batch_allocr::") + fn + ": n_ubatch must be >= 1");
  }
}
}  // namespace

batch_allocr::split_source::~split_source() = default;

batch_allocr::batch_allocr() : impl_(std::make_unique<impl>()) {}
batch_allocr::batch_allocr(split_source& src) : impl_(std::make_unique<impl>()) {
  impl_->remote = &src;
}
batch_allocr::~batch_allocr() = default;
batch_allocr::batch_allocr(batch_allocr&&) noexcept = default;
batch_allocr& batch_allocr::operator=(batch_allocr&&) noexcept = default;

uint64_t batch_allocr::generation() const noexcept {
  return impl_ && impl_->remote == nullptr ? *impl_->epoch : 0;
}

batch_allocr::epoch_token batch_allocr::epoch() const {
  if (!impl_ || impl_->remote != nullptr) {
    return {};
  }
  return {impl_->epoch, *impl_->epoch};
}

void batch_allocr::init(const batch_view& batch, const memory_i* mem, uint32_t n_seq_max,
                        bool output_all) {
  if (!impl_) {
    impl_ = std::make_unique<impl>();  // moved-from allocator
  }
  if (impl_->remote != nullptr) {
    throw error(errc::unsupported, "batch_allocr::init: forwarding allocator");
  }
  impl_->clear();
  try {
    impl_->init(batch, mem, n_seq_max, output_all);
  } catch (...) {
    impl_->clear();
    throw;
  }
}

uint32_t batch_allocr::n_tokens() const noexcept {
  if (impl_ && impl_->remote != nullptr) {
    return impl_->remote->n_tokens();
  }
  return impl_ ? impl_->n_tokens() : 0;
}
uint32_t batch_allocr::n_outputs() const noexcept {
  return impl_ ? impl_->n_outputs : 0;
}
uint32_t batch_allocr::n_used() const noexcept {
  if (impl_ && impl_->remote != nullptr) {
    return impl_->remote->n_used();
  }
  return impl_ ? impl_->n_used : 0;
}

std::span<const uint32_t> batch_allocr::out_ids() const noexcept {
  if (!impl_) {
    return {};
  }
  return impl_->out_ids;
}

pos_t batch_allocr::seq_pos_min(seq_id_t s) const noexcept {
  if (!impl_ || s < 0 || static_cast<size_t>(s) >= impl_->seq_min.size()) {
    return -1;
  }
  return impl_->seq_min[static_cast<size_t>(s)];
}

pos_t batch_allocr::seq_pos_max(seq_id_t s) const noexcept {
  if (!impl_ || s < 0 || static_cast<size_t>(s) >= impl_->seq_max.size()) {
    return -1;
  }
  return impl_->seq_max[static_cast<size_t>(s)];
}

void batch_allocr::split_reset() noexcept {
  if (impl_ && impl_->remote != nullptr) {
    impl_->remote->split_reset();
  } else if (impl_) {
    impl_->split_reset();
  }
}

ubatch batch_allocr::split_simple(uint32_t n_ubatch) {
  check_n_ubatch(n_ubatch, "split_simple");
  if (impl_ && impl_->remote != nullptr) {
    return impl_->remote->split_simple(n_ubatch);
  }
  return impl_ ? impl_->split_simple(n_ubatch) : ubatch{};
}

ubatch batch_allocr::split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail) {
  check_n_ubatch(n_ubatch, "split_equal");
  if (n_keep_tail > 0 && n_ubatch <= n_keep_tail) {
    throw error(errc::invalid_arg, "batch_allocr::split_equal: n_ubatch (" +
                                       std::to_string(n_ubatch) + ") must be > n_keep_tail (" +
                                       std::to_string(n_keep_tail) + ")");
  }
  if (impl_ && impl_->remote != nullptr) {
    return impl_->remote->split_equal(n_ubatch, sequential, n_keep_tail);
  }
  return impl_ ? impl_->split_equal(n_ubatch, sequential, n_keep_tail) : ubatch{};
}

ubatch batch_allocr::split_seq(uint32_t n_ubatch) {
  check_n_ubatch(n_ubatch, "split_seq");
  if (impl_ && impl_->remote != nullptr) {
    return impl_->remote->split_seq(n_ubatch);
  }
  return impl_ ? impl_->split_seq(n_ubatch) : ubatch{};
}

ubatch batch_allocr::ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs) {
  if (!impl_) {
    impl_ = std::make_unique<impl>();
  }
  if (impl_->remote != nullptr) {
    throw error(errc::unsupported, "batch_allocr::ubatch_reserve: forwarding allocator");
  }
  impl_->clear();
  return impl_->reserve(n_seq_tokens, n_seqs);
}

std::vector<uint32_t> chunk_sizes(uint32_t n, uint32_t chunk) {
  if (chunk == 0) {
    throw error(errc::invalid_arg, "chunk_sizes: chunk must be >= 1");
  }
  std::vector<uint32_t> out;
  out.reserve(n / chunk + 1);
  for (uint32_t done = 0; done < n;) {
    const uint32_t c = std::min(chunk, n - done);
    out.push_back(c);
    done += c;
  }
  return out;
}

}  // namespace babe::kv
