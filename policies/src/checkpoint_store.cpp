#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/policies/checkpoint_store.hpp>
#include <babe_kv/policies/prompt_cache.hpp>

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace babe::kv::policies {

namespace {

void check_seq(seq_id_t seq, const char* what) {
  if (seq < 0) {
    throw error(errc::invalid_arg, std::string("checkpoint_store::") + what +
                                       ": invalid sequence id " + std::to_string(seq));
  }
}

}  // namespace

bool checkpoint_store::maybe_checkpoint(const memory_i& mem, seq_id_t seq, pos_t pos_max) {
  check_seq(seq, "maybe_checkpoint");
  const pos_t cur_max = mem.seq_pos_max(seq);
  if (cur_max != pos_max) {
    throw error(errc::invalid_arg, "checkpoint_store::maybe_checkpoint: pos_max " +
                                       std::to_string(pos_max) + " is not the last position (" +
                                       std::to_string(cur_max) + ") of sequence " +
                                       std::to_string(seq) + " in the memory");
  }
  if (max_per_seq_ == 0 || cur_max < 0) {
    return false;
  }
  std::vector<checkpoint>& list = by_seq_[seq];
  // spacing to the newest checkpoint at or before pos_max (newer ones belong
  // to positions the sequence no longer has)
  pos_t newest = -1;
  for (const checkpoint& c : list) {
    if (c.pos_max <= pos_max) {
      newest = std::max(newest, c.pos_max);
    }
  }
  // the server stores only if n_tokens_start > last.n_tokens +
  // checkpoint_min_step (n_tokens = pos_max + 1), i.e. strictly more than
  // the minimum spacing; 0 means no minimum (a same-length one is replaced)
  if (newest >= 0 && min_interval_ > 0 &&
      static_cast<int64_t>(pos_max) <= static_cast<int64_t>(newest) + min_interval_) {
    return false;
  }
  checkpoint c;
  c.pos_min = mem.seq_pos_min(seq);
  c.pos_max = pos_max;
  // the partial state (window / recurrent part); a memory without one
  // writes nothing, then the whole sequence is the checkpoint (S-48)
  c.flags = mem.state_size(seq, state_partial_only) > 0 ? state_partial_only : state_all;
  buffer_writer w;
  mem.state_write(w, seq, c.flags);
  c.data = w.take();
  // the server replaces a checkpoint of the same length and evicts the
  // oldest one when the list is full
  std::erase_if(list, [&](const checkpoint& o) { return o.pos_max == c.pos_max; });
  while (!list.empty() && list.size() >= max_per_seq_) {
    list.erase(list.begin());
  }
  list.push_back(std::move(c));
  return true;
}

std::optional<pos_t> checkpoint_store::restore_at_or_before(memory_i& mem, seq_id_t seq,
                                                            pos_t target) {
  check_seq(seq, "restore_at_or_before");
  const auto it = by_seq_.find(seq);
  if (it == by_seq_.end() || target < 1) {
    return std::nullopt;
  }
  // newest first: by pos_max, ties by insertion order (later first)
  std::vector<size_t> order(it->second.size());
  for (size_t i = 0; i < order.size(); ++i) {
    order[i] = order.size() - 1 - i;
  }
  const std::vector<checkpoint>& list = it->second;
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return list[a].pos_max > list[b].pos_max; });
  const memory_info& info = mem.info();
  for (const size_t i : order) {
    const checkpoint& c = list[i];
    if (c.pos_max > target) {
      continue;  // server get_reuse: only checkpoints at or before the target
    }
    const pos_t n =
        std::min<pos_t>(target, std::max<pos_t>(static_cast<pos_t>(c.pos_min + 1), c.pos_max));
    if (n < 1 || !can_continue_at(info, c.pos_min, c.pos_max, n)) {
      continue;
    }
    try {
      buffer_reader r(c.data);
      mem.state_read(r, seq, c.flags);
    } catch (const error&) {
      continue;  // state_read is atomic: the memory is unchanged
    }
    if (!mem.seq_rm(seq, n, -1)) {
      (void)mem.seq_rm(seq, -1, -1);
      return std::nullopt;
    }
    return n;
  }
  return std::nullopt;
}

void checkpoint_store::invalidate_after(seq_id_t seq, pos_t pos) {
  for (auto& [s, list] : by_seq_) {
    if (seq < 0 || s == seq) {
      std::erase_if(list, [&](const checkpoint& c) { return c.pos_max >= pos; });
    }
  }
}

void checkpoint_store::clear(seq_id_t seq) {
  if (seq < 0) {
    by_seq_.clear();
  } else {
    by_seq_.erase(seq);
  }
}

const std::vector<checkpoint>& checkpoint_store::checkpoints(seq_id_t seq) const {
  static const std::vector<checkpoint> none;
  const auto it = by_seq_.find(seq);
  return it == by_seq_.end() ? none : it->second;
}

size_t checkpoint_store::size() const noexcept {
  size_t n = 0;
  for (const auto& [s, list] : by_seq_) {
    n += list.size();
  }
  return n;
}

size_t checkpoint_store::bytes() const noexcept {
  size_t n = 0;
  for (const auto& [s, list] : by_seq_) {
    for (const checkpoint& c : list) {
      n += c.data.size();
    }
  }
  return n;
}

}  // namespace babe::kv::policies
