#include <babe_kv/policies/rollback.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <vector>

namespace babe::kv::policies {

namespace {

std::vector<seq_id_t> remove_from(memory_i& mem, const std::array<pos_t, max_seq>& pos_min) {
  std::vector<seq_id_t> failed;
  for (size_t s = 0; s < pos_min.size(); ++s) {
    if (pos_min[s] == std::numeric_limits<pos_t>::max()) {
      continue;
    }
    if (!mem.seq_rm(static_cast<seq_id_t>(s), pos_min[s], -1)) {
      failed.push_back(static_cast<seq_id_t>(s));
    }
  }
  return failed;
}

}  // namespace

std::vector<seq_id_t> rollback_ubatch(memory_i& mem, const ubatch& ub) {
  std::array<pos_t, max_seq> pos_min{};
  pos_min.fill(std::numeric_limits<pos_t>::max());
  for (uint32_t i = 0; i < ub.n_tokens && i < ub.pos.size() && i < ub.n_seq_id.size(); ++i) {
    const seq_id_t* ids = ub.seq_id[i];
    for (int32_t k = 0; k < ub.n_seq_id[i]; ++k) {
      const seq_id_t s = ids[k];
      if (s >= 0 && s < max_seq) {
        pos_t& m = pos_min[static_cast<size_t>(s)];
        m = std::min(m, ub.pos[i]);
      }
    }
  }
  return remove_from(mem, pos_min);
}

std::vector<seq_id_t> rollback_batch(memory_i& mem, const batch_allocr& balloc) {
  std::array<pos_t, max_seq> pos_min{};
  pos_min.fill(std::numeric_limits<pos_t>::max());
  for (seq_id_t s = 0; s < max_seq; ++s) {
    const pos_t p = balloc.seq_pos_min(s);
    if (p >= 0) {
      pos_min[static_cast<size_t>(s)] = p;
    }
  }
  return remove_from(mem, pos_min);
}

}  // namespace babe::kv::policies
