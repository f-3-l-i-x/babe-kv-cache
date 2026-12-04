// Minimal memory_i for batch_allocr tests: position ranges per sequence and a
// stream count. M3 completes memory_i; this fake then has to implement the
// added pure virtual functions (it is the only memory_i of the M2 tests).
#pragma once

#include <babe_kv/memory.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <map>
#include <utility>

namespace babe::kv::test {

class fake_memory final : public memory_i {
 public:
  explicit fake_memory(uint32_t n_stream = 1) { info_.n_stream = n_stream; }

  /// Sequence s holds the positions [p_min, p_max].
  void set_range(seq_id_t s, pos_t p_min, pos_t p_max) { ranges_[s] = {p_min, p_max}; }

  [[nodiscard]] const memory_info& info() const override { return info_; }
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const override {
    const auto it = ranges_.find(s);
    return it == ranges_.end() ? -1 : it->second.first;
  }
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const override {
    const auto it = ranges_.find(s);
    return it == ranges_.end() ? -1 : it->second.second;
  }

 private:
  memory_info info_;
  std::map<seq_id_t, std::pair<pos_t, pos_t>> ranges_;
};

}  // namespace babe::kv::test
