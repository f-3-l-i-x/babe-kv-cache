// Minimal memory_i for batch_allocr and envelope tests: position ranges per
// sequence, a stream count and a state_format_id. Every other operation throws
// error(unsupported).
#pragma once

#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <map>
#include <ostream>
#include <string>
#include <utility>

namespace babe::kv::test {

class fake_memory final : public memory_i {
 public:
  explicit fake_memory(uint32_t n_stream = 1) { info_.n_stream = n_stream; }

  void set_state_format_id(std::string id) { info_.state_format_id = std::move(id); }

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

  memory_context_ptr init_batch(batch_allocr& /*balloc*/, uint32_t /*n_ubatch*/,
                                bool /*embd_all*/) override {
    unsupported();
  }
  memory_context_ptr init_full() override { unsupported(); }
  memory_context_ptr init_update(const shift_fn* /*fn*/, bool /*optimize*/) override {
    unsupported();
  }
  [[nodiscard]] bool get_can_shift() const override { return false; }
  void clear(bool /*data*/) override { ranges_.clear(); }
  [[nodiscard]] bool can_seq_rm(seq_id_t /*seq*/, pos_t /*p0*/, pos_t /*p1*/) const override {
    unsupported();
  }
  bool seq_rm(seq_id_t /*seq*/, pos_t /*p0*/, pos_t /*p1*/) override { unsupported(); }
  void seq_cp(seq_id_t /*src*/, seq_id_t /*dst*/, pos_t /*p0*/, pos_t /*p1*/) override {
    unsupported();
  }
  void seq_keep(seq_id_t /*seq*/) override { unsupported(); }
  void seq_add(seq_id_t /*seq*/, pos_t /*p0*/, pos_t /*p1*/, pos_t /*shift*/) override {
    unsupported();
  }
  void seq_div(seq_id_t /*seq*/, pos_t /*p0*/, pos_t /*p1*/, int /*d*/) override { unsupported(); }
  void state_write(io_write_i& /*io*/, seq_id_t /*seq*/, uint32_t /*flags*/) const override {
    unsupported();
  }
  void state_read(io_read_i& /*io*/, seq_id_t /*seq*/, uint32_t /*flags*/) override {
    unsupported();
  }
  [[nodiscard]] uint64_t state_digest() const override { return 0; }
  [[nodiscard]] memory_breakdown get_breakdown() const override { return {}; }
  void check_invariants() const override {}
  void dump(std::ostream& os) const override { os << "fake_memory\n"; }

 private:
  [[noreturn]] static void unsupported() {
    throw error(errc::unsupported, "fake_memory: not implemented");
  }

  memory_info info_;
  std::map<seq_id_t, std::pair<pos_t, pos_t>> ranges_;
};

}  // namespace babe::kv::test
