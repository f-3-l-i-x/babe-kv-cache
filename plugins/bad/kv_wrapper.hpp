// Shared helper of the C++ test plugins in plugins/bad/: a memory_i that
// forwards everything to a kv_cache. Plugins override the operations whose
// failures they inject.
#pragma once

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>

#include <cstdint>
#include <ostream>

namespace babe::kv::bad {

class kv_wrapper : public memory_i {
 public:
  kv_wrapper(const model_memory_spec& spec, const memory_params& params) : kv_(spec, params) {}

  [[nodiscard]] const memory_info& info() const override { return kv_.info(); }
  memory_context_ptr init_batch(batch_allocr& balloc, uint32_t n_ubatch, bool embd_all) override {
    return kv_.init_batch(balloc, n_ubatch, embd_all);
  }
  memory_context_ptr init_full() override { return kv_.init_full(); }
  memory_context_ptr init_update(const shift_fn* fn, bool optimize) override {
    return kv_.init_update(fn, optimize);
  }
  [[nodiscard]] bool get_can_shift() const override { return kv_.get_can_shift(); }
  void clear(bool data) override { kv_.clear(data); }
  [[nodiscard]] bool can_seq_rm(seq_id_t s, pos_t p0, pos_t p1) const override {
    return kv_.can_seq_rm(s, p0, p1);
  }
  bool seq_rm(seq_id_t s, pos_t p0, pos_t p1) override { return kv_.seq_rm(s, p0, p1); }
  void seq_cp(seq_id_t a, seq_id_t b, pos_t p0, pos_t p1) override { kv_.seq_cp(a, b, p0, p1); }
  void seq_keep(seq_id_t s) override { kv_.seq_keep(s); }
  void seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t d) override { kv_.seq_add(s, p0, p1, d); }
  void seq_div(seq_id_t s, pos_t p0, pos_t p1, int d) override { kv_.seq_div(s, p0, p1, d); }
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const override { return kv_.seq_pos_min(s); }
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const override { return kv_.seq_pos_max(s); }
  void state_write(io_write_i& io, seq_id_t seq, uint32_t flags) const override {
    kv_.state_write(io, seq, flags);
  }
  void state_read(io_read_i& io, seq_id_t seq, uint32_t flags) override {
    kv_.state_read(io, seq, flags);
  }
  [[nodiscard]] uint64_t state_digest() const override { return kv_.state_digest(); }
  [[nodiscard]] memory_breakdown get_breakdown() const override { return kv_.get_breakdown(); }
  void check_invariants() const override { kv_.check_invariants(); }
  void dump(std::ostream& os) const override { kv_.dump(os); }

 protected:
  kv_cache kv_;
};

/// kv_cache capabilities without CAP_COMPOSABLE (the wrapper is not a
/// detail::composable_i).
inline constexpr uint64_t kv_wrapper_caps =
    BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_ATTN_SWA | BABE_KV_CAP_SEQ_CP | BABE_KV_CAP_SHIFT |
    BABE_KV_CAP_PARTIAL_SEQ_RM | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_MULTI_STREAM | BABE_KV_CAP_F16 |
    BABE_KV_CAP_Q8_0 | BABE_KV_CAP_SEQ_ADD;

}  // namespace babe::kv::bad
