// Sliding-window cache of models with mixed full and sliding-window
// attention layers (docs/plan.md section 7; llama_kv_cache_iswa in
// src/llama-kv-cache-iswa.cpp at 32da68d, verified in
// docs/llama-verification.md part 2, section A).
//
// Two kv_cache children over the same sequences and ubatches:
//   base  every attn_full layer, params.kv_size cells per stream, no window;
//   swa   every attn_swa layer, swa_size(spec, params) cells per stream, the
//         window of the spec (spec.swa, spec.n_swa).
// Built only for models of memory class attention_swa (pure SWA models get
// one kv_cache with the window, docs/semantics.md S-13).
//
// Split (A2): attempt 0 split_simple (only with one unified stream), attempt
// 1 split_seq with embd_all, otherwise split_equal(n_ubatch, sequential =
// !unified); both children must place the same ubatches.
// Positions (A3): seq_pos_min / seq_pos_max of the SWA child.
// Shift (A4): get_can_shift = both children can shift and their sizes are
// equal (swa_full, or a window that already needs every cell).
// State (A6): payload "babe.kv_iswa.1", sections base (tag 1) and swa
// (tag 2); state_partial_only holds the swa section only, and reading it
// truncates the base child behind the restored position (S-55).
#pragma once

#include <babe_kv/composite_memory.hpp>
#include <babe_kv/export.h>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <vector>

namespace babe::kv {

class BABE_KV_EXPORT kv_cache_iswa final : public composite_memory {
 public:
  /// State section tags of the children.
  static constexpr uint32_t tag_base = 1;
  static constexpr uint32_t tag_swa = 2;

  /// params.validate(spec) first; error(invalid_arg) unless spec.classify()
  /// is attention_swa; allocation failure throws error(oom).
  kv_cache_iswa(const model_memory_spec& spec, const memory_params& params);
  ~kv_cache_iswa() override;
  kv_cache_iswa(const kv_cache_iswa&) = delete;
  kv_cache_iswa& operator=(const kv_cache_iswa&) = delete;

  [[nodiscard]] kv_cache* get_base() const noexcept { return base_; }
  [[nodiscard]] kv_cache* get_swa() const noexcept { return swa_; }

  /// Cells per stream of the SWA child: params.kv_size with swa_full,
  /// otherwise min(kv_size, round_up(n_swa * (unified ? n_seq_max : 1) +
  /// params.n_ubatch, n_kv_pad)) (S-30; the same value as estimate_bytes).
  [[nodiscard]] static uint32_t swa_size(const model_memory_spec& spec,
                                         const memory_params& params);

  /// Both children can shift and have the same size (A4).
  [[nodiscard]] bool get_can_shift() const override;
  /// The SWA child's positions, like llama.cpp (A3).
  [[nodiscard]] pos_t seq_pos_min(seq_id_t seq) const override;
  [[nodiscard]] pos_t seq_pos_max(seq_id_t seq) const override;

 private:
  kv_cache_iswa(const model_memory_spec& spec, const memory_params& params,
                std::vector<child> children);
  static std::vector<child> make_children(const model_memory_spec& spec,
                                          const memory_params& params);

  kv_cache* base_ = nullptr;
  kv_cache* swa_ = nullptr;
};

}  // namespace babe::kv
