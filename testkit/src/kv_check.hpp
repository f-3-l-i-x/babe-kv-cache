// Comparisons of one kv_cache with its shadow_kv, shared by the kv runner
// (a kv_cache) and the iSWA runner (each child of a kv_cache_iswa). Internal
// to the testkit. Every function returns an empty string if the cache
// matches the model, otherwise a description of the first difference.
#pragma once

#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv_testkit/shadow_model.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace babe::kv::testkit::check {

/// "[a,b,c]"
[[nodiscard]] std::string vec_str(std::span<const uint32_t> v);

/// Pending shift, heads, used counters, has_shift, every cell (position,
/// sequences, shift), seq_pos_min / seq_pos_max of every sequence and the
/// breakdown counters (P-MB).
[[nodiscard]] std::string diff_kv_state(const kv_cache& kv, const shadow_kv& sh);

/// Expected K/V bytes of the cache's layers (P-MB data part): the row of a
/// payload h(payload) = payload_value(payload, il, K/V, d), converted with
/// the transcribed ggml reference (not babe's converters), cached.
class kv_rows {
 public:
  explicit kv_rows(const kv_case_config& cfg) : cfg_(cfg) {}

  [[nodiscard]] uint32_t n_embd() const noexcept { return 2 * cfg_.head_dim; }
  /// Expected bytes of the K (is_v = false) or V row that holds `payload` in
  /// layer il, in the cache dtype and row layout (zero bytes for payload 0).
  const std::vector<std::byte>& expected_row(uint64_t payload, int32_t il, bool is_v);
  /// The bytes of cell i of stream s (row layout; transposed V is gathered).
  [[nodiscard]] std::vector<std::byte> cell_bytes(const kv_cache& kv, int32_t il, bool is_v,
                                                  uint32_t s, uint32_t i) const;
  /// The raw tensors of every layer of kv against the model's data map.
  [[nodiscard]] std::string diff_data(const kv_cache& kv, const shadow_kv& sh);
  /// A get_k / get_v view of n_kv cells of stream s against the data map:
  /// the shape, and the bytes read through the view's strides.
  [[nodiscard]] std::string diff_view(const tensor_view& v, int32_t il, bool is_v, uint32_t s,
                                      uint32_t n_kv, const shadow_kv& sh);
  /// Writes the K/V rows of an applied ubatch of every layer in `layers`
  /// through a.cpy_k / cpy_v (alternating the two accepted input shapes);
  /// the payload of a token is the data the model holds at its slot cell.
  [[nodiscard]] std::string write_ubatch(attn_context_i& a, std::span<const int32_t> layers,
                                         const shadow_kv& sh, const shadow_ubatch& sub,
                                         const shadow_slot& slot);

 private:
  kv_case_config cfg_;
  std::map<std::tuple<uint64_t, int32_t, bool>, std::vector<std::byte>> expected_;
};

/// n_kv of layer il, the stream maps (stream_tokens always, slot_indices if
/// check_slot_indices) and the KQ mask of layer il (causal and not) of an
/// applied ubatch against the model.
[[nodiscard]] std::string diff_kv_mask(const attn_context_i& a, int32_t il, const shadow_kv& sh,
                                       const shadow_ubatch& sub, const shadow_slot& slot,
                                       bool check_slot_indices);

}  // namespace babe::kv::testkit::check
