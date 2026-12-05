// kv_cache_iswa: port of llama_kv_cache_iswa (src/llama-kv-cache-iswa.cpp at
// 32da68d) on top of composite_memory. Deviations: docs/semantics.md.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/composite_memory.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/version.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv {

namespace {

bool is_kind(const model_memory_spec& spec, int32_t il, layer_kind k) {
  return il >= 0 && static_cast<size_t>(il) < spec.layers.size() &&
         spec.layers[static_cast<size_t>(il)].kind == k;
}

void checked(const model_memory_spec& spec, const memory_params& params) {
  params.validate(spec);
  const memory_kind kind = spec.classify();
  if (kind != memory_kind::attention_swa) {
    throw error(errc::invalid_arg,
                "kv_cache_iswa: the model must mix attn_full and attn_swa layers (memory class "
                "attention_swa), this one is " +
                    std::string(to_string(kind)));
  }
}

memory_info make_info(const model_memory_spec& spec, const memory_params& params) {
  memory_info info;
  info.name = "kv_iswa";
  info.version = BABE_KV_VERSION_STRING;
  info.origin = "builtin";
  info.state_format_id = "babe.kv_iswa.1";
  info.kind = memory_kind::attention_swa;
  info.caps = cap_attn_full | cap_attn_swa | cap_seq_cp | cap_shift | cap_partial_seq_rm |
              cap_state_io | cap_unified | cap_multi_stream | cap_f16 | cap_q8_0 | cap_seq_add |
              cap_composable;
  info.n_stream = params.n_stream();
  info.unified = params.unified;
  info.swa = spec.swa;
  info.n_swa = spec.n_swa;
  return info;
}

}  // namespace

uint32_t kv_cache_iswa::swa_size(const model_memory_spec& spec, const memory_params& params) {
  if (params.swa_full) {
    return params.kv_size;
  }
  // S-30: padded before the min, so never larger than the base cache
  const uint64_t want =
      static_cast<uint64_t>(spec.n_swa) * (params.unified ? params.n_seq_max : 1U) +
      params.n_ubatch;
  const uint64_t pad = std::max<uint32_t>(params.n_kv_pad, 1);
  return static_cast<uint32_t>(std::min<uint64_t>(params.kv_size, (want + pad - 1) / pad * pad));
}

std::vector<composite_memory::child> kv_cache_iswa::make_children(const model_memory_spec& spec,
                                                                  const memory_params& params) {
  checked(spec, params);
  const auto base_layers = [spec](int32_t il) { return is_kind(spec, il, layer_kind::attn_full); };
  const auto swa_layers = [spec](int32_t il) { return is_kind(spec, il, layer_kind::attn_swa); };
  std::vector<child> c(2);
  // base: every attn_full layer, kv_size cells, no window
  auto base = std::make_unique<kv_cache>(spec, params, base_layers, 0, 0, swa_type::none);
  c[0].comp = base.get();
  c[0].mem = std::move(base);
  c[0].layers = base_layers;
  c[0].name = "base";
  c[0].tag = tag_base;
  // swa: every attn_swa layer, swa_size cells, the window of the spec
  auto swa = std::make_unique<kv_cache>(spec, params, swa_layers, swa_size(spec, params),
                                        spec.n_swa, spec.swa);
  c[1].comp = swa.get();
  c[1].mem = std::move(swa);
  c[1].layers = swa_layers;
  c[1].name = "swa";
  c[1].tag = tag_swa;
  c[1].partial = true;
  return c;
}

kv_cache_iswa::kv_cache_iswa(const model_memory_spec& spec, const memory_params& params)
    : kv_cache_iswa(spec, params, make_children(spec, params)) {}

kv_cache_iswa::kv_cache_iswa(const model_memory_spec& spec, const memory_params& params,
                             std::vector<child> children)
    : composite_memory(
          spec, params, std::move(children),
          // A2: split_simple first (only with one unified stream), then
          // split_seq with embd_all, else split_equal(sequential = !unified)
          [unified = params.unified](batch_allocr& balloc, uint32_t n_ubatch, bool embd_all,
                                     uint32_t attempt) -> std::optional<std::vector<ubatch>> {
            std::vector<ubatch> ubatches;
            if (attempt > 1) {
              return std::nullopt;
            }
            if (attempt == 0 && !unified) {
              return ubatches;  // requires equal splits: no simple split
            }
            while (true) {
              ubatch ub = attempt == 0 ? balloc.split_simple(n_ubatch)
                          : embd_all   ? balloc.split_seq(n_ubatch)
                                       : balloc.split_equal(n_ubatch, !unified);
              if (ub.n_tokens == 0) {
                break;
              }
              ubatches.push_back(ub);
            }
            return ubatches;
          },
          make_info(spec, params)),
      base_(dynamic_cast<kv_cache*>(&child_memory(0))),
      swa_(dynamic_cast<kv_cache*>(&child_memory(1))) {}

kv_cache_iswa::~kv_cache_iswa() = default;

bool kv_cache_iswa::get_can_shift() const {
  return base_->get_can_shift() && swa_->get_can_shift() && base_->get_size() == swa_->get_size();
}

pos_t kv_cache_iswa::seq_pos_min(seq_id_t seq) const {
  // llama.cpp: "the base cache is a superset of the SWA cache"
  return swa_->seq_pos_min(seq);
}

pos_t kv_cache_iswa::seq_pos_max(seq_id_t seq) const {
  return swa_->seq_pos_max(seq);
}

}  // namespace babe::kv
