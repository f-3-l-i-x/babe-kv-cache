// Helpers of the plugin tests: plugin paths, error helpers and a decode loop
// over any memory_i (direct, in-process ABI or dlopen).
#pragma once

#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>

#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {

inline errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

inline std::string what_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

inline memory_params f32_params(uint32_t kv_size = 32, uint32_t n_seq_max = 1,
                                bool unified = false) {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = 16;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

/// A fresh, empty directory below the system temp directory.
inline std::filesystem::path temp_dir(const std::string& tag) {
  const std::filesystem::path d = std::filesystem::temp_directory_path() /
                                  ("babe_kv_" + tag + "_" + std::to_string(::getpid()));
  std::filesystem::remove_all(d);
  std::filesystem::create_directories(d);
  return d;
}

/// Writes K and V rows of every layer for the current ubatch (values depend
/// on the batch index, the layer and the element).
inline bool write_kv(memory_context_i& ctx, const model_memory_spec& spec) {
  attn_context_i* a = ctx.attn();
  if (a == nullptr) {
    return false;
  }
  const ubatch& ub = ctx.get_ubatch();
  for (int32_t il = 0; il < static_cast<int32_t>(spec.layers.size()); ++il) {
    if (!a->has_layer(il)) {
      continue;
    }
    for (const bool is_v : {false, true}) {
      const uint32_t n_embd = is_v ? spec.n_embd_v_gqa(il) : spec.n_embd_k_gqa(il);
      std::vector<float> rows(static_cast<size_t>(n_embd) * ub.n_tokens);
      for (uint32_t t = 0; t < ub.n_tokens; ++t) {
        for (uint32_t d = 0; d < n_embd; ++d) {
          rows[static_cast<size_t>(t) * n_embd + d] =
              static_cast<float>(ub.pos[t]) * 0.25F + static_cast<float>(il) +
              static_cast<float>(d) * (is_v ? -0.125F : 0.0625F);
        }
      }
      const tensor_view v = tensor_view::contiguous(
          rows.data(), dtype::f32, {static_cast<int64_t>(n_embd), ub.n_tokens, 1, 1});
      if (!(is_v ? a->cpy_v(il, v) : a->cpy_k(il, v))) {
        return false;
      }
    }
  }
  return true;
}

/// init + init_batch + apply (and K/V writes) of every ubatch, as
/// llama_context::decode does. Returns the status of init_batch.
inline memory_status decode(memory_i& mem, const model_memory_spec& spec, batch_allocr& balloc,
                            const batch_view& view, uint32_t n_seq_max, uint32_t n_ubatch = 8) {
  balloc.init(view, &mem, n_seq_max, false);
  auto ctx = mem.init_batch(balloc, n_ubatch, false);
  const memory_status st = ctx->get_status();
  if (st != memory_status::success) {
    return st;
  }
  do {
    EXPECT_TRUE(ctx->apply());
    EXPECT_GT(ctx->get_ubatch().n_tokens, 0u);
    EXPECT_TRUE(write_kv(*ctx, spec));
    mem.check_invariants();
  } while (ctx->next());
  return st;
}

inline memory_status decode_run(memory_i& mem, const model_memory_spec& spec, batch_allocr& balloc,
                                seq_id_t s, pos_t p0, uint32_t n, uint32_t n_seq_max,
                                uint32_t n_ubatch = 8) {
  batch_builder b;
  b.add_run(s, p0, n, true);
  return decode(mem, spec, balloc, b.view(), n_seq_max, n_ubatch);
}

}  // namespace babe::kv::test
