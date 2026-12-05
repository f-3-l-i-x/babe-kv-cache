// Suite "mask": KQ mask construction (attn_context_i::set_input_kq_mask)
// with n_kv = the whole large cache, for several ubatch sizes, a full
// causal cache and a pure-SWA cache (window 4096). Rate: mask elements
// (n_tokens * n_kv floats) per operation.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <string>
#include <vector>

#include "common.hpp"
#include "harness.hpp"

namespace babe::kv::bench {

void suite_mask(runner& r) {
  const uint32_t cells = r.opts().cells;
  constexpr uint32_t n_swa = 4096;
  for (const bool swa : {false, true}) {
    const std::string kind = swa ? "swa" : "causal";
    const std::string pre = "mask/" + kind + "_ub";
    if (!r.any_selected({pre + "1", pre + "32", pre + "512"})) {
      continue;
    }
    kv_cache kv(swa ? small_spec(layer_kind::attn_swa, n_swa) : small_spec(), make_params(cells));
    batch_allocr balloc;
    std::vector<float> buf;
    for (const uint32_t n : {1U, 32U, 512U}) {
      const std::string name = "mask/" + kind + "_ub" + std::to_string(n);
      if (!r.selected(name)) {
        continue;
      }
      // the ubatch takes the last n cells: n_kv is the whole cache
      kv.clear(false);
      prefill(kv, balloc, 0, cells - n, 1);
      token_batch tb(static_cast<pos_t>(cells - n), n);
      memory_context_ptr ctx = init_batch(kv, balloc, tb.view(), 1, 512);
      if (!ctx->apply()) {
        fail("apply failed");
      }
      attn_context_i* attn = ctx->attn();
      const uint32_t n_kv = attn->get_n_kv(0);
      if (n_kv != cells) {
        fail("mask: n_kv " + std::to_string(n_kv) + " != " + std::to_string(cells));
      }
      buf.assign(static_cast<size_t>(n) * n_kv, 0.0F);
      const uint64_t elems = uint64_t{n} * n_kv;
      r.measure(name,
                [&] {
                  if (!attn->set_input_kq_mask(0, 0, buf.data(), n_kv, mask_flags{})) {
                    fail("set_input_kq_mask failed");
                  }
                  do_not_optimize(buf.data());
                },
                {elems, "elem", elems * sizeof(float),
                 "n_kv " + std::to_string(n_kv) + ", " + std::to_string(n) + " tokens" +
                     (swa ? ", window " + std::to_string(n_swa) : std::string())});
    }
  }
}

}  // namespace babe::kv::bench
