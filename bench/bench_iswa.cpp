// Suite "prefill": large prefills of kv_cache_iswa (one full and one SWA
// layer, window 4096, SWA child of n_swa + n_ubatch cells) and of a plain
// kv_cache for comparison (docs/design.md, implementation notes M10 (second
// review): the per-cell undo log of the dry run in kv_cache::prepare). The
// "batch_init" cases time init_batch alone (the dry run that places and
// undoes every ubatch but the last: the prefill overhead), "batch_apply"
// times init_batch + apply of the whole 2048-token batch at a fill of
// about 100k tokens, "decode_1tok" a single token there.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <memory>
#include <string>

#include "common.hpp"
#include "harness.hpp"

namespace babe::kv::bench {

namespace {

constexpr uint32_t n_swa = 4096;

model_memory_spec iswa_spec() {
  model_memory_spec spec = small_spec();
  spec.layers[1].kind = layer_kind::attn_swa;
  spec.swa = swa_type::standard;
  spec.n_swa = n_swa;
  return spec;
}

void cases(runner& r, const std::string& kind, uint32_t cells) {
  const std::string prefix = "prefill/" + kind + "_";
  const std::string full = prefix + "full";
  const std::string init = prefix + "batch_init_2048";
  const std::string apply = prefix + "batch_apply_2048";
  const std::string one_tok = prefix + "decode_1tok";
  if (!r.any_selected({full, init, apply, one_tok})) {
    return;
  }
  const memory_params params = make_params(cells);
  std::unique_ptr<memory_i> mem;
  if (kind == "iswa") {
    mem = std::make_unique<kv_cache_iswa>(iswa_spec(), params);
  } else {
    mem = std::make_unique<kv_cache>(small_spec(), params);
  }
  batch_allocr balloc;
  // about 100k tokens at 128k cells
  const uint32_t fill = static_cast<uint32_t>(uint64_t{cells} * 100000 / 131072) / 2048 * 2048;
  const std::string note = std::to_string(cells) + " cells" +
                           (kind == "iswa" ? ", window " + std::to_string(n_swa) : "");

  r.measure(
      full, [&] { prefill(*mem, balloc, 0, fill, 1); }, [&] { mem->clear(false); },
      {fill, "token", 0,
       note + ", " + std::to_string(fill) + " tokens in batches of 2048, n_ubatch 512"});

  if (!r.any_selected({init, apply, one_tok})) {
    return;
  }
  mem->clear(false);
  prefill(*mem, balloc, 0, fill, 1);
  const auto p = static_cast<pos_t>(fill);
  token_batch tb(p, 2048);
  const std::string at = note + ", at " + std::to_string(fill) + " tokens";
  r.measure(init, [&] { do_not_optimize(init_batch(*mem, balloc, tb.view(), 1, 512).get()); },
            {2048, "token", 0, at + ", init_batch only (dry run of 4 ubatches)"});
  const auto undo = [&] {
    if (!mem->seq_rm(0, p, -1)) {
      fail("seq_rm failed");
    }
  };
  r.measure(apply, [&] { decode(*mem, balloc, tb.view(), 1, 512); }, undo,
            {2048, "token", 0, at + ", init_batch + apply, seq_rm untimed"});
  token_batch one(p, 1);
  r.measure(one_tok, [&] { decode(*mem, balloc, one.view(), 1, 512); }, undo,
            {1, "token", 0, at + ", seq_rm untimed"});
}

}  // namespace

void suite_iswa(runner& r) {
  cases(r, "iswa", r.opts().cells);
  cases(r, "kv", r.opts().cells);
}

}  // namespace babe::kv::bench
