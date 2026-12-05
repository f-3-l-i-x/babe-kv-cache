// Suite "slot": find_slot and init_batch + apply on a large cache (plan 15,
// M11: find_slot at 128k cells): an empty cache, steady single-token decode
// with a nearly full cache, a full prefill, a ring scan over a fragmented
// cache, and the SWA wrap-around of a pure-SWA cache whose window
// cells are reused once the stream is full.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <string>

#include "common.hpp"
#include "harness.hpp"

namespace babe::kv::bench {

namespace {

std::string cells_note(uint32_t cells, uint32_t used) {
  return std::to_string(cells) + " cells, " + std::to_string(used) + " used";
}

void find_slot_cases(runner& r, uint32_t cells) {
  if (!r.any_selected({"slot/find_slot_fresh_ub1", "slot/find_slot_fresh_ub512",
                       "slot/find_slot_near_full_ub1", "slot/find_slot_scan_ub2"})) {
    return;
  }
  kv_cache kv(small_spec(), make_params(cells));
  batch_allocr balloc;
  for (const uint32_t n : {1U, 512U}) {
    const std::string name = "slot/find_slot_fresh_ub" + std::to_string(n);
    if (!r.selected(name)) {
      continue;
    }
    token_batch tb(0, n);
    balloc.init(tb.view(), &kv, 1, false);
    const ubatch ub = balloc.split_simple(n);
    r.measure(name, [&] { do_not_optimize(kv.find_slot(ub, false)); },
              {n, "token", 0, cells_note(cells, 0)});
  }

  const uint32_t used = cells - 64;
  prefill(kv, balloc, 0, used, 1);
  if (r.selected("slot/find_slot_near_full_ub1")) {
    token_batch tb(static_cast<pos_t>(used), 1);
    balloc.init(tb.view(), &kv, 1, false);
    const ubatch ub = balloc.split_simple(1);
    r.measure("slot/find_slot_near_full_ub1", [&] { do_not_optimize(kv.find_slot(ub, false)); },
              {1, "token", 0, cells_note(cells, used) + ", head behind the used cells"});
  }

  // full stream with two free cells, at a quarter and at half of the
  // stream: seq_rm moves the head back to the first one, so a 2-token
  // ubatch takes it and then walks over a quarter of the cells to the
  // second one (the ring search of a fragmented cache)
  prefill(kv, balloc, static_cast<pos_t>(used), 64, 1);
  const uint32_t holes[2] = {cells / 4, cells / 2};
  for (const uint32_t h : holes) {
    if (!kv.seq_rm(0, static_cast<pos_t>(h), static_cast<pos_t>(h) + 1)) {
      fail("seq_rm of a hole failed");
    }
  }
  if (r.selected("slot/find_slot_scan_ub2")) {
    token_batch tb(static_cast<pos_t>(cells), 2);
    balloc.init(tb.view(), &kv, 1, false);
    const ubatch ub = balloc.split_simple(2);
    const kv_cache::slot_info si = kv.find_slot(ub, false);
    if (si.empty() || si.idxs[0][0] != holes[0] || si.idxs[0][1] != holes[1]) {
      fail("find_slot_scan: the slot is not the two holes");
    }
    r.measure("slot/find_slot_scan_ub2", [&] { do_not_optimize(kv.find_slot(ub, false)); },
              {2, "token", 0,
               cells_note(cells, cells - 2) + ", free cells " + std::to_string(holes[0]) + " and " +
                   std::to_string(holes[1]) + ", head " + std::to_string(kv.head(0))});
  }
}

void decode_cases(runner& r, uint32_t cells) {
  if (!r.any_selected(
          {"slot/decode_fresh_ub512", "slot/prefill_full", "slot/decode_near_full_1tok"})) {
    return;
  }
  kv_cache kv(small_spec(), make_params(cells));
  batch_allocr balloc;
  if (r.selected("slot/decode_fresh_ub512")) {
    token_batch tb(0, 512);
    r.measure(
        "slot/decode_fresh_ub512", [&] { decode(kv, balloc, tb.view(), 1, 512); },
        [&] { kv.clear(false); }, {512, "token", 0, cells_note(cells, 0)});
  }
  if (r.selected("slot/prefill_full")) {
    r.measure(
        "slot/prefill_full", [&] { prefill(kv, balloc, 0, cells, 1); }, [&] { kv.clear(false); },
        {cells, "token", 0, std::to_string(cells) + " tokens, batches of 2048, n_ubatch 512"});
  }
  if (r.selected("slot/decode_near_full_1tok")) {
    kv.clear(false);
    const uint32_t used = cells - 64;
    prefill(kv, balloc, 0, used, 1);
    const auto p = static_cast<pos_t>(used);
    token_batch tb(p, 1);
    r.measure(
        "slot/decode_near_full_1tok", [&] { decode(kv, balloc, tb.view(), 1, 512); },
        [&] {
          if (!kv.seq_rm(0, p, -1)) {
            fail("seq_rm failed");
          }
        },
        {1, "token", 0, cells_note(cells, used) + ", seq_rm of the token untimed"});
  }
}

void swa_cases(runner& r, uint32_t cells) {
  constexpr uint32_t n_swa = 4096;
  for (const uint32_t n : {1U, 512U}) {
    const std::string name = "slot/swa_wrap_" + (n == 1 ? std::string("1tok") : "ub512");
    if (!r.selected(name)) {
      continue;
    }
    kv_cache kv(small_spec(layer_kind::attn_swa, n_swa), make_params(cells));
    batch_allocr balloc;
    // fill the stream and wrap around once: from here on every token reuses
    // a cell that the window masks
    const uint32_t warm = cells + cells / 4;
    prefill(kv, balloc, 0, warm, 1);
    auto p = static_cast<pos_t>(warm);
    token_batch tb(p, n);
    r.measure(name,
              [&] {
                tb.set(p, n);
                decode(kv, balloc, tb.view(), 1, 512);
                p += static_cast<pos_t>(n);
              },
              {n, "token", 0,
               std::to_string(cells) + " cells, pure SWA (window " + std::to_string(n_swa) +
                   "), stream full, cells reused"});
  }
}

}  // namespace

void suite_slot(runner& r) {
  const uint32_t cells = r.opts().cells;
  find_slot_cases(r, cells);
  decode_cases(r, cells);
  swa_cases(r, cells);
}

}  // namespace babe::kv::bench
