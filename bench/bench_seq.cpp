// Suite "seq": sequence operations on a large cache. Metadata cases use a
// unified cache (sequences 0 and 1 share the cells of one stream) filled
// with sequence 0; "cp_stream" copies a whole stream between the streams of
// a non-unified cache (K/V bytes of every layer, GB/s).
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <string>

#include "common.hpp"
#include "harness.hpp"

namespace babe::kv::bench {

namespace {

void check(bool ok, const char* what) {
  if (!ok) {
    fail(std::string(what) + " failed");
  }
}

void metadata_cases(runner& r, uint32_t cells) {
  kv_cache kv(small_spec(), make_params(cells, dtype::f16, 2, true));
  batch_allocr balloc;
  const uint32_t used = cells - 16;
  prefill(kv, balloc, 0, used, 2);
  const std::string note =
      std::to_string(cells) + " cells, " + std::to_string(used) + " used, unified, 2 sequences";
  const auto half = static_cast<pos_t>(used / 2);

  r.measure(
      "seq/cp_all", [&] { kv.seq_cp(0, 1, -1, -1); },
      [&] { check(kv.seq_rm(1, -1, -1), "seq_rm"); },
      {used, "cell", 0, note + ", seq_cp(0, 1) of every cell, seq_rm(1) untimed"});

  r.measure(
      "seq/add_all", [&] { kv.seq_add(0, 0, -1, 1); }, [&] { kv.seq_add(0, 0, -1, -1); },
      {used, "cell", 0, note + ", sequence 0 alone, seq_add(0, 0, -1, +1), undone untimed"});

  kv.seq_cp(0, 1, -1, -1);  // from here on, sequence 1 shares every cell
  r.measure(
      "seq/rm_all", [&] { check(kv.seq_rm(1, -1, -1), "seq_rm"); },
      [&] { kv.seq_cp(0, 1, -1, -1); },
      {used, "cell", 0, note + ", seq_rm(1) of a sequence on every cell, seq_cp untimed"});
  r.measure(
      "seq/rm_tail_half", [&] { check(kv.seq_rm(0, half, -1), "seq_rm"); },
      [&] { kv.seq_cp(1, 0, half, -1); },
      {used / 2, "cell", 0, note + ", seq_rm(0, n/2, -1), restored by seq_cp untimed"});
  r.measure("seq/pos_max", [&] { do_not_optimize(kv.seq_pos_max(0)); }, {1, "call", 0, note});
  // kv_cache::can_seq_rm only checks the id (an attention cache can always
  // remove): one call, independent of the range.
  r.measure("seq/can_seq_rm_tail_half", [&] { do_not_optimize(kv.can_seq_rm(0, half, -1)); },
            {1, "call", 0, note + " (O(1) for kv_cache)"});
}

void stream_copy_case(runner& r) {
  if (!r.selected("seq/cp_stream")) {
    return;
  }
  constexpr uint32_t kv_size = 16384;
  kv_cache kv(data_spec(2), make_params(kv_size, dtype::f16, 2, false));
  batch_allocr balloc;
  const uint32_t used = kv_size - 16;
  prefill(kv, balloc, 0, used, 2);
  // K and V of both layers: n_embd 1024 f16 per cell; seq_cp between
  // streams copies the whole stream (llama.cpp: the stream tensors)
  const uint64_t bytes = uint64_t{2} * 2 * kv_size * 1024 * 2;
  r.measure(
      "seq/cp_stream", [&] { kv.seq_cp(0, 1, -1, -1); },
      [&] { check(kv.seq_rm(1, -1, -1), "seq_rm"); },
      {used, "cell", bytes,
       std::to_string(kv_size) + " cells, 2 layers x 8 x 128 f16, stream 0 -> 1, seq_rm untimed"});
}

}  // namespace

void suite_seq(runner& r) {
  if (r.any_selected({"seq/cp_all", "seq/add_all", "seq/rm_all", "seq/rm_tail_half", "seq/pos_max",
                      "seq/can_seq_rm_tail_half"})) {
    metadata_cases(r, r.opts().cells);
  }
  stream_copy_case(r);
}

}  // namespace babe::kv::bench
