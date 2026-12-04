// State I/O of kv_cache (docs/plan.md 5, 6.2 "State payload", 10.3, 13.4
// P-STATE; docs/state-format.md): the payload layout, roundtrips of the whole
// cache and of single sequences (also into another sequence, another stream
// layout and for every dtype / V layout), determinism, state_size,
// partial_only, the SWA window filter, atomicity of a failed state_read and
// V1 / V5 at the payload level.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "batch_builder.hpp"
#include "state_test_util.hpp"

namespace babe::kv::test {
namespace {

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

uint32_t u32_at(const std::vector<std::byte>& b, size_t off) {
  uint32_t v = 0;
  std::memcpy(&v, b.data() + off, 4);
  return v;
}

// --- payload layout -------------------------------------------------------------

TEST(KvState, PayloadLayoutFollowsLlamaCpp) {
  // 1 stream, 1 layer of 2 x 32 f32, 3 cells of sequence 0
  kv_cache kv(state_spec(false, 1), state_params(8));
  decode_run_data(kv, 0, 0, 3);
  const std::vector<std::byte> p = write_payload(kv);
  // n_stream, cell_count, 3 x (pos, n_seq_id, seq), v_trans, n_layer,
  // n_rot_k, n_rot_v, k_type, k_row (u64), rows, v_type, v_row (u64), rows
  const size_t row = size_t{64} * 4;
  ASSERT_EQ(p.size(), 4 + 4 + 3 * 12 + 16 + (4 + 8 + 3 * row) + (4 + 8 + 3 * row));
  EXPECT_EQ(u32_at(p, 0), 1u);
  EXPECT_EQ(u32_at(p, 4), 3u);
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(u32_at(p, 8 + 12 * i), i);       // pos
    EXPECT_EQ(u32_at(p, 8 + 12 * i + 4), 1u);  // n_seq_id
    EXPECT_EQ(u32_at(p, 8 + 12 * i + 8), 0u);  // seq id
  }
  const size_t data = 8 + 36;
  EXPECT_EQ(u32_at(p, data), 0u);       // v_trans
  EXPECT_EQ(u32_at(p, data + 4), 1u);   // n_layer
  EXPECT_EQ(u32_at(p, data + 8), 0u);   // n_rot_k
  EXPECT_EQ(u32_at(p, data + 12), 0u);  // n_rot_v
  EXPECT_EQ(u32_at(p, data + 16), 0u);  // K type f32
  EXPECT_EQ(u32_at(p, data + 20), row);
  float k0 = 0;
  std::memcpy(&k0, p.data() + data + 28, 4);
  EXPECT_EQ(k0, state_val(0, 0, 0, 0, false));
  EXPECT_EQ(kv.state_size(), p.size());
}

TEST(KvState, TransposedVWritesTheLayerWidthNotThePaddedMaximum) {  // S-35
  // layer 0: 2 x 32 = 64 rows of V, layer 1: 1 x 32 = 32 (the tensor has 64)
  kv_cache kv(state_spec(true), state_params(8, 1, false, dtype::f16, dtype::f16, true));
  decode_run_data(kv, 0, 0, 2);
  const std::vector<std::byte> p = write_payload(kv);
  // ... K of both layers, then per layer: v_type, el size, n_embd_v_gqa, elements
  const size_t k_part = (4 + 8 + 2 * 128) + (4 + 8 + 2 * 64);
  const size_t v0 = 4 + 4 + 2 * 12 + 16 + k_part;
  EXPECT_EQ(u32_at(p, v0), 1u);       // f16
  EXPECT_EQ(u32_at(p, v0 + 4), 2u);   // element size
  EXPECT_EQ(u32_at(p, v0 + 8), 64u);  // n_embd_v_gqa(0)
  const size_t v1 = v0 + 12 + size_t{64} * 2 * 2;
  EXPECT_EQ(u32_at(p, v1 + 8), 32u);  // n_embd_v_gqa(1)
  EXPECT_EQ(p.size(), v1 + 12 + size_t{32} * 2 * 2);
}

// --- roundtrips -------------------------------------------------------------------

struct layout_case {
  dtype tk;
  dtype tv;
  bool v_trans;
  bool hetero;
};

class KvStateRoundtrip : public ::testing::TestWithParam<layout_case> {};

TEST_P(KvStateRoundtrip, WholeCacheAndSequences) {  // P-STATE
  const layout_case lc = GetParam();
  const model_memory_spec spec = state_spec(lc.hetero);
  for (const bool unified : {true, false}) {
    SCOPED_TRACE(unified ? "unified" : "multi-stream");
    const memory_params params = state_params(24, 3, unified, lc.tk, lc.tv, lc.v_trans);
    kv_cache a(spec, params);
    decode_run_data(a, 0, 0, 7);
    decode_run_data(a, 1, 0, 4);
    decode_run_data(a, 2, 3, 5);
    if (unified) {
      a.seq_cp(0, 2, 0, 3);  // shared cells
    }
    a.seq_rm(0, 2, 4);  // a hole
    const std::vector<std::byte> whole = write_payload(a);
    EXPECT_EQ(a.state_size(), whole.size());

    // whole cache into a fresh cache, and over a used one
    for (const bool used : {false, true}) {
      kv_cache b(spec, params);
      if (used) {
        decode_run_data(b, 1, 0, 9);
      }
      buffer_reader r(whole);
      b.state_read(r);
      EXPECT_EQ(r.n_remaining(), 0u);
      b.check_invariants();
      EXPECT_EQ(content(b), content(a));
      for (seq_id_t s = 0; s < 3; ++s) {
        EXPECT_EQ(b.seq_pos_min(s), a.seq_pos_min(s));
        EXPECT_EQ(b.seq_pos_max(s), a.seq_pos_max(s));
      }
      // deterministic: the restored cache writes the same bytes
      EXPECT_EQ(write_payload(b), whole);
      for (uint32_t s = 0; s < b.n_stream(); ++s) {
        EXPECT_EQ(b.head(s), 0u);  // like llama.cpp: cells from index 0, head 0
      }
    }

    // a sequence into the same and into another sequence
    for (const seq_id_t dst : {0, 1, 2}) {
      kv_cache b(spec, params);
      decode_run_data(b, 1, 0, 2);
      const std::vector<std::byte> one = write_payload(a, 0);
      EXPECT_EQ(a.state_size(0), one.size());
      buffer_reader r(one);
      b.state_read(r, dst);
      b.check_invariants();
      EXPECT_EQ(content(b, dst), content(a, 0, dst)) << "dst " << dst;
      if (dst != 1) {
        EXPECT_EQ(b.seq_pos_max(1), 1);  // other sequences untouched
      }
      EXPECT_EQ(write_payload(b, dst).size(), one.size());
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Layouts, KvStateRoundtrip,
                         ::testing::Values(layout_case{dtype::f32, dtype::f32, false, false},
                                           layout_case{dtype::f16, dtype::f16, false, false},
                                           layout_case{dtype::q8_0, dtype::q8_0, false, false},
                                           layout_case{dtype::f16, dtype::q8_0, false, true},
                                           layout_case{dtype::f32, dtype::f32, true, false},
                                           layout_case{dtype::q8_0, dtype::f16, true, true}));

TEST(KvState, WholeStateWithEmptyStreams) {
  // one stream per sequence; streams 0 and 2 hold no cell
  const model_memory_spec spec = state_spec();
  const memory_params params = state_params(8, 3, false, dtype::f16, dtype::f32, true);
  kv_cache a(spec, params);
  decode_run_data(a, 1, 0, 5);
  const std::vector<std::byte> p = write_payload(a);
  EXPECT_EQ(u32_at(p, 0), 3u);
  EXPECT_EQ(u32_at(p, 4), 0u);  // stream 0: no cells
  kv_cache b(spec, params);
  decode_run_data(b, 0, 0, 3);
  decode_run_data(b, 2, 0, 3);
  buffer_reader r(p);
  b.state_read(r);
  b.check_invariants();
  EXPECT_EQ(content(b), content(a));
  EXPECT_EQ(b.seq_pos_max(0), -1);
  EXPECT_EQ(b.seq_pos_max(2), -1);
  EXPECT_EQ(write_payload(b), p);
}

TEST(KvState, SequenceStatesMoveBetweenStreamLayouts) {
  // a sequence state of a unified cache loads into a cache with one stream
  // per sequence and back (the stream count matters only for whole states)
  const model_memory_spec spec = state_spec();
  kv_cache uni(spec, state_params(16, 2, true));
  decode_run_data(uni, 1, 0, 6);
  kv_cache multi(spec, state_params(16, 2, false));
  {
    const std::vector<std::byte> p = write_payload(uni, 1);
    buffer_reader r(p);
    multi.state_read(r, 0);
  }
  EXPECT_EQ(content(multi, 0), content(uni, 1, 0));
  kv_cache uni2(spec, state_params(16, 2, true));
  {
    const std::vector<std::byte> p = write_payload(multi, 0);
    buffer_reader r(p);
    uni2.state_read(r, 1);
  }
  EXPECT_EQ(content(uni2, 1), content(uni, 1));
  // a whole state needs the same stream count
  const std::vector<std::byte> whole = write_payload(uni);
  buffer_reader r(whole);
  const uint64_t d0 = multi.state_digest();
  EXPECT_EQ(code_of([&] { multi.state_read(r); }), errc::state_mismatch);
  EXPECT_EQ(multi.state_digest(), d0);
}

TEST(KvState, SequenceStateIsPlacedLikeADecode) {
  // non-contiguous free cells are used (find_slot without cont), the stored
  // sequence id is replaced by the target
  const model_memory_spec spec = state_spec();
  kv_cache a(spec, state_params(8, 2, true));
  decode_run_data(a, 0, 0, 4);
  kv_cache b(spec, state_params(8, 2, true));
  decode_run_data(b, 1, 0, 6);
  b.seq_rm(1, 1, 2);
  b.seq_rm(1, 3, 5);
  // free cells: 1, 3, 4, 6, 7; head 1 (moved back by seq_rm)
  const std::vector<std::byte> p = write_payload(a, 0);
  buffer_reader r(p);
  b.state_read(r, 0);
  b.check_invariants();
  const kv_cells& c = b.cells(0);
  EXPECT_EQ(c.pos_get(1), 0);
  EXPECT_EQ(c.pos_get(3), 1);
  EXPECT_EQ(c.pos_get(4), 2);
  EXPECT_EQ(c.pos_get(6), 3);
  EXPECT_TRUE(c.seq_has(6, 0));
  EXPECT_EQ(b.head(0), 7u);
  EXPECT_EQ(content(b, 0), content(a, 0));
}

TEST(KvState, MergedPositionsSurviveARoundtrip) {  // S-24
  kv_cache a(state_spec(), state_params(16));
  decode_run_data(a, 0, 0, 8);
  a.seq_div(0, 0, -1, 2);  // positions 0,0,1,1,2,2,3,3
  const shift_fn fn = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>, const rope_spec&) {
  };
  ASSERT_TRUE(a.update(&fn));
  const std::vector<std::byte> whole = write_payload(a);
  kv_cache b(state_spec(), state_params(16));
  buffer_reader r(whole);
  b.state_read(r);
  b.check_invariants();
  EXPECT_EQ(content(b), content(a));
  kv_cache c(state_spec(), state_params(16));
  const std::vector<std::byte> one = write_payload(a, 0);
  buffer_reader r1(one);
  c.state_read(r1, 0);
  c.check_invariants();
  EXPECT_EQ(content(c, 0), content(a, 0));
}

TEST(KvState, EmptySequenceStateClearsTheTarget) {  // S-44 (llama.cpp keeps the target)
  kv_cache a(state_spec(), state_params(16, 2, true));
  kv_cache b(state_spec(), state_params(16, 2, true));
  decode_run_data(b, 0, 0, 5);
  decode_run_data(b, 1, 0, 3);
  const std::vector<std::byte> empty = write_payload(a, 1);
  buffer_reader r(empty);
  b.state_read(r, 0);
  EXPECT_EQ(b.seq_pos_max(0), -1);
  EXPECT_EQ(b.seq_pos_max(1), 2);
  b.check_invariants();
}

TEST(KvState, PartialOnlyWithoutSlidingWindowIsEmpty) {  // verified part 1, 3.17 (4)
  kv_cache a(state_spec(), state_params(16));
  decode_run_data(a, 0, 0, 5);
  EXPECT_TRUE(write_payload(a, -1, state_partial_only).empty());
  EXPECT_TRUE(write_payload(a, 0, state_partial_only).empty());
  EXPECT_EQ(a.state_size(0, state_partial_only), 0u);
  // reading the empty payload changes nothing (the target is not cleared)
  const uint64_t d0 = a.state_digest();
  const std::vector<std::byte> none;
  buffer_reader r(none);
  a.state_read(r, 0, state_partial_only);
  EXPECT_EQ(a.state_digest(), d0);
}

TEST(KvState, SlidingWindowSequenceStateKeepsTheWindow) {  // verified part 1, 3.17 (5)
  // pure SWA model: window 4 (standard); positions 0..9, the last is 9:
  // cells with 9 - p >= 4 are masked, i.e. only 6..9 are written
  model_memory_spec spec = state_spec();
  for (auto& l : spec.layers) {
    l.kind = layer_kind::attn_swa;
  }
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  kv_cache a(spec, state_params(12));
  ASSERT_EQ(a.n_swa(), 4u);
  decode_run_data(a, 0, 0, 10);
  const std::vector<std::byte> one = write_payload(a, 0);
  EXPECT_EQ(u32_at(one, 4), 4u);  // cell_count
  kv_cache b(spec, state_params(12));
  buffer_reader r(one);
  b.state_read(r, 0);
  EXPECT_EQ(b.seq_pos_min(0), 6);
  EXPECT_EQ(b.seq_pos_max(0), 9);
  b.check_invariants();
  // partial_only on a SWA cache writes the full state
  EXPECT_EQ(write_payload(a, -1, state_partial_only), write_payload(a));
}

// --- errors and atomicity -----------------------------------------------------------

TEST(KvState, FailedReadsLeaveTheCacheUnchanged) {  // P-STATE corruption, S-44
  const model_memory_spec spec = state_spec();
  const memory_params params = state_params(16, 2, true, dtype::f16, dtype::q8_0);
  kv_cache a(spec, params);
  decode_run_data(a, 0, 0, 6);
  decode_run_data(a, 1, 0, 4);
  const std::vector<std::byte> whole = write_payload(a);
  const std::vector<std::byte> one = write_payload(a, 0);

  kv_cache b(spec, params);
  decode_run_data(b, 0, 0, 3);
  decode_run_data(b, 1, 0, 9);
  const uint64_t d0 = b.state_digest();
  const std::vector<std::byte> b0 = write_payload(b);
  // every truncation, of the whole and of a sequence state
  for (const auto* src : {&whole, &one}) {
    for (size_t cut = 0; cut < src->size(); cut += (cut < 64 ? 1 : 97)) {
      const std::vector<std::byte> part(src->begin(), src->begin() + static_cast<ptrdiff_t>(cut));
      buffer_reader r(part);
      const errc e = code_of([&] { b.state_read(r, src == &whole ? -1 : 1); });
      ASSERT_EQ(e, errc::io) << "cut " << cut;
      ASSERT_EQ(b.state_digest(), d0) << "cut " << cut;
    }
  }
  b.check_invariants();
  // malformed metadata
  auto patched = [&](size_t off, uint32_t v) {
    std::vector<std::byte> p = whole;
    std::memcpy(p.data() + off, &v, 4);
    return p;
  };
  const std::vector<std::tuple<size_t, uint32_t, errc>> bad = {
      {0, 2, errc::state_mismatch},          // n_stream
      {4, 17, errc::no_slot},                // cell_count > kv_size
      {8, 0xFFFFFFFFU, errc::state_format},  // negative position
      {12, 0, errc::state_format},           // a cell without sequence
      {12, 3, errc::state_format},           // more ids than n_seq_max
      {16, 5, errc::state_format},           // sequence id >= n_seq_max
  };
  for (const auto& [off, v, want] : bad) {
    const std::vector<std::byte> p = patched(off, v);
    buffer_reader r(p);
    EXPECT_EQ(code_of([&] { b.state_read(r); }), want) << "offset " << off;
    EXPECT_EQ(b.state_digest(), d0);
  }
  // data header: v_trans, layer count, rotation, K type, row size
  const size_t data = 8 + 10 * 12;
  for (const auto& [off, v] : std::vector<std::pair<size_t, uint32_t>>{
           {data, 1}, {data + 4, 3}, {data + 8, 1}, {data + 16, 0}, {data + 20, 7}}) {
    const std::vector<std::byte> p = patched(off, v);
    buffer_reader r(p);
    EXPECT_EQ(code_of([&] { b.state_read(r); }), errc::state_mismatch) << "offset " << off;
    EXPECT_EQ(b.state_digest(), d0);
  }
  EXPECT_EQ(write_payload(b), b0);
}

TEST(KvState, NoRoomForASequenceStateIsNoSlot) {
  kv_cache a(state_spec(), state_params(16, 2, true));
  decode_run_data(a, 0, 0, 10);
  kv_cache b(state_spec(), state_params(16, 2, true));
  decode_run_data(b, 1, 0, 12);
  decode_run_data(b, 0, 0, 2);
  const uint64_t d0 = b.state_digest();
  const std::vector<std::byte> p = write_payload(a, 0);
  buffer_reader r(p);
  // 10 cells, 2 + 2 free after clearing sequence 0
  EXPECT_EQ(code_of([&] { b.state_read(r, 0); }), errc::no_slot);
  EXPECT_EQ(b.state_digest(), d0);
  EXPECT_EQ(b.seq_pos_max(0), 1);  // the target is not cleared either
  b.check_invariants();
}

// A reader that refuses at the commit point (like a wrong envelope trailer).
class refusing_reader final : public io_read_i {
 public:
  explicit refusing_reader(const std::vector<std::byte>& b) : r_(b) {}
  void read_to(void* dst, size_t n) override { r_.read_to(dst, n); }
  [[nodiscard]] size_t n_bytes() const override { return r_.n_bytes(); }
  void commit_point() override {
    ++commits;
    throw error(errc::state_format, "refused at the commit point");
  }
  int commits = 0;

 private:
  buffer_reader r_;
};

TEST(KvState, CommitPointComesBeforeAnyChange) {
  kv_cache a(state_spec(), state_params(16, 2, true));
  decode_run_data(a, 0, 0, 5);
  decode_run_data(a, 1, 0, 5);
  kv_cache b(state_spec(), state_params(16, 2, true));
  decode_run_data(b, 0, 0, 3);
  const uint64_t d0 = b.state_digest();
  for (const seq_id_t seq : {-1, 0, 1}) {
    const std::vector<std::byte> p = write_payload(a, seq);
    refusing_reader r(p);
    EXPECT_EQ(code_of([&] { b.state_read(r, seq); }), errc::state_format);
    EXPECT_EQ(r.commits, 1);
    EXPECT_EQ(r.n_bytes(), p.size());  // the whole payload was read first
    EXPECT_EQ(b.state_digest(), d0) << "seq " << seq;
  }
  b.check_invariants();
}

TEST(KvState, InvalidArgumentsAndPendingShift) {  // V5
  kv_cache kv(state_spec(), state_params(16, 2, false));
  decode_run_data(kv, 0, 0, 4);
  buffer_writer w;
  EXPECT_EQ(code_of([&] { kv.state_write(w, 2); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { kv.state_write(w, -2); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { kv.state_write(w, -1, 4); }), errc::invalid_arg);
  const std::vector<std::byte> p = write_payload(kv);
  buffer_reader r(p);
  EXPECT_EQ(code_of([&] { kv.state_read(r, 5); }), errc::invalid_arg);
  EXPECT_EQ(w.n_bytes(), 0u);
  kv.seq_add(0, 1, -1, 3);
  EXPECT_EQ(code_of([&] { kv.state_write(w); }), errc::pending_update);
  EXPECT_EQ(code_of([&] { static_cast<void>(kv.state_size(0)); }), errc::pending_update);
  EXPECT_EQ(w.n_bytes(), 0u);
  const shift_fn fn = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>, const rope_spec&) {
  };
  ASSERT_TRUE(kv.init_update(&fn, false)->apply());
  kv.state_write(w);
  EXPECT_GT(w.n_bytes(), 0u);
}

TEST(KvState, FailedPrepareLeavesStateWriteByteIdentical) {  // V1 (from M7)
  kv_cache kv(state_spec(), state_params(8));
  decode_run_data(kv, 0, 0, 6);
  const std::vector<std::byte> before = write_payload(kv);
  batch_builder b;
  b.add_run(0, 6, 5, true);  // 5 tokens, 2 free cells
  batch_allocr balloc;
  balloc.init(b.view(), &kv, 1, false);
  EXPECT_EQ(kv.init_batch(balloc, 16, false)->get_status(), memory_status::failed_prepare);
  EXPECT_EQ(write_payload(kv), before);
}

TEST(KvState, FileStreams) {
  kv_cache a(state_spec(), state_params(16));
  decode_run_data(a, 0, 0, 7);
  const std::string path = ::testing::TempDir() + "babe_kv_state_test.bin";
  {
    file_writer w(path);
    a.state_write(w);
    EXPECT_EQ(w.n_bytes(), a.state_size());
    w.close();
  }
  kv_cache b(state_spec(), state_params(16));
  {
    file_reader r(path);
    EXPECT_EQ(r.file_size(), a.state_size());
    b.state_read(r);
    EXPECT_EQ(r.n_bytes(), r.file_size());
    std::byte extra{};
    EXPECT_EQ(code_of([&] { r.read_to(&extra, 1); }), errc::io);
  }
  EXPECT_EQ(content(b), content(a));
  EXPECT_EQ(code_of([&] { file_reader bad(path + ".missing"); }), errc::io);
  EXPECT_EQ(code_of([&] { file_writer bad(::testing::TempDir() + "no/such/dir/x.bin"); }),
            errc::io);
}

}  // namespace
}  // namespace babe::kv::test
