// Unit tests of the C ABI helpers (include/babe_kv/abi.hpp): status / error
// mapping in both directions, struct_size rules, conversions and the host /
// plugin callback adapters (docs/plan.md 11.2-11.4, PL-15 for the host
// trampolines).
#include <gtest/gtest.h>

#include <babe_kv/abi.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

using namespace babe::kv::cabi;  // NOLINT(google-build-using-namespace)

constexpr std::array<errc, 13> all_errc = {errc::ok,
                                           errc::invalid_arg,
                                           errc::invalid_batch,
                                           errc::no_slot,
                                           errc::unsupported,
                                           errc::refused,
                                           errc::pending_update,
                                           errc::state_format,
                                           errc::state_mismatch,
                                           errc::io,
                                           errc::oom,
                                           errc::abi,
                                           errc::internal};

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

babe_kv_error fresh_error() {
  babe_kv_error e{};
  e.struct_size = sizeof(e);
  return e;
}

// ---------------------------------------------------------------------------
// status mapping

TEST(AbiStatus, ErrcRoundTripIsOneToOne) {
  std::vector<babe_kv_status> seen;
  for (const errc e : all_errc) {
    const babe_kv_status st = to_status(e);
    EXPECT_EQ(to_errc(st), e) << to_string(e);
    EXPECT_EQ(st == BABE_KV_OK, e == errc::ok);
    EXPECT_LE(st, 0);
    for (const babe_kv_status s : seen) {
      EXPECT_NE(s, st) << "two errc map to " << st;
    }
    seen.push_back(st);
  }
}

TEST(AbiStatus, PlanTableValues) {
  // plan 11.3: the status values of the sketch are fixed
  EXPECT_EQ(to_status(errc::invalid_arg), -1);
  EXPECT_EQ(to_status(errc::no_slot), -2);
  EXPECT_EQ(to_status(errc::unsupported), -3);
  EXPECT_EQ(to_status(errc::refused), -4);
  EXPECT_EQ(to_status(errc::oom), -5);
  EXPECT_EQ(to_status(errc::state_format), -6);
  EXPECT_EQ(to_status(errc::abi), -7);
  EXPECT_EQ(to_status(errc::internal), -8);
  EXPECT_EQ(to_status(errc::pending_update), -9);
}

TEST(AbiStatus, UnknownAndPositiveValues) {
  EXPECT_EQ(to_errc(-1000), errc::internal);
  EXPECT_EQ(to_errc(1), errc::ok);
  EXPECT_EQ(status_name(BABE_KV_E_PENDING), "E_PENDING");
  EXPECT_EQ(status_name(-1000), "E_UNKNOWN");
  EXPECT_EQ(status_name(BABE_KV_OK), "OK");
}

TEST(AbiStatus, SetErrorRespectsStructSize) {
  set_error(nullptr, BABE_KV_E_INVALID, "ignored");  // NULL is allowed
  babe_kv_error e = fresh_error();
  set_error(&e, BABE_KV_E_STATE, "bad state");
  EXPECT_EQ(e.code, BABE_KV_E_STATE);
  EXPECT_STREQ(e.message, "bad state");
  // truncation keeps a NUL
  const std::string long_msg(1000, 'x');
  set_error(&e, BABE_KV_E_IO, long_msg);
  EXPECT_EQ(std::strlen(e.message), sizeof(e.message) - 1);
  // a caller with a smaller struct (only 4 message bytes)
  babe_kv_error small{};
  std::memset(&small, 0x7f, sizeof(small));
  small.struct_size = offsetof(babe_kv_error, message) + 4;
  set_error(&small, BABE_KV_E_OOM, "abcdefgh");
  EXPECT_EQ(small.code, BABE_KV_E_OOM);
  EXPECT_STREQ(small.message, "abc");
  EXPECT_EQ(small.message[4], 0x7f);  // beyond struct_size: untouched
  // too small for code and message: nothing written
  babe_kv_error tiny{};
  tiny.struct_size = 4;
  tiny.code = 123;
  set_error(&tiny, BABE_KV_E_OOM, "x");
  EXPECT_EQ(tiny.code, 123);
}

TEST(AbiStatus, ExceptionsBecomeStatuses) {
  const auto run = [](const std::function<void()>& thrower, babe_kv_error& e) {
    return guarded(&e, [&]() -> babe_kv_status {
      thrower();
      return BABE_KV_OK;
    });
  };
  babe_kv_error e = fresh_error();
  EXPECT_EQ(run([] { throw std::bad_alloc(); }, e), BABE_KV_E_OOM);
  e = fresh_error();
  EXPECT_EQ(run([] { throw error(errc::pending_update, "shift pending"); }, e), BABE_KV_E_PENDING);
  EXPECT_STREQ(e.message, "shift pending");
  e = fresh_error();
  EXPECT_EQ(run([] { throw std::runtime_error("boom"); }, e), BABE_KV_E_INTERNAL);
  EXPECT_STREQ(e.message, "boom");
  e = fresh_error();
  EXPECT_EQ(run([] { throw 42; }, e), BABE_KV_E_INTERNAL);
  EXPECT_STREQ(e.message, "unknown exception");
  e = fresh_error();
  EXPECT_EQ(run([] { throw error(errc::ok, "bogus"); }, e), BABE_KV_E_INTERNAL);
  EXPECT_EQ(guarded(nullptr, []() -> babe_kv_status { throw std::logic_error("x"); }),
            BABE_KV_E_INTERNAL);
  EXPECT_EQ(run([] {}, e), BABE_KV_OK);
}

// ---------------------------------------------------------------------------
// struct_size rules

struct v2_ubatch {  // a "newer" sender: one field appended
  babe_kv_ubatch v1;
  uint64_t extra;
};

TEST(AbiStructSize, ReadStructChecksAndTruncates) {
  EXPECT_EQ(code_of([] {
              static_cast<void>(read_struct<babe_kv_io>(nullptr, BABE_KV_IO_V1_0_SIZE, "io"));
            }),
            errc::abi);
  babe_kv_io io{};
  io.struct_size = BABE_KV_IO_V1_0_SIZE - 1;
  EXPECT_EQ(code_of([&] { static_cast<void>(read_struct(&io, BABE_KV_IO_V1_0_SIZE, "io")); }),
            errc::abi);
  // a newer sender: only the known fields are read
  v2_ubatch big{};
  big.v1.struct_size = sizeof(v2_ubatch);
  big.v1.n_tokens = 7;
  big.extra = 99;
  const babe_kv_ubatch r = read_struct(&big.v1, BABE_KV_UBATCH_V1_0_SIZE, "ubatch");
  EXPECT_EQ(r.n_tokens, 7u);
  EXPECT_EQ(r.struct_size, sizeof(babe_kv_ubatch));
  // an older sender (simulated with a smaller minimum): the rest reads as 0
  babe_kv_tensor_view v{};
  std::memset(&v, 0xff, sizeof(v));
  v.struct_size = offsetof(babe_kv_tensor_view, data);
  const babe_kv_tensor_view t = read_struct(&v, 8, "view");
  EXPECT_EQ(t.dtype, 0xffffffffu);
  EXPECT_EQ(t.data, nullptr);
  EXPECT_EQ(t.ne[0], 0);
}

TEST(AbiStructSize, WriteOutHonoursTheCallerSize) {
  babe_kv_tensor_view value{};
  value.struct_size = sizeof(value);
  value.dtype = BABE_KV_DTYPE_F16;
  value.ne[0] = 5;
  // an old caller that knows only the first 16 bytes
  babe_kv_tensor_view out{};
  std::memset(&out, 0x5a, sizeof(out));
  out.struct_size = 16;
  write_out(&out, value);
  EXPECT_EQ(out.struct_size, 16u);
  EXPECT_EQ(out.dtype, static_cast<uint32_t>(BABE_KV_DTYPE_F16));
  EXPECT_EQ(out.ne[0], 0x5a5a5a5a5a5a5a5a);  // untouched
  // a newer caller with a larger struct: struct_size tells what was filled
  v2_ubatch big{};
  big.v1.struct_size = sizeof(v2_ubatch);
  big.extra = 77;
  babe_kv_ubatch u{};
  u.n_tokens = 3;
  write_out(&big.v1, u);
  EXPECT_EQ(big.v1.struct_size, sizeof(babe_kv_ubatch));
  EXPECT_EQ(big.v1.n_tokens, 3u);
  EXPECT_EQ(big.extra, 77u);
  write_out<babe_kv_ubatch>(nullptr, u);  // no-op
}

// ---------------------------------------------------------------------------
// conversions

TEST(AbiConvert, ModelSpecRoundTrip) {
  model_memory_spec s;
  s.arch = "gemma-ish";
  s.layers = {layer_spec{layer_kind::attn_full, 2, 32, 16, 0, 0, -1},
              layer_spec{layer_kind::attn_swa, 4, 8, 8, 0, 0, -1},
              layer_spec{layer_kind::recurrent, 0, 0, 0, 12, 34, -1},
              layer_spec{static_cast<layer_kind>(0x10005), 1, 2, 3, 4, 5, -1}};
  s.swa = swa_type::chunked;
  s.n_swa = 64;
  s.causal = false;
  s.alibi = true;
  s.rope = rope_spec{16, 2, 500000.0F, 0.5F};
  const c_model_spec c(s);
  EXPECT_EQ(c.get()->fingerprint, s.fingerprint());
  EXPECT_EQ(c.get()->n_layer, 4u);
  const model_memory_spec r = from_c(c.get());
  EXPECT_EQ(r.fingerprint(), s.fingerprint());
  EXPECT_EQ(r.arch, s.arch);
  ASSERT_TRUE(r.rope.has_value());
  EXPECT_EQ(r.rope.value_or(rope_spec{}).freq_base, 500000.0F);
  EXPECT_FALSE(r.causal);
  EXPECT_TRUE(r.alibi);
  // without RoPE
  s.rope.reset();
  EXPECT_FALSE(from_c(c_model_spec(s).get()).rope.has_value());
}

TEST(AbiConvert, ModelSpecStrideAndChecks) {
  // a sender with larger layer structs (stride 48)
  struct big_layer {
    babe_kv_layer_spec l;
    uint64_t extra[2];
  };
  std::array<big_layer, 2> layers{};
  for (uint32_t i = 0; i < 2; ++i) {
    layers[i].l.struct_size = sizeof(big_layer);
    layers[i].l.kind = BABE_KV_LAYER_ATTN_FULL;
    layers[i].l.n_head_kv = i + 1;
    layers[i].l.head_dim_k = 4;
    layers[i].l.head_dim_v = 4;
    layers[i].l.kv_reuse_from = -1;
  }
  babe_kv_model_spec c{};
  c.struct_size = sizeof(c);
  c.arch = nullptr;  // tolerated as ""
  c.n_layer = 2;
  c.layer_spec_size = sizeof(big_layer);
  c.layers = &layers[0].l;
  c.n_pos_per_token = 1;
  c.flags = BABE_KV_MODEL_CAUSAL;
  const model_memory_spec r = from_c(&c);
  ASSERT_EQ(r.layers.size(), 2u);
  EXPECT_EQ(r.layers[1].n_head_kv, 2u);
  EXPECT_EQ(r.arch, "");
  // stride below the v1.0 size, NULL layers, short struct, bad kind / swa
  c.layer_spec_size = 8;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&c)); }), errc::abi);
  c.layer_spec_size = sizeof(big_layer);
  c.layers = nullptr;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&c)); }), errc::abi);
  c.layers = &layers[0].l;
  c.struct_size = 16;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&c)); }), errc::abi);
  c.struct_size = sizeof(c);
  layers[0].l.kind = 7;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&c)); }), errc::invalid_arg);
  layers[0].l.kind = BABE_KV_LAYER_ATTN_FULL;
  c.swa_type = 9;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&c)); }), errc::invalid_arg);
}

TEST(AbiConvert, ParamsRoundTrip) {
  memory_params p;
  p.kv_size = 123;
  p.n_seq_max = 3;
  p.n_ubatch = 17;
  p.type_k = dtype::q8_0;
  p.type_v = dtype::f32;
  p.unified = true;
  p.v_trans = true;
  p.swa_full = true;
  p.require_contiguous = true;
  p.n_kv_pad = 256;
  p.rs_size = 5;
  p.impl = "not.passed";
  p.options = {{"acme.page", "16"}, {"acme.mode", "fast"}};
  const c_params c(p);
  EXPECT_EQ(c.get()->flags, BABE_KV_PARAM_UNIFIED | BABE_KV_PARAM_V_TRANS | BABE_KV_PARAM_SWA_FULL |
                                BABE_KV_PARAM_REQUIRE_CONTIG);
  const memory_params r = from_c(c.get());
  EXPECT_EQ(r.kv_size, 123u);
  EXPECT_EQ(r.n_seq_max, 3u);
  EXPECT_EQ(r.n_ubatch, 17u);
  EXPECT_EQ(r.type_k, dtype::q8_0);
  EXPECT_EQ(r.type_v, dtype::f32);
  EXPECT_TRUE(r.unified && r.v_trans && r.swa_full && r.require_contiguous);
  EXPECT_EQ(r.n_kv_pad, 256u);
  EXPECT_EQ(r.rs_size, 5u);
  EXPECT_EQ(r.options, p.options);
  EXPECT_TRUE(r.impl.empty());
  EXPECT_EQ(r.alloc, nullptr);

  babe_kv_params bad = *c.get();
  bad.option_size = 4;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&bad)); }), errc::abi);
  bad.option_size = sizeof(babe_kv_option);
  bad.options = nullptr;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&bad)); }), errc::abi);
  babe_kv_option null_key{sizeof(babe_kv_option), 0, nullptr, "v"};
  bad.options = &null_key;
  bad.n_options = 1;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&bad)); }), errc::abi);
}

TEST(AbiConvert, TensorViews) {
  std::array<float, 8> buf{};
  const tensor_view v = tensor_view::contiguous(buf.data(), dtype::f32, {4, 2, 1, 1});
  babe_kv_tensor_view c = to_c(v);
  EXPECT_EQ(c.buffer_kind, 0u);
  const tensor_view r = from_c(&c);
  EXPECT_EQ(r.data, buf.data());
  EXPECT_EQ(r.ne, v.ne);
  EXPECT_EQ(r.nb, v.nb);
  c.buffer_kind = 1;  // reserved (GPU): a v1 host rejects it (rule 9)
  EXPECT_EQ(from_c(&c).data, nullptr);
  c.buffer_kind = 0;
  c.dtype = 2;
  EXPECT_EQ(from_c(&c).data, nullptr);
  c.dtype = BABE_KV_DTYPE_F32;
  c.ne[1] = -1;
  EXPECT_EQ(from_c(&c).data, nullptr);
  c.ne[1] = 2;
  c.struct_size = 8;
  EXPECT_EQ(from_c(&c).data, nullptr);
  EXPECT_EQ(from_c(static_cast<const babe_kv_tensor_view*>(nullptr)).data, nullptr);
}

TEST(AbiConvert, UbatchRoundTripAndChecks) {
  batch_allocr balloc;
  batch_builder b;
  b.add(0, {0, 1}).add(1, {0, 1}, true).add(5, {2});
  balloc.init(b.view(), nullptr, 3, false);
  const ubatch u = balloc.split_simple(8);
  ASSERT_EQ(u.n_tokens, 3u);
  const babe_kv_ubatch c = to_c(u);
  EXPECT_EQ(c.n_seq_idx, static_cast<uint32_t>(BABE_KV_MAX_SEQ));
  const ubatch r = from_c(&c);
  EXPECT_EQ(r.n_tokens, u.n_tokens);
  EXPECT_EQ(r.n_seqs_unq, u.n_seqs_unq);
  EXPECT_EQ(r.pos.data(), u.pos.data());
  EXPECT_EQ(r.seq_id.data(), u.seq_id.data());
  EXPECT_EQ(r.seq_idx.size(), u.seq_idx.size());
  EXPECT_EQ(r.equal_seqs, u.equal_seqs);

  babe_kv_ubatch bad = c;
  bad.pos = nullptr;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&bad)); }), errc::invalid_batch);
  bad = c;
  bad.n_seqs = 2;  // n_seq_tokens * n_seqs != n_tokens
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&bad)); }), errc::invalid_batch);
  bad = c;
  bad.n_seq_idx = 4;
  EXPECT_EQ(code_of([&] { static_cast<void>(from_c(&bad)); }), errc::invalid_batch);
  // empty ubatch: no arrays needed
  babe_kv_ubatch empty{};
  empty.struct_size = sizeof(empty);
  EXPECT_TRUE(from_c(&empty).empty());
}

// ---------------------------------------------------------------------------
// host splitter and the forwarding allocator of the plugin side

TEST(AbiSplitter, HostTrampolinesRecordAndMapErrors) {
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 5, true);
  balloc.init(b.view(), nullptr, 1, false);
  host_splitter hs(balloc);
  const babe_kv_splitter* s = hs.get();
  EXPECT_EQ(s->n_tokens(s->self), 5u);
  babe_kv_ubatch out{};
  out.struct_size = sizeof(out);
  EXPECT_EQ(s->split_simple(s->self, 2, &out), 1);
  EXPECT_EQ(out.n_tokens, 2u);
  EXPECT_EQ(s->n_used(s->self), 2u);
  EXPECT_EQ(hs.ubatches().size(), 1u);
  // PL-15 (splitter): an exception of the allocator becomes a status
  EXPECT_EQ(s->split_simple(s->self, 0, &out), BABE_KV_E_INVALID);
  EXPECT_NE(hs.last_error().find("n_ubatch"), std::string::npos) << hs.last_error();
  EXPECT_EQ(s->split_equal(s->self, 1, 1, 1, &out), BABE_KV_E_INVALID);  // n_ubatch <= tail
  EXPECT_EQ(s->split_seq(s->self, 2, nullptr), BABE_KV_E_INVALID);
  EXPECT_EQ(s->split_seq(s->self, 8, &out), 1);
  EXPECT_EQ(s->split_simple(s->self, 8, &out), 0);
  EXPECT_EQ(hs.ubatches().size(), 2u);
  s->split_reset(s->self);
  EXPECT_TRUE(hs.ubatches().empty());
  EXPECT_EQ(s->n_used(s->self), 0u);
}

TEST(AbiSplitter, ForwardingAllocatorMatchesTheDirectSplit) {
  batch_allocr direct;
  batch_allocr host;
  batch_builder b;
  b.add_run(0, 0, 4).add_run(1, 0, 3).add(9, {2}, true);
  direct.init(b.view(), nullptr, 3, false);
  host.init(b.view(), nullptr, 3, false);
  host_splitter hs(host);
  c_split_source src(hs.get());
  batch_allocr fwd(src);
  EXPECT_EQ(fwd.n_tokens(), 8u);
  EXPECT_EQ(fwd.generation(), 0u);
  EXPECT_FALSE(fwd.epoch().tracking());
  EXPECT_EQ(fwd.seq_pos_min(0), -1);
  EXPECT_EQ(code_of([&] { fwd.init(b.view(), nullptr, 3, false); }), errc::unsupported);
  EXPECT_EQ(code_of([&] { static_cast<void>(fwd.ubatch_reserve(1, 1)); }), errc::unsupported);
  for (int round = 0; round < 2; ++round) {
    direct.split_reset();
    fwd.split_reset();
    std::vector<ubatch> got;
    while (true) {
      const ubatch d = round == 0 ? direct.split_equal(2, false) : direct.split_seq(3);
      const ubatch f = round == 0 ? fwd.split_equal(2, false) : fwd.split_seq(3);
      ASSERT_EQ(d.n_tokens, f.n_tokens);
      if (d.n_tokens == 0) {
        break;
      }
      EXPECT_EQ(std::vector<pos_t>(d.pos.begin(), d.pos.end()),
                std::vector<pos_t>(f.pos.begin(), f.pos.end()));
      EXPECT_EQ(d.n_seqs, f.n_seqs);
      EXPECT_EQ(d.n_seq_tokens, f.n_seq_tokens);
      got.push_back(f);
    }
    EXPECT_EQ(fwd.n_used(), direct.n_used());
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_EQ(src.index_of(got[i]), static_cast<int32_t>(i));
    }
    EXPECT_EQ(src.index_of(ubatch{}), -1);
  }
  // the split argument checks of batch_allocr still apply before forwarding
  EXPECT_EQ(code_of([&] { static_cast<void>(fwd.split_simple(0)); }), errc::invalid_arg);
}

TEST(AbiSplitter, HostFailureSurfacesWithTheHostCode) {
  babe_kv_splitter s{};
  s.struct_size = sizeof(s);
  s.split_reset = [](void*) {};
  s.split_simple = [](void*, uint32_t, babe_kv_ubatch*) -> int32_t { return BABE_KV_E_STATE; };
  s.split_equal = [](void*, uint32_t, uint32_t, uint32_t, babe_kv_ubatch*) -> int32_t {
    return -77;  // unknown negative value
  };
  s.split_seq = [](void*, uint32_t, babe_kv_ubatch*) -> int32_t { return BABE_KV_E_OOM; };
  s.n_tokens = [](void*) -> uint32_t { return 3; };
  s.n_used = [](void*) -> uint32_t { return 0; };
  c_split_source src(&s);
  batch_allocr fwd(src);
  EXPECT_EQ(code_of([&] { static_cast<void>(fwd.split_simple(1)); }), errc::state_format);
  EXPECT_EQ(code_of([&] { static_cast<void>(fwd.split_equal(1, true)); }), errc::internal);
  EXPECT_EQ(code_of([&] { static_cast<void>(fwd.split_seq(1)); }), errc::oom);
  EXPECT_EQ(fwd.n_tokens(), 3u);
}

TEST(AbiSplitter, ShortOrIncompleteSplitterIsRejected) {
  babe_kv_splitter s{};
  s.struct_size = 8;
  EXPECT_EQ(code_of([&] { c_split_source src(&s); }), errc::abi);
  s.struct_size = sizeof(s);
  EXPECT_EQ(code_of([&] { c_split_source src(&s); }), errc::abi);  // NULL callbacks
  EXPECT_EQ(code_of([&] { c_split_source src(nullptr); }), errc::abi);
}

// ---------------------------------------------------------------------------
// io and shift adapters

class throwing_writer final : public io_write_i {
 public:
  void write(const void* /*src*/, size_t /*n*/) override { throw error(errc::io, "disk full"); }
  [[nodiscard]] size_t n_bytes() const override { return 0; }
};

TEST(AbiIo, RoundTripThroughBothSides) {
  buffer_writer sink;
  const host_io_writer hw(sink);
  c_io_writer w(hw.get());
  const std::array<uint8_t, 5> data = {1, 2, 3, 4, 5};
  w.write(data.data(), data.size());
  w.write(data.data(), 2);
  EXPECT_EQ(w.n_bytes(), 7u);
  ASSERT_EQ(sink.n_bytes(), 7u);
  EXPECT_EQ(hw.get()->read(hw.get()->user, nullptr, 0), BABE_KV_E_UNSUPPORTED);

  buffer_reader src(sink.data());
  const host_io_reader hr(src);
  c_io_reader r(hr.get());
  std::array<uint8_t, 7> back{};
  r.read_to(back.data(), back.size());
  EXPECT_EQ(back[4], 5);
  EXPECT_EQ(back[6], 2);
  EXPECT_EQ(r.n_bytes(), 7u);
  // reading past the end: the host's io_read_i throws, the plugin side gets
  // the status and throws error(io) again
  EXPECT_EQ(code_of([&] { r.read_to(back.data(), 1); }), errc::io);
  EXPECT_FALSE(hr.last_error().empty());
  EXPECT_EQ(hr.get()->write(hr.get()->user, data.data(), 1), BABE_KV_E_UNSUPPORTED);
}

TEST(AbiIo, HostCallbackThrows) {  // PL-15 (io)
  throwing_writer bad;
  const host_io_writer hw(bad);
  EXPECT_EQ(hw.get()->write(hw.get()->user, "x", 1), BABE_KV_E_IO);
  EXPECT_EQ(hw.last_error(), "disk full");
  c_io_writer w(hw.get());
  EXPECT_EQ(code_of([&] { w.write("x", 1); }), errc::io);
  EXPECT_EQ(hw.get()->write(hw.get()->user, nullptr, 3), BABE_KV_E_INVALID);
  babe_kv_io no_write{};
  no_write.struct_size = sizeof(no_write);
  EXPECT_EQ(code_of([&] { c_io_writer x(&no_write); }), errc::abi);
  EXPECT_EQ(code_of([&] { c_io_reader x(&no_write); }), errc::abi);
}

TEST(AbiShift, AdapterPassesArgumentsAndMapsExceptions) {  // PL-15 (shift)
  int calls = 0;
  int32_t got_il = -1;
  uint32_t got_stream = 9;
  std::vector<pos_t> got_delta;
  rope_spec got_rope;
  const shift_fn fn = [&](int32_t il, uint32_t stream, tensor_view k, std::span<const pos_t> delta,
                          const rope_spec& rope) {
    ++calls;
    got_il = il;
    got_stream = stream;
    got_delta.assign(delta.begin(), delta.end());
    got_rope = rope;
    static_cast<float*>(k.data)[0] = 42.0F;
  };
  const host_shift hs(fn, rope_spec{8, 2, 1000.0F, 1.0F});
  const shift_fn back = make_shift_fn(hs.get());
  std::array<float, 4> k{};
  const std::array<pos_t, 2> delta = {3, -1};
  back(5, 1, tensor_view::contiguous(k.data(), dtype::f32, {2, 2, 1, 1}), delta,
       rope_spec{});  // the plugin's rope is ignored: the host passes its own
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(got_il, 5);
  EXPECT_EQ(got_stream, 1u);
  EXPECT_EQ(got_delta, (std::vector<pos_t>{3, -1}));
  EXPECT_EQ(got_rope.n_rot, 8);
  EXPECT_EQ(k[0], 42.0F);

  const host_shift bad([](int32_t, uint32_t, tensor_view, std::span<const pos_t>,
                          const rope_spec&) { throw std::runtime_error("rotate failed"); },
                       rope_spec{});
  const shift_fn bad_back = make_shift_fn(bad.get());
  EXPECT_EQ(code_of([&] {
              bad_back(0, 0, tensor_view::contiguous(k.data(), dtype::f32, {2, 2, 1, 1}), delta,
                       rope_spec{});
            }),
            errc::internal);
  EXPECT_EQ(bad.last_error(), "rotate failed");
  // invalid view from the plugin
  babe_kv_tensor_view v{};
  v.struct_size = sizeof(v);
  EXPECT_EQ(hs.get()->shift_k(hs.get()->user, 0, 0, &v, delta.data(), 2), BABE_KV_E_INVALID);
  babe_kv_shift_cb none{};
  none.struct_size = sizeof(none);
  EXPECT_EQ(code_of([&] { static_cast<void>(make_shift_fn(&none)); }), errc::abi);
}

// ---------------------------------------------------------------------------
// host API

TEST(AbiHostApi, VersionLogAndAllocation) {
  const babe_kv_host_api* h = host_api();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(h->struct_size, sizeof(babe_kv_host_api));
  EXPECT_EQ(h->abi_major, static_cast<uint32_t>(BABE_KV_ABI_MAJOR));
  EXPECT_EQ(h->abi_minor, static_cast<uint32_t>(BABE_KV_ABI_MINOR));
  EXPECT_EQ(host_api(), h);  // a static object

  std::vector<std::pair<log_level, std::string>> lines;
  set_log_callback([&](log_level l, std::string_view m) { lines.emplace_back(l, m); });
  h->log(h->log_user, BABE_KV_LOG_WARN, "from plugin");
  h->log(h->log_user, 99, "clamped");
  h->log(h->log_user, BABE_KV_LOG_INFO, nullptr);
  set_log_callback({});
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_EQ(lines[0].first, log_level::warn);
  EXPECT_EQ(lines[0].second, "from plugin");
  EXPECT_EQ(lines[1].first, log_level::error);

  void* p = h->alloc(h->alloc_user, 1000, 128);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % 128, 0u);
  const auto* bytes = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < 1000; ++i) {
    ASSERT_EQ(bytes[i], 0);
  }
  h->free(h->alloc_user, p, 1000);
  h->free(h->alloc_user, nullptr, 0);
  // PL-15 (alloc): failures are NULL, never an exception
  EXPECT_EQ(h->alloc(h->alloc_user, uint64_t{1} << 62, 64), nullptr);
  EXPECT_EQ(h->alloc(h->alloc_user, 64, 3), nullptr);  // bad alignment
  // absurd alignments from a plugin: NULL, not an abort or a wrapped size
  EXPECT_EQ(h->alloc(h->alloc_user, 16, uint64_t{1} << 62), nullptr);
  EXPECT_EQ(h->alloc(h->alloc_user, 16, uint64_t{1} << 63), nullptr);
  EXPECT_EQ(h->alloc(h->alloc_user, 16, uint64_t{max_alignment} * 2), nullptr);
}

TEST(AbiHostApi, ThrowingLogSinkDoesNotEscape) {  // PL-15 (log)
  set_log_callback([](log_level, std::string_view) { throw std::runtime_error("sink broken"); });
  host_api()->log(nullptr, BABE_KV_LOG_ERROR, "message");
  log(log_level::error, "direct");
  set_log_callback({});
  SUCCEED();
}

// A struct of a hypothetical newer minor version: v1.0 ends after `a`.
struct grown_struct {
  uint32_t struct_size;
  uint32_t a;
  uint64_t appended;  // a 1.1 field
};

TEST(AbiStructSize, ReadPrefixReadsOnlyUpToTheSendersStructSize) {  // PL-16
  // an older sender: exactly the v1.0 bytes in an allocation of that size
  // (ASan reports any read past them), followed by garbage in a larger
  // buffer for the non-sanitized builds
  const auto old_sender = std::make_unique<uint32_t[]>(2);
  old_sender[0] = 8;
  old_sender[1] = 7;
  grown_struct out{};
  ASSERT_TRUE(read_prefix(reinterpret_cast<const grown_struct*>(old_sender.get()), 8, out));
  EXPECT_EQ(out.struct_size, 8u);  // the sender's size is kept
  EXPECT_EQ(out.a, 7u);
  EXPECT_EQ(out.appended, 0u);
  alignas(grown_struct) unsigned char buf[sizeof(grown_struct)];
  std::memset(buf, 0xFF, sizeof(buf));
  const uint32_t eight = 8;
  std::memcpy(buf, &eight, sizeof(eight));
  ASSERT_TRUE(read_prefix(reinterpret_cast<const grown_struct*>(buf), 8, out));
  EXPECT_EQ(out.appended, 0u);  // garbage past the sender's struct is not read
  // a newer sender: the known prefix only
  grown_struct full{sizeof(grown_struct), 1, 2};
  ASSERT_TRUE(read_prefix(&full, 8, out));
  EXPECT_EQ(out.appended, 2u);
  // too short or NULL: false, zeroed
  full.struct_size = 4;
  EXPECT_FALSE(read_prefix(&full, 8, out));
  EXPECT_EQ(out.a, 0u);
  EXPECT_FALSE(read_prefix(static_cast<const grown_struct*>(nullptr), 8, out));
}

TEST(AbiHostApi, HostAllocatorOfThePluginSide) {
  host_allocator a(host_api());
  void* p = a.allocate(256, 64);
  EXPECT_TRUE(a.returns_zeroed());
  a.release(p, 256);
  EXPECT_EQ(code_of([&] { static_cast<void>(a.allocate(size_t{1} << 62, 64)); }), errc::oom);
  EXPECT_EQ(code_of([&] { static_cast<void>(a.allocate(16, 3)); }), errc::invalid_arg);
  // a host without an allocator (or a short struct, PL-16): the default
  babe_kv_host_api short_host{};
  short_host.struct_size = 12;
  host_allocator d(&short_host);
  void* q = d.allocate(64, 64);
  d.release(q, 64);
  host_allocator n(nullptr);
  void* r = n.allocate(64, 64);
  n.release(r, 64);
}

}  // namespace
}  // namespace babe::kv::test
