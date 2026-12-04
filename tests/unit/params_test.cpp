// Unit tests of memory_params::validate (docs/plan.md 10.1, 13.2).
#include <gtest/gtest.h>

#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <limits>
#include <string>

namespace babe::kv {
namespace {

template <class F>
errc thrown(const F& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

errc validate(const memory_params& p, const model_memory_spec& s) {
  return thrown([&] { p.validate(s); });
}

model_memory_spec board() {
  return model_memory_spec::transformer(32, 8, 128);
}

TEST(ParamsValidate, DefaultsAreValid) {
  const memory_params p;
  EXPECT_EQ(p.kv_size, 4096U);
  EXPECT_EQ(p.n_seq_max, 1U);
  EXPECT_EQ(p.n_ubatch, 512U);
  EXPECT_EQ(p.type_k, dtype::f16);
  EXPECT_EQ(p.type_v, dtype::f16);
  EXPECT_FALSE(p.unified);
  EXPECT_FALSE(p.v_trans);
  EXPECT_FALSE(p.swa_full);
  EXPECT_FALSE(p.require_contiguous);
  EXPECT_EQ(p.n_kv_pad, 1U);
  EXPECT_EQ(p.rs_size, 0U);
  EXPECT_TRUE(p.impl.empty());
  EXPECT_TRUE(p.options.empty());
  EXPECT_EQ(p.alloc, nullptr);
  EXPECT_EQ(validate(p, board()), errc::ok);
}

TEST(ParamsValidate, Streams) {
  memory_params p;
  p.n_seq_max = 4;
  EXPECT_EQ(p.n_stream(), 4U);
  p.unified = true;
  EXPECT_EQ(p.n_stream(), 1U);
  EXPECT_EQ(p.rs_cells(), 4U);
  p.rs_size = 6;
  EXPECT_EQ(p.rs_cells(), 6U);
  p.n_seq_max = 1;
  p.rs_size = 0;
  EXPECT_EQ(p.rs_cells(), 1U);
}

TEST(ParamsValidate, NSeqMax) {
  memory_params p;
  p.n_seq_max = 0;
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p.n_seq_max = max_seq + 1;
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p.n_seq_max = max_seq;
  EXPECT_EQ(validate(p, board()), errc::ok);
}

TEST(ParamsValidate, Sizes) {
  memory_params p;
  p.kv_size = 0;
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p = {};
  p.n_ubatch = 0;
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p = {};
  p.n_kv_pad = 0;
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p = {};
  p.kv_size = 1;
  p.n_ubatch = 1;
  p.n_kv_pad = 256;
  EXPECT_EQ(validate(p, board()), errc::ok);
}

TEST(ParamsValidate, RsSize) {
  memory_params p;
  p.n_seq_max = 4;
  p.rs_size = 3;
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p.rs_size = 4;
  EXPECT_EQ(validate(p, board()), errc::ok);
  p.rs_size = 0;
  EXPECT_EQ(validate(p, board()), errc::ok);
}

TEST(ParamsValidate, DtypeValues) {
  memory_params p;
  p.type_k = static_cast<dtype>(2);
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p = {};
  p.type_v = static_cast<dtype>(99);
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
}

TEST(ParamsValidate, Q8_0NeedsHeadDimMultipleOf32) {
  memory_params p;
  p.type_k = dtype::q8_0;
  EXPECT_EQ(validate(p, model_memory_spec::transformer(2, 8, 128)), errc::ok);
  EXPECT_EQ(validate(p, model_memory_spec::transformer(2, 8, 48)), errc::invalid_arg);
  // n_embd_k_gqa = 2 x 16 = 32 satisfies the plan's n_embd rule, but q8_0
  // blocks would straddle heads (S-14)
  EXPECT_EQ(validate(p, model_memory_spec::transformer(2, 2, 16)), errc::invalid_arg);
  p = {};
  p.type_v = dtype::q8_0;
  auto s = model_memory_spec::transformer(2, 8, 128);
  s.layers[1].head_dim_v = 80;
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  p.type_v = dtype::f16;
  EXPECT_EQ(validate(p, s), errc::ok);
}

TEST(ParamsValidate, QuantizedVForbidsVTrans) {
  memory_params p;
  p.type_v = dtype::q8_0;
  p.v_trans = true;
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p.v_trans = false;
  EXPECT_EQ(validate(p, board()), errc::ok);
  p.type_v = dtype::f16;
  p.v_trans = true;
  EXPECT_EQ(validate(p, board()), errc::ok);
  p.type_k = dtype::q8_0;  // only V matters
  EXPECT_EQ(validate(p, board()), errc::ok);
}

TEST(ParamsValidate, ReservedFeaturesAreUnsupported) {
  const memory_params p;
  auto s = board();
  s.n_pos_per_token = 3;  // M-RoPE
  EXPECT_EQ(validate(p, s), errc::unsupported);
  s.n_pos_per_token = 0;
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s = board();
  s.layers[5].kv_reuse_from = 2;  // layer sharing
  EXPECT_EQ(validate(p, s), errc::unsupported);
}

TEST(ParamsValidate, SpecShape) {
  const memory_params p;
  model_memory_spec empty;
  EXPECT_EQ(validate(p, empty), errc::invalid_arg);
  auto s = board();
  s.layers[0].n_head_kv = 0;
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s = board();
  s.layers[0].head_dim_v = 0;
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s = board();
  s.layers[0].kind = static_cast<layer_kind>(5);
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s = board();
  s.layers[0].n_head_kv = 1U << 20;
  s.layers[0].head_dim_k = 1U << 20;
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  // recurrent and vendor layers need no attention shape
  s = board();
  s.layers[0] = layer_spec{};
  s.layers[0].kind = layer_kind::recurrent;
  EXPECT_EQ(validate(p, s), errc::ok);
  s.layers[1] = layer_spec{};
  s.layers[1].kind = layer_kind::vendor_begin;
  EXPECT_EQ(validate(p, s), errc::ok);
}

TEST(ParamsValidate, SwaLayersNeedAWindow) {
  const memory_params p;
  auto s = board();
  s.layers[1].kind = layer_kind::attn_swa;
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s.swa = swa_type::standard;
  EXPECT_EQ(validate(p, s), errc::invalid_arg);  // n_swa == 0
  s.n_swa = 4096;
  EXPECT_EQ(validate(p, s), errc::ok);
  s.swa = static_cast<swa_type>(4);
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
}

TEST(ParamsValidate, Rope) {
  const memory_params p;
  auto s = board();
  s.rope = rope_spec{128, 0, 10000.0f, 1.0f};
  EXPECT_EQ(validate(p, s), errc::ok);
  s.rope->mode = 2;  // NEOX
  EXPECT_EQ(validate(p, s), errc::ok);
  s.rope->mode = 8;  // M-RoPE
  EXPECT_EQ(validate(p, s), errc::unsupported);
  s.rope = rope_spec{0, 0, 10000.0f, 1.0f};
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s.rope = rope_spec{-2, 0, 10000.0f, 1.0f};
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s.rope = rope_spec{63, 0, 10000.0f, 1.0f};
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s.rope = rope_spec{130, 0, 10000.0f, 1.0f};  // > head_dim_k
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s.rope = rope_spec{64, 0, 0.0f, 1.0f};
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
  s.rope = rope_spec{64, 0, 10000.0f, std::numeric_limits<float>::infinity()};
  EXPECT_EQ(validate(p, s), errc::invalid_arg);
}

TEST(ParamsValidate, OptionKeysNeedAPrefix) {
  memory_params p;
  p.options["acme.page_size"] = "16";
  EXPECT_EQ(validate(p, board()), errc::ok);
  p.options["page_size"] = "16";
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p.options.erase("page_size");
  p.options[".x"] = "1";
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
  p.options.erase(".x");
  p.options["acme."] = "1";
  EXPECT_EQ(validate(p, board()), errc::invalid_arg);
}

TEST(ParamsValidate, CheckKnownOptions) {
  option_bag o{{"acme.page_size", "16"}, {"acme.mode", "x"}, {"other.foo", "1"}};
  EXPECT_EQ(thrown([&] { check_known_options(o, "acme", {"page_size", "mode"}); }), errc::ok);
  EXPECT_EQ(thrown([&] { check_known_options(o, "acme", {"page_size"}); }), errc::invalid_arg);
  o["acme.pagesize"] = "typo";
  EXPECT_EQ(thrown([&] { check_known_options(o, "acme", {"page_size", "mode"}); }),
            errc::invalid_arg);
  // a prefix that is only a prefix of another prefix does not match
  option_bag o2{{"acmex.foo", "1"}};
  EXPECT_EQ(thrown([&] { check_known_options(o2, "acme", {}); }), errc::ok);
}

}  // namespace
}  // namespace babe::kv
