// Unit tests of model_memory_spec (docs/plan.md 4.3).
#include <gtest/gtest.h>

#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>

#include <bit>
#include <cstdint>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <vector>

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

layer_spec attn(layer_kind k = layer_kind::attn_full, uint32_t n_head_kv = 8,
                uint32_t head_dim = 128) {
  layer_spec l;
  l.kind = k;
  l.n_head_kv = n_head_kv;
  l.head_dim_k = head_dim;
  l.head_dim_v = head_dim;
  return l;
}

layer_spec recr(uint32_t n_embd_r = 96, uint32_t n_embd_s = 512) {
  layer_spec l;
  l.kind = layer_kind::recurrent;
  l.n_embd_r = n_embd_r;
  l.n_embd_s = n_embd_s;
  return l;
}

layer_spec with_kind(layer_kind k) {
  layer_spec l;
  l.kind = k;
  return l;
}

model_memory_spec spec_of(std::vector<layer_spec> layers) {
  model_memory_spec s;
  s.arch = "test";
  s.layers = std::move(layers);
  s.swa = swa_type::standard;
  s.n_swa = 4;
  return s;
}

// ---------------------------------------------------------------- classify

TEST(ModelSpecClassify, Rule1VendorKindIsCustom) {
  const auto vendor = static_cast<layer_kind>(0x10000);
  const auto vendor2 = static_cast<layer_kind>(0xABCDE);
  EXPECT_EQ(spec_of({with_kind(vendor)}).classify(), memory_kind::custom);
  // rule 1 wins over every mixture
  EXPECT_EQ(spec_of({attn(), recr(), with_kind(vendor2)}).classify(), memory_kind::custom);
  EXPECT_EQ(spec_of({attn(), attn(layer_kind::attn_swa), with_kind(vendor)}).classify(),
            memory_kind::custom);
}

TEST(ModelSpecClassify, Rule2AttentionAndRecurrentIsHybrid) {
  EXPECT_EQ(spec_of({attn(), recr()}).classify(), memory_kind::hybrid);
  EXPECT_EQ(spec_of({recr(), attn(layer_kind::attn_swa)}).classify(), memory_kind::hybrid);
  EXPECT_EQ(spec_of({attn(), attn(layer_kind::attn_swa), recr()}).classify(), memory_kind::hybrid);
}

TEST(ModelSpecClassify, Rule3OnlyRecurrent) {
  EXPECT_EQ(spec_of({recr(), recr()}).classify(), memory_kind::recurrent);
  EXPECT_EQ(spec_of({recr(), with_kind(layer_kind::none)}).classify(), memory_kind::recurrent);
}

TEST(ModelSpecClassify, Rule4MixedFullAndSwa) {
  EXPECT_EQ(spec_of({attn(), attn(layer_kind::attn_swa)}).classify(), memory_kind::attention_swa);
}

TEST(ModelSpecClassify, Rule5Attention) {
  EXPECT_EQ(model_memory_spec::transformer(32, 8, 128).classify(), memory_kind::attention);
  EXPECT_EQ(spec_of({attn(), with_kind(layer_kind::none)}).classify(), memory_kind::attention);
}

TEST(ModelSpecClassify, PureSwaIsAttention) {
  // a single kv_cache with an SWA mask instead of iSWA with an empty base (S-13)
  EXPECT_EQ(spec_of({attn(layer_kind::attn_swa), attn(layer_kind::attn_swa)}).classify(),
            memory_kind::attention);
}

TEST(ModelSpecClassify, NoMemoryLayersIsAttention) {
  EXPECT_EQ(spec_of({}).classify(), memory_kind::attention);
  EXPECT_EQ(spec_of({with_kind(layer_kind::none)}).classify(), memory_kind::attention);
}

TEST(ModelSpecClassify, InvalidKindThrows) {
  EXPECT_EQ(thrown([] { (void)spec_of({with_kind(static_cast<layer_kind>(4))}).classify(); }),
            errc::invalid_arg);
  EXPECT_EQ(thrown([] { (void)spec_of({with_kind(static_cast<layer_kind>(0xFFFF))}).classify(); }),
            errc::invalid_arg);
}

TEST(ModelSpec, KindHelpersAndNames) {
  EXPECT_TRUE(is_vendor(layer_kind::vendor_begin));
  EXPECT_FALSE(is_vendor(layer_kind::recurrent));
  EXPECT_TRUE(is_attention(layer_kind::attn_swa));
  EXPECT_FALSE(is_attention(layer_kind::recurrent));
  EXPECT_FALSE(is_valid(static_cast<layer_kind>(7)));
  EXPECT_TRUE(is_valid(static_cast<layer_kind>(0x10007)));
  EXPECT_EQ(to_string(layer_kind::attn_swa), "attn_swa");
  EXPECT_EQ(to_string(static_cast<layer_kind>(0x10001)), "vendor");
  EXPECT_EQ(to_string(static_cast<layer_kind>(9)), "unknown");
  EXPECT_EQ(to_string(swa_type::chunked), "chunked");
  EXPECT_EQ(to_string(memory_kind::attention_swa), "attention_swa");
  EXPECT_EQ(to_string(static_cast<memory_kind>(99)), "unknown");
}

// ---------------------------------------------------------------- shapes

TEST(ModelSpec, TransformerFactory) {
  const auto s = model_memory_spec::transformer(32, 8, 128);
  EXPECT_EQ(s.arch, "transformer");
  ASSERT_EQ(s.layers.size(), 32U);
  for (const auto& l : s.layers) {
    EXPECT_EQ(l.kind, layer_kind::attn_full);
    EXPECT_EQ(l.n_head_kv, 8U);
    EXPECT_EQ(l.head_dim_k, 128U);
    EXPECT_EQ(l.head_dim_v, 128U);
    EXPECT_EQ(l.kv_reuse_from, -1);
  }
  EXPECT_EQ(s.swa, swa_type::none);
  EXPECT_EQ(s.n_pos_per_token, 1U);
  EXPECT_TRUE(s.causal);
  EXPECT_FALSE(s.alibi);
  EXPECT_FALSE(s.rope.has_value());
  EXPECT_EQ(s.n_embd_k_gqa(0), 1024U);  // board: 8 x 128
  EXPECT_EQ(s.n_embd_v_gqa(31), 1024U);
}

TEST(ModelSpec, NEmbdPerLayer) {
  auto l = attn(layer_kind::attn_full, 4, 64);
  l.head_dim_v = 32;
  const auto s = spec_of({attn(), l});
  EXPECT_EQ(s.n_embd_k_gqa(1), 256U);
  EXPECT_EQ(s.n_embd_v_gqa(1), 128U);
  EXPECT_EQ(thrown([&] { (void)s.n_embd_k_gqa(2); }), errc::invalid_arg);
  EXPECT_EQ(thrown([&] { (void)s.n_embd_v_gqa(-1); }), errc::invalid_arg);
  const auto big = spec_of({attn(layer_kind::attn_full, 1U << 20, 1U << 20)});
  EXPECT_EQ(thrown([&] { (void)big.n_embd_k_gqa(0); }), errc::invalid_arg);
}

// ---------------------------------------------------------------- fingerprint

// Independent re-implementation of the encoding documented in
// docs/state-format.md ("Model fingerprint").
uint64_t reference_fingerprint(const model_memory_spec& s) {
  std::vector<uint8_t> b;
  auto put = [&](uint64_t v, int n) {
    for (int i = 0; i < n; ++i) {
      b.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
  };
  for (const char c : std::string("babe_kv.model_memory_spec.v1")) {
    b.push_back(static_cast<uint8_t>(c));
  }
  put(s.arch.size(), 8);
  for (const char c : s.arch) {
    b.push_back(static_cast<uint8_t>(c));
  }
  put(s.layers.size(), 8);
  for (const auto& l : s.layers) {
    put(static_cast<uint32_t>(l.kind), 4);
    put(l.n_head_kv, 4);
    put(l.head_dim_k, 4);
    put(l.head_dim_v, 4);
    put(l.n_embd_r, 4);
    put(l.n_embd_s, 4);
    put(static_cast<uint32_t>(l.kv_reuse_from), 4);
  }
  put(static_cast<uint32_t>(s.swa), 4);
  put(s.n_swa, 4);
  put(s.n_pos_per_token, 4);
  put(s.causal ? 1 : 0, 1);
  put(s.alibi ? 1 : 0, 1);
  put(s.rope ? 1 : 0, 1);
  if (s.rope) {
    put(static_cast<uint32_t>(s.rope->n_rot), 4);
    put(static_cast<uint32_t>(s.rope->mode), 4);
    put(std::bit_cast<uint32_t>(s.rope->freq_base), 4);
    put(std::bit_cast<uint32_t>(s.rope->freq_scale), 4);
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (const uint8_t c : b) {
    h ^= c;
    h *= 0x100000001b3ULL;
  }
  return h;
}

model_memory_spec board_spec() {
  auto s = model_memory_spec::transformer(32, 8, 128);
  s.rope = rope_spec{128, 0, 10000.0f, 1.0f};
  return s;
}

TEST(ModelSpecFingerprint, StableValues) {
  // Literal values pin the format: changing them breaks saved states.
  // Computed with an independent Python implementation of the documented
  // encoding (FNV-1a 64).
  EXPECT_EQ(model_memory_spec{}.fingerprint(), 0xafe7ee364d79194dULL);
  EXPECT_EQ(model_memory_spec::transformer(32, 8, 128).fingerprint(), 0xfbf96119294a2c65ULL);
  EXPECT_EQ(board_spec().fingerprint(), 0xed7b5265bc9c1259ULL);
}

TEST(ModelSpecFingerprint, MatchesTheDocumentedEncoding) {
  std::vector<model_memory_spec> specs{model_memory_spec{}, board_spec(),
                                       spec_of({attn(), recr(), attn(layer_kind::attn_swa)})};
  specs.back().alibi = true;
  specs.back().causal = false;
  for (const auto& s : specs) {
    EXPECT_EQ(s.fingerprint(), reference_fingerprint(s));
  }
}

TEST(ModelSpecFingerprint, EveryFieldChangesTheValue) {
  const model_memory_spec base = board_spec();
  std::vector<std::function<void(model_memory_spec&)>> edits{
      [](auto& s) { s.arch = "llama"; },
      [](auto& s) { s.layers.pop_back(); },
      [](auto& s) { s.layers[3].kind = layer_kind::attn_swa; },
      [](auto& s) { s.layers[3].n_head_kv = 4; },
      [](auto& s) { s.layers[3].head_dim_k = 64; },
      [](auto& s) { s.layers[3].head_dim_v = 64; },
      [](auto& s) { s.layers[3].n_embd_r = 1; },
      [](auto& s) { s.layers[3].n_embd_s = 1; },
      [](auto& s) { s.layers[3].kv_reuse_from = 0; },
      [](auto& s) { s.swa = swa_type::chunked; },
      [](auto& s) { s.n_swa = 1; },
      [](auto& s) { s.n_pos_per_token = 2; },
      [](auto& s) { s.causal = false; },
      [](auto& s) { s.alibi = true; },
      [](auto& s) { s.rope.reset(); },
      [](auto& s) { s.rope->n_rot = 64; },
      [](auto& s) { s.rope->mode = 2; },
      [](auto& s) { s.rope->freq_base = 500000.0f; },
      [](auto& s) { s.rope->freq_scale = 0.5f; },
      // same bytes in a different field split must differ too
      [](auto& s) {
        s.arch = "transforme";
        s.layers.clear();
      },
  };
  std::set<uint64_t> seen{base.fingerprint()};
  for (size_t i = 0; i < edits.size(); ++i) {
    model_memory_spec s = base;
    edits[i](s);
    EXPECT_TRUE(seen.insert(s.fingerprint()).second) << "edit " << i;
  }
  // identical specs give identical values
  EXPECT_EQ(board_spec().fingerprint(), base.fingerprint());
}

// ---------------------------------------------------------------- estimate_bytes

memory_params board_params() {
  memory_params p;
  p.n_seq_max = 2;
  p.type_k = dtype::f16;
  p.type_v = dtype::f16;
  return p;
}

TEST(ModelSpecEstimate, BoardSizes) {
  const auto spec = model_memory_spec::transformer(32, 8, 128);
  memory_params p = board_params();
  // G-01a numbers: unified, 4096 cells -> 131072 B per token, 512 MiB
  p.unified = true;
  p.kv_size = 4096;
  EXPECT_EQ(spec.estimate_bytes(p), 536870912U);
  p.kv_size = 1;
  EXPECT_EQ(spec.estimate_bytes(p), 131072U);
  // G-01b numbers: non-unified, 2048 cells per stream
  p.unified = false;
  p.kv_size = 2048;
  EXPECT_EQ(spec.estimate_bytes(p), 2U * 268435456U);
  // G-01c numbers: 2 streams x 4096 cells
  p.kv_size = 4096;
  EXPECT_EQ(spec.estimate_bytes(p), 1073741824U);
  // G-02 numbers: q8_0 and f32, unified 4096
  p.unified = true;
  p.type_k = p.type_v = dtype::q8_0;
  EXPECT_EQ(spec.estimate_bytes(p), 285212672U);
  p.type_k = p.type_v = dtype::f32;
  EXPECT_EQ(spec.estimate_bytes(p), 1073741824U);
  // mixed K/V types
  p.type_k = dtype::f32;
  p.type_v = dtype::f16;
  EXPECT_EQ(spec.estimate_bytes(p), 32U * 4096U * (4096U + 2048U));
}

// S-30: babe pads by n_kv_pad before the min; llama.cpp pads by 256 after
// it. Equal for n_kv_pad 256 and kv_size % 256 == 0.
TEST(ModelSpecEstimate, IswaSwaSizeMatchesLlamaWithPad256) {
  auto spec = spec_of({attn(layer_kind::attn_full, 1, 32), attn(layer_kind::attn_swa, 1, 32)});
  spec.n_swa = 1000;
  memory_params p;
  p.kv_size = 4096;
  p.n_ubatch = 512;
  p.type_k = p.type_v = dtype::f32;
  const uint64_t row = uint64_t{2} * 32 * 4;
  p.n_kv_pad = 256;
  EXPECT_EQ(spec.estimate_bytes(p), row * (4096 + 1536));  // llama.cpp: PAD(1512, 256)
  p.n_kv_pad = 1;
  EXPECT_EQ(spec.estimate_bytes(p), row * (4096 + 1512));  // plan formula, unpadded
}

TEST(ModelSpecEstimate, IswaUsesTheSwaCacheSize) {
  // G-16 setup: n_swa 4, n_ubatch 8, kv_size 64, pad 1, 2 full + 2 SWA layers
  auto spec = spec_of({attn(layer_kind::attn_full, 1, 32), attn(layer_kind::attn_swa, 1, 32),
                       attn(layer_kind::attn_full, 1, 32), attn(layer_kind::attn_swa, 1, 32)});
  memory_params p;
  p.kv_size = 64;
  p.n_ubatch = 8;
  p.type_k = p.type_v = dtype::f32;
  const uint64_t row = uint64_t{2} * 32 * 4;                     // K + V, f32
  EXPECT_EQ(spec.estimate_bytes(p), row * (64 + 64 + 12 + 12));  // SWA size 4 + 8 = 12
  p.swa_full = true;
  EXPECT_EQ(spec.estimate_bytes(p), row * 64 * 4);
  p.swa_full = false;
  p.n_kv_pad = 256;  // padded, then capped at kv_size
  EXPECT_EQ(spec.estimate_bytes(p), row * 64 * 4);
  p.n_kv_pad = 16;
  EXPECT_EQ(spec.estimate_bytes(p), row * (64 + 64 + 16 + 16));
  // unified: n_swa * n_seq_max + n_ubatch, one stream
  p.n_kv_pad = 1;
  p.n_seq_max = 3;
  p.unified = true;
  EXPECT_EQ(spec.estimate_bytes(p), row * (64 + 64 + 20 + 20));
  // non-unified: n_swa + n_ubatch per stream, 3 streams
  p.unified = false;
  EXPECT_EQ(spec.estimate_bytes(p), 3 * row * (64 + 64 + 12 + 12));
}

TEST(ModelSpecEstimate, PureSwaUsesKvSizeForEveryLayer) {
  auto spec = spec_of({attn(layer_kind::attn_swa, 1, 32), attn(layer_kind::attn_swa, 1, 32)});
  memory_params p;
  p.kv_size = 64;
  p.n_ubatch = 8;
  p.type_k = p.type_v = dtype::f32;
  EXPECT_EQ(spec.estimate_bytes(p), 2U * 64U * 2U * 32U * 4U);
}

TEST(ModelSpecEstimate, RecurrentAndHybrid) {
  memory_params p;
  p.n_seq_max = 3;
  p.kv_size = 16;
  p.type_k = p.type_v = dtype::f32;
  const auto r = spec_of({recr(96, 512), recr(96, 512), with_kind(layer_kind::none)});
  EXPECT_EQ(r.estimate_bytes(p), 2U * (96U + 512U) * 4U * 3U);  // rs_size 0 -> n_seq_max cells
  p.rs_size = 5;
  EXPECT_EQ(r.estimate_bytes(p), 2U * (96U + 512U) * 4U * 5U);
  const auto h = spec_of({attn(layer_kind::attn_full, 2, 32), recr(96, 512)});
  p.unified = true;
  EXPECT_EQ(h.estimate_bytes(p), 16U * 2U * 64U * 4U + (96U + 512U) * 4U * 5U);
}

TEST(ModelSpecEstimate, CustomAndInvalid) {
  memory_params p;
  EXPECT_EQ(thrown([&] {
              (void)spec_of({with_kind(static_cast<layer_kind>(0x10000))}).estimate_bytes(p);
            }),
            errc::unsupported);
  p.n_seq_max = 0;  // validate() runs first
  EXPECT_EQ(thrown([&] { (void)model_memory_spec::transformer(1, 1, 32).estimate_bytes(p); }),
            errc::invalid_arg);
  memory_params huge;
  huge.n_seq_max = 256;
  huge.kv_size = std::numeric_limits<uint32_t>::max();
  huge.type_k = huge.type_v = dtype::f32;
  auto big =
      model_memory_spec::transformer(std::numeric_limits<uint16_t>::max(), 1U << 15, 1U << 15);
  EXPECT_EQ(thrown([&] { (void)big.estimate_bytes(huge); }), errc::invalid_arg);
}

}  // namespace
}  // namespace babe::kv
