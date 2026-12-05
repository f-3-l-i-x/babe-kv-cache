// Unit tests of composite_memory and kv_cache_iswa (docs/plan.md section 7,
// M8; llama-verification.md part 2, A1-A7; semantics.md S-52 ff.):
// construction and sizes, split policy and fallback, window masks of all
// three kinds, aggregation rules, composite pre-checks (P-ATOM), stale
// contexts across children (L1/L2) and the K-shift across children (V5).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/composite_memory.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

constexpr float neg_inf = -std::numeric_limits<float>::infinity();

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

std::string what_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.what();
  }
  return {};
}

/// Layers of the given kinds, 2 KV heads of 4, RoPE, window (t, n_swa).
model_memory_spec iswa_spec(swa_type t = swa_type::standard, uint32_t n_swa = 4,
                            const std::vector<layer_kind>& kinds = {layer_kind::attn_full,
                                                                    layer_kind::attn_swa}) {
  model_memory_spec spec =
      model_memory_spec::transformer(static_cast<uint32_t>(kinds.size()), 2, 4);
  spec.arch = "iswa-test";
  for (size_t i = 0; i < kinds.size(); ++i) {
    spec.layers[i].kind = kinds[i];
  }
  spec.swa = t;
  spec.n_swa = n_swa;
  spec.rope = rope_spec{4, 0, 10000.0F, 1.0F};
  return spec;
}

memory_params iswa_params(uint32_t kv_size, uint32_t n_seq_max = 1, bool unified = false,
                          uint32_t n_ubatch = 8) {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = n_ubatch;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

float val(seq_id_t s, pos_t p, int32_t il, uint32_t d, bool is_v) {
  return static_cast<float>(s) * 10.0F + static_cast<float>(p) * 0.5F +
         static_cast<float>(il) * 0.125F + static_cast<float>(d) * (is_v ? -0.25F : 0.25F);
}

/// Shape of an applied ubatch.
struct shape {
  uint32_t n_tokens;
  uint32_t n_seqs_unq;
  bool equal_seqs;
};

/// init_batch + apply + K/V writes of every ubatch; invariants after each.
memory_status decode(memory_i& m, const model_memory_spec& spec, const memory_params& params,
                     batch_builder& b, uint32_t n_ubatch = 0, bool embd_all = false,
                     std::vector<shape>* shapes = nullptr) {
  batch_allocr balloc;
  balloc.init(b.view(), &m, params.n_seq_max, false);
  memory_context_ptr ctx =
      m.init_batch(balloc, n_ubatch == 0 ? params.n_ubatch : n_ubatch, embd_all);
  const memory_status st = ctx->get_status();
  if (st != memory_status::success) {
    return st;
  }
  do {
    EXPECT_TRUE(ctx->apply());
    const ubatch& ub = ctx->get_ubatch();
    if (shapes != nullptr) {
      shapes->push_back(shape{ub.n_tokens, ub.n_seqs_unq, ub.equal_seqs});
    }
    attn_context_i* a = ctx->attn();
    EXPECT_NE(a, nullptr);
    for (int32_t il = 0; a != nullptr && il < static_cast<int32_t>(spec.layers.size()); ++il) {
      if (!a->has_layer(il)) {
        continue;
      }
      for (const bool is_v : {false, true}) {
        const uint32_t n_embd = is_v ? spec.n_embd_v_gqa(il) : spec.n_embd_k_gqa(il);
        std::vector<float> rows;
        for (uint32_t t = 0; t < ub.n_tokens; ++t) {
          for (uint32_t d = 0; d < n_embd; ++d) {
            rows.push_back(val(ub.seq_id[t][0], ub.pos[t], il, d, is_v));
          }
        }
        const tensor_view cur =
            tensor_view::contiguous(rows.data(), dtype::f32, {n_embd, ub.n_tokens, 1, 1});
        EXPECT_TRUE(is_v ? a->cpy_v(il, cur) : a->cpy_k(il, cur));
      }
    }
    m.check_invariants();
  } while (ctx->next());
  return st;
}

memory_status decode_run(memory_i& m, const model_memory_spec& spec, const memory_params& params,
                         seq_id_t s, pos_t p0, uint32_t n, uint32_t n_ubatch = 0) {
  batch_builder b;
  b.add_run(s, p0, n, true);
  return decode(m, spec, params, b, n_ubatch);
}

/// A composite over arbitrary children (test only), so that the composite
/// rules can be checked with children that differ (stream layout, window,
/// refusals).
class test_composite final : public composite_memory {
 public:
  using composite_memory::set_batch_order;
  using composite_memory::split_policy;
  struct part {
    std::unique_ptr<memory_i> mem;
    detail::composable_i* comp = nullptr;
    std::function<bool(int32_t)> layers;
    std::string name;
    uint32_t tag = 0;
    bool partial = false;
  };

  test_composite(const model_memory_spec& spec, const memory_params& params,
                 std::vector<part> parts, split_policy split)
      : composite_memory(spec, params, to_children(std::move(parts)), std::move(split),
                         make_info(params)) {}

 private:
  static std::vector<child> to_children(std::vector<part> parts) {
    std::vector<child> out;
    for (part& p : parts) {
      child c;
      c.mem = std::move(p.mem);
      c.comp = p.comp;
      c.layers = std::move(p.layers);
      c.name = std::move(p.name);
      c.tag = p.tag;
      c.partial = p.partial;
      out.push_back(std::move(c));
    }
    return out;
  }
  static memory_info make_info(const memory_params& params) {
    memory_info info;
    info.name = "test_composite";
    info.version = "0";
    info.origin = "test";
    info.state_format_id = "test.composite.1";
    info.kind = memory_kind::attention;
    info.caps = cap_attn_full | cap_seq_cp | cap_seq_add | cap_state_io | cap_composable;
    info.n_stream = params.n_stream();
    info.unified = params.unified;
    return info;
  }
};

/// A child context whose apply() fails once *fail is set (like an
/// allocation failure); everything else is forwarded.
class failing_context final : public memory_context_i {
 public:
  failing_context(memory_context_ptr inner, std::shared_ptr<bool> fail)
      : inner_(std::move(inner)), fail_(std::move(fail)) {}
  [[nodiscard]] memory_status get_status() const override { return inner_->get_status(); }
  [[nodiscard]] bool apply() noexcept override {
    if (*fail_) {
      *fail_ = false;
      return false;
    }
    return inner_->apply();
  }
  bool next() override { return inner_->next(); }
  [[nodiscard]] const ubatch& get_ubatch() const override { return inner_->get_ubatch(); }
  [[nodiscard]] attn_context_i* attn() override { return inner_->attn(); }

 private:
  memory_context_ptr inner_;
  std::shared_ptr<bool> fail_;
};

/// A kv_cache child that refuses a seq_rm starting inside a sequence (like
/// the recurrent memory) and whose stage_state_read, init_full, the apply()
/// of its batch contexts and state_size can be made to fail or lie.
class refusing_kv final : public memory_i, public detail::composable_i {
 public:
  refusing_kv(const model_memory_spec& spec, const memory_params& params,
              const kv_cache::layer_filter& layers, uint32_t kv_size = 0, uint32_t n_swa = 0,
              swa_type swa = swa_type::none)
      : kv_(spec, params, layers, kv_size, n_swa, swa) {}
  bool fail_stage = false;
  bool fail_init_full = false;
  size_t state_size_extra = 0;
  std::shared_ptr<bool> fail_apply = std::make_shared<bool>(false);
  bool fail_prepare = false;  // prepare_apply throws std::bad_alloc

  [[nodiscard]] const memory_info& info() const override { return kv_.info(); }
  memory_context_ptr init_batch(batch_allocr& b, uint32_t n, bool e) override {
    return kv_.init_batch(b, n, e);
  }
  memory_context_ptr init_full() override {
    if (fail_init_full) {
      return std::make_unique<kv_cache_context>(memory_status::failed_prepare);
    }
    return kv_.init_full();
  }
  memory_context_ptr init_update(const shift_fn* fn, bool o) override {
    return kv_.init_update(fn, o);
  }
  [[nodiscard]] bool get_can_shift() const override { return kv_.get_can_shift(); }
  void clear(bool data) override { kv_.clear(data); }
  [[nodiscard]] bool can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const override {
    return kv_.can_seq_rm(seq, p0, p1) && p0 <= 0;
  }
  bool seq_rm(seq_id_t seq, pos_t p0, pos_t p1) override {
    return can_seq_rm(seq, p0, p1) && kv_.seq_rm(seq, p0, p1);
  }
  void seq_cp(seq_id_t a, seq_id_t b, pos_t p0, pos_t p1) override { kv_.seq_cp(a, b, p0, p1); }
  void seq_keep(seq_id_t s) override { kv_.seq_keep(s); }
  void seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t d) override { kv_.seq_add(s, p0, p1, d); }
  void seq_div(seq_id_t s, pos_t p0, pos_t p1, int d) override { kv_.seq_div(s, p0, p1, d); }
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const override { return kv_.seq_pos_min(s); }
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const override { return kv_.seq_pos_max(s); }
  [[nodiscard]] size_t state_size(seq_id_t s, uint32_t f) const override {
    return kv_.state_size(s, f) + state_size_extra;
  }
  void state_write(io_write_i& io, seq_id_t s, uint32_t f) const override {
    kv_.state_write(io, s, f);
  }
  void state_read(io_read_i& io, seq_id_t s, uint32_t f) override { kv_.state_read(io, s, f); }
  [[nodiscard]] uint64_t state_digest() const override { return kv_.state_digest(); }
  [[nodiscard]] memory_breakdown get_breakdown() const override { return kv_.get_breakdown(); }
  void check_invariants() const override { kv_.check_invariants(); }
  void dump(std::ostream& os) const override { kv_.dump(os); }
  memory_context_ptr init_ubatches(std::span<const ubatch> u) override {
    memory_context_ptr ctx = kv_.init_ubatches(u);
    if (ctx->get_status() != memory_status::success) {
      return ctx;
    }
    return std::make_unique<failing_context>(std::move(ctx), fail_apply);
  }
  [[nodiscard]] errc check_seq_op(const detail::seq_op& op) const override {
    return kv_.check_seq_op(op);
  }
  [[nodiscard]] uint64_t generation() const noexcept override { return kv_.generation(); }
  /// Prepares nothing (like a plugin child), or fails like an allocation.
  bool prepare_apply(memory_context_i& /*ctx*/) override {
    if (fail_prepare) {
      throw std::bad_alloc();
    }
    return true;
  }
  std::unique_ptr<detail::state_stage> stage_state_read(io_read_i& io, seq_id_t s,
                                                        uint32_t f) override {
    auto st = kv_.stage_state_read(io, s, f);
    if (fail_stage) {
      throw error(errc::state_format, "refusing_kv: injected stage failure");
    }
    return st;
  }
  [[nodiscard]] bool commit_state_read(detail::state_stage& st) noexcept override {
    return kv_.commit_state_read(st);
  }

 private:
  kv_cache kv_;
};

/// One split attempt per entry: split_simple(n) (0 = does not apply,
/// -1 = only the first ubatch, an incomplete split); records the attempts.
test_composite::split_policy simple_attempts(std::vector<int> sizes,
                                             const std::shared_ptr<std::vector<uint32_t>>& seen) {
  return [sizes = std::move(sizes), seen](batch_allocr& balloc, uint32_t /*n_ubatch*/,
                                          bool /*embd_all*/,
                                          uint32_t attempt) -> std::optional<std::vector<ubatch>> {
    if (attempt >= sizes.size()) {
      return std::nullopt;
    }
    seen->push_back(attempt);
    std::vector<ubatch> out;
    const int n = sizes[attempt];
    if (n == 0) {
      return out;
    }
    while (true) {
      const ubatch ub = balloc.split_simple(n < 0 ? 2 : static_cast<uint32_t>(n));
      if (ub.n_tokens == 0) {
        break;
      }
      out.push_back(ub);
      if (n < 0) {
        break;
      }
    }
    return out;
  };
}

test_composite::split_policy equal_split() {
  return [](batch_allocr& balloc, uint32_t n_ubatch, bool /*embd_all*/,
            uint32_t attempt) -> std::optional<std::vector<ubatch>> {
    if (attempt > 0) {
      return std::nullopt;
    }
    std::vector<ubatch> out;
    while (true) {
      const ubatch ub = balloc.split_equal(n_ubatch, true);
      if (ub.n_tokens == 0) {
        break;
      }
      out.push_back(ub);
    }
    return out;
  };
}

template <class M>
test_composite::part make_part(std::unique_ptr<M> m, int32_t layer, std::string name, uint32_t tag,
                               bool partial = false) {
  test_composite::part p;
  p.comp = m.get();
  p.mem = std::move(m);
  p.layers = [layer](int32_t il) { return il == layer; };
  p.name = std::move(name);
  p.tag = tag;
  p.partial = partial;
  return p;
}

// ---------------------------------------------------------------------------
// construction

TEST(KvIswa, BuildsABaseAndASwaChild) {
  const model_memory_spec spec = iswa_spec(
      swa_type::standard, 4,
      {layer_kind::attn_full, layer_kind::attn_swa, layer_kind::attn_full, layer_kind::attn_swa});
  const memory_params p = iswa_params(64, 2, false);
  kv_cache_iswa m(spec, p);
  ASSERT_NE(m.get_base(), nullptr);
  ASSERT_NE(m.get_swa(), nullptr);
  EXPECT_EQ(m.get_base()->layer_ids(), (std::vector<int32_t>{0, 2}));
  EXPECT_EQ(m.get_swa()->layer_ids(), (std::vector<int32_t>{1, 3}));
  EXPECT_EQ(m.get_base()->get_size(), 64u);
  EXPECT_EQ(m.get_swa()->get_size(), 12u);  // min(64, 4 * 1 + 8)
  EXPECT_EQ(m.get_base()->swa(), swa_type::none);
  EXPECT_EQ(m.get_base()->n_swa(), 0u);
  EXPECT_EQ(m.get_swa()->swa(), swa_type::standard);
  EXPECT_EQ(m.get_swa()->n_swa(), 4u);
  const memory_info& info = m.info();
  EXPECT_EQ(info.name, "kv_iswa");
  EXPECT_EQ(info.origin, "builtin");
  EXPECT_EQ(info.state_format_id, "babe.kv_iswa.1");
  EXPECT_EQ(info.kind, memory_kind::attention_swa);
  EXPECT_EQ(info.n_stream, 2u);
  EXPECT_FALSE(info.unified);
  EXPECT_EQ(info.swa, swa_type::standard);
  EXPECT_EQ(info.n_swa, 4u);
  EXPECT_EQ(info.caps & (cap_attn_full | cap_attn_swa | cap_composable | cap_state_io),
            cap_attn_full | cap_attn_swa | cap_composable | cap_state_io);
  ASSERT_EQ(m.n_children(), 2u);
  EXPECT_EQ(m.child_name(0), "base");
  EXPECT_EQ(m.child_name(1), "swa");
  EXPECT_EQ(&m.child_memory(0), m.get_base());
  EXPECT_EQ(code_of([&] { static_cast<void>(m.child_memory(2)); }), errc::invalid_arg);
  EXPECT_EQ(m.layer_child(0), 0);
  EXPECT_EQ(m.layer_child(1), 1);
  EXPECT_EQ(m.layer_child(3), 1);
  EXPECT_EQ(m.layer_child(4), -1);
  EXPECT_EQ(m.layer_child(-1), -1);

  // sizes: the sum of the children, per layer in global layer order
  const memory_breakdown b = m.get_breakdown();
  EXPECT_EQ(b.k_bytes + b.v_bytes, spec.estimate_bytes(p));
  ASSERT_EQ(b.per_layer.size(), 4u);
  const size_t full_layer =
      size_t{2} * 64 * 2 * 8 * sizeof(float);  // K+V, 64 cells, 2 streams, 8 floats
  const size_t swa_layer = size_t{2} * 12 * 2 * 8 * sizeof(float);
  EXPECT_EQ(b.per_layer, (std::vector<size_t>{full_layer, swa_layer, full_layer, swa_layer}));
  EXPECT_EQ(b.cells_total, 2u * 64u + 2u * 12u);
  EXPECT_EQ(b.head_per_stream.size(), 4u);  // two streams of each child
  m.check_invariants();
  std::ostringstream os;
  m.dump(os);
  EXPECT_NE(os.str().find("child 'swa'"), std::string::npos) << os.str();
}

TEST(KvIswa, SwaSizeFollowsThePlanFormula) {  // A1, S-30
  const model_memory_spec spec = iswa_spec(swa_type::standard, 4);
  const auto size = [&](const memory_params& p) {
    const uint32_t s = kv_cache_iswa::swa_size(spec, p);
    const kv_cache_iswa m(spec, p);
    EXPECT_EQ(m.get_swa()->get_size(), s);
    EXPECT_EQ(m.get_base()->get_size(), p.kv_size);
    return s;
  };
  EXPECT_EQ(size(iswa_params(64, 3, false)), 12u);  // n_swa * 1 + n_ubatch
  EXPECT_EQ(size(iswa_params(64, 3, true)), 20u);   // unified: n_swa * n_seq_max + n_ubatch
  memory_params full = iswa_params(64, 3, true);
  full.swa_full = true;
  EXPECT_EQ(size(full), 64u);
  memory_params padded = iswa_params(64, 1, false);
  padded.n_kv_pad = 16;
  EXPECT_EQ(size(padded), 16u);  // round_up(12, 16)
  padded.kv_size = 14;
  EXPECT_EQ(size(padded), 14u);  // padded before the min: never larger than the base
  EXPECT_EQ(size(iswa_params(10, 1, false)), 10u);
  // a window that needs every cell: equal sizes without swa_full (A4)
  EXPECT_EQ(kv_cache_iswa::swa_size(iswa_spec(swa_type::standard, 24), iswa_params(32)), 32u);
}

TEST(KvIswa, OnlyForMixedFullAndSlidingWindowModels) {
  EXPECT_EQ(
      code_of([] { kv_cache_iswa m(model_memory_spec::transformer(2, 2, 4), iswa_params(16)); }),
      errc::invalid_arg);
  // every attention layer SWA: one kv_cache with the window (S-13)
  EXPECT_EQ(code_of([] {
              kv_cache_iswa m(
                  iswa_spec(swa_type::standard, 4, {layer_kind::attn_swa, layer_kind::attn_swa}),
                  iswa_params(16));
            }),
            errc::invalid_arg);
  memory_params bad = iswa_params(16);
  bad.n_seq_max = 0;
  EXPECT_EQ(code_of([&] { kv_cache_iswa m(iswa_spec(), bad); }), errc::invalid_arg);
  // layers of kind none are ignored
  const kv_cache_iswa m(iswa_spec(swa_type::chunked, 2,
                                  {layer_kind::none, layer_kind::attn_swa, layer_kind::attn_full}),
                        iswa_params(16));
  EXPECT_EQ(m.get_base()->layer_ids(), std::vector<int32_t>{2});
  EXPECT_EQ(m.get_swa()->layer_ids(), std::vector<int32_t>{1});
  EXPECT_EQ(m.layer_child(0), -1);
}

TEST(KvIswa, NUbatchMustNotExceedTheParams) {
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(32);
  kv_cache_iswa m(spec, p);
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 4), memory_status::success);
  const uint64_t d0 = m.state_digest();
  batch_builder b;
  b.add_run(0, 4, 2, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 1, false);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.init_batch(balloc, p.n_ubatch + 1, false)); }),
            errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.init_batch(balloc, 0, false)); }), errc::invalid_arg);
  EXPECT_EQ(m.state_digest(), d0);
  EXPECT_EQ(m.init_batch(balloc, p.n_ubatch, false)->get_status(), memory_status::success);
}

// ---------------------------------------------------------------------------
// split policy (A2) and fallback

TEST(KvIswa, SplitPolicyFollowsLlamaCpp) {
  const model_memory_spec spec = iswa_spec();
  const auto shapes_of = [&](bool unified, bool embd_all) {
    const memory_params p = iswa_params(32, 2, unified);
    kv_cache_iswa m(spec, p);
    batch_builder b;
    for (pos_t i = 0; i < 4; ++i) {
      b.add(i, {0}, true);
      b.add(i, {1}, true);
    }
    std::vector<shape> shapes;
    EXPECT_EQ(decode(m, spec, p, b, 8, embd_all, &shapes), memory_status::success);
    return shapes;
  };
  // unified: attempt 0 is split_simple (also with embd_all)
  for (const bool embd_all : {false, true}) {
    const std::vector<shape> s = shapes_of(true, embd_all);
    ASSERT_EQ(s.size(), 1u);
    EXPECT_EQ(s[0].n_tokens, 8u);
    EXPECT_FALSE(s[0].equal_seqs) << "split_simple expected";
  }
  // one stream per sequence: split_equal(sequential = !unified)
  std::vector<shape> s = shapes_of(false, false);
  ASSERT_EQ(s.size(), 1u);
  EXPECT_TRUE(s[0].equal_seqs);
  EXPECT_EQ(s[0].n_seqs_unq, 2u);
  // ... and split_seq with embd_all: one sequence per ubatch
  s = shapes_of(false, true);
  ASSERT_EQ(s.size(), 2u);
  EXPECT_EQ(s[0].n_seqs_unq, 1u);
  EXPECT_EQ(s[1].n_seqs_unq, 1u);
}

TEST(Composite, SplitFallsBackToTheNextAttempt) {
  // child 0: full layer 0, 32 cells; child 1: layer 1 with a window of 2 in
  // 4 cells, which takes 8 tokens in ubatches of 2 (SWA reuse) but not in one
  const model_memory_spec spec = iswa_spec(swa_type::standard, 2);
  const memory_params p = iswa_params(32);
  const auto make = [&](std::vector<int> sizes,
                        const std::shared_ptr<std::vector<uint32_t>>& seen) {
    std::vector<test_composite::part> parts;
    parts.push_back(make_part(
        std::make_unique<kv_cache>(spec, p, [](int32_t il) { return il == 0; }), 0, "c0", 1));
    parts.push_back(
        make_part(std::make_unique<kv_cache>(
                      spec, p, [](int32_t il) { return il == 1; }, 4, 2, swa_type::standard),
                  1, "c1", 2));
    return std::make_unique<test_composite>(spec, p, std::move(parts),
                                            simple_attempts(std::move(sizes), seen));
  };
  {
    // attempt 0 does not apply, 1 is incomplete, 2 does not fit into child
    // 1, 3 fits
    auto seen = std::make_shared<std::vector<uint32_t>>();
    auto m = make({0, -1, 8, 2}, seen);
    std::vector<shape> shapes;
    batch_builder b;
    b.add_run(0, 0, 8, true);
    ASSERT_EQ(decode(*m, spec, p, b, 8, false, &shapes), memory_status::success);
    EXPECT_EQ(*seen, (std::vector<uint32_t>{0, 1, 2, 3}));
    ASSERT_EQ(shapes.size(), 4u);
    EXPECT_EQ(shapes[0].n_tokens, 2u);
    EXPECT_EQ(m->seq_pos_max(0), 7);
    EXPECT_EQ(m->child_memory(0).seq_pos_min(0), 0);
    EXPECT_GE(m->child_memory(1).seq_pos_min(0), 4);  // the window child reused cells
  }
  {
    // no attempt fits: failed_prepare, and child 0 (which could place the
    // ubatches) is unchanged too (V1)
    auto seen = std::make_shared<std::vector<uint32_t>>();
    auto m = make({8, 8}, seen);
    ASSERT_EQ(decode_run(*m, spec, p, 0, 0, 2), memory_status::success);
    const uint64_t d0 = m->child_memory(0).state_digest();
    const uint64_t d1 = m->child_memory(1).state_digest();
    seen->clear();
    EXPECT_EQ(decode_run(*m, spec, p, 0, 2, 8), memory_status::failed_prepare);
    EXPECT_EQ(*seen, (std::vector<uint32_t>{0, 1}));
    EXPECT_EQ(m->child_memory(0).state_digest(), d0);
    EXPECT_EQ(m->child_memory(1).state_digest(), d1);
  }
}

// ---------------------------------------------------------------------------
// masks (plan section 7 "Window", pinned against llama-hparams.h:569-603)

// llama_hparams::is_masked_swa written from the llama.cpp source (p0 = cell,
// p1 = token), independent of kv_cache::is_masked_swa
bool llama_masked(swa_type t, uint32_t n_swa, pos_t p0, pos_t p1) {
  switch (t) {
    case swa_type::none:
      return false;
    case swa_type::standard:
      return p1 - p0 >= static_cast<int32_t>(n_swa);
    case swa_type::chunked:
      return p0 < (p1 / static_cast<int32_t>(n_swa)) * static_cast<int32_t>(n_swa);
    case swa_type::symmetric: {
      const int32_t half = static_cast<int32_t>(n_swa) / 2;
      const int32_t diff = p1 - p0;
      return diff < -half || diff > half;
    }
  }
  return false;
}

TEST(KvIswa, WindowBoundariesOfAllThreeKinds) {
  // pinned boundary values (cell, token)
  EXPECT_FALSE(kv_cache::is_masked_swa(4, swa_type::standard, 7, 10));  // 10 - 7 = 3 < 4
  EXPECT_TRUE(kv_cache::is_masked_swa(4, swa_type::standard, 6, 10));   // 10 - 6 = 4 >= 4
  EXPECT_FALSE(kv_cache::is_masked_swa(4, swa_type::standard, 12, 10));
  EXPECT_FALSE(kv_cache::is_masked_swa(4, swa_type::chunked, 8, 8));  // chunk [8, 12)
  EXPECT_TRUE(kv_cache::is_masked_swa(4, swa_type::chunked, 7, 8));
  EXPECT_FALSE(kv_cache::is_masked_swa(4, swa_type::chunked, 8, 11));
  EXPECT_TRUE(kv_cache::is_masked_swa(4, swa_type::chunked, 7, 11));
  EXPECT_FALSE(kv_cache::is_masked_swa(4, swa_type::chunked, 3, 3));
  EXPECT_FALSE(kv_cache::is_masked_swa(4, swa_type::symmetric, 8, 10));  // |d| = 2 = n_swa / 2
  EXPECT_TRUE(kv_cache::is_masked_swa(4, swa_type::symmetric, 7, 10));
  EXPECT_FALSE(kv_cache::is_masked_swa(4, swa_type::symmetric, 12, 10));
  EXPECT_TRUE(kv_cache::is_masked_swa(4, swa_type::symmetric, 13, 10));
  EXPECT_FALSE(kv_cache::is_masked_swa(5, swa_type::symmetric, 12, 10));  // 5 / 2 = 2
  EXPECT_TRUE(kv_cache::is_masked_swa(5, swa_type::symmetric, 13, 10));
  EXPECT_TRUE(kv_cache::is_masked_swa(0, swa_type::standard, 5, 5));  // n_swa 0 masks all
  EXPECT_TRUE(kv_cache::is_masked_swa(0, swa_type::chunked, 5, 5));
  EXPECT_FALSE(kv_cache::is_masked_swa(0, swa_type::none, 0, 1000));
  for (const swa_type t : {swa_type::standard, swa_type::chunked, swa_type::symmetric}) {
    for (const uint32_t w : {1U, 2U, 3U, 4U, 5U, 8U}) {
      for (pos_t c = 0; c < 24; ++c) {
        for (pos_t k = 0; k < 24; ++k) {
          EXPECT_EQ(kv_cache::is_masked_swa(w, t, c, k), llama_masked(t, w, c, k))
              << to_string(t) << " n_swa " << w << " cell " << c << " token " << k;
        }
      }
    }
  }

  // the masks of an iSWA context: the window on the SWA layer only
  struct kind_case {
    swa_type t;
    uint32_t w;
  };
  for (const kind_case kc : {kind_case{swa_type::standard, 4}, kind_case{swa_type::chunked, 4},
                             kind_case{swa_type::symmetric, 4}, kind_case{swa_type::symmetric, 5},
                             kind_case{swa_type::chunked, 3}}) {
    const model_memory_spec spec = iswa_spec(kc.t, kc.w);
    memory_params p = iswa_params(32, 1, false, 16);
    p.swa_full = true;  // the SWA child keeps every cell: the mask decides alone
    kv_cache_iswa m(spec, p);
    batch_builder b;
    b.add_run(0, 0, 14, true);
    batch_allocr balloc;
    balloc.init(b.view(), &m, 1, false);
    memory_context_ptr ctx = m.init_batch(balloc, 16, false);
    ASSERT_EQ(ctx->get_status(), memory_status::success);
    ASSERT_TRUE(ctx->apply());
    attn_context_i* a = ctx->attn();
    ASSERT_NE(a, nullptr);
    const ubatch& ub = ctx->get_ubatch();
    const auto toks = a->stream_tokens(0);
    ASSERT_EQ(toks.size(), 14u);
    for (const bool causal : {true, false}) {
      for (const int32_t il : {0, 1}) {
        const uint32_t n_kv = a->get_n_kv(il);
        const kv_cells& cells = il == 0 ? m.get_base()->cells(0) : m.get_swa()->cells(0);
        std::vector<float> mask(toks.size() * n_kv, 1.0F);
        ASSERT_TRUE(a->set_input_kq_mask(il, 0, mask.data(), n_kv, mask_flags{causal, false}));
        for (size_t r = 0; r < toks.size(); ++r) {
          const pos_t p_tok = ub.pos[toks[r]];
          for (uint32_t j = 0; j < n_kv; ++j) {
            const pos_t p_cell = cells.pos_get(j);
            const bool masked = cells.is_empty(j) || (causal && p_cell > p_tok) ||
                                (il == 1 && llama_masked(kc.t, kc.w, p_cell, p_tok));
            EXPECT_EQ(mask[r * n_kv + j], masked ? neg_inf : 0.0F)
                << to_string(kc.t) << " n_swa " << kc.w << " layer " << il << " causal " << causal
                << " token " << p_tok << " cell " << p_cell;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// aggregation (A3, A4)

TEST(KvIswa, PositionsAreThoseOfTheSwaChild) {
  const model_memory_spec spec = iswa_spec(swa_type::standard, 4);
  const memory_params p = iswa_params(32);  // SWA child: 12 cells
  kv_cache_iswa m(spec, p);
  EXPECT_EQ(m.seq_pos_min(0), -1);
  EXPECT_EQ(m.seq_pos_max(0), -1);
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 20), memory_status::success);
  const pos_t swa_min = m.get_swa()->seq_pos_min(0);
  EXPECT_EQ(m.get_base()->seq_pos_min(0), 0);
  EXPECT_GE(swa_min, 20 - 12);
  EXPECT_LE(swa_min, 20 - 4);  // the window of the next token is kept
  EXPECT_EQ(m.seq_pos_min(0), swa_min);
  EXPECT_EQ(m.seq_pos_max(0), 19);
  // cutting into the window: the base keeps positions the SWA child lost
  ASSERT_TRUE(m.seq_rm(0, 10, -1));
  EXPECT_EQ(m.get_base()->seq_pos_max(0), 9);
  EXPECT_EQ(m.seq_pos_max(0), m.get_swa()->seq_pos_max(0));
  EXPECT_EQ(m.seq_pos_min(0), m.get_swa()->seq_pos_min(0));
  EXPECT_EQ(code_of([&] { static_cast<void>(m.seq_pos_min(1)); }), errc::invalid_arg);
  // the breakdown counts the cells of both children
  const memory_breakdown b = m.get_breakdown();
  EXPECT_EQ(b.cells_used,
            m.get_base()->get_breakdown().cells_used + m.get_swa()->get_breakdown().cells_used);
}

TEST(KvIswa, CanShiftOnlyWithEqualSizes) {  // A4
  EXPECT_FALSE(kv_cache_iswa(iswa_spec(), iswa_params(32)).get_can_shift());
  memory_params full = iswa_params(32);
  full.swa_full = true;
  EXPECT_TRUE(kv_cache_iswa(iswa_spec(), full).get_can_shift());
  // equal sizes without swa_full (the window needs every cell)
  EXPECT_TRUE(kv_cache_iswa(iswa_spec(swa_type::standard, 24), iswa_params(32)).get_can_shift());
}

TEST(KvIswa, DigestCoversBothChildren) {
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(32);
  kv_cache_iswa m(spec, p);
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 6), memory_status::success);
  const uint64_t d0 = m.state_digest();
  ASSERT_TRUE(m.get_swa()->seq_rm(0, 5, -1));  // one child only
  EXPECT_NE(m.state_digest(), d0);
  const uint64_t d1 = m.state_digest();
  ASSERT_TRUE(m.get_base()->seq_rm(0, 5, -1));
  EXPECT_NE(m.state_digest(), d1);
}

// ---------------------------------------------------------------------------
// composite pre-checks (P-ATOM): an error leaves every child unchanged

struct digests {
  uint64_t all, c0, c1;
  bool operator==(const digests&) const = default;
};

digests digest_of(const composite_memory& m) {
  return {m.state_digest(), m.child_memory(0).state_digest(), m.child_memory(1).state_digest()};
}

/// Two kv_cache children over layers 0 and 1 of a 2-layer transformer: child
/// i is unified if unified[i] (n_seq_max 2).
std::unique_ptr<test_composite> mixed_layouts(const model_memory_spec& spec, bool unified0,
                                              bool unified1) {
  const memory_params p0 = iswa_params(32, 2, unified0);
  const memory_params p1 = iswa_params(32, 2, unified1);
  std::vector<test_composite::part> parts;
  parts.push_back(make_part(
      std::make_unique<kv_cache>(spec, p0, [](int32_t il) { return il == 0; }), 0, "c0", 1));
  parts.push_back(make_part(
      std::make_unique<kv_cache>(spec, p1, [](int32_t il) { return il == 1; }), 1, "c1", 2));
  return std::make_unique<test_composite>(spec, p1, std::move(parts), equal_split());
}

TEST(Composite, RefusalOfTheSecondChildChangesNoChild) {
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32, 2, false);
  {
    // cross-stream partial seq_cp: child 0 (unified) would copy, child 1
    // (one stream per sequence) takes whole sequences only
    auto m = mixed_layouts(spec, true, false);
    ASSERT_EQ(decode_run(*m, spec, p, 0, 0, 6), memory_status::success);
    ASSERT_EQ(decode_run(*m, spec, p, 1, 0, 3), memory_status::success);
    const digests d0 = digest_of(*m);
    EXPECT_EQ(m->check_seq_op({detail::seq_op::cp, 0, 1, 2, 4, 0}), errc::unsupported);
    const std::string msg = what_of([&] { m->seq_cp(0, 1, 2, 4); });
    EXPECT_NE(msg.find("child 'c1'"), std::string::npos) << msg;
    EXPECT_EQ(code_of([&] { m->seq_cp(0, 1, 2, 4); }), errc::unsupported);
    EXPECT_EQ(digest_of(*m), d0);
    m->check_invariants();
    m->seq_cp(0, 1, -1, -1);  // whole sequences: both children copy
    EXPECT_EQ(m->child_memory(0).seq_pos_max(1), 5);
    EXPECT_EQ(m->child_memory(1).seq_pos_max(1), 5);
  }
  {
    // seq_add on a shared cell: child 0 (own streams) would shift, child 1
    // (unified, shared prefix after seq_cp) refuses
    auto m = mixed_layouts(spec, false, true);
    ASSERT_EQ(decode_run(*m, spec, p, 0, 0, 6), memory_status::success);
    m->seq_cp(0, 1, -1, -1);
    const digests d0 = digest_of(*m);
    EXPECT_EQ(m->check_seq_op({detail::seq_op::add, 0, 0, 2, -1, 3}), errc::unsupported);
    EXPECT_EQ(code_of([&] { m->seq_add(0, 2, -1, 3); }), errc::unsupported);
    EXPECT_EQ(code_of([&] { m->seq_div(0, 2, -1, 2); }), errc::unsupported);
    EXPECT_EQ(digest_of(*m), d0);
    EXPECT_FALSE(m->child_memory(0).init_update(nullptr, false)->get_status() ==
                 memory_status::success);  // no shift became pending in child 0
    // invalid ids and arguments: every child unchanged
    EXPECT_EQ(code_of([&] { m->seq_keep(2); }), errc::invalid_arg);
    EXPECT_EQ(code_of([&] { m->seq_cp(0, 7, -1, -1); }), errc::invalid_arg);
    EXPECT_EQ(code_of([&] { m->seq_add(-3, 0, -1, 1); }), errc::invalid_arg);
    EXPECT_EQ(code_of([&] { m->seq_div(0, 0, -1, 0); }), errc::invalid_arg);
    EXPECT_EQ(code_of([&] { static_cast<void>(m->seq_rm(5, 0, -1)); }), errc::invalid_arg);
    EXPECT_EQ(code_of([&] { static_cast<void>(m->can_seq_rm(-2, 0, -1)); }), errc::invalid_arg);
    EXPECT_EQ(digest_of(*m), d0);
    m->check_invariants();
  }
}

TEST(KvIswa, RefusedSequenceOperationsChangeNeitherChild) {  // P-ATOM for kv_iswa
  const model_memory_spec spec = iswa_spec();
  for (const bool unified : {true, false}) {
    const memory_params p = iswa_params(32, 2, unified);
    kv_cache_iswa m(spec, p);
    ASSERT_EQ(decode_run(m, spec, p, 0, 0, 10), memory_status::success);  // SWA reuse
    ASSERT_EQ(decode_run(m, spec, p, 1, 0, 3), memory_status::success);
    if (unified) {
      m.seq_cp(0, 1, -1, -1);
    }
    const digests d0 = digest_of(m);
    if (unified) {
      EXPECT_EQ(code_of([&] { m.seq_add(0, 0, -1, 2); }), errc::unsupported);  // shared cells
    } else {
      EXPECT_EQ(code_of([&] { m.seq_cp(0, 1, 3, -1); }), errc::unsupported);  // partial copy
    }
    EXPECT_EQ(code_of([&] { m.seq_keep(9); }), errc::invalid_arg);
    EXPECT_EQ(code_of([&] { m.seq_div(1, 0, -1, -1); }), errc::invalid_arg);
    EXPECT_EQ(digest_of(m), d0);
    m.check_invariants();
  }
}

TEST(Composite, SeqRmIsCheckedOnEveryChildFirst) {  // V2, V3
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32);
  std::vector<test_composite::part> parts;
  parts.push_back(make_part(std::make_unique<kv_cache>(spec, p, [](int32_t il) { return il == 0; }),
                            0, "c0", 1));
  parts.push_back(make_part(
      std::make_unique<refusing_kv>(spec, p, [](int32_t il) { return il == 1; }), 1, "c1", 2));
  test_composite m(spec, p, std::move(parts), equal_split());
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 8), memory_status::success);
  const digests d0 = digest_of(m);
  EXPECT_FALSE(m.can_seq_rm(0, 3, -1));
  EXPECT_FALSE(m.seq_rm(0, 3, -1));
  EXPECT_EQ(digest_of(m), d0);  // child 0 would have removed, but nothing changed
  EXPECT_TRUE(m.can_seq_rm(0, -1, -1));
  EXPECT_TRUE(m.seq_rm(0, -1, -1));
  EXPECT_EQ(m.child_memory(0).seq_pos_max(0), -1);
  EXPECT_EQ(m.child_memory(1).seq_pos_max(0), -1);
}

TEST(Composite, SeqRmRefusedByTheFirstChildChangesNoChild) {  // V2, V3
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32);
  std::vector<test_composite::part> parts;
  parts.push_back(make_part(
      std::make_unique<refusing_kv>(spec, p, [](int32_t il) { return il == 0; }), 0, "c0", 1));
  parts.push_back(make_part(std::make_unique<kv_cache>(spec, p, [](int32_t il) { return il == 1; }),
                            1, "c1", 2));
  test_composite m(spec, p, std::move(parts), equal_split());
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 8), memory_status::success);
  const digests d0 = digest_of(m);
  EXPECT_FALSE(m.can_seq_rm(0, 3, -1));
  EXPECT_FALSE(m.seq_rm(0, 3, -1));
  EXPECT_EQ(digest_of(m), d0);  // child 1 would have removed, but nothing changed
  EXPECT_EQ(m.child_memory(1).seq_pos_max(0), 7);
}

TEST(Composite, ValidationNamesTheFirstChild) {  // P-ATOM
  // cross-stream partial seq_cp: child 0 (one stream per sequence) refuses,
  // child 1 (unified) would copy
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32, 2, false);
  auto m = mixed_layouts(spec, false, true);
  ASSERT_EQ(decode_run(*m, spec, p, 0, 0, 6), memory_status::success);
  const digests d0 = digest_of(*m);
  const std::string msg = what_of([&] { m->seq_cp(0, 1, 2, 4); });
  EXPECT_NE(msg.find("child 'c0'"), std::string::npos) << msg;
  EXPECT_EQ(digest_of(*m), d0);
}

TEST(Composite, PositionsAggregateOverTheChildren) {
  // seq_pos_min is the largest, seq_pos_max the smallest of the children
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32, 2, false);
  auto m = mixed_layouts(spec, false, false);
  ASSERT_EQ(decode_run(*m, spec, p, 0, 0, 6), memory_status::success);
  ASSERT_TRUE(m->child_memory(1).seq_rm(0, 4, -1));  // c1: 0..3
  ASSERT_TRUE(m->child_memory(0).seq_rm(0, 0, 1));   // c0: 1..5
  EXPECT_EQ(m->seq_pos_min(0), 1);
  EXPECT_EQ(m->seq_pos_max(0), 3);
  EXPECT_EQ(m->seq_pos_min(1), -1);
  EXPECT_EQ(m->seq_pos_max(1), -1);
}

/// Child 0 holds layer 0 (full, not partial); children 1.. hold one layer
/// each with a standard window of 4 and form the state_partial_only part.
template <class Full>
std::unique_ptr<test_composite> windowed_composite(const model_memory_spec& spec,
                                                   const memory_params& p, uint32_t n_windowed) {
  std::vector<test_composite::part> parts;
  parts.push_back(
      make_part(std::make_unique<Full>(spec, p, [](int32_t il) { return il == 0; }), 0, "c0", 1));
  for (uint32_t k = 1; k <= n_windowed; ++k) {
    const auto il = static_cast<int32_t>(k);
    parts.push_back(
        make_part(std::make_unique<kv_cache>(
                      spec, p, [il](int32_t l) { return l == il; }, 0, 4, swa_type::standard),
                  il, "c" + std::to_string(k), k + 1, true));
  }
  return std::make_unique<test_composite>(spec, p, std::move(parts), equal_split());
}

std::vector<std::byte> write_state(const memory_i& m, seq_id_t seq, uint32_t flags) {
  buffer_writer w;
  m.state_write(w, seq, flags);
  return w.take();
}

TEST(Composite, PartialReadTruncatesBehindTheSmallestRestoredPosition) {  // S-55
  const model_memory_spec spec = iswa_spec(
      swa_type::standard, 4, {layer_kind::attn_full, layer_kind::attn_swa, layer_kind::attn_swa});
  const memory_params p = iswa_params(32);
  auto m = windowed_composite<kv_cache>(spec, p, 2);
  ASSERT_EQ(decode_run(*m, spec, p, 0, 0, 10), memory_status::success);
  ASSERT_TRUE(m->child_memory(2).seq_rm(0, 8, -1));  // c1: ..9, c2: ..7
  const std::vector<std::byte> ckpt = write_state(*m, 0, state_partial_only);
  buffer_reader r(ckpt);
  m->state_read(r, 0, state_partial_only);
  EXPECT_EQ(m->child_memory(0).seq_pos_max(0), 7);
  EXPECT_EQ(m->child_memory(1).seq_pos_max(0), 9);
  EXPECT_EQ(m->child_memory(2).seq_pos_max(0), 7);
  m->check_invariants();
}

TEST(Composite, PartialReadRefusedWhenTheOtherChildCannotBeTruncated) {  // S-55
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(32, 2);
  auto m = windowed_composite<refusing_kv>(spec, p, 1);
  ASSERT_EQ(decode_run(*m, spec, p, 0, 0, 6), memory_status::success);
  const std::vector<std::byte> ckpt = write_state(*m, 0, state_partial_only);
  ASSERT_EQ(decode_run(*m, spec, p, 0, 6, 4), memory_status::success);
  const digests d0 = digest_of(*m);
  buffer_reader r(ckpt);
  EXPECT_EQ(code_of([&] { m->state_read(r, 0, state_partial_only); }), errc::state_mismatch);
  EXPECT_EQ(digest_of(*m), d0);
  // the whole sequence can be removed from c0: an empty checkpoint loads
  const std::vector<std::byte> empty = write_state(*m, 1, state_partial_only);
  buffer_reader r2(empty);
  m->state_read(r2, 0, state_partial_only);
  EXPECT_EQ(m->child_memory(0).seq_pos_max(0), -1);
  EXPECT_EQ(m->child_memory(1).seq_pos_max(0), -1);
}

TEST(Composite, InitFullCombinesEveryChildStatus) {
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32);
  auto refusing = std::make_unique<refusing_kv>(spec, p, [](int32_t il) { return il == 0; });
  refusing->fail_init_full = true;
  std::vector<test_composite::part> parts;
  parts.push_back(make_part(std::move(refusing), 0, "c0", 1));
  parts.push_back(make_part(std::make_unique<kv_cache>(spec, p, [](int32_t il) { return il == 1; }),
                            1, "c1", 2));
  test_composite m(spec, p, std::move(parts), equal_split());
  EXPECT_EQ(m.init_full()->get_status(), memory_status::failed_prepare);
}

TEST(Composite, StateWriteChecksTheSizeOfEverySection) {
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32);
  auto lying = std::make_unique<refusing_kv>(spec, p, [](int32_t il) { return il == 1; });
  lying->state_size_extra = 1;
  std::vector<test_composite::part> parts;
  parts.push_back(make_part(std::make_unique<kv_cache>(spec, p, [](int32_t il) { return il == 0; }),
                            0, "c0", 1));
  parts.push_back(make_part(std::move(lying), 1, "c1", 2));
  test_composite m(spec, p, std::move(parts), equal_split());
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 3), memory_status::success);
  buffer_writer w;
  const std::string msg = what_of([&] { m.state_write(w); });
  EXPECT_NE(msg.find("child 'c1' wrote"), std::string::npos) << msg;
  EXPECT_EQ(code_of([&] { m.state_write(w); }), errc::internal);
}

TEST(KvIswa, SeqRmAlwaysSucceeds) {  // A5
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(32, 2, true);
  kv_cache_iswa m(spec, p);
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 16), memory_status::success);
  for (const auto& [s, p0, p1] : std::vector<std::tuple<seq_id_t, pos_t, pos_t>>{
           {0, 3, 5}, {0, 12, -1}, {-1, 0, 2}, {1, -1, -1}, {-1, -1, -1}}) {
    EXPECT_TRUE(m.can_seq_rm(s, p0, p1));
    EXPECT_TRUE(m.seq_rm(s, p0, p1));
    m.check_invariants();
  }
  EXPECT_EQ(m.get_breakdown().cells_used, 0u);
}

// ---------------------------------------------------------------------------
// contexts: lockstep, forwarding by layer, stale contexts (L1, L2)

TEST(KvIswa, ContextForwardsByLayer) {
  const model_memory_spec spec = iswa_spec(
      swa_type::standard, 4, {layer_kind::attn_full, layer_kind::attn_swa, layer_kind::attn_full});
  const memory_params p = iswa_params(32);
  kv_cache_iswa m(spec, p);
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 16), memory_status::success);  // SWA child: 12 cells
  batch_builder b;
  b.add_run(0, 16, 2, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 1, false);
  memory_context_ptr ctx = m.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  auto* cc = dynamic_cast<composite_context*>(ctx.get());
  ASSERT_NE(cc, nullptr);
  EXPECT_EQ(cc->kind(), composite_context::kind_t::batch);
  ASSERT_EQ(cc->n_children(), 2u);
  EXPECT_EQ(cc->child_context(2), nullptr);
  attn_context_i* a = ctx->attn();
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(ctx->recr(), nullptr);
  EXPECT_TRUE(a->has_layer(0));
  EXPECT_TRUE(a->has_layer(1));
  EXPECT_TRUE(a->has_layer(2));
  EXPECT_FALSE(a->has_layer(3));
  EXPECT_EQ(a->n_stream(), 1u);
  // before apply: no views
  EXPECT_EQ(a->get_k(0, 0).data, nullptr);
  ASSERT_TRUE(ctx->apply());
  EXPECT_FALSE(ctx->apply());  // the current ubatch is applied already
  EXPECT_EQ(a->get_n_kv(0), 18u);
  EXPECT_EQ(a->get_n_kv(2), 18u);
  EXPECT_EQ(a->get_n_kv(1), 12u);
  EXPECT_EQ(a->get_n_kv(3), 0u);
  // slot indices and stream tokens are those of the base child
  const auto* base_ctx = dynamic_cast<const kv_cache_context*>(cc->child_context(0));
  const auto* swa_ctx = dynamic_cast<const kv_cache_context*>(cc->child_context(1));
  ASSERT_NE(base_ctx, nullptr);
  ASSERT_NE(swa_ctx, nullptr);
  EXPECT_EQ(std::vector<uint32_t>(a->slot_indices(0).begin(), a->slot_indices(0).end()),
            base_ctx->slot().idxs[0]);
  EXPECT_EQ(a->stream_tokens(0).size(), 2u);
  EXPECT_NE(base_ctx->slot().idxs[0], swa_ctx->slot().idxs[0]);
  const tensor_view k1 = a->get_k(1, 0);
  ASSERT_NE(k1.data, nullptr);
  EXPECT_EQ(k1.ne[2], 12);
  EXPECT_EQ(k1.data, m.get_swa()->k_view(1, 0, 12).data);
  EXPECT_EQ(a->get_v(0, 0).data, m.get_base()->v_view(0, 0, 18).data);
  EXPECT_EQ(a->get_k(3, 0).data, nullptr);
  std::vector<float> rows(size_t{2} * 8, 1.0F);
  const tensor_view cur = tensor_view::contiguous(rows.data(), dtype::f32, {8, 2, 1, 1});
  EXPECT_TRUE(a->cpy_k(1, cur));
  EXPECT_FALSE(a->cpy_k(3, cur));
  std::vector<float> mask(size_t{2} * 12);
  EXPECT_TRUE(a->set_input_kq_mask(1, 0, mask.data(), 12, mask_flags{}));
  EXPECT_FALSE(a->set_input_kq_mask(1, 0, mask.data(), 11, mask_flags{}));  // stride < n_kv
  EXPECT_FALSE(a->set_input_kq_mask(3, 0, mask.data(), 12, mask_flags{}));
  EXPECT_FALSE(ctx->next());
}

TEST(KvIswa, ContextsAreRefusedAfterAnyChildChanged) {  // L1/L2 across children
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(32, 2, false);
  kv_cache_iswa m(spec, p);
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 4), memory_status::success);
  batch_builder b;
  b.add_run(0, 4, 2, true);
  batch_allocr balloc;

  // a change of one child only (the SWA child, behind the composite's back)
  balloc.init(b.view(), &m, 2, false);
  memory_context_ptr ctx = m.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  auto* cc = dynamic_cast<composite_context*>(ctx.get());
  ASSERT_NE(cc, nullptr);
  EXPECT_TRUE(cc->valid());
  ASSERT_TRUE(m.get_swa()->seq_rm(1, -1, -1));  // no-op on the cells, but a mutation
  EXPECT_FALSE(cc->valid());
  const uint64_t base0 = m.get_base()->state_digest();
  EXPECT_FALSE(ctx->apply());
  EXPECT_EQ(m.get_base()->state_digest(), base0);  // the base child did not apply alone

  // a change through the composite
  balloc.init(b.view(), &m, 2, false);
  ctx = m.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(m.seq_rm(1, -1, -1));
  EXPECT_FALSE(ctx->apply());

  // the allocator was re-initialised (L2)
  balloc.init(b.view(), &m, 2, false);
  ctx = m.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  {
    batch_builder other;
    other.add_run(1, 0, 1, true);
    balloc.init(other.view(), &m, 2, false);
  }
  EXPECT_FALSE(ctx->apply());
  EXPECT_EQ(ctx->get_ubatch().n_tokens, 0u);
  EXPECT_EQ(m.get_base()->state_digest(), base0);

  // a context of init_ubatches (the composite as a child) is tracked too
  balloc.init(b.view(), &m, 2, false);
  balloc.split_reset();
  const std::vector<ubatch> ubs{balloc.split_equal(8, true)};
  memory_context_ptr uctx = m.init_ubatches(ubs);
  ASSERT_EQ(uctx->get_status(), memory_status::success);
  m.get_base()->clear(false);
  EXPECT_FALSE(uctx->apply());
  EXPECT_EQ(m.init_ubatches({})->get_status(), memory_status::failed_prepare);

  // after an applied ubatch, a mutation stops the rest of the batch
  m.clear(true);
  batch_builder two;
  two.add_run(0, 0, 4, true);
  balloc.init(two.view(), &m, 2, false);
  ctx = m.init_batch(balloc, 2, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  ASSERT_TRUE(ctx->next());
  ASSERT_TRUE(ctx->apply());  // lockstep: both children moved on
  EXPECT_EQ(m.get_base()->seq_pos_max(0), 3);
  EXPECT_EQ(m.get_swa()->seq_pos_max(0), 3);
  EXPECT_FALSE(ctx->next());
  m.check_invariants();
}

TEST(KvIswa, ViewsAreRefusedAfterTheAllocatorWasReinitialised) {  // L2
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(32);
  kv_cache_iswa m(spec, p);
  batch_builder b;
  b.add_run(0, 0, 4, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 1, false);
  memory_context_ptr ctx = m.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  attn_context_i* a = ctx->attn();
  ASSERT_NE(a, nullptr);
  auto* cc = dynamic_cast<composite_context*>(ctx.get());
  ASSERT_NE(cc, nullptr);
  // child contexts are for inspection only: they cannot apply alone (S-52)
  static_assert(std::is_same_v<decltype(cc->child_context(0)), const memory_context_i*>);
  std::vector<float> rows(size_t{4} * 8, 1.0F);
  const tensor_view cur = tensor_view::contiguous(rows.data(), dtype::f32, {8, 4, 1, 1});
  std::vector<float> mask(size_t{4} * 64);
  for (const int32_t il : {0, 1}) {
    EXPECT_TRUE(a->cpy_k(il, cur));
    EXPECT_TRUE(a->cpy_v(il, cur));
    EXPECT_NE(a->get_k(il, 0).data, nullptr);
    EXPECT_NE(a->get_v(il, 0).data, nullptr);
    EXPECT_TRUE(a->set_input_kq_mask(il, 0, mask.data(), 64, mask_flags{}));
  }
  {
    batch_builder other;
    other.add_run(0, 4, 2, true);
    balloc.init(other.view(), &m, 1, false);
  }
  const uint64_t d0 = m.state_digest();
  for (const int32_t il : {0, 1}) {
    EXPECT_FALSE(a->cpy_k(il, cur)) << il;
    EXPECT_FALSE(a->cpy_v(il, cur)) << il;
    EXPECT_EQ(a->get_k(il, 0).data, nullptr) << il;
    EXPECT_EQ(a->get_v(il, 0).data, nullptr) << il;
    EXPECT_FALSE(a->set_input_kq_mask(il, 0, mask.data(), 64, mask_flags{})) << il;
  }
  EXPECT_EQ(m.state_digest(), d0);
  // the child contexts share the composite's epoch
  for (size_t i = 0; i < 2; ++i) {
    const auto* kc = dynamic_cast<const kv_cache_context*>(cc->child_context(i));
    ASSERT_NE(kc, nullptr);
    EXPECT_TRUE(kc->batch_expired()) << i;
    EXPECT_EQ(kc->get_ubatch().n_tokens, 0u) << i;
  }
}

TEST(Composite, ChildApplyFailureBreaksTheContext) {
  // child 1 fails to apply after child 0 applied: the context stays unusable,
  // so no later ubatch reaches child 0 alone
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32);
  auto failing = std::make_unique<refusing_kv>(spec, p, [](int32_t il) { return il == 1; });
  const std::shared_ptr<bool> fail = failing->fail_apply;
  std::vector<test_composite::part> parts;
  parts.push_back(make_part(std::make_unique<kv_cache>(spec, p, [](int32_t il) { return il == 0; }),
                            0, "c0", 1));
  parts.push_back(make_part(std::move(failing), 1, "c1", 2));
  test_composite m(spec, p, std::move(parts), equal_split());
  batch_builder b;
  b.add_run(0, 0, 4, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 1, false);
  memory_context_ptr ctx = m.init_batch(balloc, 2, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  *fail = true;
  EXPECT_FALSE(ctx->apply());
  EXPECT_EQ(m.child_memory(0).seq_pos_max(0), 1);
  EXPECT_EQ(m.child_memory(1).seq_pos_max(0), -1);
  EXPECT_FALSE(ctx->apply());  // also a retry of the same ubatch
  EXPECT_TRUE(ctx->next());
  EXPECT_FALSE(ctx->apply());
  EXPECT_EQ(m.child_memory(0).seq_pos_max(0), 1);
  EXPECT_EQ(m.child_memory(1).seq_pos_max(0), -1);
}

TEST(Composite, FailedPreparationChangesNoChild) {  // S-79
  // every child prepares before the first one applies: a child whose
  // preparation fails (an allocation) leaves the child before it unapplied,
  // and the same context applies once the preparation succeeds
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32);
  auto failing = std::make_unique<refusing_kv>(spec, p, [](int32_t il) { return il == 1; });
  refusing_kv* f = failing.get();
  std::vector<test_composite::part> parts;
  parts.push_back(make_part(std::make_unique<kv_cache>(spec, p, [](int32_t il) { return il == 0; }),
                            0, "c0", 1));
  parts.push_back(make_part(std::move(failing), 1, "c1", 2));
  test_composite m(spec, p, std::move(parts), equal_split());
  batch_builder b;
  b.add_run(0, 0, 4, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 1, false);
  memory_context_ptr ctx = m.init_batch(balloc, 2, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  const uint64_t d0 = m.state_digest();
  f->fail_prepare = true;
  EXPECT_FALSE(ctx->apply());
  EXPECT_EQ(m.state_digest(), d0);
  EXPECT_EQ(m.child_memory(0).seq_pos_max(0), -1);
  f->fail_prepare = false;
  ASSERT_TRUE(ctx->apply());  // not broken: nothing was applied
  EXPECT_EQ(m.child_memory(0).seq_pos_max(0), 1);
  EXPECT_EQ(m.child_memory(1).seq_pos_max(0), 1);
  m.check_invariants();
}

TEST(KvIswa, ChildrenNeedNotAgreeOnTheLastPosition) {  // S-88
  // equal last positions of the two children are no invariant: a seq_add on
  // positions that only the base child still holds, or a checkpoint whose
  // last position was removed afterwards, separates them legally
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(64, 1, true, 4);
  {
    kv_cache_iswa m(spec, p);
    ASSERT_EQ(decode_run(m, spec, p, 0, 0, 20), memory_status::success);
    ASSERT_GT(m.get_swa()->seq_pos_min(0), 4);
    m.seq_add(0, 0, 5, 100);
    EXPECT_EQ(m.get_base()->seq_pos_max(0), 104);
    EXPECT_EQ(m.get_swa()->seq_pos_max(0), 19);
    EXPECT_EQ(m.seq_pos_max(0), 19);  // the SWA child's (S-54)
    m.check_invariants();
  }
  {
    kv_cache_iswa m(spec, p);
    ASSERT_EQ(decode_run(m, spec, p, 0, 0, 12), memory_status::success);
    const std::vector<std::byte> ckpt = write_state(m, 0, state_partial_only);
    ASSERT_EQ(decode_run(m, spec, p, 0, 12, 8), memory_status::success);
    ASSERT_TRUE(m.seq_rm(0, 11, 12));
    buffer_reader r(ckpt);
    m.state_read(r, 0, state_partial_only);  // the base child holds 19 >= 11 (S-55)
    EXPECT_EQ(m.get_base()->seq_pos_max(0), 10);
    EXPECT_EQ(m.get_swa()->seq_pos_max(0), 11);
    m.check_invariants();
    // the sequence continues behind both children
    ASSERT_EQ(decode_run(m, spec, p, 0, 12, 2), memory_status::success);
    EXPECT_EQ(m.get_base()->seq_pos_max(0), 13);
    EXPECT_EQ(m.get_swa()->seq_pos_max(0), 13);
  }
}

TEST(Composite, BatchOrderDecidesWhichChildAppliesFirst) {  // S-79
  // the child that can fail applies first: its failure changes nothing and
  // the context can be retried; a failure after another child applied
  // breaks the context (the order of memory_hybrid: recurrent first)
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(32);
  for (const bool failing_first : {true, false}) {
    auto failing = std::make_unique<refusing_kv>(spec, p, [](int32_t il) { return il == 0; });
    const std::shared_ptr<bool> fail = failing->fail_apply;
    std::vector<test_composite::part> parts;
    parts.push_back(make_part(std::move(failing), 0, "c0", 1));
    parts.push_back(make_part(
        std::make_unique<kv_cache>(spec, p, [](int32_t il) { return il == 1; }), 1, "c1", 2));
    test_composite m(spec, p, std::move(parts), equal_split());
    EXPECT_EQ(m.batch_order(), (std::vector<size_t>{0, 1}));
    EXPECT_EQ(code_of([&] { m.set_batch_order({0, 0}); }), errc::invalid_arg);
    EXPECT_EQ(code_of([&] { m.set_batch_order({1}); }), errc::invalid_arg);
    EXPECT_EQ(code_of([&] { m.set_batch_order({0, 2}); }), errc::invalid_arg);
    if (!failing_first) {
      m.set_batch_order({1, 0});
    }
    batch_builder b;
    b.add_run(0, 0, 2, true);
    batch_allocr balloc;
    balloc.init(b.view(), &m, 1, false);
    memory_context_ptr ctx = m.init_batch(balloc, 2, false);
    ASSERT_EQ(ctx->get_status(), memory_status::success);
    *fail = true;
    EXPECT_FALSE(ctx->apply());
    EXPECT_EQ(m.child_memory(0).seq_pos_max(0), -1);
    EXPECT_EQ(m.child_memory(1).seq_pos_max(0), failing_first ? -1 : 1);
    // the injected failure happens once: a retry applies unless broken
    EXPECT_EQ(ctx->apply(), failing_first);
    EXPECT_EQ(m.child_memory(0).seq_pos_max(0), failing_first ? 1 : -1);
    EXPECT_EQ(m.child_memory(1).seq_pos_max(0), 1);
  }
}

TEST(KvIswa, FailedContextsAreInert) {
  composite_context failed(memory_status::failed_prepare);
  EXPECT_EQ(failed.get_status(), memory_status::failed_prepare);
  EXPECT_FALSE(failed.apply());
  EXPECT_FALSE(failed.next());
  EXPECT_EQ(failed.get_ubatch().n_tokens, 0u);
  EXPECT_EQ(failed.attn(), nullptr);
  EXPECT_EQ(failed.recr(), nullptr);
  EXPECT_FALSE(failed.has_layer(0));
  EXPECT_EQ(failed.n_stream(), 0u);
  EXPECT_EQ(failed.get_n_kv(0), 0u);
  EXPECT_FALSE(failed.valid());
}

TEST(KvIswa, InitFullReservesBothChildren) {
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(32, 2, true);
  kv_cache_iswa m(spec, p);
  const uint64_t d0 = m.state_digest();
  memory_context_ptr ctx = m.init_full();
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  attn_context_i* a = ctx->attn();
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a->get_n_kv(0), 32u);
  EXPECT_EQ(a->get_n_kv(1), kv_cache_iswa::swa_size(spec, p));
  EXPECT_GT(ctx->get_ubatch().n_tokens, 0u);
  EXPECT_FALSE(ctx->apply());
  EXPECT_FALSE(ctx->next());
  EXPECT_EQ(m.state_digest(), d0);
}

// ---------------------------------------------------------------------------
// K-shift across children (V5, A4)

TEST(KvIswa, PendingShiftWithoutCanShiftBlocksUntilCleared) {  // C-09, V5
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(32);
  kv_cache_iswa m(spec, p);
  ASSERT_FALSE(m.get_can_shift());
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 8), memory_status::success);
  m.seq_add(0, 4, -1, 2);  // allowed: cap_seq_add
  EXPECT_TRUE(m.get_base()->has_pending_shift());
  EXPECT_TRUE(m.get_swa()->has_pending_shift());
  EXPECT_EQ(decode_run(m, spec, p, 0, 10, 1), memory_status::failed_prepare);
  buffer_writer w;
  EXPECT_EQ(code_of([&] { m.state_write(w); }), errc::pending_update);
  EXPECT_EQ(code_of([&] { m.state_write(w, 0, state_partial_only); }), errc::pending_update);
  EXPECT_EQ(w.n_bytes(), 0u);  // nothing was written
  const shift_fn fn = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>, const rope_spec&) {
  };
  EXPECT_EQ(m.init_update(&fn, false)->get_status(), memory_status::failed_compute);
  EXPECT_FALSE(m.init_update(&fn, false)->apply());
  EXPECT_EQ(decode_run(m, spec, p, 0, 10, 1), memory_status::failed_prepare);
  m.clear(true);
  EXPECT_EQ(m.init_update(&fn, false)->get_status(), memory_status::no_update);
  EXPECT_EQ(decode_run(m, spec, p, 0, 0, 2), memory_status::success);
}

TEST(KvIswa, ShiftRunsOnEveryChildWithAPendingShift) {
  const model_memory_spec spec = iswa_spec();
  memory_params p = iswa_params(32);
  p.swa_full = true;
  kv_cache_iswa m(spec, p);
  ASSERT_TRUE(m.get_can_shift());
  EXPECT_EQ(m.init_update(nullptr, false)->get_status(), memory_status::no_update);
  ASSERT_EQ(decode_run(m, spec, p, 0, 0, 8), memory_status::success);
  ASSERT_TRUE(m.seq_rm(0, 2, 4));
  m.seq_add(0, 4, -1, -2);
  std::vector<int32_t> calls;
  bool fail_swa = true;
  const shift_fn fn = [&](int32_t il, uint32_t, tensor_view, std::span<const pos_t> delta,
                          const rope_spec&) {
    EXPECT_EQ(delta[0], 0);
    if (il == 1 && fail_swa) {
      fail_swa = false;
      throw error(errc::internal, "injected shift failure");
    }
    calls.push_back(il);
  };
  memory_context_ptr u = m.init_update(&fn, false);
  ASSERT_EQ(u->get_status(), memory_status::success);
  EXPECT_EQ(u->attn(), nullptr);
  EXPECT_FALSE(u->apply());  // the SWA child failed; the base child is shifted
  EXPECT_EQ(calls, std::vector<int32_t>{0});
  EXPECT_FALSE(m.get_base()->has_pending_shift());
  EXPECT_TRUE(m.get_swa()->has_pending_shift());
  EXPECT_EQ(decode_run(m, spec, p, 0, 6, 1), memory_status::failed_prepare);
  // the next update resumes: only the SWA child still has a shift
  u = m.init_update(&fn, false);
  ASSERT_EQ(u->get_status(), memory_status::success);
  EXPECT_TRUE(u->apply());
  EXPECT_EQ(calls, (std::vector<int32_t>{0, 1}));
  EXPECT_EQ(m.init_update(&fn, false)->get_status(), memory_status::no_update);
  EXPECT_EQ(m.seq_pos_min(0), 0);
  EXPECT_EQ(m.seq_pos_max(0), 5);
  EXPECT_EQ(decode_run(m, spec, p, 0, 6, 1), memory_status::success);
  m.check_invariants();
}

TEST(KvIswa, RetryOfTheSameUpdateContextResumes) {  // S-47 across children
  const model_memory_spec spec = iswa_spec();
  memory_params p = iswa_params(32);
  p.swa_full = true;
  for (const int32_t fail_il : {0, 1}) {
    SCOPED_TRACE(fail_il);
    kv_cache_iswa m(spec, p);
    ASSERT_EQ(decode_run(m, spec, p, 0, 0, 8), memory_status::success);
    m.seq_add(0, 4, -1, -2);
    std::vector<int32_t> calls;
    bool fail = true;
    const shift_fn fn = [&](int32_t il, uint32_t, tensor_view, std::span<const pos_t>,
                            const rope_spec&) {
      if (il == fail_il && fail) {
        fail = false;
        throw error(errc::internal, "injected shift failure");
      }
      calls.push_back(il);
    };
    memory_context_ptr u = m.init_update(&fn, false);
    ASSERT_EQ(u->get_status(), memory_status::success);
    EXPECT_FALSE(u->apply());
    EXPECT_TRUE(m.get_base()->has_pending_shift() || m.get_swa()->has_pending_shift());
    EXPECT_TRUE(u->apply());  // like a kv_cache update context (S-47)
    EXPECT_FALSE(m.get_base()->has_pending_shift());
    EXPECT_FALSE(m.get_swa()->has_pending_shift());
    std::sort(calls.begin(), calls.end());
    EXPECT_EQ(calls, (std::vector<int32_t>{0, 1}));  // every layer rotated exactly once
    EXPECT_FALSE(u->apply());                        // nothing left
    EXPECT_EQ(calls.size(), 2u);
    EXPECT_EQ(decode_run(m, spec, p, 0, 6, 1), memory_status::success);
    m.check_invariants();
  }
  // the same retry on a plain kv_cache
  const model_memory_spec full =
      iswa_spec(swa_type::none, 0, {layer_kind::attn_full, layer_kind::attn_full});
  kv_cache kv(full, p);
  ASSERT_EQ(decode_run(kv, full, p, 0, 0, 8), memory_status::success);
  kv.seq_add(0, 4, -1, -2);
  bool fail = true;
  const shift_fn fn = [&](int32_t, uint32_t, tensor_view, std::span<const pos_t>,
                          const rope_spec&) {
    if (fail) {
      fail = false;
      throw error(errc::internal, "injected shift failure");
    }
  };
  memory_context_ptr u = kv.init_update(&fn, false);
  EXPECT_FALSE(u->apply());
  EXPECT_TRUE(u->apply());
  EXPECT_FALSE(kv.has_pending_shift());
}

TEST(KvIswa, RemovingTheShiftedCellsUnblocksAMemoryThatCannotShift) {  // S-53, S-63
  const model_memory_spec spec = iswa_spec();
  const memory_params p = iswa_params(32, 2, true);
  const shift_fn fn = [](int32_t, uint32_t, tensor_view, std::span<const pos_t> delta,
                         const rope_spec&) {
    for (const pos_t d : delta) {
      EXPECT_EQ(d, 0);
    }
  };
  struct removal {
    seq_id_t seq;
    pos_t p0;
    pos_t p1;
    bool unblocks;
  };
  for (const removal rm : {removal{0, -1, -1, true}, removal{0, 6, -1, true},
                           removal{-1, -1, -1, true}, removal{0, 7, -1, false}}) {
    SCOPED_TRACE(std::to_string(rm.seq) + " " + std::to_string(rm.p0));
    kv_cache_iswa m(spec, p);
    ASSERT_FALSE(m.get_can_shift());
    ASSERT_EQ(decode_run(m, spec, p, 0, 0, 8), memory_status::success);
    ASSERT_EQ(decode_run(m, spec, p, 1, 0, 8), memory_status::success);
    m.seq_add(0, 4, -1, 2);  // 4..7 -> 6..9
    EXPECT_EQ(m.init_update(&fn, false)->get_status(), memory_status::failed_compute);
    ASSERT_TRUE(m.seq_rm(rm.seq, rm.p0, rm.p1));
    EXPECT_TRUE(m.get_base()->has_pending_shift());  // like llama.cpp: the flag stays
    memory_context_ptr u = m.init_update(&fn, false);
    if (!rm.unblocks) {
      // a moved cell is left (position 6, shift 2): the shift stays pending
      EXPECT_EQ(u->get_status(), memory_status::failed_compute);
      EXPECT_EQ(decode_run(m, spec, p, 1, 8, 1), memory_status::failed_prepare);
      continue;
    }
    ASSERT_EQ(u->get_status(), memory_status::success);
    EXPECT_TRUE(u->apply());
    EXPECT_FALSE(m.get_base()->has_pending_shift());
    EXPECT_FALSE(m.get_swa()->has_pending_shift());
    EXPECT_EQ(m.init_update(&fn, false)->get_status(), memory_status::no_update);
    if (rm.seq == 0) {
      EXPECT_EQ(decode_run(m, spec, p, 1, 8, 1), memory_status::success);  // untouched sequence
    }
    buffer_writer w;
    m.state_write(w);
    EXPECT_GT(w.n_bytes(), 0u);
    m.check_invariants();
  }
}

TEST(Composite, ConstructionRulesAreChecked) {
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = iswa_params(16);
  const auto two = [&](uint32_t tag1, const char* name1, int32_t layer1) {
    std::vector<test_composite::part> parts;
    parts.push_back(make_part(
        std::make_unique<kv_cache>(spec, p, [](int32_t il) { return il == 0; }), 0, "c0", 1));
    parts.push_back(make_part(
        std::make_unique<kv_cache>(spec, p, [layer1](int32_t il) { return il == layer1; }), layer1,
        name1, tag1));
    return std::make_unique<test_composite>(spec, p, std::move(parts), equal_split());
  };
  EXPECT_NE(two(2, "c1", 1), nullptr);
  EXPECT_EQ(code_of([&] { static_cast<void>(two(1, "c1", 1)); }), errc::invalid_arg);  // tag
  EXPECT_EQ(code_of([&] { static_cast<void>(two(2, "c0", 1)); }), errc::invalid_arg);  // name
  EXPECT_EQ(code_of([&] { static_cast<void>(two(2, "c1", 0)); }), errc::invalid_arg);  // layer
  EXPECT_EQ(code_of([&] { test_composite m(spec, p, {}, equal_split()); }), errc::invalid_arg);
}

}  // namespace
}  // namespace babe::kv::test
