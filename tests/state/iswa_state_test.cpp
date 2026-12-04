// State I/O of kv_cache_iswa (docs/plan.md section 7 "state_partial_only",
// 13.4 P-STATE; docs/state-format.md "Composite payload"; semantics.md
// S-55): one tagged section per child, roundtrips of the whole memory and of
// single sequences, the atomic partial read (SWA child restored, base child
// truncated behind the restored position), atomicity of every failed read
// across both children (truncation at every byte, a refused commit point,
// a malformed second section) and the host envelope (memory kind, format id).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/kv_cells.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <set>
#include <span>
#include <string>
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
uint64_t u64_at(const std::vector<std::byte>& b, size_t off) {
  uint64_t v = 0;
  std::memcpy(&v, b.data() + off, 8);
  return v;
}
void put_u32_at(std::vector<std::byte>& b, size_t off, uint32_t v) {
  std::memcpy(b.data() + off, &v, 4);
}
void put_u64_at(std::vector<std::byte>& b, size_t off, uint64_t v) {
  std::memcpy(b.data() + off, &v, 8);
}

constexpr uint32_t n_swa = 4;

/// Layer 0 attn_full, layer 1 attn_swa (2 KV heads of 32, RoPE, window 4).
model_memory_spec iswa_state_spec() {
  model_memory_spec s = state_spec();
  s.layers[1].kind = layer_kind::attn_swa;
  s.swa = swa_type::standard;
  s.n_swa = n_swa;
  return s;
}

/// n_ubatch 4: the SWA child has min(kv_size, 4 * k + 4) cells.
memory_params iswa_state_params(uint32_t kv_size, uint32_t n_seq_max = 1, bool unified = false,
                                dtype t = dtype::f32) {
  memory_params p = state_params(kv_size, n_seq_max, unified, t, t);
  p.n_ubatch = 4;
  return p;
}

/// Decodes n tokens of s at p0.. with K/V data (state_val) in every layer.
void decode_iswa(kv_cache_iswa& m, seq_id_t s, pos_t p0, uint32_t n) {
  batch_builder b;
  b.add_run(s, p0, n, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, m.params().n_seq_max, false);
  memory_context_ptr ctx = m.init_batch(balloc, m.params().n_ubatch, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  const model_memory_spec& spec = m.spec();
  do {
    ASSERT_TRUE(ctx->apply());
    const ubatch& ub = ctx->get_ubatch();
    attn_context_i* a = ctx->attn();
    ASSERT_NE(a, nullptr);
    for (int32_t il = 0; il < static_cast<int32_t>(spec.layers.size()); ++il) {
      for (const bool is_v : {false, true}) {
        const uint32_t n_embd = is_v ? spec.n_embd_v_gqa(il) : spec.n_embd_k_gqa(il);
        std::vector<float> rows;
        for (uint32_t t = 0; t < ub.n_tokens; ++t) {
          for (uint32_t d = 0; d < n_embd; ++d) {
            rows.push_back(state_val(ub.seq_id[t][0], ub.pos[t], il, d, is_v));
          }
        }
        const tensor_view cur =
            tensor_view::contiguous(rows.data(), dtype::f32, {n_embd, ub.n_tokens, 1, 1});
        ASSERT_TRUE(is_v ? a->cpy_v(il, cur) : a->cpy_k(il, cur));
      }
    }
  } while (ctx->next());
  m.check_invariants();
}

/// Content of both children (cells by sequences and position, with bytes).
struct both {
  std::vector<cell_content> base, swa;
  bool operator==(const both&) const = default;
};
both content_of(const kv_cache_iswa& m, seq_id_t seq = -1, seq_id_t as = -1) {
  return {content(*m.get_base(), seq, as), content(*m.get_swa(), seq, as)};
}

/// Positions of `seq` in a cache.
std::set<pos_t> positions(const kv_cache& kv, seq_id_t seq) {
  std::set<pos_t> out;
  const kv_cells& c = kv.cells(kv.seq_to_stream(seq));
  for (uint32_t i = 0; i < c.size(); ++i) {
    if (!c.is_empty(i) && c.seq_has(i, seq)) {
      out.insert(c.pos_get(i));
    }
  }
  return out;
}

// --- payload layout -----------------------------------------------------------

TEST(IswaState, OneTaggedSectionPerChild) {
  kv_cache_iswa m(iswa_state_spec(), iswa_state_params(32));
  ASSERT_EQ(m.get_swa()->get_size(), 8u);
  decode_iswa(m, 0, 0, 12);
  for (const seq_id_t seq : {-1, 0}) {
    const std::vector<std::byte> p = write_payload(m, seq);
    const std::vector<std::byte> pb = write_payload(*m.get_base(), seq);
    const std::vector<std::byte> ps = write_payload(*m.get_swa(), seq);
    ASSERT_EQ(p.size(), 4 + (4 + 8 + pb.size()) + (4 + 8 + ps.size()));
    EXPECT_EQ(m.state_size(seq), p.size());
    EXPECT_EQ(u32_at(p, 0), 2u);
    EXPECT_EQ(u32_at(p, 4), kv_cache_iswa::tag_base);
    EXPECT_EQ(u64_at(p, 8), pb.size());
    EXPECT_TRUE(std::equal(pb.begin(), pb.end(), p.begin() + 16));
    const size_t s1 = 16 + pb.size();
    EXPECT_EQ(u32_at(p, s1), kv_cache_iswa::tag_swa);
    EXPECT_EQ(u64_at(p, s1 + 4), ps.size());
    EXPECT_TRUE(std::equal(ps.begin(), ps.end(), p.begin() + static_cast<ptrdiff_t>(s1 + 12)));
    // partial: the SWA section only
    const std::vector<std::byte> q = write_payload(m, seq, state_partial_only);
    const std::vector<std::byte> qs = write_payload(*m.get_swa(), seq, state_partial_only);
    EXPECT_EQ(write_payload(*m.get_base(), seq, state_partial_only).size(), 0u);
    ASSERT_EQ(q.size(), 4 + 4 + 8 + qs.size());
    EXPECT_EQ(m.state_size(seq, state_partial_only), q.size());
    EXPECT_EQ(u32_at(q, 0), 1u);
    EXPECT_EQ(u32_at(q, 4), kv_cache_iswa::tag_swa);
    EXPECT_EQ(u64_at(q, 8), qs.size());
    EXPECT_TRUE(std::equal(qs.begin(), qs.end(), q.begin() + 16));
  }
  // a sequence state of the SWA child keeps only the window of its last position
  const std::vector<std::byte> ps = write_payload(*m.get_swa(), 0);
  EXPECT_EQ(u32_at(ps, 4), n_swa);  // cell count: positions 8..11
}

// --- roundtrips ------------------------------------------------------------------

TEST(IswaState, WholeMemoryRoundtrip) {
  for (const bool unified : {true, false}) {
    for (const dtype t : {dtype::f32, dtype::f16, dtype::q8_0}) {
      SCOPED_TRACE(std::string(unified ? "unified " : "streams ") + traits(t).name);
      const memory_params p = iswa_state_params(32, 2, unified, t);
      kv_cache_iswa a(iswa_state_spec(), p);
      decode_iswa(a, 0, 0, 14);  // the SWA child reuses cells
      decode_iswa(a, 1, 0, 5);
      ASSERT_TRUE(a.seq_rm(1, 1, 2));
      const std::vector<std::byte> payload = write_payload(a);
      EXPECT_EQ(write_payload(a), payload);  // deterministic
      kv_cache_iswa b(iswa_state_spec(), p);
      decode_iswa(b, 1, 0, 9);
      buffer_reader r(payload);
      b.state_read(r);
      EXPECT_EQ(r.n_remaining(), 0u);
      b.check_invariants();
      EXPECT_EQ(content_of(b), content_of(a));
      EXPECT_EQ(write_payload(b), payload);
      for (const seq_id_t s : {0, 1}) {
        EXPECT_EQ(b.seq_pos_min(s), a.seq_pos_min(s));
        EXPECT_EQ(b.seq_pos_max(s), a.seq_pos_max(s));
      }
      decode_iswa(b, 0, 14, 2);  // continues
    }
  }
}

TEST(IswaState, SequenceIntoAnotherSequence) {
  const memory_params p = iswa_state_params(32, 2, false);
  kv_cache_iswa a(iswa_state_spec(), p);
  decode_iswa(a, 0, 0, 11);
  const std::vector<std::byte> one = write_payload(a, 0);
  kv_cache_iswa c(iswa_state_spec(), p);
  decode_iswa(c, 0, 0, 3);
  decode_iswa(c, 1, 0, 6);
  const both seq0 = content_of(c, 0);
  buffer_reader r(one);
  c.state_read(r, 1);
  c.check_invariants();
  EXPECT_EQ(content_of(c, 0), seq0);  // the other sequence is untouched
  EXPECT_EQ(content(*c.get_base(), 1), content(*a.get_base(), 0, 1));
  // the SWA child gets the window of the saved sequence (positions 7..10)
  EXPECT_EQ(positions(*c.get_swa(), 1), (std::set<pos_t>{7, 8, 9, 10}));
  EXPECT_EQ(c.seq_pos_min(1), 7);
  EXPECT_EQ(c.seq_pos_max(1), 10);
  decode_iswa(c, 1, 11, 2);
}

TEST(IswaState, PartialReadRestoresTheWindowAndTruncatesTheBase) {
  for (const bool unified : {true, false}) {
    SCOPED_TRACE(unified ? "unified" : "streams");
    const memory_params p = iswa_state_params(32, 2, unified);
    kv_cache_iswa m(iswa_state_spec(), p);
    decode_iswa(m, 0, 0, 12);
    decode_iswa(m, 1, 0, 3);
    const std::vector<std::byte> ckpt = write_payload(m, 0, state_partial_only);
    const std::vector<cell_content> base_at = content(*m.get_base(), 0);
    const std::set<pos_t> window{8, 9, 10, 11};
    const both other = content_of(m, 1);
    decode_iswa(m, 0, 12, 16);  // the window moves on
    ASSERT_GT(m.seq_pos_min(0), 11);
    buffer_reader r(ckpt);
    m.state_read(r, 0, state_partial_only);
    m.check_invariants();
    EXPECT_EQ(positions(*m.get_swa(), 0), window);
    EXPECT_EQ(content(*m.get_base(), 0), base_at);  // 12..27 removed in the same call
    EXPECT_EQ(m.seq_pos_min(0), 8);
    EXPECT_EQ(m.seq_pos_max(0), 11);
    EXPECT_EQ(content_of(m, 1), other);
    decode_iswa(m, 0, 12, 2);

    // every sequence at once (seq -1): each one is truncated behind its own
    // restored position
    const std::vector<std::byte> all = write_payload(m, -1, state_partial_only);
    decode_iswa(m, 0, 14, 6);
    decode_iswa(m, 1, 3, 6);
    buffer_reader r2(all);
    m.state_read(r2, -1, state_partial_only);
    m.check_invariants();
    EXPECT_EQ(m.get_base()->seq_pos_max(0), 13);
    EXPECT_EQ(m.get_base()->seq_pos_max(1), 2);
    EXPECT_EQ(m.seq_pos_max(0), 13);
    EXPECT_EQ(m.seq_pos_max(1), 2);
  }
}

TEST(IswaState, PartialReadNeedsTheBaseChildUpToTheRestoredPosition) {  // S-63
  for (const bool unified : {true, false}) {
    SCOPED_TRACE(unified ? "unified" : "streams");
    const memory_params p = iswa_state_params(64, 2, unified);
    kv_cache_iswa m(iswa_state_spec(), p);
    decode_iswa(m, 0, 0, 12);
    const std::vector<std::byte> ckpt = write_payload(m, 0, state_partial_only);  // 8..11
    const std::vector<std::byte> all = write_payload(m, -1, state_partial_only);
    const auto refused = [&](seq_id_t dst, const std::vector<std::byte>& payload,
                             const std::string& what) {
      const uint64_t d0 = m.state_digest();
      const uint64_t db = m.get_base()->state_digest();
      const uint64_t ds = m.get_swa()->state_digest();
      buffer_reader r(payload);
      EXPECT_EQ(code_of([&] { m.state_read(r, dst, state_partial_only); }), errc::state_mismatch)
          << what;
      EXPECT_EQ(m.state_digest(), d0) << what;
      EXPECT_EQ(m.get_base()->state_digest(), db) << what;
      EXPECT_EQ(m.get_swa()->state_digest(), ds) << what;
    };
    refused(1, ckpt, "into an empty sequence");
    decode_iswa(m, 1, 0, 6);
    refused(1, ckpt, "into a shorter sequence (0..5)");
    // the base child of sequence 0 lost 9..11 behind the composite's back
    ASSERT_TRUE(m.get_base()->seq_rm(0, 9, -1));
    refused(0, ckpt, "into its own sequence with a shortened base child");
    refused(-1, all, "every sequence, one of them shortened");
    // base children that cover the restored position: the reads succeed
    ASSERT_TRUE(m.seq_rm(0, -1, -1));
    decode_iswa(m, 0, 0, 16);
    decode_iswa(m, 1, 6, 8);  // 0..13
    for (const seq_id_t dst : {0, 1}) {
      buffer_reader r(ckpt);
      m.state_read(r, dst, state_partial_only);
      m.check_invariants();
      EXPECT_EQ(m.get_base()->seq_pos_max(dst), 11);
      EXPECT_EQ(positions(*m.get_swa(), dst), (std::set<pos_t>{8, 9, 10, 11}));
      decode_iswa(m, dst, 12, 2);
    }
  }
}

TEST(IswaState, EmptyPartialStateClearsTheSequence) {  // S-44 across children
  kv_cache_iswa a(iswa_state_spec(), iswa_state_params(32, 2, false));
  decode_iswa(a, 1, 0, 3);
  const std::vector<std::byte> empty = write_payload(a, 0, state_partial_only);
  decode_iswa(a, 0, 0, 6);
  buffer_reader r(empty);
  a.state_read(r, 0, state_partial_only);
  EXPECT_EQ(a.get_base()->seq_pos_max(0), -1);
  EXPECT_EQ(a.get_swa()->seq_pos_max(0), -1);
  EXPECT_EQ(a.seq_pos_max(1), 2);
  a.check_invariants();
}

// --- atomicity ----------------------------------------------------------------------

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

TEST(IswaState, EveryFailedReadLeavesBothChildrenUnchanged) {  // P-STATE, S-44, S-55
  const memory_params p = iswa_state_params(32, 2, true);
  kv_cache_iswa a(iswa_state_spec(), p);
  decode_iswa(a, 0, 0, 13);
  decode_iswa(a, 1, 0, 4);
  kv_cache_iswa b(iswa_state_spec(), p);
  decode_iswa(b, 0, 0, 20);
  decode_iswa(b, 1, 0, 5);  // the base child covers every restored position (S-63)
  const uint64_t d0 = b.state_digest();
  const uint64_t db = b.get_base()->state_digest();
  const uint64_t ds = b.get_swa()->state_digest();
  const std::vector<std::byte> w0 = write_payload(b);
  const auto unchanged = [&](const std::string& what) {
    EXPECT_EQ(b.state_digest(), d0) << what;
    EXPECT_EQ(b.get_base()->state_digest(), db) << what;
    EXPECT_EQ(b.get_swa()->state_digest(), ds) << what;
    b.check_invariants();
  };
  struct read_case {
    seq_id_t seq;
    uint32_t flags;
  };
  for (const read_case rc : {read_case{-1, state_all}, read_case{0, state_all},
                             read_case{0, state_partial_only}, read_case{-1, state_partial_only}}) {
    const std::vector<std::byte> payload = write_payload(a, rc.seq, rc.flags);
    const std::string tag =
        "seq " + std::to_string(rc.seq) + " flags " + std::to_string(rc.flags) + " ";
    // truncated anywhere: in the section headers, in the base section and in
    // the SWA section after the base section was read completely (every byte
    // around the headers and section boundaries, every 41st elsewhere)
    std::set<size_t> cuts;
    size_t section = 4;
    for (uint32_t i = 0; i < u32_at(payload, 0); ++i) {
      for (size_t k = section > 8 ? section - 8 : 0; k < section + 40; ++k) {
        cuts.insert(k);
      }
      section += 12 + static_cast<size_t>(u64_at(payload, section + 4));
    }
    for (size_t k = 0; k < payload.size(); k += 41) {
      cuts.insert(k);
    }
    cuts.insert(payload.size() - 1);
    for (const size_t k : cuts) {
      if (k >= payload.size()) {
        continue;
      }
      const std::vector<std::byte> cut(payload.begin(),
                                       payload.begin() + static_cast<ptrdiff_t>(k));
      buffer_reader r(cut);
      EXPECT_NE(code_of([&] { b.state_read(r, rc.seq, rc.flags); }), errc::ok)
          << tag << "truncated at " << k;
      unchanged(tag + "truncated at " + std::to_string(k));
    }
    // refused at the commit point, after everything was read
    refusing_reader rr(payload);
    EXPECT_EQ(code_of([&] { b.state_read(rr, rc.seq, rc.flags); }), errc::state_format);
    EXPECT_EQ(rr.commits, 1);
    EXPECT_EQ(rr.n_bytes(), payload.size());
    unchanged(tag + "commit point");
  }
  // a malformed second section: the base section was staged, then the SWA
  // section names another stream count
  std::vector<std::byte> bad = write_payload(a);
  const size_t s1 = 16 + static_cast<size_t>(u64_at(bad, 8));
  ASSERT_EQ(u32_at(bad, s1), kv_cache_iswa::tag_swa);
  put_u32_at(bad, s1 + 12, 7);  // n_stream of the SWA payload
  buffer_reader r(bad);
  EXPECT_EQ(code_of([&] { b.state_read(r); }), errc::state_mismatch);
  unchanged("malformed SWA section");
  EXPECT_EQ(write_payload(b), w0);
}

TEST(IswaState, CommitRefusesAStaleStage) {  // composable_i::commit_state_read
  for (const uint32_t flags : {uint32_t{state_all}, uint32_t{state_partial_only}}) {
    SCOPED_TRACE(flags);
    kv_cache_iswa m(iswa_state_spec(), iswa_state_params(32));
    decode_iswa(m, 0, 0, 8);
    const std::vector<std::byte> payload = write_payload(m, -1, flags);
    decode_iswa(m, 0, 8, 4);
    buffer_reader r(payload);
    const std::unique_ptr<detail::state_stage> st = m.stage_state_read(r, -1, flags);
    ASSERT_NE(st, nullptr);
    // one child changes behind the composite's back after staging
    ASSERT_TRUE(m.get_swa()->seq_rm(0, 11, -1));
    const uint64_t db = m.get_base()->state_digest();
    const uint64_t ds = m.get_swa()->state_digest();
    EXPECT_FALSE(m.commit_state_read(*st));
    EXPECT_EQ(m.get_base()->state_digest(), db);  // not half restored
    EXPECT_EQ(m.get_swa()->state_digest(), ds);
    m.check_invariants();
    // a fresh stage commits once
    buffer_reader r2(payload);
    const std::unique_ptr<detail::state_stage> st2 = m.stage_state_read(r2, -1, flags);
    EXPECT_TRUE(m.commit_state_read(*st2));
    EXPECT_FALSE(m.commit_state_read(*st2));
    EXPECT_EQ(m.seq_pos_max(0), 7);
    m.check_invariants();
  }
  // the same contract for a plain kv_cache
  kv_cache kv(state_spec(), state_params(32));
  decode_run_data(kv, 0, 0, 6);
  const std::vector<std::byte> payload = write_payload(kv);
  decode_run_data(kv, 0, 6, 2);
  buffer_reader r(payload);
  const std::unique_ptr<detail::state_stage> st = kv.stage_state_read(r, -1, state_all);
  ASSERT_TRUE(kv.seq_rm(0, 7, -1));
  const uint64_t d0 = kv.state_digest();
  EXPECT_FALSE(kv.commit_state_read(*st));
  EXPECT_EQ(kv.state_digest(), d0);
  EXPECT_EQ(kv.seq_pos_max(0), 6);
}

TEST(IswaState, SectionErrorsAreStateFormat) {
  kv_cache_iswa a(iswa_state_spec(), iswa_state_params(32));
  decode_iswa(a, 0, 0, 9);
  kv_cache_iswa b(iswa_state_spec(), iswa_state_params(32));
  decode_iswa(b, 0, 0, 3);
  const uint64_t d0 = b.state_digest();
  const std::vector<std::byte> good = write_payload(a);
  const size_t len0 = static_cast<size_t>(u64_at(good, 8));
  const auto refused = [&](const std::vector<std::byte>& p, seq_id_t seq, uint32_t flags, errc code,
                           const std::string& what) {
    buffer_reader r(p);
    EXPECT_EQ(code_of([&] { b.state_read(r, seq, flags); }), code) << what;
    EXPECT_EQ(b.state_digest(), d0) << what;
  };
  std::vector<std::byte> p = good;
  put_u32_at(p, 0, 3);
  refused(p, -1, state_all, errc::state_format, "three sections");
  p = good;
  put_u32_at(p, 4, kv_cache_iswa::tag_swa);
  refused(p, -1, state_all, errc::state_format, "wrong tag");
  p = good;
  put_u64_at(p, 8, len0 - 1);
  refused(p, -1, state_all, errc::state_format, "base section one byte short");
  p = good;
  put_u64_at(p, 8, len0 + 4);
  p.insert(p.begin() + static_cast<ptrdiff_t>(16 + len0), 4, std::byte{0});
  refused(p, -1, state_all, errc::state_format, "trailing bytes in the base section");
  // trailing bytes in the last section: everything else of the payload is
  // well-formed, only the section length gives them away
  p = good;
  const size_t s1 = 16 + len0;
  ASSERT_EQ(u32_at(p, s1), kv_cache_iswa::tag_swa);
  put_u64_at(p, s1 + 4, u64_at(p, s1 + 4) + 4);
  p.insert(p.end(), 4, std::byte{0});
  refused(p, -1, state_all, errc::state_format, "trailing bytes in the SWA section");
  {
    buffer_reader r(p);
    std::string msg;
    try {
      b.state_read(r);
    } catch (const error& e) {
      msg = e.what();
    }
    EXPECT_NE(msg.find("'swa' has 4 bytes after its payload"), std::string::npos) << msg;
  }
  refused(write_payload(a, -1, state_partial_only), -1, state_all, errc::state_format,
          "a partial state read as a whole state");
  refused(good, -1, state_partial_only, errc::state_format, "a whole state read as partial");
  refused(good, -1, 4, errc::invalid_arg, "unknown flags");
  refused(good, 3, state_all, errc::invalid_arg, "invalid sequence");
  b.check_invariants();
}

TEST(IswaState, InvalidArgumentsAndPendingShift) {  // V5
  kv_cache_iswa m(iswa_state_spec(), iswa_state_params(32, 2, false));
  decode_iswa(m, 0, 0, 6);
  buffer_writer w;
  EXPECT_EQ(code_of([&] { m.state_write(w, 2); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { m.state_write(w, -1, 4); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.state_size(-1, 2)); }), errc::invalid_arg);
  EXPECT_EQ(w.n_bytes(), 0u);
  for (const seq_id_t seq : {-1, 0, 1}) {
    for (const uint32_t flags : {uint32_t{state_all}, uint32_t{state_partial_only}}) {
      EXPECT_EQ(m.state_size(seq, flags), write_payload(m, seq, flags).size());
    }
  }
  m.seq_add(0, 2, -1, 3);
  EXPECT_EQ(code_of([&] { m.state_write(w); }), errc::pending_update);
  EXPECT_EQ(code_of([&] { m.state_write(w, 0, state_partial_only); }), errc::pending_update);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.state_size(1)); }), errc::pending_update);
  EXPECT_EQ(w.n_bytes(), 0u);  // nothing was written before the refusal
}

TEST(IswaState, FailedPrepareLeavesStateWriteByteIdentical) {  // V1
  kv_cache_iswa m(iswa_state_spec(), iswa_state_params(16));
  decode_iswa(m, 0, 0, 13);
  const std::vector<std::byte> before = write_payload(m);
  batch_builder b;
  b.add_run(0, 13, 4, true);  // 4 tokens, 3 free cells in the base child
  batch_allocr balloc;
  balloc.init(b.view(), &m, 1, false);
  EXPECT_EQ(m.init_batch(balloc, 4, false)->get_status(), memory_status::failed_prepare);
  EXPECT_EQ(write_payload(m), before);
}

// --- host envelope --------------------------------------------------------------------

TEST(IswaState, EnvelopeNamesTheCompositeAndItsModel) {
  const model_memory_spec spec = iswa_state_spec();
  const memory_params p = iswa_state_params(32, 2, false);
  kv_cache_iswa a(spec, p);
  decode_iswa(a, 0, 0, 10);
  decode_iswa(a, 1, 0, 4);
  buffer_writer w;
  save_state(a, spec, p, w, -1, state_all);
  const std::vector<std::byte> whole = w.take();
  const state_blob_info info = verify_state_blob(whole);
  EXPECT_EQ(info.header.state_format_id, "babe.kv_iswa.1");
  EXPECT_EQ(info.header.kind, memory_kind::attention_swa);
  EXPECT_EQ(info.header.spec_fingerprint, spec.fingerprint());
  EXPECT_EQ(info.payload_bytes, a.state_size());
  EXPECT_EQ(saved_state_size(a, spec, p), whole.size());

  kv_cache_iswa b(spec, p);
  {
    buffer_reader r(whole);
    load_state(b, spec, p, r);
  }
  EXPECT_EQ(content_of(b), content_of(a));

  // a checkpoint through the envelope: partial state of sequence 0
  buffer_writer cw;
  save_state(a, spec, p, cw, 0, state_partial_only);
  const std::vector<std::byte> ckpt = cw.take();
  decode_iswa(b, 0, 10, 8);
  {
    buffer_reader r(ckpt);
    load_state(b, spec, p, r, 0, state_partial_only);
  }
  EXPECT_EQ(b.seq_pos_max(0), 9);
  EXPECT_EQ(b.get_base()->seq_pos_max(0), 9);
  b.check_invariants();

  const uint64_t d0 = b.state_digest();
  const auto refused = [&](const std::vector<std::byte>& blob, const model_memory_spec& s,
                           seq_id_t seq, uint32_t flags, errc code, const std::string& what) {
    buffer_reader r(blob);
    EXPECT_EQ(code_of([&] { load_state(b, s, p, r, seq, flags); }), code) << what;
    EXPECT_EQ(b.state_digest(), d0) << what;
  };
  refused(ckpt, spec, 0, state_all, errc::state_mismatch, "flags differ");
  model_memory_spec other = spec;
  other.n_swa = 5;
  refused(whole, other, -1, state_all, errc::state_mismatch, "another window");
  std::vector<std::byte> damaged = whole;
  damaged[damaged.size() - 20] ^= std::byte{0x10};  // K/V data of the SWA section
  refused(damaged, spec, -1, state_all, errc::state_format, "damaged payload (CRC)");
  // a kv state is not an iSWA state (format id)
  kv_cache plain(state_spec(), state_params(32));
  decode_run_data(plain, 0, 0, 3);
  buffer_writer kw;
  save_state(plain, state_spec(), state_params(32), kw, -1, state_all);
  refused(kw.take(), spec, -1, state_all, errc::state_mismatch, "a kv state");
}

}  // namespace
}  // namespace babe::kv::test
