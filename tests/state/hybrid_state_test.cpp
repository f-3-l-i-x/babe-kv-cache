// State I/O of memory_hybrid (docs/plan.md section 9 "State", 13.4
// P-STATE; docs/state-format.md "hybrid"; semantics.md S-78): one tagged
// section per child, state_partial_only = the recurrent section (plus the
// windowed attention section of a pure-SWA attention part), roundtrips of
// the whole memory and of single sequences, the atomic partial read (the
// recurrent state restored and the attention child truncated behind the
// restored position in the same call, so that H1 holds at once), atomicity
// of every failed read across both children (truncation at every byte, a
// refused commit point, a damaged second section, an H1 mismatch) and the
// host envelope (memory kind hybrid).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/state.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "batch_builder.hpp"
#include "hybrid_test_util.hpp"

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

std::string what_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.what();
  }
  return {};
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

/// The payload of section k (0-based) of a composite payload.
std::vector<std::byte> section(const std::vector<std::byte>& p, uint32_t k, uint32_t* tag) {
  size_t off = 4;
  for (uint32_t i = 0; i < k; ++i) {
    off += 12 + static_cast<size_t>(u64_at(p, off + 4));
  }
  *tag = u32_at(p, off);
  const auto len = static_cast<size_t>(u64_at(p, off + 4));
  return {p.begin() + static_cast<ptrdiff_t>(off + 12),
          p.begin() + static_cast<ptrdiff_t>(off + 12 + len)};
}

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

TEST(HybridState, SectionsAreTheChildPayloads) {  // C5, S-78
  memory_hybrid m(hyb_spec(), hyb_params(32, 2, true));
  hyb_engine e(m);
  batch_builder b;
  b.add_run(0, 0, 7).add_run(1, 0, 3, true);
  ASSERT_EQ(e.decode(b), memory_status::success);
  for (const seq_id_t seq : {-1, 0, 1}) {
    const std::vector<std::byte> whole = hyb_bytes(m, seq);
    ASSERT_EQ(u32_at(whole, 0), 2u);
    uint32_t tag = 0;
    EXPECT_EQ(section(whole, 0, &tag), hyb_bytes(*m.get_mem_attn(), seq));
    EXPECT_EQ(tag, memory_hybrid::tag_attn);
    EXPECT_EQ(section(whole, 1, &tag), hyb_bytes(*m.get_mem_recr(), seq));
    EXPECT_EQ(tag, memory_hybrid::tag_recr);
    EXPECT_EQ(m.state_size(seq), whole.size());
    // state_partial_only: the recurrent section only (the attention child
    // without a window has no partial part, A6)
    const std::vector<std::byte> part = hyb_bytes(m, seq, state_partial_only);
    ASSERT_EQ(u32_at(part, 0), 1u);
    EXPECT_EQ(section(part, 0, &tag), hyb_bytes(*m.get_mem_recr(), seq, state_partial_only));
    EXPECT_EQ(tag, memory_hybrid::tag_recr);
    EXPECT_EQ(m.state_size(seq, state_partial_only), part.size());
  }
  EXPECT_EQ(code_of([&] { static_cast<void>(hyb_bytes(m, 0, 2)); }), errc::invalid_arg);
}

TEST(HybridState, WindowedAttentionIsPartOfTheCheckpoint) {  // C1 / D, S-78
  memory_params p = hyb_params(8);
  p.n_ubatch = 4;
  memory_hybrid m(hyb_spec(4), p);
  hyb_engine e(m);
  ASSERT_EQ(e.run(0, 0, 12), memory_status::success);
  const std::vector<std::byte> part = hyb_bytes(m, 0, state_partial_only);
  ASSERT_EQ(u32_at(part, 0), 2u);
  uint32_t tag = 0;
  EXPECT_EQ(section(part, 0, &tag), hyb_bytes(*m.get_mem_attn(), 0, state_partial_only));
  EXPECT_EQ(tag, memory_hybrid::tag_attn);
  EXPECT_EQ(section(part, 1, &tag), hyb_bytes(*m.get_mem_recr(), 0, state_partial_only));
  // restored after the window moved on: both children at 11 again
  ASSERT_EQ(e.run(0, 12, 8), memory_status::success);
  buffer_reader r(part);
  m.state_read(r, 0, state_partial_only);
  EXPECT_EQ(m.get_mem_attn()->seq_pos_max(0), 11);
  EXPECT_EQ(m.get_mem_recr()->seq_pos_max(0), 11);
  EXPECT_EQ(hyb_bytes(m, 0, state_partial_only), part);
  m.check_invariants();
}

TEST(HybridState, RoundtripsOfTheWholeMemoryAndOfSequences) {
  for (const bool unified : {false, true}) {
    SCOPED_TRACE(unified ? "unified" : "streams");
    const memory_params p = hyb_params(32, 3, unified);
    memory_hybrid a(hyb_spec(), p);
    hyb_engine ea(a);
    batch_builder b;
    b.add_run(0, 0, 9).add_run(2, 0, 4, true);
    ASSERT_EQ(ea.decode(b), memory_status::success);
    a.seq_cp(2, 1, -1, -1);
    // whole memory into a memory with other content
    memory_hybrid c(hyb_spec(), p);
    hyb_engine ec(c);
    ASSERT_EQ(ec.run(1, 0, 5), memory_status::success);
    const std::vector<std::byte> whole = hyb_bytes(a);
    buffer_reader r(whole);
    c.state_read(r);
    // the cells are placed from index 0 (like llama.cpp), so the payloads
    // are compared, not the digests
    EXPECT_EQ(hyb_bytes(*c.get_mem_attn()), hyb_bytes(*a.get_mem_attn()));
    EXPECT_EQ(hyb_bytes(*c.get_mem_recr()), hyb_bytes(*a.get_mem_recr()));
    EXPECT_EQ(hyb_bytes(c), whole);
    c.check_invariants();
    // sequence 0 into sequence 1 of another memory
    memory_hybrid d(hyb_spec(), p);
    const std::vector<std::byte> seq0 = hyb_bytes(a, 0);
    buffer_reader rs(seq0);
    d.state_read(rs, 1);
    EXPECT_EQ(d.seq_pos_max(1), 8);
    EXPECT_EQ(d.get_mem_attn()->seq_pos_min(1), 0);
    // a recurrent sequence state carries no ids, an attention one does
    EXPECT_EQ(hyb_bytes(*d.get_mem_recr(), 1), hyb_bytes(*a.get_mem_recr(), 0));
    EXPECT_EQ(d.get_mem_attn()->get_breakdown().cells_used, 9u);
    d.check_invariants();
    // the restored sequence continues in both children
    hyb_engine ed(d);
    ASSERT_EQ(ed.run(1, 9, 2), memory_status::success);
    EXPECT_EQ(d.seq_pos_max(1), 10);
  }
}

TEST(HybridState, PartialReadRestoresTheRecurrentStateAndTruncatesTheAttention) {  // S-78
  for (const bool unified : {false, true}) {
    SCOPED_TRACE(unified ? "unified" : "streams");
    memory_hybrid m(hyb_spec(), hyb_params(64, 2, unified));
    hyb_engine e(m);
    ASSERT_EQ(e.run(0, 0, 20), memory_status::success);
    ASSERT_EQ(e.run(1, 0, 6), memory_status::success);
    const std::vector<std::byte> ckpt = hyb_bytes(m, 0, state_partial_only);
    const std::vector<std::byte> attn_at = hyb_bytes(*m.get_mem_attn(), 0);
    const std::vector<std::byte> recr_at = hyb_bytes(*m.get_mem_recr(), 0);
    const std::vector<std::byte> other = hyb_bytes(m, 1);
    ASSERT_EQ(e.run(0, 20, 15), memory_status::success);
    ASSERT_EQ(m.seq_pos_max(0), 34);
    buffer_reader r(ckpt);
    m.state_read(r, 0, state_partial_only);
    // H1 at once: the attention child lost 20..34 in the same call
    m.check_invariants();
    EXPECT_EQ(m.get_mem_recr()->seq_pos_max(0), 19);
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(0), 19);
    EXPECT_EQ(hyb_bytes(*m.get_mem_attn(), 0), attn_at);
    EXPECT_EQ(hyb_bytes(*m.get_mem_recr(), 0), recr_at);
    EXPECT_EQ(hyb_bytes(m, 1), other);
    // the sequence continues behind the checkpoint
    ASSERT_EQ(e.run(0, 20, 3), memory_status::success);
    EXPECT_EQ(m.seq_pos_max(0), 22);

    // every sequence at once: each one is truncated behind its own position
    const std::vector<std::byte> all = hyb_bytes(m, -1, state_partial_only);
    ASSERT_EQ(e.run(0, 23, 4), memory_status::success);
    ASSERT_EQ(e.run(1, 6, 4), memory_status::success);
    buffer_reader r2(all);
    m.state_read(r2, -1, state_partial_only);
    m.check_invariants();
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(0), 22);
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(1), 5);
    EXPECT_EQ(m.seq_pos_max(0), 22);
    EXPECT_EQ(m.seq_pos_max(1), 5);
    // an empty sequence state empties the sequence in both children
    memory_hybrid empty(hyb_spec(), hyb_params(64, 2, unified));
    const std::vector<std::byte> none = hyb_bytes(empty, 1, state_partial_only);
    buffer_reader r3(none);
    m.state_read(r3, 1, state_partial_only);
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(1), -1);
    EXPECT_EQ(m.get_mem_recr()->seq_pos_max(1), -1);
    m.check_invariants();
  }
}

TEST(HybridState, PartialReadNeedsTheAttentionChildAtTheRestoredPosition) {  // S-63, S-78
  memory_hybrid m(hyb_spec(), hyb_params(64, 2));
  hyb_engine e(m);
  ASSERT_EQ(e.run(0, 0, 16), memory_status::success);
  const std::vector<std::byte> ckpt = hyb_bytes(m, 0, state_partial_only);  // at 15
  ASSERT_EQ(e.run(0, 16, 14), memory_status::success);
  const auto refused = [&](seq_id_t dst, const std::string& what, const char* text) {
    const hyb_snapshot before(m);
    buffer_reader r(ckpt);
    const std::string msg = what_of([&] { m.state_read(r, dst, state_partial_only); });
    EXPECT_NE(msg.find(text), std::string::npos) << what << ": " << msg;
    buffer_reader r2(ckpt);
    EXPECT_EQ(code_of([&] { m.state_read(r2, dst, state_partial_only); }), errc::state_mismatch)
        << what;
    EXPECT_EQ(hyb_snapshot(m), before) << what;
    m.check_invariants();
  };
  // into an empty sequence: the attention child has nothing up to 15
  refused(1, "empty sequence", "only up to position -1");
  // a hole at the restored position: the attention child would end at 9
  // after the truncation, the recurrent state at 15 (H1)
  ASSERT_TRUE(m.seq_rm(0, 10, 20));
  refused(0, "hole", "does not hold the restored position");
}

TEST(HybridState, EveryFailedReadLeavesBothChildrenUnchanged) {  // P-STATE, S-44, S-55
  const memory_params p = hyb_params(32, 2, true);
  memory_hybrid a(hyb_spec(), p);
  hyb_engine ea(a);
  batch_builder ba;
  ba.add_run(0, 0, 6).add_run(1, 0, 3, true);
  ASSERT_EQ(ea.decode(ba), memory_status::success);
  memory_hybrid b(hyb_spec(), p);
  hyb_engine eb(b);
  batch_builder bb;
  bb.add_run(0, 0, 9).add_run(1, 0, 4, true);  // covers every restored position (S-63)
  ASSERT_EQ(eb.decode(bb), memory_status::success);
  const hyb_snapshot before(b);
  const std::vector<std::byte> w0 = hyb_bytes(b);
  struct read_case {
    seq_id_t seq;
    uint32_t flags;
  };
  for (const read_case rc : {read_case{-1, state_all}, read_case{0, state_all},
                             read_case{1, state_partial_only}, read_case{-1, state_partial_only}}) {
    const std::vector<std::byte> payload = hyb_bytes(a, rc.seq, rc.flags);
    const std::string tag =
        "seq " + std::to_string(rc.seq) + " flags " + std::to_string(rc.flags) + " ";
    // truncated at every byte
    for (size_t k = 0; k < payload.size(); ++k) {
      const std::vector<std::byte> cut(payload.begin(),
                                       payload.begin() + static_cast<ptrdiff_t>(k));
      buffer_reader r(cut);
      EXPECT_NE(code_of([&] { b.state_read(r, rc.seq, rc.flags); }), errc::ok)
          << tag << "truncated at " << k;
      if (!(hyb_snapshot(b) == before)) {
        ADD_FAILURE() << tag << "changed after truncation at " << k;
        return;
      }
    }
    // refused at the commit point, after everything was read
    refusing_reader rr(payload);
    EXPECT_EQ(code_of([&] { b.state_read(rr, rc.seq, rc.flags); }), errc::state_format) << tag;
    EXPECT_EQ(rr.commits, 1) << tag;
    EXPECT_EQ(rr.n_bytes(), payload.size()) << tag;
    EXPECT_EQ(hyb_snapshot(b), before) << tag;
    b.check_invariants();
  }
  // a damaged second section: the attention section was staged, then the
  // recurrent section names another layer count
  std::vector<std::byte> bad = hyb_bytes(a);
  const size_t s1 = 16 + static_cast<size_t>(u64_at(bad, 8));
  ASSERT_EQ(u32_at(bad, s1), memory_hybrid::tag_recr);
  ASSERT_GE(u32_at(bad, s1 + 12), 1u);  // cell_count of the recurrent payload
  put_u32_at(bad, s1 + 12, 99);         // more cells than the memory has
  buffer_reader r(bad);
  EXPECT_NE(code_of([&] { b.state_read(r); }), errc::ok);
  EXPECT_EQ(hyb_snapshot(b), before);
  // sections in the wrong order, a wrong section count
  std::vector<std::byte> swapped = hyb_bytes(a);
  put_u32_at(swapped, 4, memory_hybrid::tag_recr);
  buffer_reader rw(swapped);
  EXPECT_EQ(code_of([&] { b.state_read(rw); }), errc::state_format);
  std::vector<std::byte> count = hyb_bytes(a);
  put_u32_at(count, 0, 1);
  buffer_reader rc(count);
  EXPECT_EQ(code_of([&] { b.state_read(rc); }), errc::state_format);
  // a whole state read as a partial one
  const std::vector<std::byte> whole = hyb_bytes(a, 0);
  buffer_reader rp(whole);
  EXPECT_EQ(code_of([&] { b.state_read(rp, 0, state_partial_only); }), errc::state_format);
  EXPECT_EQ(hyb_snapshot(b), before);
  EXPECT_EQ(hyb_bytes(b), w0);
  b.check_invariants();
}

TEST(HybridState, SectionsThatDisagreeAreRefused) {  // S-78 (review M10)
  // whole and sequence states spliced from two memories whose sequence 0
  // ends at 9 and at 5: the attention section of one, the recurrent
  // section of the other. Both directions break H1 (the attention child
  // ending behind and before the recurrent state) and are refused before
  // anything changes.
  const memory_params p = hyb_params(64, 1);
  memory_hybrid a(hyb_spec(), p);
  hyb_engine ea(a);
  ASSERT_EQ(ea.run(0, 0, 10), memory_status::success);
  memory_hybrid b(hyb_spec(), p);
  hyb_engine eb(b);
  ASSERT_EQ(eb.run(0, 0, 6), memory_status::success);
  // the first section (attention) of x, then the second (recurrent) of y
  const auto splice = [](const std::vector<std::byte>& x, const std::vector<std::byte>& y) {
    const size_t end_x = 16 + static_cast<size_t>(u64_at(x, 8));
    const size_t end_y = 16 + static_cast<size_t>(u64_at(y, 8));
    EXPECT_EQ(u32_at(x, 4), memory_hybrid::tag_attn);
    EXPECT_EQ(u32_at(y, end_y), memory_hybrid::tag_recr);
    std::vector<std::byte> out(x.begin(), x.begin() + static_cast<ptrdiff_t>(end_x));
    out.insert(out.end(), y.begin() + static_cast<ptrdiff_t>(end_y), y.end());
    return out;
  };
  for (const seq_id_t seq : {-1, 0}) {
    const std::vector<std::byte> wa = hyb_bytes(a, seq);
    const std::vector<std::byte> wb = hyb_bytes(b, seq);
    struct splice_case {
      std::vector<std::byte> bytes;
      const char* what;
    };
    for (const splice_case& sc : {splice_case{splice(wa, wb), "attention at 9, recurrent at 5"},
                                  splice_case{splice(wb, wa), "attention at 5, recurrent at 9"}}) {
      for (const bool occupied : {false, true}) {
        SCOPED_TRACE(std::string(sc.what) + ", seq " + std::to_string(seq) +
                     (occupied ? ", into an occupied memory" : ", into an empty memory"));
        memory_hybrid c(hyb_spec(), p);
        if (occupied) {
          hyb_engine ec(c);
          ASSERT_EQ(ec.run(0, 0, 4), memory_status::success);
        }
        const hyb_snapshot before(c);
        buffer_reader r(sc.bytes);
        EXPECT_EQ(code_of([&] { c.state_read(r, seq); }), errc::state_mismatch);
        EXPECT_EQ(hyb_snapshot(c), before);
        c.check_invariants();
      }
    }
    // the unspliced states are read
    memory_hybrid c(hyb_spec(), p);
    buffer_reader r(wa);
    c.state_read(r, seq);
    c.check_invariants();
    EXPECT_EQ(c.seq_pos_max(0), 9);
  }
}

TEST(HybridState, EnvelopeNamesTheHybridMemory) {  // 10.3
  const model_memory_spec spec = hyb_spec();
  const memory_params p = hyb_params(32, 2);
  memory_hybrid a(spec, p);
  hyb_engine ea(a);
  ASSERT_EQ(ea.run(0, 0, 5), memory_status::success);
  buffer_writer w;
  save_state(a, spec, p, w);
  EXPECT_EQ(w.data().size(), saved_state_size(a, spec, p));
  const state_blob_info info = verify_state_blob(w.data());
  EXPECT_EQ(info.header.kind, memory_kind::hybrid);
  EXPECT_EQ(info.header.state_format_id, "babe.hybrid.1");
  memory_hybrid b(spec, p);
  buffer_reader r(w.data());
  load_state(b, spec, p, r);
  EXPECT_EQ(hyb_bytes(b), hyb_bytes(a));
  // a checkpoint through the envelope
  buffer_writer wc;
  save_state(a, spec, p, wc, 0, state_partial_only);
  ASSERT_EQ(ea.run(0, 5, 3), memory_status::success);
  buffer_reader rc(wc.data());
  load_state(a, spec, p, rc, 0, state_partial_only);
  EXPECT_EQ(a.seq_pos_max(0), 4);
  a.check_invariants();
  // another memory kind refuses the state
  memory_recurrent other(spec, p, [](int32_t il) { return il == 1 || il == 4; });
  buffer_reader ro(w.data());
  EXPECT_EQ(code_of([&] { load_state(other, spec, p, ro); }), errc::state_mismatch);
}

}  // namespace
}  // namespace babe::kv::test
