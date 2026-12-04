// State I/O of memory_recurrent (payload "babe.recurrent.1", docs/state-format.md;
// llama.cpp layout verified in docs/llama-verification.md part 2, B11):
// layout, roundtrips (whole, per sequence, partial == full), atomic failed
// reads (S-44), stage / commit for composites and the host envelope with
// memory kind recurrent.
#include <gtest/gtest.h>

#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/state.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "batch_builder.hpp"
#include "recurrent_test_util.hpp"

namespace babe::kv::test {
namespace {

template <class F>
errc code_of(const F& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

void run(recr_engine& e, seq_id_t seq, pos_t p0, uint32_t n) {
  batch_builder b;
  b.add_run(seq, p0, n, true);
  ASSERT_EQ(e.decode(b), memory_status::success);
}

// Little-endian payload builder.
struct bytes_builder {
  std::vector<std::byte> b;
  template <class T>
  bytes_builder& put(T v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    b.insert(b.end(), p, p + sizeof v);
    return *this;
  }
  bytes_builder& rows(const tensor_view& t, int32_t c) {
    const std::byte* p = t.row(c);
    b.insert(b.end(), p, p + t.nb[1]);
    return *this;
  }
  // The data part for recr_spec() with n rows per tensor: s_trans 0, three
  // layers, the r rows of layers 1 and 2, then their s rows (f32).
  bytes_builder& data(uint32_t n) {
    put<uint32_t>(0).put<uint32_t>(3);
    for (const uint64_t row : {12U, 8U, 20U, 16U}) {
      put<int32_t>(0).put<uint64_t>(row);
      b.insert(b.end(), row * n, std::byte{0x11});
    }
    return *this;
  }
};

std::vector<std::byte> payload(const memory_i& m, seq_id_t seq = -1, uint32_t flags = state_all) {
  return recr_bytes(m, seq, flags);
}

void read(memory_i& m, const std::vector<std::byte>& p, seq_id_t seq = -1,
          uint32_t flags = state_all) {
  buffer_reader r(p);
  m.state_read(r, seq, flags);
  ASSERT_EQ(r.n_bytes(), p.size());
}

// Rows of the state of `seq` (r then s of every layer).
std::vector<float> state_of(const memory_recurrent& m, seq_id_t seq) {
  std::vector<float> v;
  const int32_t c = m.tail(seq);
  if (c < 0) {
    return v;
  }
  for (const int32_t il : m.layer_ids()) {
    for (const tensor_view& t : {m.r_tensor(il), m.s_tensor(il)}) {
      const auto* row = reinterpret_cast<const float*>(t.row(c));
      v.insert(v.end(), row, row + t.ne[0]);
    }
  }
  return v;
}

// Sequence 1 (cell 0, shared with sequence 2 by seq_cp) and sequence 0
// (cell 1).
std::unique_ptr<memory_recurrent> sample() {
  auto m = std::make_unique<memory_recurrent>(recr_spec(), recr_params(3));
  recr_engine e(*m);
  run(e, 1, 0, 4);
  run(e, 0, 0, 6);
  m->seq_cp(1, 2, -1, -1);
  return m;
}

TEST(RecurrentState, PayloadLayoutFollowsLlamaCpp) {
  const auto m = sample();
  ASSERT_EQ(m->tail(1), 0);
  ASSERT_EQ(m->tail(0), 1);
  bytes_builder want;
  want.put<uint32_t>(2);                                                  // cell_count
  want.put<int32_t>(3).put<uint32_t>(2).put<int32_t>(1).put<int32_t>(2);  // cell 0: seqs 1, 2
  want.put<int32_t>(5).put<uint32_t>(1).put<int32_t>(0);                  // cell 1: seq 0
  want.put<uint32_t>(0).put<uint32_t>(3);  // s_trans, n_layer (all layers of the model)
  for (const bool is_s : {false, true}) {
    for (const int32_t il : {1, 2}) {
      const tensor_view t = is_s ? m->s_tensor(il) : m->r_tensor(il);
      want.put<int32_t>(0).put<uint64_t>(t.nb[1]).rows(t, 0).rows(t, 1);
    }
  }
  EXPECT_EQ(payload(*m), want.b);
  EXPECT_EQ(m->state_size(), want.b.size());
  // a sequence state: its cell without ids (n_seq_id = 0)
  bytes_builder seq;
  seq.put<uint32_t>(1).put<int32_t>(3).put<uint32_t>(0);
  seq.put<uint32_t>(0).put<uint32_t>(3);
  for (const bool is_s : {false, true}) {
    for (const int32_t il : {1, 2}) {
      const tensor_view t = is_s ? m->s_tensor(il) : m->r_tensor(il);
      seq.put<int32_t>(0).put<uint64_t>(t.nb[1]).rows(t, 0);
    }
  }
  EXPECT_EQ(payload(*m, 2), seq.b);
  EXPECT_EQ(m->state_size(2), seq.b.size());
  // state_partial_only is the full state (B11)
  EXPECT_EQ(payload(*m, -1, state_partial_only), payload(*m));
  EXPECT_EQ(payload(*m, 0, state_partial_only), payload(*m, 0));
  // an empty memory still writes the data header
  const memory_recurrent empty(recr_spec(), recr_params(3));
  EXPECT_EQ(payload(empty).size(), 4u + 8u + 4u * 12u);
}

TEST(RecurrentState, WholeRoundtrip) {
  const auto a = sample();
  memory_recurrent b(recr_spec(), recr_params(3));
  recr_engine eb(b);
  run(eb, 2, 0, 9);  // replaced by the read
  const std::vector<std::byte> p = payload(*a);
  read(b, p);
  EXPECT_EQ(payload(b), p);
  for (seq_id_t q = 0; q < 3; ++q) {
    EXPECT_EQ(b.seq_pos_max(q), a->seq_pos_max(q));
    EXPECT_EQ(state_of(b, q), state_of(*a, q));
  }
  EXPECT_EQ(b.tail(1), b.tail(2));  // still shared
  EXPECT_EQ(b.get_head(), 0u);
  EXPECT_EQ(b.get_used(), 2u);
  b.check_invariants();
  // the shared state is copied on write after the read, too
  recr_engine e2(b);
  run(e2, 2, 4, 1);
  EXPECT_NE(b.tail(2), b.tail(1));
  EXPECT_EQ(state_of(b, 1), state_of(*a, 1));
  b.check_invariants();
}

// A whole read is clear(true) followed by the payload (B11): rows of cells
// the payload does not fill are zero, as in a fresh memory.
TEST(RecurrentState, WholeReadEqualsAFreshMemory) {
  memory_recurrent a(recr_spec(), recr_params(3));
  recr_engine ea(a);
  run(ea, 0, 0, 3);
  memory_recurrent b(recr_spec(), recr_params(3));
  recr_engine eb(b);
  run(eb, 0, 0, 2);
  run(eb, 1, 0, 2);
  run(eb, 2, 0, 2);
  const std::vector<std::byte> p = payload(a);
  read(b, p);
  memory_recurrent c(recr_spec(), recr_params(3));
  read(c, p);
  EXPECT_EQ(b.state_digest(), c.state_digest());
  EXPECT_EQ(payload(b), payload(c));
}

// A sequence read frees the target's cell first (the head moves back to it)
// and then places the state like find_slot: the state lands in the freed
// cell, as with llama.cpp's seq_rm + find_slot (S-64, S-67).
TEST(RecurrentState, SequenceReadReusesTheFreedCell) {
  memory_recurrent m(recr_spec(), recr_params(2, 6));
  recr_engine e(m);
  run(e, 0, 0, 2);  // cell 0
  run(e, 1, 0, 2);  // cell 1, head 1
  ASSERT_EQ(m.tail(0), 0);
  ASSERT_EQ(m.get_head(), 1u);
  const std::vector<std::byte> p = payload(m, 0);
  read(m, p, 0);
  EXPECT_EQ(m.tail(0), 0);
  EXPECT_EQ(m.tail(1), 1);
  EXPECT_EQ(payload(m, 0), p);
  m.check_invariants();
}

TEST(RecurrentState, SequenceRoundtripIntoAnotherSequenceAndMemory) {
  const auto a = sample();
  // another layout: more cells than sequences
  memory_recurrent b(recr_spec(), recr_params(2, 4));
  recr_engine eb(b);
  run(eb, 0, 0, 2);
  run(eb, 1, 0, 7);
  const std::vector<float> keep = state_of(b, 0);
  read(b, payload(*a, 0), 1);
  EXPECT_EQ(b.seq_pos_max(1), 5);
  EXPECT_EQ(state_of(b, 1), state_of(*a, 0));
  EXPECT_EQ(state_of(b, 0), keep);
  EXPECT_EQ(b.get_used(), 2u);
  b.check_invariants();
  // a shared state read as one sequence
  read(b, payload(*a, 2, state_partial_only), 0, state_partial_only);
  EXPECT_EQ(b.seq_pos_max(0), 3);
  EXPECT_EQ(state_of(b, 0), state_of(*a, 1));
  b.check_invariants();
}

TEST(RecurrentState, EmptySequenceStateClearsTheTarget) {
  const memory_recurrent a(recr_spec(), recr_params(3));
  const auto b = sample();
  read(*b, payload(a, 0), 1);
  EXPECT_EQ(b->seq_pos_max(1), -1);
  EXPECT_EQ(b->seq_pos_max(2), 3);  // the shared cell stays for sequence 2
  EXPECT_EQ(b->get_used(), 2u);
  read(*b, payload(a, 0), 2);
  EXPECT_EQ(b->get_used(), 1u);
  b->check_invariants();
  // the whole empty state clears everything
  read(*b, payload(a));
  EXPECT_EQ(b->get_used(), 0u);
  b->check_invariants();
}

std::vector<std::byte> patched(std::vector<std::byte> p, size_t at, std::vector<std::byte> v) {
  std::copy(v.begin(), v.end(), p.begin() + static_cast<std::ptrdiff_t>(at));
  return p;
}

template <class T>
std::vector<std::byte> le(T v) {
  std::vector<std::byte> out(sizeof v);
  std::memcpy(out.data(), &v, sizeof v);
  return out;
}

TEST(RecurrentState, FailedReadsLeaveTheMemoryUnchanged) {
  const auto a = sample();
  const auto b = sample();
  recr_engine eb(*b);
  run(eb, 0, 6, 2);  // b differs from a
  const uint64_t d0 = b->state_digest();
  const std::vector<std::byte> s0 = payload(*b);
  const auto unchanged = [&](const char* what) {
    EXPECT_EQ(b->state_digest(), d0) << what;
    EXPECT_EQ(payload(*b), s0) << what;
    b->check_invariants();
  };
  const auto try_read = [&](const std::vector<std::byte>& p, seq_id_t seq) {
    buffer_reader r(p);
    return code_of([&] { b->state_read(r, seq); });
  };

  // truncated anywhere
  for (const seq_id_t seq : {-1, 1}) {
    const std::vector<std::byte> p = payload(*a, seq);
    for (size_t n = 0; n < p.size(); ++n) {
      const std::vector<std::byte> cut(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(n));
      EXPECT_NE(try_read(cut, seq), errc::ok) << "seq " << seq << " cut at " << n;
    }
    unchanged("truncated");
  }

  const std::vector<std::byte> whole = payload(*a);
  // whole: cell 0 = pos 3, 2 ids (1, 2) at offsets 4..19; cell 1 at 20..31
  EXPECT_EQ(try_read(patched(whole, 0, le<uint32_t>(4)), -1), errc::no_slot);  // > size
  EXPECT_EQ(try_read(patched(whole, 4, le<int32_t>(-1)), -1), errc::state_format);
  EXPECT_EQ(try_read(patched(whole, 8, le<uint32_t>(0)), -1), errc::state_format);
  EXPECT_EQ(try_read(patched(whole, 12, le<int32_t>(3)), -1), errc::state_format);  // id range
  EXPECT_EQ(try_read(patched(whole, 16, le<int32_t>(1)), -1), errc::state_format);  // repeated
  EXPECT_EQ(try_read(patched(whole, 28, le<int32_t>(2)), -1),
            errc::state_format);  // duplicate tail of 2
  EXPECT_EQ(try_read(patched(whole, 32, le<uint32_t>(1)), -1), errc::state_mismatch);   // s_trans
  EXPECT_EQ(try_read(patched(whole, 36, le<uint32_t>(2)), -1), errc::state_mismatch);   // n_layer
  EXPECT_EQ(try_read(patched(whole, 40, le<int32_t>(1)), -1), errc::state_mismatch);    // r type
  EXPECT_EQ(try_read(patched(whole, 44, le<uint64_t>(16)), -1), errc::state_mismatch);  // r row
  unchanged("damaged whole state");

  const std::vector<std::byte> seq = payload(*a, 0);
  EXPECT_EQ(try_read(patched(seq, 0, le<uint32_t>(2)), 1), errc::state_format);  // two cells
  EXPECT_EQ(try_read(patched(seq, 8, le<uint32_t>(1)), 1), errc::state_format);  // ids
  // trailing data is left to the caller (the envelope checks the length)
  unchanged("damaged sequence state");

  // Well-formed payloads (every length and every other field valid) that
  // break exactly one rule of S-67. Each control payload is accepted by a
  // fresh memory, so the refusal comes from the one rule.
  const auto accepted = [](const std::vector<std::byte>& p, seq_id_t target) {
    memory_recurrent fresh(recr_spec(), recr_params(3));
    buffer_reader r(p);
    return code_of([&] { fresh.state_read(r, target); });
  };
  {
    bytes_builder one;
    one.put<uint32_t>(1).put<int32_t>(3).put<uint32_t>(0).data(1);
    EXPECT_EQ(accepted(one.b, 1), errc::ok);
    // a sequence state with two cells (two rows per tensor)
    bytes_builder two;
    two.put<uint32_t>(2).put<int32_t>(3).put<uint32_t>(0).put<int32_t>(4).put<uint32_t>(0).data(2);
    EXPECT_EQ(try_read(two.b, 1), errc::state_format);
  }
  {
    bytes_builder one;
    one.put<uint32_t>(1).put<int32_t>(3).put<uint32_t>(1).put<int32_t>(0).data(1);
    EXPECT_EQ(accepted(one.b, -1), errc::ok);
    // a cell of a whole state without a sequence
    bytes_builder none;
    none.put<uint32_t>(1).put<int32_t>(3).put<uint32_t>(0).data(1);
    EXPECT_EQ(try_read(none.b, -1), errc::state_format);
    // a cell position above max_pos (S-28)
    bytes_builder far;
    far.put<uint32_t>(1)
        .put<int32_t>(std::numeric_limits<int32_t>::max())
        .put<uint32_t>(1)
        .put<int32_t>(0)
        .data(1);
    EXPECT_EQ(try_read(far.b, -1), errc::state_format);
  }
  unchanged("payloads breaking one rule");

  // invalid arguments
  EXPECT_EQ(try_read(whole, 3), errc::invalid_arg);
  EXPECT_EQ(try_read(whole, -2), errc::invalid_arg);
  {
    buffer_reader r(whole);
    EXPECT_EQ(code_of([&] { b->state_read(r, -1, 2); }), errc::invalid_arg);
  }
  buffer_writer w;
  EXPECT_EQ(code_of([&] { b->state_write(w, 3); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { b->state_write(w, -1, 4); }), errc::invalid_arg);
  EXPECT_EQ(w.n_bytes(), 0u);
  unchanged("invalid arguments");

  // another model: the layer count differs
  model_memory_spec other = recr_spec();
  other.layers.erase(other.layers.begin());
  const memory_recurrent c(other, recr_params(3));
  EXPECT_EQ(try_read(payload(c), -1), errc::state_mismatch);
  unchanged("other model");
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

TEST(RecurrentState, CommitPointComesBeforeAnyChange) {
  const auto a = sample();
  memory_recurrent b(recr_spec(), recr_params(3));
  recr_engine eb(b);
  run(eb, 0, 0, 2);
  const uint64_t d0 = b.state_digest();
  for (const seq_id_t seq : {-1, 0, 1}) {
    const std::vector<std::byte> p = payload(*a, seq);
    refusing_reader r(p);
    EXPECT_EQ(code_of([&] { b.state_read(r, seq); }), errc::state_format);
    EXPECT_EQ(r.commits, 1);
    EXPECT_EQ(r.n_bytes(), p.size());
    EXPECT_EQ(b.state_digest(), d0) << "seq " << seq;
  }
}

TEST(RecurrentState, StageAndCommit) {
  const auto a = sample();
  memory_recurrent b(recr_spec(), recr_params(3));
  recr_engine eb(b);
  run(eb, 0, 0, 2);
  const uint64_t d0 = b.state_digest();
  const std::vector<std::byte> p = payload(*a, 1);
  buffer_reader r(p);
  std::unique_ptr<detail::state_stage> st = b.stage_state_read(r, 2, state_partial_only);
  EXPECT_EQ(b.state_digest(), d0);  // staging changes nothing
  EXPECT_EQ(st->seq_pos_max(2), 3);
  EXPECT_EQ(st->seq_pos_max(0), 1);
  EXPECT_EQ(st->seq_pos_max(1), -1);
  EXPECT_EQ(st->seq_pos_max(7), -1);
  ASSERT_TRUE(b.commit_state_read(*st));
  EXPECT_FALSE(b.commit_state_read(*st));  // only once
  EXPECT_EQ(b.seq_pos_max(2), 3);
  EXPECT_EQ(state_of(b, 2), state_of(*a, 1));
  b.check_invariants();

  // a stage is refused once the memory changed
  buffer_reader r2(p);
  std::unique_ptr<detail::state_stage> stale = b.stage_state_read(r2, 1, state_all);
  ASSERT_TRUE(b.seq_rm(0, -1, -1));
  const uint64_t d1 = b.state_digest();
  EXPECT_FALSE(b.commit_state_read(*stale));
  EXPECT_EQ(b.state_digest(), d1);
  // a stage of another memory is refused
  buffer_reader r3(p);
  std::unique_ptr<detail::state_stage> foreign = a->stage_state_read(r3, 1, state_all);
  EXPECT_FALSE(b.commit_state_read(*foreign));
}

TEST(RecurrentState, ThroughTheHostEnvelope) {
  const model_memory_spec spec = recr_spec();
  const memory_params params = recr_params(3);
  const auto a = sample();
  for (const seq_id_t seq : {-1, 2}) {
    buffer_writer w;
    save_state(*a, spec, params, w, seq);
    EXPECT_EQ(w.n_bytes(), saved_state_size(*a, spec, params, seq));
    buffer_reader hr(w.data());
    const state_header h = read_state_header(hr);
    EXPECT_EQ(h.kind, memory_kind::recurrent);
    EXPECT_EQ(h.state_format_id, "babe.recurrent.1");
    memory_recurrent b(spec, params);
    buffer_reader r(w.data());
    load_state(b, spec, params, r, seq == -1 ? -1 : 0);
    if (seq == -1) {
      EXPECT_EQ(payload(b), payload(*a));
    } else {
      EXPECT_EQ(state_of(b, 0), state_of(*a, 2));
    }
    // a damaged trailer changes nothing
    std::vector<std::byte> bad = w.data();
    bad.back() ^= std::byte{1};
    const uint64_t d = b.state_digest();
    buffer_reader rb(bad);
    EXPECT_EQ(code_of([&] { load_state(b, spec, params, rb, seq == -1 ? -1 : 0); }),
              errc::state_format);
    EXPECT_EQ(b.state_digest(), d);
  }
  // a recurrent state does not load into an attention memory
  buffer_writer w;
  save_state(*a, spec, params, w);
  const model_memory_spec kv_spec = model_memory_spec::transformer(1, 1, 4);
  memory_params kp;
  kp.kv_size = 8;
  kv_cache kv(kv_spec, kp);
  buffer_reader r(w.data());
  EXPECT_EQ(code_of([&] { load_state(kv, kv_spec, kp, r); }), errc::state_mismatch);
}

}  // namespace
}  // namespace babe::kv::test
