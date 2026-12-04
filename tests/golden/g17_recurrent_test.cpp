// G-17 identical prompt (docs/plan.md 13.3), the `recurrent` part, and the
// golden state files of the recurrent memory ("babe.recurrent.1",
// docs/state-format.md "recurrent").
//
// The prompt equals the slot content (21 tokens). A recurrent state cannot
// drop its last token, so without a checkpoint policies::prompt_cache_reuse
// re-processes the whole prompt (n_past = 0); with a checkpoint at position
// c <= 19 it restores it and continues at n_past = c + 1. Either way the
// recomputed outputs equal a fresh run (bit for bit: the same float
// operations in the same order) and forward_full (S-32: f32 1e-5).
//
// The golden files tests/data/state_v1_recurrent.bin (whole memory with a
// shared state) and state_v1_recurrent_seq.bin (a state_partial_only
// sequence state, i.e. a checkpoint) come from the independent encoder
// tests/data/gen_state_v1.py; save_state must reproduce them byte for byte
// and both must load.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/checkpoint_store.hpp>
#include <babe_kv/policies/prompt_cache.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_ref/toy_recurrent.hpp>
#include <babe_kv_testkit/engine_sim.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

std::vector<int32_t> slot_tokens() {
  std::vector<int32_t> v(21);
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = static_cast<int32_t>((i * 11 + 5) % 64);
  }
  return v;
}

memory_params rec_params() {
  memory_params p;
  p.n_seq_max = 1;
  p.n_ubatch = 32;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

ref::toy_rec_result run(const ref::toy_recurrent& m, memory_i& mem, batch_allocr& balloc,
                        const std::vector<int32_t>& toks, size_t from, size_t to) {
  std::vector<ref::toy_rec_token> batch;
  for (size_t i = from; i < to; ++i) {
    batch.push_back({toks[i], static_cast<pos_t>(i), {0}, true});
  }
  ref::toy_rec_options opt;
  opt.n_ubatch = 8;
  return m.decode(mem, balloc, batch, opt);
}

float max_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }
  float m = 0.0F;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::fmax(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

// the recomputed outputs of positions [from, 21) against a fresh run
void expect_fresh(const ref::toy_recurrent& m, const ref::toy_rec_result& again, size_t from) {
  const std::vector<int32_t> slot = slot_tokens();
  memory_recurrent fresh(m.spec(), rec_params());
  batch_allocr b;
  const ref::toy_rec_result f = run(m, fresh, b, slot, 0, slot.size());
  ASSERT_EQ(f.status, memory_status::success);
  const auto full = m.forward_full(slot);
  ASSERT_EQ(again.out.size(), slot.size() - from);
  for (size_t i = from; i < slot.size(); ++i) {
    EXPECT_EQ(again.out[i - from], f.out[i]) << "position " << i;
    EXPECT_LE(max_err(again.out[i - from], full[i]), 1e-5F) << "position " << i;
  }
}

ref::toy_recurrent_config toy_config() {
  ref::toy_recurrent_config tc;
  tc.n_layer = 2;
  tc.seed = 17;
  return tc;
}

TEST(G17Recurrent, WithoutCheckpointTheWholePromptIsRecomputed) {
  const ref::toy_recurrent m(toy_config());
  const std::vector<int32_t> slot = slot_tokens();
  memory_recurrent mem(m.spec(), rec_params());
  batch_allocr balloc;
  ASSERT_EQ(run(m, mem, balloc, slot, 0, slot.size()).status, memory_status::success);
  EXPECT_EQ(mem.seq_pos_max(0), 20);
  // n_past would be 20 (one token for the logits), but the state holds 20
  EXPECT_FALSE(policies::can_reuse_prefix(mem, 0, 20));
  const policies::reuse_result rr =
      policies::prompt_cache_reuse(mem, 0, slot, slot, nullptr, policies::reuse_options{});
  EXPECT_EQ(rr.n_past, 0);
  EXPECT_EQ(rr.n_prefix, 21U);
  EXPECT_TRUE(rr.full_reprocess);
  EXPECT_FALSE(rr.from_checkpoint);
  EXPECT_EQ(mem.seq_pos_max(0), -1);
  EXPECT_EQ(mem.get_used(), 0U);
  const ref::toy_rec_result again = run(m, mem, balloc, slot, 0, slot.size());
  ASSERT_EQ(again.status, memory_status::success);
  expect_fresh(m, again, 0);
}

class G17RecurrentCheckpoint : public ::testing::TestWithParam<pos_t> {};

TEST_P(G17RecurrentCheckpoint, RestoreContinuesBehindTheCheckpoint) {
  const pos_t c = GetParam();
  const ref::toy_recurrent m(toy_config());
  const std::vector<int32_t> slot = slot_tokens();
  memory_recurrent mem(m.spec(), rec_params());
  batch_allocr balloc;
  policies::checkpoint_store store(8, 0);
  // the prompt in two rounds; the checkpoint holds the state after position c
  ASSERT_EQ(run(m, mem, balloc, slot, 0, static_cast<size_t>(c) + 1).status,
            memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, c));
  EXPECT_EQ(store.checkpoints(0).back().flags, state_partial_only);  // the full state (B11)
  ASSERT_EQ(run(m, mem, balloc, slot, static_cast<size_t>(c) + 1, slot.size()).status,
            memory_status::success);
  const policies::reuse_result rr =
      policies::prompt_cache_reuse(mem, 0, slot, slot, &store, policies::reuse_options{});
  EXPECT_TRUE(rr.from_checkpoint);
  EXPECT_FALSE(rr.full_reprocess);
  EXPECT_EQ(rr.n_past, c + 1);  // the checkpoint position + 1
  EXPECT_EQ(mem.seq_pos_max(0), c);
  mem.check_invariants();
  const ref::toy_rec_result again =
      run(m, mem, balloc, slot, static_cast<size_t>(rr.n_past), slot.size());
  ASSERT_EQ(again.status, memory_status::success);
  expect_fresh(m, again, static_cast<size_t>(rr.n_past));
}

INSTANTIATE_TEST_SUITE_P(Positions, G17RecurrentCheckpoint, ::testing::Values(19, 15, 8, 0));

TEST(G17Recurrent, ACheckpointOfTheWholePromptCannotBeUsed) {
  // the checkpoint at 20 would leave no token to evaluate: it is skipped and
  // the older one at 12 is restored
  const ref::toy_recurrent m(toy_config());
  const std::vector<int32_t> slot = slot_tokens();
  memory_recurrent mem(m.spec(), rec_params());
  batch_allocr balloc;
  policies::checkpoint_store store(8, 0);
  ASSERT_EQ(run(m, mem, balloc, slot, 0, 13).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 12));
  ASSERT_EQ(run(m, mem, balloc, slot, 13, slot.size()).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 20));
  const pos_t n_past = policies::prompt_cache_reuse(mem, 0, slot, slot, &store);
  EXPECT_EQ(n_past, 13);
  const ref::toy_rec_result again =
      run(m, mem, balloc, slot, static_cast<size_t>(n_past), slot.size());
  ASSERT_EQ(again.status, memory_status::success);
  expect_fresh(m, again, static_cast<size_t>(n_past));
}

TEST(G17RecurrentEngine, IdenticalPromptWithAndWithoutCheckpoints) {
  const ref::toy_recurrent m(toy_config());
  const std::vector<int32_t> slot = slot_tokens();
  for (const uint32_t n_ckpt : {0U, 8U}) {
    SCOPED_TRACE(n_ckpt);
    memory_recurrent mem(m.spec(), rec_params());
    testkit::engine_config ec;
    ec.n_slots = 1;
    ec.n_ctx_slot = 64;
    ec.n_batch = 8;
    ec.n_ubatch = 8;
    ec.n_ctx_checkpoints = n_ckpt;
    ec.checkpoint_min_step = 0;
    testkit::engine_sim eng(mem, ec);
    ASSERT_TRUE(eng.process_prompt(slot, 0).ok);
    eng.release(0);
    // checkpoints before the rounds at 8 and 16: positions 7 and 15
    EXPECT_EQ(eng.checkpoints().checkpoints(0).size(), n_ckpt == 0 ? 0U : 2U);
    const testkit::prompt_result r = eng.process_prompt(slot);
    ASSERT_TRUE(r.ok) << r.error;
    if (n_ckpt == 0) {
      EXPECT_EQ(r.n_past, 0);
      EXPECT_TRUE(r.full_reprocess);
      ASSERT_EQ(r.attempts.size(), 3U);  // 8 + 8 + 5 tokens again
    } else {
      EXPECT_EQ(r.n_past, 16);
      EXPECT_TRUE(r.from_checkpoint);
      ASSERT_EQ(r.attempts.size(), 1U);
      EXPECT_EQ(r.attempts[0].off, 16U);
      EXPECT_EQ(r.attempts[0].n_tokens, 5U);
    }
    EXPECT_EQ(mem.seq_pos_max(0), 20);
    mem.check_invariants();
  }
}

// --- golden state files ---------------------------------------------------------

model_memory_spec golden_spec() {
  model_memory_spec s;
  s.arch = "golden-recurrent";
  layer_spec none;
  none.kind = layer_kind::none;
  layer_spec a;
  a.kind = layer_kind::recurrent;
  a.n_embd_r = 3;
  a.n_embd_s = 5;
  layer_spec b = a;
  b.n_embd_r = 2;
  b.n_embd_s = 4;
  s.layers = {none, a, b};
  return s;
}

memory_params golden_params() {
  memory_params p;
  p.kv_size = 8;
  p.n_seq_max = 3;
  p.n_ubatch = 8;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

// gen_state_v1.py k_val / v_val (r and s rows of cell c in layer il)
float r_val(int32_t il, uint32_t c, uint32_t d) {
  return static_cast<float>(
             static_cast<int32_t>((c * 5 + d * 3 + static_cast<uint32_t>(il) * 7) % 17) - 8) /
         4.0F;
}

float s_val(int32_t il, uint32_t c, uint32_t d) {
  return static_cast<float>(
             static_cast<int32_t>((c * 3 + d * 7 + static_cast<uint32_t>(il) * 5) % 13) - 6) /
         8.0F;
}

void decode_run(memory_recurrent& mem, seq_id_t s, uint32_t n) {
  batch_builder b;
  b.add_run(s, 0, n, true);
  batch_allocr balloc;
  balloc.init(b.view(), &mem, 3, false);
  memory_context_ptr ctx = mem.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
  } while (ctx->next());
}

void expect_rows(const memory_recurrent& mem, uint32_t c, uint32_t want_c) {
  for (const int32_t il : mem.layer_ids()) {
    for (const bool is_s : {false, true}) {
      const tensor_view v = is_s ? mem.s_tensor(il) : mem.r_tensor(il);
      const auto* row = reinterpret_cast<const float*>(v.row(c));
      for (int64_t d = 0; d < v.ne[0]; ++d) {
        const auto e = static_cast<uint32_t>(d);
        EXPECT_EQ(row[d], is_s ? s_val(il, want_c, e) : r_val(il, want_c, e))
            << "layer " << il << (is_s ? " s" : " r") << " cell " << c << " element " << d;
      }
    }
  }
}

std::vector<std::byte> read_file(const std::string& name) {
  std::ifstream f(std::string(BABE_KV_TEST_DATA_DIR) + "/" + name, std::ios::binary);
  EXPECT_TRUE(f.good()) << "cannot open " << name;
  const std::vector<char> c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<std::byte> b(c.size());
  std::memcpy(b.data(), c.data(), c.size());
  return b;
}

void expect_same(const std::vector<std::byte>& mine, const std::vector<std::byte>& golden) {
  ASSERT_EQ(mine.size(), golden.size());
  for (size_t i = 0; i < mine.size(); ++i) {
    ASSERT_EQ(mine[i], golden[i]) << "first difference at byte " << i;
  }
}

TEST(G17StateRecurrent, SaveReproducesTheGoldenFiles) {
  memory_recurrent mem(golden_spec(), golden_params());
  decode_run(mem, 0, 7);
  decode_run(mem, 1, 4);
  mem.seq_cp(1, 2, -1, -1);
  ASSERT_EQ(mem.tail(0), 0);
  ASSERT_EQ(mem.tail(1), 1);
  ASSERT_EQ(mem.tail(2), 1);
  for (const int32_t il : mem.layer_ids()) {
    for (const bool is_s : {false, true}) {
      const tensor_view v = is_s ? mem.s_tensor(il) : mem.r_tensor(il);
      for (uint32_t c = 0; c < 2; ++c) {
        auto* row = reinterpret_cast<float*>(v.row(c));
        for (int64_t d = 0; d < v.ne[0]; ++d) {
          const auto e = static_cast<uint32_t>(d);
          row[d] = is_s ? s_val(il, c, e) : r_val(il, c, e);
        }
      }
    }
  }
  buffer_writer w;
  save_state(mem, golden_spec(), golden_params(), w);
  expect_same(w.data(), read_file("state_v1_recurrent.bin"));
  buffer_writer ws;
  save_state(mem, golden_spec(), golden_params(), ws, 1, state_partial_only);
  expect_same(ws.data(), read_file("state_v1_recurrent_seq.bin"));
  EXPECT_EQ(saved_state_size(mem, golden_spec(), golden_params(), 1, state_partial_only),
            ws.data().size());
  // state_partial_only is the full state (B11)
  buffer_writer full;
  save_state(mem, golden_spec(), golden_params(), full, 1, state_all);
  EXPECT_EQ(full.data().size(), ws.data().size());
}

TEST(G17StateRecurrent, TheGoldenFilesLoad) {
  const std::vector<std::byte> golden = read_file("state_v1_recurrent.bin");
  const state_blob_info info = verify_state_blob(golden);
  EXPECT_EQ(info.header.state_format_id, "babe.recurrent.1");
  EXPECT_EQ(info.header.spec_fingerprint, golden_spec().fingerprint());
  EXPECT_EQ(info.header.kind, memory_kind::recurrent);
  {
    memory_recurrent mem(golden_spec(), golden_params());
    decode_run(mem, 2, 3);  // replaced by the whole state
    buffer_reader r(golden);
    load_state(mem, golden_spec(), golden_params(), r);
    EXPECT_EQ(r.n_remaining(), 0U);
    mem.check_invariants();
    EXPECT_EQ(mem.seq_pos_max(0), 6);
    EXPECT_EQ(mem.seq_pos_max(1), 3);
    EXPECT_EQ(mem.seq_pos_max(2), 3);
    EXPECT_EQ(mem.tail(1), mem.tail(2));
    EXPECT_EQ(mem.get_used(), 2U);
    expect_rows(mem, static_cast<uint32_t>(mem.tail(0)), 0);
    expect_rows(mem, static_cast<uint32_t>(mem.tail(1)), 1);
    buffer_writer w;
    save_state(mem, golden_spec(), golden_params(), w);
    EXPECT_EQ(w.data(), golden);
  }
  {
    // the checkpoint of sequence 1 into sequence 0 of a memory where
    // sequence 0 went on: the state of position 3 comes back, unshared
    memory_recurrent mem(golden_spec(), golden_params());
    decode_run(mem, 0, 9);
    const std::vector<std::byte> seq = read_file("state_v1_recurrent_seq.bin");
    EXPECT_EQ(verify_state_blob(seq).header.flags, state_partial_only);
    EXPECT_EQ(verify_state_blob(seq).header.seq, 1);
    buffer_reader r(seq);
    load_state(mem, golden_spec(), golden_params(), r, 0, state_partial_only);
    mem.check_invariants();
    EXPECT_EQ(mem.seq_pos_max(0), 3);
    EXPECT_EQ(mem.get_used(), 1U);
    expect_rows(mem, static_cast<uint32_t>(mem.tail(0)), 1);
    // and the decode continues behind it
    batch_builder b;
    b.add_run(0, 4, 2, true);
    batch_allocr balloc;
    balloc.init(b.view(), &mem, 3, false);
    EXPECT_EQ(mem.init_batch(balloc, 8, false)->get_status(), memory_status::success);
  }
}

}  // namespace
}  // namespace babe::kv::test
