// Golden tests G-03 and G-04 (docs/plan.md 13.3) and the batch shapes of the
// board running example (plan section 12).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>

#include <cstdint>
#include <numeric>
#include <vector>

#include "batch_builder.hpp"
#include "fake_memory.hpp"

namespace babe::kv {
namespace {

using test::batch_builder;
using test::default_view;
using test::fake_memory;

enum class split_kind {
  simple,
  equal,
  seq
};

std::vector<uint32_t> ubatch_sizes(batch_allocr& ba, split_kind k, uint32_t n_ubatch) {
  ba.split_reset();
  std::vector<uint32_t> sizes;
  while (true) {
    const ubatch u = k == split_kind::simple  ? ba.split_simple(n_ubatch)
                     : k == split_kind::equal ? ba.split_equal(n_ubatch, true)
                                              : ba.split_seq(n_ubatch);
    if (u.empty()) {
      break;
    }
    sizes.push_back(u.n_tokens);
  }
  return sizes;
}

// G-03: n_batch rounds of a 5000-token prompt with n_batch 2048.
TEST(Golden, G03NBatchRounds) {
  EXPECT_EQ(chunk_sizes(5000, 2048), (std::vector<uint32_t>{2048, 2048, 904}));
}

// G-04: ubatches of 12 and 1200 tokens with n_ubatch 512, for every split
// a single-sequence batch can take (split_simple: one stream; split_equal:
// several streams; split_seq: embd_all).
TEST(Golden, G04UBatches) {
  batch_allocr ba;
  for (const split_kind k : {split_kind::simple, split_kind::equal, split_kind::seq}) {
    ba.init(default_view(12), nullptr, 1, false);
    EXPECT_EQ(ubatch_sizes(ba, k, 512), std::vector<uint32_t>{12});
    ba.init(default_view(1200), nullptr, 1, false);
    EXPECT_EQ(ubatch_sizes(ba, k, 512), (std::vector<uint32_t>{512, 512, 176}));
  }
}

// Board history (plan 12): slot 0 = seq 0 with 60 tokens, slot 1 = seq 1 with
// 30 tokens, non-unified (2 streams) -> split_equal(512, sequential).
TEST(Golden, BoardHistoryTwoStreams) {
  fake_memory mem(2);
  batch_builder b;
  b.add_run(0, 0, 60, true).add_run(1, 0, 30, true);
  batch_allocr ba;
  ba.init(b.view(), &mem, 2, false);
  EXPECT_EQ(ba.n_outputs(), 2U);
  ba.split_reset();
  const ubatch u1 = ba.split_equal(512, true);
  EXPECT_TRUE(u1.equal_seqs);
  EXPECT_EQ(u1.n_seqs, 2U);
  EXPECT_EQ(u1.n_seq_tokens, 30U);
  EXPECT_EQ(u1.n_tokens, 60U);
  EXPECT_EQ(u1.pos[29], 29);
  EXPECT_EQ(u1.seq_id[30][0], 1);
  const ubatch u2 = ba.split_equal(512, true);
  EXPECT_EQ(u2.n_seqs, 1U);
  EXPECT_EQ(u2.n_tokens, 30U);
  EXPECT_EQ(u2.pos[0], 30);
  EXPECT_TRUE(ba.split_equal(512, true).empty());
}

// Board prefill (G-07 batch): after seq_rm(0, 9, -1) the cache holds 0..8;
// tokens 9..20, output only for token 20 -> one ubatch of 12, one output.
TEST(Golden, BoardPrefillBatch) {
  fake_memory mem;
  mem.set_range(0, 0, 8);
  std::vector<pos_t> pos(12);
  std::iota(pos.begin(), pos.end(), 9);
  std::vector<int8_t> out(12, 0);
  out.back() = 1;
  batch_view bv;
  bv.n_tokens = 12;
  bv.pos = pos.data();
  bv.output = out.data();
  batch_allocr ba;
  ba.init(bv, &mem, 2, false);
  EXPECT_EQ(ba.n_outputs(), 1U);
  EXPECT_EQ(ba.seq_pos_min(0), 9);
  EXPECT_EQ(ba.seq_pos_max(0), 20);
  ba.split_reset();
  const ubatch u = ba.split_simple(512);
  EXPECT_EQ(u.n_tokens, 12U);
  EXPECT_EQ(u.pos.front(), 9);
  EXPECT_EQ(u.pos.back(), 20);
  EXPECT_EQ(u.output.back(), 1);
  EXPECT_EQ(u.n_seqs_unq, 1U);
  EXPECT_EQ(u.seq_id_unq[0], 0);
  EXPECT_TRUE(ba.split_simple(512).empty());

  // without the seq_rm the batch violates Y = X + 1
  fake_memory full;
  full.set_range(0, 0, 59);
  EXPECT_THROW(ba.init(bv, &full, 2, false), error);

  // decode: pos 21, one token, output
  mem.set_range(0, 0, 20);
  const pos_t p21 = 21;
  const int8_t o1 = 1;
  batch_view dv;
  dv.n_tokens = 1;
  dv.pos = &p21;
  dv.output = &o1;
  ba.init(dv, &mem, 2, false);
  ba.split_reset();
  const ubatch d = ba.split_simple(512);
  EXPECT_EQ(d.n_tokens, 1U);
  EXPECT_EQ(d.pos[0], 21);
  EXPECT_EQ(ba.n_outputs(), 1U);
}

}  // namespace
}  // namespace babe::kv
