// G-17 (kv): the golden state file tests/data/state_v1.bin (docs/plan.md
// 10.3: 2 layers, 4 cells) freezes the state format. It is produced by
// tests/data/gen_state_v1.py, an independent encoder written from
// docs/state-format.md; this test builds the same cache through the library
// and requires save_state to reproduce the file byte for byte, then loads the
// file into a fresh cache and checks cells and K/V.
//
// Regenerating (only for a deliberate format change, together with
// docs/state-format.md and a new state_format_id or envelope version):
//   python3 -I tests/data/gen_state_v1.py tests/data/state_v1.bin
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>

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

model_memory_spec golden_spec() {
  model_memory_spec s = model_memory_spec::transformer(2, 1, 4);
  s.arch = "golden-state";
  s.rope = rope_spec{4, 0, 10000.0F, 1.0F};
  return s;
}

memory_params golden_params() {
  memory_params p;
  p.kv_size = 8;
  p.n_seq_max = 2;
  p.unified = true;
  p.n_ubatch = 8;
  p.type_k = dtype::f16;
  p.type_v = dtype::f32;
  return p;
}

float k_val(int32_t il, uint32_t c, uint32_t d) {
  return static_cast<float>(
             static_cast<int32_t>((c * 5 + d * 3 + static_cast<uint32_t>(il) * 7) % 17) - 8) /
         4.0F;
}

float v_val(int32_t il, uint32_t c, uint32_t d) {
  return static_cast<float>(
             static_cast<int32_t>((c * 3 + d * 7 + static_cast<uint32_t>(il) * 5) % 13) - 6) /
         8.0F;
}

// cells 0: pos 0 {0,1}, 1: pos 1 {0}, 2: pos 2 {0}, 3: pos 1 {1}
void build(kv_cache& kv) {
  batch_builder b;
  b.add(0, {0, 1}).add(1, {0}).add(2, {0}).add(1, {1}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &kv, 2, false);
  memory_context_ptr ctx = kv.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  attn_context_i* a = ctx->attn();
  const auto cells = a->slot_indices(0);
  ASSERT_EQ(std::vector<uint32_t>(cells.begin(), cells.end()), (std::vector<uint32_t>{0, 1, 2, 3}));
  for (int32_t il = 0; il < 2; ++il) {
    std::vector<float> k;
    std::vector<float> v;
    for (uint32_t c = 0; c < 4; ++c) {
      for (uint32_t d = 0; d < 4; ++d) {
        k.push_back(k_val(il, c, d));
        v.push_back(v_val(il, c, d));
      }
    }
    ASSERT_TRUE(a->cpy_k(il, tensor_view::contiguous(k.data(), dtype::f32, {4, 4, 1, 1})));
    ASSERT_TRUE(a->cpy_v(il, tensor_view::contiguous(v.data(), dtype::f32, {4, 4, 1, 1})));
  }
  ASSERT_FALSE(ctx->next());
}

std::vector<std::byte> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  EXPECT_TRUE(f.good()) << "cannot open " << path;
  const std::vector<char> c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<std::byte> b(c.size());
  std::memcpy(b.data(), c.data(), c.size());
  return b;
}

const std::string golden_path = std::string(BABE_KV_TEST_DATA_DIR) + "/state_v1.bin";

TEST(G17State, SaveReproducesTheGoldenFile) {
  const std::vector<std::byte> golden = read_file(golden_path);
  ASSERT_EQ(golden.size(), 403u);
  kv_cache kv(golden_spec(), golden_params());
  build(kv);
  buffer_writer w;
  save_state(kv, golden_spec(), golden_params(), w);
  const std::vector<std::byte>& mine = w.data();
  ASSERT_EQ(mine.size(), golden.size());
  for (size_t i = 0; i < mine.size(); ++i) {
    ASSERT_EQ(mine[i], golden[i]) << "first difference at byte " << i;
  }
  EXPECT_EQ(saved_state_size(kv, golden_spec(), golden_params()), golden.size());
}

TEST(G17State, TheGoldenFileLoads) {
  const std::vector<std::byte> golden = read_file(golden_path);
  const state_blob_info info = verify_state_blob(golden);
  EXPECT_EQ(info.header.state_format_id, "babe.kv.1");
  EXPECT_EQ(info.header.spec_fingerprint, golden_spec().fingerprint());
  EXPECT_EQ(info.header.seq, -1);
  EXPECT_EQ(info.header_bytes, 75u);
  EXPECT_EQ(info.payload_bytes, 316u);

  kv_cache kv(golden_spec(), golden_params());
  buffer_reader r(golden);
  load_state(kv, golden_spec(), golden_params(), r);
  EXPECT_EQ(r.n_remaining(), 0u);
  kv.check_invariants();
  const kv_cells& c = kv.cells(0);
  EXPECT_EQ(c.get_used(), 4u);
  EXPECT_EQ(c.pos_get(0), 0);
  EXPECT_TRUE(c.seq_has(0, 0) && c.seq_has(0, 1));
  EXPECT_EQ(c.pos_get(3), 1);
  EXPECT_TRUE(c.seq_has(3, 1) && !c.seq_has(3, 0));
  EXPECT_EQ(kv.seq_pos_max(0), 2);
  EXPECT_EQ(kv.seq_pos_max(1), 1);
  for (int32_t il = 0; il < 2; ++il) {
    const tensor_view k = kv.k_tensor(il);
    const tensor_view v = kv.v_tensor(il);
    for (uint32_t cell = 0; cell < 4; ++cell) {
      for (uint32_t d = 0; d < 4; ++d) {
        uint16_t h = 0;
        std::memcpy(
            &h, static_cast<const std::byte*>(k.data) + size_t{cell} * k.nb[1] + size_t{d} * 2, 2);
        EXPECT_EQ(fp16_to_fp32(h), k_val(il, cell, d));
        float x = 0;
        std::memcpy(
            &x, static_cast<const std::byte*>(v.data) + size_t{cell} * v.nb[1] + size_t{d} * 4, 4);
        EXPECT_EQ(x, v_val(il, cell, d));
      }
    }
  }
  // and the loaded cache saves the same file again
  buffer_writer w;
  save_state(kv, golden_spec(), golden_params(), w);
  EXPECT_EQ(w.data(), golden);
}

}  // namespace
}  // namespace babe::kv::test
