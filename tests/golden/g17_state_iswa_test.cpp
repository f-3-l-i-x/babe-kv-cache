// Golden state files of kv_iswa ("babe.kv_iswa.1", docs/state-format.md
// "kv_iswa (composite payload)"): tests/data/state_v1_iswa.bin (whole memory,
// base and SWA sections) and state_v1_iswa_partial.bin (a state_partial_only
// sequence state, the SWA section of a context checkpoint), written by the
// independent encoder tests/data/gen_state_v1.py. This test builds the same
// memory through the library, requires save_state to reproduce both files
// byte for byte, and loads them (the whole file into a fresh memory, the
// partial file over a longer sequence, which truncates the base child).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>

#include <array>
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

model_memory_spec iswa_spec() {
  model_memory_spec s = model_memory_spec::transformer(2, 1, 4);
  s.arch = "golden-iswa";
  s.layers[1].kind = layer_kind::attn_swa;
  s.swa = swa_type::standard;
  s.n_swa = 2;
  s.rope = rope_spec{4, 0, 10000.0F, 1.0F};
  return s;
}

memory_params iswa_params() {
  memory_params p;
  p.kv_size = 8;
  p.n_seq_max = 1;
  p.unified = true;
  p.n_ubatch = 2;
  p.type_k = dtype::f16;
  p.type_v = dtype::f32;
  return p;
}

// gen_state_v1.py k_val / v_val of the token at position p
float k_val(int32_t il, pos_t p, uint32_t d) {
  return static_cast<float>(
             static_cast<int32_t>(
                 (static_cast<uint32_t>(p) * 5 + d * 3 + static_cast<uint32_t>(il) * 7) % 17) -
             8) /
         4.0F;
}

float v_val(int32_t il, pos_t p, uint32_t d) {
  return static_cast<float>(
             static_cast<int32_t>(
                 (static_cast<uint32_t>(p) * 3 + d * 7 + static_cast<uint32_t>(il) * 5) % 13) -
             6) /
         8.0F;
}

// positions p0.. of sequence 0, ubatches of 2, K/V rows by position
void decode(kv_cache_iswa& mem, pos_t p0, uint32_t n) {
  batch_builder b;
  b.add_run(0, p0, n, true);
  batch_allocr balloc;
  balloc.init(b.view(), &mem, 1, false);
  memory_context_ptr ctx = mem.init_batch(balloc, 2, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
    const ubatch& ub = ctx->get_ubatch();
    for (int32_t il = 0; il < 2; ++il) {
      std::vector<float> k;
      std::vector<float> v;
      for (uint32_t t = 0; t < ub.n_tokens; ++t) {
        for (uint32_t d = 0; d < 4; ++d) {
          k.push_back(k_val(il, ub.pos[t], d));
          v.push_back(v_val(il, ub.pos[t], d));
        }
      }
      const std::array<int64_t, 4> ne{4, ub.n_tokens, 1, 1};
      ASSERT_TRUE(ctx->attn()->cpy_k(il, tensor_view::contiguous(k.data(), dtype::f32, ne)));
      ASSERT_TRUE(ctx->attn()->cpy_v(il, tensor_view::contiguous(v.data(), dtype::f32, ne)));
    }
  } while (ctx->next());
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

// cell -> position of a child, and its K/V rows by position
void expect_child(const kv_cache& c, const std::vector<pos_t>& pos_of_cell) {
  const int32_t il = c.layer_ids().front();
  const tensor_view k = c.k_tensor(il);
  const tensor_view v = c.v_tensor(il);
  for (uint32_t cell = 0; cell < c.get_size(); ++cell) {
    const pos_t p = cell < pos_of_cell.size() ? pos_of_cell[cell] : -1;
    EXPECT_EQ(c.cells(0).is_empty(cell) ? -1 : c.cells(0).pos_get(cell), p) << "cell " << cell;
    if (p < 0) {
      continue;
    }
    for (uint32_t d = 0; d < 4; ++d) {
      uint16_t h = 0;
      std::memcpy(
          &h, static_cast<const std::byte*>(k.data) + size_t{cell} * k.nb[1] + size_t{d} * 2, 2);
      EXPECT_EQ(fp16_to_fp32(h), k_val(il, p, d));
      float x = 0;
      std::memcpy(
          &x, static_cast<const std::byte*>(v.data) + size_t{cell} * v.nb[1] + size_t{d} * 4, 4);
      EXPECT_EQ(x, v_val(il, p, d));
    }
  }
}

TEST(G17StateIswa, SaveReproducesTheGoldenFiles) {
  kv_cache_iswa mem(iswa_spec(), iswa_params());
  ASSERT_EQ(mem.get_swa()->get_size(), 4u);
  decode(mem, 0, 6);
  // the SWA ring of the header comment of gen_state_v1.py
  expect_child(*mem.get_base(), {0, 1, 2, 3, 4, 5});
  expect_child(*mem.get_swa(), {4, 5, 2, 3});
  buffer_writer w;
  save_state(mem, iswa_spec(), iswa_params(), w);
  expect_same(w.data(), read_file("state_v1_iswa.bin"));
  buffer_writer wp;
  save_state(mem, iswa_spec(), iswa_params(), wp, 0, state_partial_only);
  expect_same(wp.data(), read_file("state_v1_iswa_partial.bin"));
  EXPECT_EQ(saved_state_size(mem, iswa_spec(), iswa_params(), 0, state_partial_only),
            wp.data().size());
}

TEST(G17StateIswa, TheGoldenFilesLoad) {
  const std::vector<std::byte> golden = read_file("state_v1_iswa.bin");
  const state_blob_info info = verify_state_blob(golden);
  EXPECT_EQ(info.header.state_format_id, "babe.kv_iswa.1");
  EXPECT_EQ(info.header.spec_fingerprint, iswa_spec().fingerprint());
  EXPECT_EQ(info.header.kind, memory_kind::attention_swa);
  {
    kv_cache_iswa mem(iswa_spec(), iswa_params());
    buffer_reader r(golden);
    load_state(mem, iswa_spec(), iswa_params(), r);
    EXPECT_EQ(r.n_remaining(), 0u);
    mem.check_invariants();
    // a whole state is read back into cells 0.. in the order it was written
    expect_child(*mem.get_base(), {0, 1, 2, 3, 4, 5});
    expect_child(*mem.get_swa(), {4, 5, 2, 3});
    EXPECT_EQ(mem.seq_pos_min(0), 2);
    EXPECT_EQ(mem.seq_pos_max(0), 5);
    buffer_writer w;
    save_state(mem, iswa_spec(), iswa_params(), w);
    EXPECT_EQ(w.data(), golden);
  }
  {
    // the checkpoint over a sequence that went on to position 7: the SWA
    // child gets the window 4..5 back, the base child is truncated behind 5
    kv_cache_iswa mem(iswa_spec(), iswa_params());
    decode(mem, 0, 8);
    const std::vector<std::byte> partial = read_file("state_v1_iswa_partial.bin");
    EXPECT_EQ(verify_state_blob(partial).header.flags, state_partial_only);
    buffer_reader r(partial);
    load_state(mem, iswa_spec(), iswa_params(), r, 0, state_partial_only);
    mem.check_invariants();
    EXPECT_EQ(mem.seq_pos_min(0), 4);
    EXPECT_EQ(mem.seq_pos_max(0), 5);
    EXPECT_EQ(mem.get_base()->seq_pos_min(0), 0);
    EXPECT_EQ(mem.get_base()->seq_pos_max(0), 5);
    // decoding continues at 6 with the restored window
    decode(mem, 6, 2);
    EXPECT_EQ(mem.seq_pos_max(0), 7);
  }
}

}  // namespace
}  // namespace babe::kv::test
