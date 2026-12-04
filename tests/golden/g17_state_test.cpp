// G-17 (kv): the golden state file tests/data/state_v1.bin (docs/plan.md
// 10.3: 2 layers, 4 cells) freezes the state format. It is produced by
// tests/data/gen_state_v1.py, an independent encoder written from
// docs/state-format.md; this test builds the same cache through the library
// and requires save_state to reproduce the file byte for byte, then loads the
// file into a fresh cache and checks cells and K/V.
//
// The same script writes golden files for the other parts of the babe.kv.1
// layout (G17Layout): transposed V with heterogeneous layer widths and a hole
// (several cell runs), a sequence state (the saved id, three runs), and three
// stream blocks with an empty one and q8_0 rows. Reader and writer are
// symmetric, so a roundtrip cannot catch a layout drift; these files can.
//
// Regenerating (only for a deliberate format change, together with
// docs/state-format.md and a new state_format_id or envelope version):
//   python3 -I tests/data/gen_state_v1.py tests/data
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
#include <babe_kv/types.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <ostream>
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

// --- the other parts of the layout ----------------------------------------------

// Value of element d of the K (or V) row of cell c of stream s in layer il.
using value_fn = std::function<float(bool is_v, int32_t il, uint32_t s, uint32_t c, uint32_t d)>;

float kv_value(bool is_v, int32_t il, uint32_t /*s*/, uint32_t c, uint32_t d) {
  return is_v ? v_val(il, c, d) : k_val(il, c, d);
}

// gen_state_v1.py q8_q / 8: every block has amax 127 / 8, so d = 0.125 and the
// quantization is exact
float q8_value(bool is_v, int32_t il, uint32_t s, uint32_t c, uint32_t d) {
  int32_t q = 0;
  if (d == 0) {
    q = (c + s) % 2 == 0 ? 127 : -127;
  } else {
    q = static_cast<int32_t>(
            (c * 13 + d * 29 + static_cast<uint32_t>(il) * 7 + s * 3 + (is_v ? 5U : 0U)) % 255) -
        127;
  }
  return static_cast<float>(q) / 8.0F;
}

// Decodes the batch; every token's K/V rows get the values of its target cell.
void decode_cells(kv_cache& kv, batch_builder& b, const value_fn& val) {
  batch_allocr balloc;
  balloc.init(b.view(), &kv, kv.n_seq_max(), false);
  memory_context_ptr ctx = kv.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
    const ubatch& ub = ctx->get_ubatch();
    attn_context_i* a = ctx->attn();
    ASSERT_NE(a, nullptr);
    std::vector<uint32_t> strm(ub.n_tokens);
    std::vector<uint32_t> cell(ub.n_tokens);
    for (uint32_t s = 0; s < a->n_stream(); ++s) {
      const auto toks = a->stream_tokens(s);
      const auto slots = a->slot_indices(s);
      for (size_t i = 0; i < toks.size(); ++i) {
        strm[toks[i]] = s;
        cell[toks[i]] = slots[i];
      }
    }
    for (const int32_t il : kv.layer_ids()) {
      for (const bool is_v : {false, true}) {
        const uint32_t n = is_v ? kv.spec().n_embd_v_gqa(il) : kv.spec().n_embd_k_gqa(il);
        std::vector<float> rows;
        for (uint32_t t = 0; t < ub.n_tokens; ++t) {
          for (uint32_t d = 0; d < n; ++d) {
            rows.push_back(val(is_v, il, strm[t], cell[t], d));
          }
        }
        const tensor_view cur =
            tensor_view::contiguous(rows.data(), dtype::f32, {n, ub.n_tokens, 1, 1});
        ASSERT_TRUE(is_v ? a->cpy_v(il, cur) : a->cpy_k(il, cur));
      }
    }
  } while (ctx->next());
}

// Element d of the stored K (or V) row of cell c of stream s, read through
// the tensor strides (a transposed V: dimension d is row d of the tensor).
float stored(const kv_cache& kv, bool is_v, int32_t il, uint32_t s, uint32_t c, uint32_t d) {
  const tensor_view t = is_v ? kv.v_tensor(il) : kv.k_tensor(il);
  const dtype type = is_v ? kv.params().type_v : kv.params().type_k;
  const std::byte* p = static_cast<const std::byte*>(t.data) + s * t.nb[2];
  uint32_t e = d;
  if (is_v && kv.params().v_trans) {
    p += size_t{d} * t.nb[1] + size_t{c} * t.nb[0];
    e = 0;
  } else {
    p += size_t{c} * t.nb[1];
  }
  switch (type) {
    case dtype::f32: {
      float x = 0;
      std::memcpy(&x, p + size_t{e} * 4, 4);
      return x;
    }
    case dtype::f16: {
      uint16_t h = 0;
      std::memcpy(&h, p + size_t{e} * 2, 2);
      return fp16_to_fp32(h);
    }
    case dtype::q8_0: {
      const std::byte* blk = p + size_t{e / 32} * 34;
      uint16_t h = 0;
      std::memcpy(&h, blk, 2);
      int8_t q = 0;
      std::memcpy(&q, blk + 2 + e % 32, 1);
      return static_cast<float>(q) * fp16_to_fp32(h);
    }
    default:
      ADD_FAILURE() << "unexpected dtype";
      return 0;
  }
}

// A cell expected after loading: where it lands and the cell whose data it carries.
struct loaded_cell {
  uint32_t s;
  uint32_t c;
  pos_t pos;
  std::vector<seq_id_t> seqs;
  uint32_t src_s;
  uint32_t src_c;
};

struct golden_case {
  const char* file;
  model_memory_spec spec;
  memory_params params;
  seq_id_t seq;  // the saved sequence, -1 = whole memory
  std::function<void(kv_cache&)> build;
  value_fn val;
  std::vector<loaded_cell> loaded;  // after loading into a fresh cache as `seq`
};

void PrintTo(const golden_case& c, std::ostream* os) {
  *os << c.file;
}

model_memory_spec spec_of(const char* arch, std::vector<uint32_t> heads, uint32_t head_dim) {
  model_memory_spec s =
      model_memory_spec::transformer(static_cast<uint32_t>(heads.size()), 1, head_dim);
  s.arch = arch;
  s.rope = rope_spec{static_cast<int32_t>(head_dim), 0, 10000.0F, 1.0F};
  for (size_t i = 0; i < heads.size(); ++i) {
    s.layers[i].n_head_kv = heads[i];
  }
  return s;
}

memory_params params_of(uint32_t kv_size, uint32_t n_seq_max, bool unified, dtype tk, dtype tv,
                        bool v_trans) {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = 8;
  p.type_k = tk;
  p.type_v = tv;
  p.v_trans = v_trans;
  return p;
}

std::vector<golden_case> golden_cases() {
  std::vector<golden_case> out;
  // whole memory, plain rows, one run (the file of plan 10.3)
  out.push_back({"state_v1.bin",
                 golden_spec(),
                 golden_params(),
                 -1,
                 [](kv_cache& kv) {
                   batch_builder b;
                   b.add(0, {0, 1}).add(1, {0}).add(2, {0}).add(1, {1});
                   decode_cells(kv, b, kv_value);
                 },
                 kv_value,
                 {{0, 0, 0, {0, 1}, 0, 0},
                  {0, 1, 1, {0}, 0, 1},
                  {0, 2, 2, {0}, 0, 2},
                  {0, 3, 1, {1}, 0, 3}}});
  // transposed V, layer widths 8 and 4, a hole at cell 1: runs [0,1) [2,5)
  out.push_back(
      {"state_v1_vtrans.bin",
       spec_of("golden-vtrans", {2, 1}, 4),
       params_of(8, 2, true, dtype::f16, dtype::f16, true),
       -1,
       [](kv_cache& kv) {
         batch_builder b;
         b.add(0, {0}).add(1, {0}).add(2, {0}).add(0, {1}).add(1, {1});
         decode_cells(kv, b, kv_value);
         ASSERT_TRUE(kv.seq_rm(0, 1, 2));
         ASSERT_TRUE(kv.cells(0).is_empty(1));
       },
       kv_value,
       {{0, 0, 0, {0}, 0, 0}, {0, 1, 2, {0}, 0, 2}, {0, 2, 0, {1}, 0, 3}, {0, 3, 1, {1}, 0, 4}}});
  // sequence 1: cells 0 (shared with 0), 2, 4, written with the id 1 only
  out.push_back({"state_v1_seq.bin",
                 spec_of("golden-seq", {1, 1}, 4),
                 params_of(8, 2, true, dtype::f32, dtype::f16, false),
                 1,
                 [](kv_cache& kv) {
                   batch_builder b;
                   b.add(0, {0, 1}).add(1, {0}).add(1, {1}).add(2, {0}).add(2, {1});
                   decode_cells(kv, b, kv_value);
                 },
                 kv_value,
                 {{0, 0, 0, {1}, 0, 0}, {0, 1, 1, {1}, 0, 2}, {0, 2, 2, {1}, 0, 4}}});
  // three streams, stream 1 empty, q8_0 rows
  out.push_back({"state_v1_streams.bin",
                 spec_of("golden-streams", {1}, 32),
                 params_of(4, 3, false, dtype::q8_0, dtype::q8_0, false),
                 -1,
                 [](kv_cache& kv) {
                   batch_builder b0;
                   b0.add_run(0, 0, 2);
                   decode_cells(kv, b0, q8_value);
                   batch_builder b2;
                   b2.add_run(2, 0, 1);
                   decode_cells(kv, b2, q8_value);
                 },
                 q8_value,
                 {{0, 0, 0, {0}, 0, 0}, {0, 1, 1, {0}, 0, 1}, {2, 0, 0, {2}, 2, 0}}});
  return out;
}

class G17Layout : public ::testing::TestWithParam<golden_case> {};

TEST_P(G17Layout, SaveReproducesTheGoldenFile) {
  const golden_case& gc = GetParam();
  const std::vector<std::byte> golden =
      read_file(std::string(BABE_KV_TEST_DATA_DIR) + "/" + gc.file);
  ASSERT_FALSE(golden.empty());
  kv_cache kv(gc.spec, gc.params);
  gc.build(kv);
  kv.check_invariants();
  buffer_writer w;
  save_state(kv, gc.spec, gc.params, w, gc.seq);
  const std::vector<std::byte>& mine = w.data();
  ASSERT_EQ(mine.size(), golden.size());
  for (size_t i = 0; i < mine.size(); ++i) {
    ASSERT_EQ(mine[i], golden[i]) << "first difference at byte " << i;
  }
  EXPECT_EQ(saved_state_size(kv, gc.spec, gc.params, gc.seq), golden.size());
}

// Loads the file as `target` into a fresh cache and checks every cell and
// every K/V element against the values the cell was built with.
void check_load(const golden_case& gc, const std::vector<std::byte>& golden, seq_id_t target) {
  kv_cache kv(gc.spec, gc.params);
  buffer_reader r(golden);
  load_state(kv, gc.spec, gc.params, r, target);
  EXPECT_EQ(r.n_remaining(), 0u);
  kv.check_invariants();
  std::vector<uint32_t> used(kv.n_stream(), 0);
  for (const loaded_cell& lc : gc.loaded) {
    SCOPED_TRACE("stream " + std::to_string(lc.s) + " cell " + std::to_string(lc.c));
    ++used[lc.s];
    const kv_cells& c = kv.cells(lc.s);
    ASSERT_FALSE(c.is_empty(lc.c));
    EXPECT_EQ(c.pos_get(lc.c), lc.pos);
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(gc.params.n_seq_max); ++q) {
      bool want = false;
      for (const seq_id_t w : lc.seqs) {
        want = want || (target >= 0 ? w == gc.seq && q == target : w == q);
      }
      EXPECT_EQ(c.seq_has(lc.c, q), want) << "seq " << q;
    }
    for (const int32_t il : kv.layer_ids()) {
      for (const bool is_v : {false, true}) {
        const uint32_t n = is_v ? gc.spec.n_embd_v_gqa(il) : gc.spec.n_embd_k_gqa(il);
        for (uint32_t d = 0; d < n; ++d) {
          ASSERT_EQ(stored(kv, is_v, il, lc.s, lc.c, d), gc.val(is_v, il, lc.src_s, lc.src_c, d))
              << (is_v ? "V" : "K") << " layer " << il << " dim " << d;
        }
      }
    }
  }
  for (uint32_t s = 0; s < kv.n_stream(); ++s) {
    EXPECT_EQ(kv.cells(s).get_used(), used[s]) << "stream " << s;
  }
  if (target == gc.seq) {
    // and the loaded cache saves the same file again
    buffer_writer w;
    save_state(kv, gc.spec, gc.params, w, target);
    EXPECT_EQ(w.data(), golden);
  }
}

TEST_P(G17Layout, TheGoldenFileLoads) {
  const golden_case& gc = GetParam();
  const std::vector<std::byte> golden =
      read_file(std::string(BABE_KV_TEST_DATA_DIR) + "/" + gc.file);
  const state_blob_info info = verify_state_blob(golden);
  EXPECT_EQ(info.header.state_format_id, "babe.kv.1");
  EXPECT_EQ(info.header.spec_fingerprint, gc.spec.fingerprint());
  EXPECT_EQ(info.header.seq, gc.seq);
  check_load(gc, golden, gc.seq);
  if (gc.seq >= 0) {
    // a sequence state also loads into another sequence
    check_load(gc, golden, gc.seq == 0 ? 1 : 0);
  }
}

INSTANTIATE_TEST_SUITE_P(Files, G17Layout, ::testing::ValuesIn(golden_cases()),
                         [](const ::testing::TestParamInfo<golden_case>& i) {
                           // state_v1_vtrans.bin -> stateV1Vtrans
                           const std::string f = i.param.file;
                           std::string n;
                           bool up = false;
                           for (const char ch : f.substr(0, f.find('.'))) {
                             if (ch == '_') {
                               up = true;
                             } else {
                               n += up ? static_cast<char>(ch - 'a' + 'A') : ch;
                               up = false;
                             }
                           }
                           return n;
                         });

}  // namespace
}  // namespace babe::kv::test
