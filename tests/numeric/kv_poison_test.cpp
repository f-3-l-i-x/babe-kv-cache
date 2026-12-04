// Zeroing and NaN poison of the KV cache data (docs/plan.md 13.7).
//
//   - Zeroing: every cache buffer is zero after construction (also on an
//     allocator that does not return zeroed memory, and with lazy mmap) and
//     after clear(true).
//   - NaN poison: if never-written cells held NaN (memory that was not
//     zeroed), the skipping attention would stay finite with a correct mask
//     (the mask hides them), but the dense attention, which multiplies masked
//     entries by weight 0, yields NaN (0 * NaN = NaN): the proof why zeroing is
//     required. On zeroed buffers the dense attention stays finite, also with
//     n_kv_pad 256 (n_kv covers never-written cells), and equals the skipping
//     one bit for bit.
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv_ref/toy_transformer.hpp>
#include <babe_kv_testkit/poison_allocator.hpp>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace babe::kv::test {
namespace {

ref::toy_transformer toy() {
  return ref::toy_transformer(ref::toy_config{});
}

memory_params params(dtype t, uint32_t n_kv_pad, allocator_i* alloc = nullptr) {
  memory_params p;
  p.kv_size = 300;
  p.n_seq_max = 1;
  p.type_k = t;
  p.type_v = t;
  p.n_kv_pad = n_kv_pad;
  p.alloc = alloc;
  return p;
}

std::vector<ref::toy_token> prompt(uint32_t n) {
  std::vector<ref::toy_token> b;
  for (uint32_t i = 0; i < n; ++i) {
    b.push_back({static_cast<int32_t>((i * 7 + 3) % 64), static_cast<pos_t>(i), {0}, true});
  }
  return b;
}

// every byte of every K/V tensor equals `byte`
bool all_bytes(const kv_cache& kv, unsigned char byte) {
  for (const int32_t il : kv.layer_ids()) {
    for (const tensor_view& t : {kv.k_tensor(il), kv.v_tensor(il)}) {
      const auto* p = static_cast<const unsigned char*>(t.data);
      for (size_t i = 0; i < t.nb[3]; ++i) {
        if (p[i] != byte) {
          return false;
        }
      }
    }
  }
  return true;
}

void poison(kv_cache& kv) {
  for (const int32_t il : kv.layer_ids()) {
    for (const tensor_view& t : {kv.k_tensor(il), kv.v_tensor(il)}) {
      std::memset(t.data, testkit::poison_allocator::nan_fill, t.nb[3]);
    }
  }
}

bool any_nan(const std::vector<std::vector<float>>& out) {
  for (const auto& o : out) {
    for (const float x : o) {
      if (std::isnan(x)) {
        return true;
      }
    }
  }
  return false;
}

bool all_finite(const std::vector<std::vector<float>>& out) {
  for (const auto& o : out) {
    for (const float x : o) {
      if (!std::isfinite(x)) {
        return false;
      }
    }
  }
  return true;
}

class KvPoison : public ::testing::TestWithParam<dtype> {};

TEST_P(KvPoison, BuffersAreZeroOnEveryAllocatorAndAfterClear) {
  const ref::toy_transformer m = toy();
  testkit::poison_allocator pa;
  for (allocator_i* alloc :
       {static_cast<allocator_i*>(&pa), &lazy_mmap_allocator(), &default_allocator()}) {
    kv_cache kv(m.spec(), params(GetParam(), 1, alloc));
    EXPECT_TRUE(all_bytes(kv, 0));  // returns_zeroed() == false -> memset
    batch_allocr balloc;
    ASSERT_EQ(m.decode(kv, balloc, prompt(6)).status, memory_status::success);
    EXPECT_FALSE(all_bytes(kv, 0));
    kv.clear(true);
    EXPECT_TRUE(all_bytes(kv, 0));
  }
  EXPECT_GT(pa.n_discards(), 0u);
  EXPECT_EQ(pa.live_bytes(), 0u);
}

TEST_P(KvPoison, NanInUnwrittenCellsOnlyHurtsTheDenseAttention) {
  const ref::toy_transformer m = toy();
  const auto batch = prompt(10);
  std::vector<int32_t> ids;
  for (const auto& t : batch) {
    ids.push_back(t.id);
  }
  const auto full = m.forward_full(ids);
  for (const uint32_t pad : {1U, 256U}) {
    SCOPED_TRACE("n_kv_pad " + std::to_string(pad));
    for (const auto mode : {ref::attention_mode::skipping, ref::attention_mode::dense}) {
      kv_cache kv(m.spec(), params(GetParam(), pad));
      poison(kv);  // memory that was never zeroed
      batch_allocr balloc;
      ref::toy_run_options opt;
      opt.mode = mode;
      const ref::toy_decode_result r = m.decode(kv, balloc, batch, opt);
      ASSERT_EQ(r.status, memory_status::success);
      if (mode == ref::attention_mode::skipping) {
        // the mask hides every unwritten cell: finite and correct
        EXPECT_TRUE(all_finite(r.out));
        float err = 0.0F;
        for (size_t i = 0; i < full.size(); ++i) {
          for (size_t d = 0; d < full[i].size(); ++d) {
            err = std::max(err, std::fabs(r.out[i][d] - full[i][d]));
          }
        }
        EXPECT_LE(err, GetParam() == dtype::f32 ? 1e-5F : 5e-2F);
      } else if (pad == 256) {
        // n_kv = 256 > 10 written cells: weight 0 times NaN
        EXPECT_TRUE(any_nan(r.out));
      } else {
        // n_kv = used cells: every visited cell was written by this batch
        // before the attention read it, masked or not
        EXPECT_TRUE(all_finite(r.out));
      }
    }
  }
}

TEST_P(KvPoison, ZeroedBuffersKeepTheDenseAttentionFiniteAndExact) {
  const ref::toy_transformer m = toy();
  std::vector<std::vector<float>> skipping;
  for (const auto mode : {ref::attention_mode::skipping, ref::attention_mode::dense}) {
    kv_cache kv(m.spec(), params(GetParam(), 256));
    batch_allocr balloc;
    ref::toy_run_options opt;
    opt.mode = mode;
    const auto r1 = m.decode(kv, balloc, prompt(10), opt);
    ASSERT_EQ(r1.status, memory_status::success);
    ASSERT_TRUE(kv.seq_rm(0, 4, -1));  // cells 4..9: stale but finite
    auto more = prompt(10);
    more.resize(3);
    for (auto& t : more) {
      t.pos += 4;
    }
    const auto r2 = m.decode(kv, balloc, more, opt);
    ASSERT_EQ(r2.status, memory_status::success);
    std::vector<std::vector<float>> out = r1.out;
    out.insert(out.end(), r2.out.begin(), r2.out.end());
    EXPECT_TRUE(all_finite(out));
    if (mode == ref::attention_mode::skipping) {
      skipping = out;
    } else {
      EXPECT_EQ(out, skipping);  // masked entries contribute exactly nothing
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Types, KvPoison, ::testing::Values(dtype::f32, dtype::f16, dtype::q8_0),
                         [](const ::testing::TestParamInfo<dtype>& i) {
                           return std::string(traits(i.param).name);
                         });

}  // namespace
}  // namespace babe::kv::test
