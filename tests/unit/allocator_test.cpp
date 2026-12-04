// Allocators and buffer (docs/plan.md 4.2, 13.2 "Alignment 64,
// Nullinitialisierung, returns_zeroed", 13.7 "Nullen").
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/error.hpp>

#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace bk = babe::kv;

namespace {

bool all_zero(const std::byte* p, size_t n) {
  return std::all_of(p, p + n, [](std::byte b) { return b == std::byte{0}; });
}

uintptr_t addr(const void* p) {
  return reinterpret_cast<uintptr_t>(p);
}

// Allocator that hands out non-zero memory (like the M4 poison allocator).
class pattern_allocator final : public bk::allocator_i {
 public:
  void* allocate(size_t bytes, size_t align) override {
    void* p = bk::default_allocator().allocate(bytes, align);
    std::memset(p, 0xAB, bytes);
    ++live;
    return p;
  }
  void release(void* p, size_t bytes) noexcept override {
    bk::default_allocator().release(p, bytes);
    --live;
  }
  [[nodiscard]] bool returns_zeroed() const noexcept override { return false; }
  int live = 0;
};

class AllocatorTest : public ::testing::TestWithParam<int> {
 protected:
  [[nodiscard]] bk::allocator_i& alloc() const {
    return GetParam() == 0 ? bk::default_allocator() : bk::lazy_mmap_allocator();
  }
};

TEST_P(AllocatorTest, ReturnsZeroedAndAligned) {
  bk::allocator_i& a = alloc();
  EXPECT_TRUE(a.returns_zeroed());
  for (const size_t bytes : {size_t{1}, size_t{63}, size_t{64}, size_t{4097}, size_t{1} << 20}) {
    for (const size_t align : {size_t{1}, size_t{8}, size_t{64}, size_t{4096}}) {
      void* p = a.allocate(bytes, align);
      ASSERT_NE(p, nullptr);
      EXPECT_EQ(addr(p) % 64, 0u) << bytes << "/" << align;
      EXPECT_EQ(addr(p) % align, 0u) << bytes << "/" << align;
      EXPECT_TRUE(all_zero(static_cast<std::byte*>(p), bytes));
      std::memset(p, 0x5A, bytes);  // must be writable
      a.release(p, bytes);
    }
  }
}

TEST_P(AllocatorTest, LargeAlignment) {
  bk::allocator_i& a = alloc();
  const size_t align = size_t{1} << 16;
  void* p = a.allocate(100000, align);
  EXPECT_EQ(addr(p) % align, 0u);
  EXPECT_TRUE(all_zero(static_cast<std::byte*>(p), 100000));
  a.release(p, 100000);
}

TEST_P(AllocatorTest, ZeroBytesGivesUniquePointers) {
  bk::allocator_i& a = alloc();
  void* p = a.allocate(0, 64);
  void* q = a.allocate(0, 64);
  EXPECT_NE(p, nullptr);
  EXPECT_NE(q, nullptr);
  EXPECT_NE(p, q);
  a.release(p, 0);
  a.release(q, 0);
}

TEST_P(AllocatorTest, BadAlignmentIsInvalidArg) {
  try {
    (void)alloc().allocate(64, 48);
    FAIL() << "expected error";
  } catch (const bk::error& e) {
    EXPECT_EQ(e.code(), bk::errc::invalid_arg);
  }
  EXPECT_THROW((void)alloc().allocate(64, 0), bk::error);
  // absurd powers of two: rejected before the size arithmetic can wrap
  // (2 * 2^63 == 0); this used to reach operator new / mmap with a wrapped
  // size and abort under ASan
  for (const size_t align : {bk::max_alignment * 2, size_t{1} << 62, size_t{1} << 63}) {
    try {
      (void)alloc().allocate(16, align);
      FAIL() << "expected error for alignment " << align;
    } catch (const bk::error& e) {
      EXPECT_EQ(e.code(), bk::errc::invalid_arg) << align;
    }
  }
}

TEST_P(AllocatorTest, DiscardZeroesIncludingUnalignedEdges) {
  bk::allocator_i& a = alloc();
  const size_t n = 5 * 4096 + 123;
  auto* p = static_cast<std::byte*>(a.allocate(n, 64));
  std::memset(p, 0x77, n);
  a.discard(p + 100, n - 200);  // partial pages at both ends
  EXPECT_TRUE(std::all_of(p, p + 100, [](std::byte b) { return b == std::byte{0x77}; }));
  EXPECT_TRUE(all_zero(p + 100, n - 200));
  EXPECT_TRUE(std::all_of(p + n - 100, p + n, [](std::byte b) { return b == std::byte{0x77}; }));
  std::memset(p, 0x77, n);
  a.discard(p, n);
  EXPECT_TRUE(all_zero(p, n));
  a.release(p, n);
}

INSTANTIATE_TEST_SUITE_P(Allocators, AllocatorTest, ::testing::Values(0, 1),
                         [](const ::testing::TestParamInfo<int>& pinfo) {
                           return pinfo.param == 0 ? std::string("heap") : std::string("mmap");
                         });

TEST(Allocator, OomIsReported) {
  try {
    (void)bk::default_allocator().allocate(SIZE_MAX - 1000, 64);
    FAIL() << "expected error";
  } catch (const bk::error& e) {
    EXPECT_EQ(e.code(), bk::errc::oom);
  }
  try {
    (void)bk::lazy_mmap_allocator().allocate(size_t{1} << 62, 64);
    FAIL() << "expected error";
  } catch (const bk::error& e) {
    EXPECT_EQ(e.code(), bk::errc::oom);
  }
}

size_t rss_bytes() {
  std::ifstream f("/proc/self/statm");
  size_t pages_total = 0;
  size_t pages_rss = 0;
  f >> pages_total >> pages_rss;
  return pages_rss * static_cast<size_t>(::sysconf(_SC_PAGESIZE));
}

TEST(Allocator, LazyMmapCostsNoRssUntilTouched) {
  const size_t gib = size_t{1} << 30;
  const size_t before = rss_bytes();
  void* p = bk::lazy_mmap_allocator().allocate(gib, 64);
  {
    bk::buffer touch_free(0, bk::lazy_mmap_allocator());  // a zero-byte buffer is fine
    EXPECT_EQ(touch_free.size(), 0u);
  }
  const size_t after = rss_bytes();
  EXPECT_LT(after, before + (size_t{64} << 20)) << "1 GiB reservation must not be resident";
  // Touch one page in the middle, then give it back.
  auto* b = static_cast<std::byte*>(p);
  b[gib / 2] = std::byte{1};
  bk::lazy_mmap_allocator().discard(b + gib / 2 - 4096, size_t{3} * 4096);
  EXPECT_EQ(b[gib / 2], std::byte{0});
  bk::lazy_mmap_allocator().release(p, gib);
}

TEST(Buffer, ZeroedWithZeroingAllocators) {
  for (bk::allocator_i* a : {&bk::default_allocator(), &bk::lazy_mmap_allocator()}) {
    bk::buffer buf(10000, *a);
    EXPECT_EQ(buf.size(), 10000u);
    EXPECT_EQ(addr(buf.data()) % bk::buffer_alignment, 0u);
    EXPECT_TRUE(all_zero(buf.data(), buf.size()));
    EXPECT_EQ(&buf.allocator(), a);
  }
}

TEST(Buffer, MemsetsWhenAllocatorDoesNotZero) {
  pattern_allocator pa;
  {
    bk::buffer buf(4096 + 7, pa);
    EXPECT_TRUE(all_zero(buf.data(), buf.size()));
    EXPECT_EQ(pa.live, 1);
  }
  EXPECT_EQ(pa.live, 0);
}

TEST(Buffer, AsAllocatedKeepsAllocatorContent) {
  pattern_allocator pa;
  bk::buffer buf(256, pa, bk::buffer_init::as_allocated);
  EXPECT_TRUE(std::all_of(buf.data(), buf.data() + buf.size(),
                          [](std::byte b) { return b == std::byte{0xAB}; }));
  buf.zero();
  EXPECT_TRUE(all_zero(buf.data(), buf.size()));
}

TEST(Buffer, ZeroClearsDataWithMmapAllocator) {
  bk::buffer buf(size_t{3} * 4096 + 100, bk::lazy_mmap_allocator());
  std::memset(buf.data(), 0xCD, buf.size());
  buf.zero();
  EXPECT_TRUE(all_zero(buf.data(), buf.size()));
}

TEST(Buffer, MoveTransfersOwnership) {
  pattern_allocator pa;
  bk::buffer a(128, pa);
  std::byte* p = a.data();
  bk::buffer b(std::move(a));
  EXPECT_EQ(b.data(), p);
  EXPECT_EQ(b.size(), 128u);
  EXPECT_EQ(a.data(), nullptr);  // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(a.size(), 0u);       // NOLINT(bugprone-use-after-move)
  bk::buffer c(64, pa);
  EXPECT_EQ(pa.live, 2);
  c = std::move(b);
  EXPECT_EQ(pa.live, 1);
  EXPECT_EQ(c.data(), p);
  a.zero();  // NOLINT(bugprone-use-after-move): no-op on an empty buffer
}

}  // namespace
