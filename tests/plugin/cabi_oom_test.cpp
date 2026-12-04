// Out-of-memory injection on the host side of the C ABI (review M9): when
// the host cannot allocate the adapter of a context the plugin has already
// returned, the plugin's context is destroyed (no leak) and the memory is
// unchanged. Every allocation of this executable goes through the
// replaceable operator new below, which fails the n-th next allocation on
// request. The plugin is the in-process loopback recurrent memory, whose
// context destroy is counted, so a leaked context is detected without a
// leak sanitizer (LSan reports it as well in the asan-ubsan preset).
#include <gtest/gtest.h>

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/memory.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/plugin_sdk.hpp>
#include <babe_kv/registry.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "batch_builder.hpp"
#include "loopback.hpp"
#include "recurrent_test_util.hpp"

namespace {

std::atomic<int64_t> g_fail_in{-1};  // -1: off; n: the n-th next allocation fails
std::atomic<int64_t> g_failed{0};

bool should_fail() noexcept {
  int64_t v = g_fail_in.load();
  while (v >= 0) {
    if (g_fail_in.compare_exchange_weak(v, v - 1)) {
      if (v == 0) {
        ++g_failed;
        return true;
      }
      return false;
    }
  }
  return false;
}

void* plain_alloc(std::size_t n) {
  if (should_fail()) {
    throw std::bad_alloc();
  }
  // NOLINTNEXTLINE(cppcoreguidelines-no-malloc): the replaceable operator new
  void* p = std::malloc(n == 0 ? 1 : n);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

void* aligned_alloc_or_throw(std::size_t n, std::align_val_t a) {
  if (should_fail()) {
    throw std::bad_alloc();
  }
  const auto al = static_cast<std::size_t>(a);
  const std::size_t size = n == 0 ? al : (n + al - 1) / al * al;
  void* p = std::aligned_alloc(al, size);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

}  // namespace

// NOLINTBEGIN(cppcoreguidelines-no-malloc,misc-new-delete-overloads)
void* operator new(std::size_t n) {
  return plain_alloc(n);
}
void* operator new[](std::size_t n) {
  return plain_alloc(n);
}
void* operator new(std::size_t n, const std::nothrow_t& /*tag*/) noexcept {
  try {
    return plain_alloc(n);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t n, const std::nothrow_t& /*tag*/) noexcept {
  try {
    return plain_alloc(n);
  } catch (...) {
    return nullptr;
  }
}
void* operator new(std::size_t n, std::align_val_t a) {
  return aligned_alloc_or_throw(n, a);
}
void* operator new[](std::size_t n, std::align_val_t a) {
  return aligned_alloc_or_throw(n, a);
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t& /*tag*/) noexcept {
  try {
    return aligned_alloc_or_throw(n, a);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t& /*tag*/) noexcept {
  try {
    return aligned_alloc_or_throw(n, a);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* p) noexcept {
  std::free(p);
}
void operator delete[](void* p) noexcept {
  std::free(p);
}
void operator delete(void* p, std::size_t /*n*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t /*n*/) noexcept {
  std::free(p);
}
void operator delete(void* p, const std::nothrow_t& /*tag*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, const std::nothrow_t& /*tag*/) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t /*a*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::align_val_t /*a*/) noexcept {
  std::free(p);
}
void operator delete(void* p, std::size_t /*n*/, std::align_val_t /*a*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t /*n*/, std::align_val_t /*a*/) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t /*a*/, const std::nothrow_t& /*tag*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::align_val_t /*a*/, const std::nothrow_t& /*tag*/) noexcept {
  std::free(p);
}
// NOLINTEND(cppcoreguidelines-no-malloc,misc-new-delete-overloads)

namespace babe::kv::test {
namespace {

// The loopback recurrent descriptor with counting wrappers around the
// context-creating calls and the context destroy.
struct counted_plugin {
  static inline babe_kv_plugin desc{};
  static inline babe_kv_memory_vtbl mvt{};
  static inline babe_kv_mctx_vtbl cvt{};
  static inline babe_kv_memory_vtbl orig_m{};
  static inline babe_kv_mctx_vtbl orig_c{};
  static inline std::atomic<int64_t> live{0};

  static void count(babe_kv_mctx* const* out) noexcept {
    if (*out != nullptr) {
      ++live;
    }
  }
  static babe_kv_status init_batch(babe_kv_memory* m, const babe_kv_splitter* splitter,
                                   uint32_t n_ubatch, uint32_t embd_all, babe_kv_mctx** out,
                                   babe_kv_error* err) {
    const babe_kv_status st = orig_m.init_batch(m, splitter, n_ubatch, embd_all, out, err);
    count(out);
    return st;
  }
  static babe_kv_status init_ubatches(babe_kv_memory* m, const babe_kv_ubatch* ubatches, uint32_t n,
                                      babe_kv_mctx** out, babe_kv_error* err) {
    const babe_kv_status st = orig_m.init_ubatches(m, ubatches, n, out, err);
    count(out);
    return st;
  }
  static babe_kv_status init_update(babe_kv_memory* m, const babe_kv_shift_cb* shift,
                                    uint32_t optimize, babe_kv_mctx** out, babe_kv_error* err) {
    const babe_kv_status st = orig_m.init_update(m, shift, optimize, out, err);
    count(out);
    return st;
  }
  static babe_kv_status init_full(babe_kv_memory* m, babe_kv_mctx** out, babe_kv_error* err) {
    const babe_kv_status st = orig_m.init_full(m, out, err);
    count(out);
    return st;
  }
  static void destroy(babe_kv_mctx* c) {
    if (c != nullptr) {
      --live;
    }
    orig_c.destroy(c);
  }

  static const babe_kv_plugin* get() {
    const babe_kv_plugin* d = sdk::descriptor<loopback::recurrent_def>();
    desc = *d;
    orig_m = *d->memory_vtbl;
    orig_c = *d->mctx_vtbl;
    mvt = orig_m;
    cvt = orig_c;
    mvt.init_batch = &init_batch;
    mvt.init_ubatches = &init_ubatches;
    mvt.init_update = &init_update;
    mvt.init_full = &init_full;
    cvt.destroy = &destroy;
    desc.memory_vtbl = &mvt;
    desc.mctx_vtbl = &cvt;
    return &desc;
  }
};

// Runs op with the k-th allocation failing, for k = 0, 1, ... until op
// succeeds without a failure. After every attempt no plugin context is
// alive and the memory is unchanged.
void inject(memory_i& m, const std::function<void()>& op, const char* what) {
  bool any_threw = false;
  for (int64_t k = 0; k < 10000; ++k) {
    const uint64_t d = m.state_digest();
    const int64_t failed = g_failed.load();
    bool threw = false;
    g_fail_in = k;
    try {
      op();
    } catch (const std::exception&) {
      threw = true;
    }
    g_fail_in = -1;
    EXPECT_EQ(counted_plugin::live.load(), 0) << what << ": leaked plugin context at k = " << k;
    EXPECT_EQ(m.state_digest(), d) << what << " k = " << k;
    m.check_invariants();
    any_threw = any_threw || threw;
    if (g_failed.load() == failed) {
      ASSERT_FALSE(threw) << what;
      EXPECT_TRUE(any_threw) << what;
      return;  // no allocation was failed: every point has been tried
    }
  }
  ADD_FAILURE() << what << ": did not finish";
}

TEST(CabiOom, ContextsOfThePluginAreNotLeaked) {
  const memory_factory f = make_plugin_factory(counted_plugin::get(), nullptr, "in-process");
  const std::unique_ptr<memory_i> m = f.create(recr_spec(), recr_params(2));
  {
    // some state, so that the digest means something
    batch_builder b;
    b.add_run(1, 0, 3, true);
    batch_allocr balloc;
    balloc.init(b.view(), m.get(), 2, false);
    memory_context_ptr ctx = m->init_batch(balloc, 16, false);
    ASSERT_TRUE(ctx->apply());
  }
  ASSERT_EQ(counted_plugin::live.load(), 0);

  auto* comp = dynamic_cast<detail::composable_i*>(m.get());
  ASSERT_NE(comp, nullptr);
  batch_builder b;
  b.add_run(0, 0, 2, true);
  batch_allocr balloc;
  inject(
      *m,
      [&] {
        balloc.init(b.view(), m.get(), 2, false);
        const memory_context_ptr ctx = m->init_batch(balloc, 16, false);
      },
      "init_batch");
  inject(*m, [&] { const memory_context_ptr ctx = m->init_full(); }, "init_full");
  inject(*m, [&] { const memory_context_ptr ctx = m->init_update(nullptr, false); }, "init_update");
  inject(
      *m,
      [&] {
        balloc.init(b.view(), m.get(), 2, false);
        const ubatch ub = balloc.split_equal(16, true);
        const memory_context_ptr ctx = comp->init_ubatches(std::vector<ubatch>{ub});
      },
      "init_ubatches");
}

}  // namespace
}  // namespace babe::kv::test
