// Plugin tests with real shared objects from plugins/bad and the pure C
// plugin (docs/plan.md 13.6):
//   PL-01  c_minimal_kv loads, describes itself and passes the attention
//          parts of the conformance suite
//   PL-03  ABI major 2 -> "ABI major mismatch", no crash
//   PL-04  a plugin built against the frozen v1.0 headers loads and works
//   PL-05  entry missing / returning NULL or nothing / NULL descriptor /
//          mandatory pointer NULL / capability without function / function
//          without capability -> error with the reason
//   PL-06  unresolved symbol -> the dlerror() text
//   PL-08  exceptions inside a plugin: SDK plugin -> E_INTERNAL + message,
//          the process keeps running; non-SDK plugin letting an exception
//          escape through the C ABI -> deterministic termination; abort()
//          in a plugin ends the process (death tests)
//   PL-15  host callbacks that throw or fail (log, alloc, io, shift) through
//          a real dlopen boundary -> statuses, nothing crosses the C frames
//   PL-16  a plugin of a hypothetical ABI 1.1 loads; the host ignores the
//          appended fields and the unknown capability bit; the plugin reads
//          the host API only up to its struct_size
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/registry.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "plugin_util.hpp"
#include <babe_kv_conformance/suite.hpp>

namespace babe::kv::test {
namespace {

// Collects the log lines while alive.
class log_capture {
 public:
  log_capture() {
    set_log_callback([this](log_level l, std::string_view m) {
      lines_.emplace_back(std::string(to_string(l)) + ": " + std::string(m));
    });
  }
  ~log_capture() { set_log_callback({}); }
  log_capture(const log_capture&) = delete;
  log_capture& operator=(const log_capture&) = delete;
  [[nodiscard]] size_t count(const std::string& needle) const {
    size_t n = 0;
    for (const std::string& l : lines_) {
      n += l.find(needle) != std::string::npos ? 1U : 0U;
    }
    return n;
  }

 private:
  std::vector<std::string> lines_;
};

std::string load_error(const char* path) {
  const auto reg = memory_registry::with_builtins();
  const std::string msg = what_of([&] { static_cast<void>(reg->load_plugin(path)); });
  EXPECT_EQ(reg->list().size(), memory_registry::with_builtins()->list().size())
      << "a failed load registered something";
  return msg;
}

errc load_code(const char* path) {
  const auto reg = memory_registry::with_builtins();
  return code_of([&] { static_cast<void>(reg->load_plugin(path)); });
}

model_memory_spec small_spec() {
  model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  spec.rope = rope_spec{4, 0, 10000.0F, 1.0F};
  return spec;
}

// ---------------------------------------------------------------------------
// PL-01 c_minimal_kv

TEST(CMinimalKv, LoadsAndDescribesItself) {  // PL-01
  const auto reg = memory_registry::with_builtins();
  ASSERT_EQ(reg->load_plugin(BABE_KV_C_MINIMAL_PLUGIN),
            std::vector<std::string>{"babe.c_minimal_kv"});
  const factory_ptr f = reg->find("babe.c_minimal_kv");
  ASSERT_NE(f, nullptr);
  EXPECT_EQ(f->caps, BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_SEQ_CP);
  EXPECT_EQ(f->state_format_id, "babe.c_minimal_kv/1");
  EXPECT_EQ(f->origin, std::filesystem::canonical(BABE_KV_C_MINIMAL_PLUGIN).string());
  // supports(): f32 and one stream only, with a reason
  const model_memory_spec spec = small_spec();
  std::string why;
  memory_params p = f32_params(16, 2, true);
  EXPECT_TRUE(f->supports(spec, p, &why)) << why;
  p.type_k = dtype::f16;
  EXPECT_FALSE(f->supports(spec, p, &why));
  EXPECT_NE(why.find("f32"), std::string::npos) << why;
  p = f32_params(16, 2, false);
  EXPECT_FALSE(f->supports(spec, p, &why));
  EXPECT_NE(why.find("multi-stream"), std::string::npos) << why;
  // the registry picks it only explicitly (no binding) and checks the caps
  p = f32_params(16, 2, true);
  p.impl = "babe.c_minimal_kv";
  const auto mem = reg->create(spec, p);
  EXPECT_EQ(mem->info().name, "babe.c_minimal_kv");
  EXPECT_EQ(mem->info().n_stream, 1u);
  batch_allocr balloc;
  EXPECT_EQ(decode_run(*mem, spec, balloc, 0, 0, 5, 2), memory_status::success);
  EXPECT_EQ(decode_run(*mem, spec, balloc, 1, 0, 3, 2), memory_status::success);
  EXPECT_EQ(mem->get_breakdown().cells_used, 8u);
  mem->seq_cp(0, 1, 0, 2);  // shares two cells, dst range cleared first
  EXPECT_EQ(mem->seq_pos_max(1), 2);
  EXPECT_EQ(mem->get_breakdown().cells_used, 6u);
  mem->check_invariants();
  EXPECT_EQ(code_of([&] { mem->seq_add(0, 0, -1, 1); }), errc::unsupported);  // no CAP_SEQ_ADD
  EXPECT_EQ(code_of([&] { static_cast<void>(mem->init_full()); }), errc::unsupported);
  p.type_v = dtype::f16;  // the host rejects missing caps before supports()
  const selection sel = reg->select(spec, p);
  EXPECT_EQ(sel.chosen, nullptr);
  EXPECT_NE(sel.describe().find("f16"), std::string::npos) << sel.describe();
}

TEST(CMinimalKv, PassesTheAttentionPartsOfTheConformanceSuite) {  // PL-01
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_C_MINIMAL_PLUGIN));
  const conformance::target t{"c_minimal_kv", reg->find("babe.c_minimal_kv")};
  int passed = 0;
  for (const conformance::check_result& r : conformance::run_all(t)) {
    EXPECT_NE(r.result, conformance::verdict::fail)
        << r.id << ": " << (r.failures.empty() ? "" : r.failures.front());
    passed += r.result == conformance::verdict::pass ? 1 : 0;
  }
  EXPECT_EQ(passed, 13);  // everything except C-10 (no state I/O) and C-14 (no K-shift)
}

// ---------------------------------------------------------------------------
// PL-03 / PL-05 / PL-06: rejected libraries

TEST(BadPlugins, AbiMajor2IsRejected) {  // PL-03
  const std::string msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_abi_major_2);
  EXPECT_NE(msg.find("ABI major mismatch"), std::string::npos) << msg;
  EXPECT_EQ(load_code(BABE_KV_PLUGIN_babe_kv_bad_abi_major_2), errc::abi);
}

TEST(BadPlugins, AbiMajor2WithAnotherLayoutIsRejectedWithoutReadingIt) {  // PL-03
  // integer data where v1 has the name pointer: the host must check the
  // major before it reads any field beyond abi_minor
  const std::string msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_abi_major_2_layout);
  EXPECT_NE(msg.find("ABI major mismatch"), std::string::npos) << msg;
  EXPECT_NE(msg.find("plugin has 2"), std::string::npos) << msg;
  EXPECT_EQ(load_code(BABE_KV_PLUGIN_babe_kv_bad_abi_major_2_layout), errc::abi);
}

TEST(BadPlugins, MissingEntryIsNotAV1Plugin) {  // PL-05
  const std::string msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_no_entry);
  EXPECT_NE(msg.find("is not a v1 plugin"), std::string::npos) << msg;
  EXPECT_NE(msg.find("babe_kv_plugin_entry_v1"), std::string::npos) << msg;
  EXPECT_EQ(load_code(BABE_KV_PLUGIN_babe_kv_bad_no_entry), errc::abi);
}

TEST(BadPlugins, EntryReportingAnErrorIsRejected) {  // PL-05
  std::string msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_entry_null);
  EXPECT_NE(msg.find("returned NULL"), std::string::npos) << msg;
  msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_entry_zero);
  EXPECT_NE(msg.find("returned 0"), std::string::npos) << msg;
  msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_entry_null_desc);
  EXPECT_NE(msg.find("NULL"), std::string::npos) << msg;
  EXPECT_EQ(load_code(BABE_KV_PLUGIN_babe_kv_bad_entry_null_desc), errc::abi);
}

TEST(BadPlugins, MandatoryPointerNullIsRejected) {  // PL-05
  const std::string msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_null_vtbl);
  EXPECT_NE(msg.find("memory_vtbl.destroy"), std::string::npos) << msg;
  EXPECT_NE(msg.find("babe_test.null_vtbl"), std::string::npos) << msg;
}

TEST(BadPlugins, CapabilitiesAndPointersMustMatch) {  // PL-05
  std::string msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_cap_without_fn);
  EXPECT_NE(msg.find("capability SEQ_ADD is set but seq_add is NULL"), std::string::npos) << msg;
  msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_fn_without_cap);
  EXPECT_NE(msg.find("seq_cp is set without capability SEQ_CP"), std::string::npos) << msg;
}

TEST(BadPlugins, UnresolvedSymbolGivesTheDlerrorText) {  // PL-06
  const std::string msg = load_error(BABE_KV_PLUGIN_babe_kv_bad_undefined_sym);
  EXPECT_NE(msg.find("undefined symbol"), std::string::npos) << msg;
  EXPECT_NE(msg.find("babe_kv_test_symbol_that_does_not_exist"), std::string::npos) << msg;
  EXPECT_EQ(load_code(BABE_KV_PLUGIN_babe_kv_bad_undefined_sym), errc::io);
}

TEST(BadPlugins, FailedLoadsAreLoggedAndLeaveTheProcessUsable) {
  for (const char* path :
       {BABE_KV_PLUGIN_babe_kv_bad_abi_major_2, BABE_KV_PLUGIN_babe_kv_bad_no_entry,
        BABE_KV_PLUGIN_babe_kv_bad_null_vtbl, BABE_KV_PLUGIN_babe_kv_bad_undefined_sym}) {
    // every attempt is logged with the path (a failure the process cache
    // remembers is reported again at a lower level)
    const log_capture logs;
    static_cast<void>(load_error(path));
    EXPECT_GE(logs.count(std::filesystem::path(path).filename().string()), 1u) << path;
  }
  // a good plugin still loads and works in the same process
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_C_MINIMAL_PLUGIN));
  memory_params p = f32_params(16, 1, false);
  p.impl = "babe.c_minimal_kv";
  const auto mem = reg->create(small_spec(), p);
  batch_allocr balloc;
  EXPECT_EQ(decode_run(*mem, small_spec(), balloc, 0, 0, 3, 1), memory_status::success);
}

// ---------------------------------------------------------------------------
// PL-08 exceptions inside plugins

std::unique_ptr<memory_i> make_from(const char* path, const std::string& name,
                                    memory_params p = f32_params(16, 2, true)) {
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(path));
  p.impl = name;
  return reg->create(small_spec(), p);
}

TEST(ThrowingPlugin, ExceptionsBecomeErrorCodes) {  // PL-08
  const auto mem = make_from(BABE_KV_PLUGIN_babe_kv_bad_throws, "babe_test.throws");
  batch_allocr balloc;
  EXPECT_EQ(decode_run(*mem, small_spec(), balloc, 0, 0, 4, 2), memory_status::success);
  const uint64_t d0 = mem->state_digest();
  std::string msg = what_of([&] { mem->seq_keep(0); });
  EXPECT_EQ(code_of([&] { mem->seq_keep(0); }), errc::internal);
  EXPECT_NE(
      msg.find("babe_test.throws: seq_keep failed (E_INTERNAL): throws.cpp: seq_keep exploded"),
      std::string::npos)
      << msg;
  msg = what_of([&] { mem->seq_cp(0, 1, -1, -1); });
  EXPECT_NE(msg.find("unknown exception"), std::string::npos) << msg;
  EXPECT_EQ(code_of([&] { mem->clear(true); }), errc::oom);
  EXPECT_EQ(mem->state_digest(), d0);  // nothing changed
  // the process keeps running and the instance keeps working
  EXPECT_EQ(decode_run(*mem, small_spec(), balloc, 0, 4, 2, 2), memory_status::success);
  EXPECT_EQ(mem->seq_pos_max(0), 5);
  // a throwing check_invariants keeps the code of babe::kv::error
  memory_params broken = f32_params(16, 2, true);
  broken.options["babe_test.broken_invariants"] = "1";
  const auto mem2 = make_from(BABE_KV_PLUGIN_babe_kv_bad_throws, "babe_test.throws", broken);
  msg = what_of([&] { mem2->check_invariants(); });
  EXPECT_EQ(code_of([&] { mem2->check_invariants(); }), errc::internal);
  EXPECT_NE(msg.find("invariant I0 violated"), std::string::npos) << msg;
  // create() throwing babe::kv::error keeps its code and message
  memory_params p = f32_params(16, 2, true);
  p.options["babe_test.create_throws"] = "1";
  msg = what_of([&] {
    static_cast<void>(make_from(BABE_KV_PLUGIN_babe_kv_bad_throws, "babe_test.throws", p));
  });
  EXPECT_NE(msg.find("create failed (E_INVALID): throws.cpp: create refused"), std::string::npos)
      << msg;
}

TEST(ThrowingPlugin, SupportsThatThrowsIsARejectionWithTheMessage) {  // PL-08
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_PLUGIN_babe_kv_bad_throws));
  model_memory_spec spec = small_spec();
  spec.arch = "throwing-arch";
  memory_params p = f32_params(16, 2, true);
  p.impl = "babe_test.throws";
  const selection sel = reg->select(spec, p);
  EXPECT_EQ(sel.chosen, nullptr);
  EXPECT_NE(sel.describe().find("throws.cpp: supports exploded"), std::string::npos)
      << sel.describe();
}

class RawThrowDeathTest : public ::testing::Test {
 protected:
  void SetUp() override { GTEST_FLAG_SET(death_test_style, "threadsafe"); }
};

TEST_F(RawThrowDeathTest, ExceptionEscapingTheCAbiTerminatesTheProcess) {  // PL-08
  EXPECT_DEATH(
      {
        const auto mem = make_from(BABE_KV_PLUGIN_babe_kv_bad_raw_throw, "babe_test.raw_throw");
        mem->seq_keep(0);
      },
      "escaped through the C ABI");
  // the parent is unaffected; the plugin's other operations work
  const auto mem = make_from(BABE_KV_PLUGIN_babe_kv_bad_raw_throw, "babe_test.raw_throw");
  batch_allocr balloc;
  EXPECT_EQ(decode_run(*mem, small_spec(), balloc, 0, 0, 3, 2), memory_status::success);
}

TEST_F(RawThrowDeathTest, ExceptionEscapingAnAttentionListTerminatesWithTheLog) {  // PL-08
  // stream_tokens/slot_indices go through plugin_call like every other call
  // into a plugin: the violation is logged before the process terminates
  EXPECT_DEATH(
      {
        const auto mem = make_from(BABE_KV_PLUGIN_babe_kv_bad_raw_throw, "babe_test.raw_throw");
        batch_allocr balloc;
        batch_builder b;
        b.add_run(0, 0, 3, true);
        balloc.init(b.view(), mem.get(), 2, false);
        auto ctx = mem->init_batch(balloc, 8, false);
        if (ctx->get_status() == memory_status::success && ctx->apply()) {
          static_cast<void>(ctx->attn()->stream_tokens(0));
        }
      },
      "escaped through the C ABI");
}

TEST_F(RawThrowDeathTest, AbortInsideAPluginEndsTheProcess) {  // PL-08
  EXPECT_DEATH(
      {
        const auto mem = make_from(BABE_KV_PLUGIN_babe_kv_bad_raw_throw, "babe_test.raw_throw");
        mem->clear(false);
      },
      "");
}

// ---------------------------------------------------------------------------
// PL-15 host callbacks through dlopen

class failing_writer final : public io_write_i {
 public:
  void write(const void* /*src*/, size_t n) override {
    if (n_ + n > 8) {
      throw std::runtime_error("disk full after " + std::to_string(n_) + " bytes");
    }
    n_ += n;
  }
  [[nodiscard]] size_t n_bytes() const override { return n_; }

 private:
  size_t n_ = 0;
};

TEST(HostCallbacks, ThrowingOrFailingHostCallbacksBecomeStatuses) {  // PL-15
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_PLUGIN_babe_kv_test_host_cb));
  memory_params p = f32_params(16, 1, false);
  p.impl = "babe_test.host_cb";
  // log: a throwing sink is swallowed by the host's log trampoline
  int logged = 0;
  static_cast<void>(set_log_callback([&logged](log_level, std::string_view m) {
    if (m.find("host_cb: create") != std::string_view::npos) {
      ++logged;
      throw std::runtime_error("log sink exploded");
    }
  }));
  std::unique_ptr<memory_i> mem;
  EXPECT_NO_THROW(mem = reg->create(small_spec(), p));
  static_cast<void>(set_log_callback({}));
  EXPECT_EQ(logged, 1);
  ASSERT_NE(mem, nullptr);
  // io: a sink throwing std::runtime_error -> E_INTERNAL (any exception that
  // is not a babe::kv::error) with the host's message appended
  failing_writer bad;
  const std::string msg = what_of([&] { mem->state_write(bad); });
  EXPECT_EQ(code_of([&] { mem->state_write(bad); }), errc::internal);
  EXPECT_NE(msg.find("[host: disk full after 8 bytes]"), std::string::npos) << msg;
  buffer_writer w;
  mem->state_write(w);
  EXPECT_EQ(w.n_bytes(), 20u);
  buffer_reader r(w.data());
  mem->state_read(r);
  const std::vector<std::byte> few(w.data().begin(), w.data().begin() + 10);
  buffer_reader short_r(few);
  EXPECT_EQ(code_of([&] { mem->state_read(short_r); }), errc::io)
      << what_of([&] { mem->state_read(short_r); });
  // shift: a throwing shift_fn makes apply() fail, nothing escapes
  batch_allocr balloc;
  ASSERT_EQ(decode_run(*mem, small_spec(), balloc, 0, 0, 6, 1), memory_status::success);
  mem->seq_add(0, 2, -1, 3);
  const shift_fn throwing = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>,
                               const rope_spec&) { throw std::runtime_error("rope failed"); };
  auto ctx = mem->init_update(&throwing, false);
  EXPECT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_FALSE(ctx->apply());
  ctx.reset();
  const shift_fn ok = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>, const rope_spec&) {
  };
  EXPECT_TRUE(mem->init_update(&ok, false)->apply());
  EXPECT_EQ(decode_run(*mem, small_spec(), balloc, 0, 9, 1, 1), memory_status::success);
  // alloc: the host allocator returns NULL for 2^62 bytes -> E_OOM
  p.options["babe_test.alloc_huge"] = "1";
  EXPECT_EQ(code_of([&] { static_cast<void>(reg->create(small_spec(), p)); }), errc::oom);
  // alloc: absurd alignments -> NULL from the host -> E_OOM (no abort, also
  // under ASan)
  p.options.erase("babe_test.alloc_huge");
  for (const char* v : {"62", "63"}) {
    p.options["babe_test.alloc_align_huge"] = v;
    EXPECT_EQ(code_of([&] { static_cast<void>(reg->create(small_spec(), p)); }), errc::oom) << v;
  }
  mem->check_invariants();
}

// ---------------------------------------------------------------------------
// PL-04 frozen v1.0 headers, PL-16 future minor version

TEST(AbiVersions, PluginBuiltAgainstTheFrozenV10HeadersLoads) {  // PL-04
  const auto reg = memory_registry::with_builtins();
  ASSERT_EQ(reg->load_plugin(BABE_KV_PLUGIN_babe_kv_test_frozen_v1_0),
            std::vector<std::string>{"babe_test.frozen_v1_0"});
  const auto lib = plugin_library::open(BABE_KV_PLUGIN_babe_kv_test_frozen_v1_0);
  ASSERT_EQ(lib->descriptors().size(), 1u);
  const babe_kv_plugin* d = lib->descriptors()[0];
  EXPECT_EQ(d->abi_major, 1u);
  EXPECT_EQ(d->abi_minor, 0u);
  EXPECT_GE(d->struct_size, BABE_KV_PLUGIN_V1_0_SIZE);
  const auto mem = make_from(BABE_KV_PLUGIN_babe_kv_test_frozen_v1_0, "babe_test.frozen_v1_0");
  batch_allocr balloc;
  EXPECT_EQ(decode_run(*mem, small_spec(), balloc, 0, 0, 7, 2), memory_status::success);
  EXPECT_TRUE(mem->seq_rm(0, 3, -1));
  EXPECT_EQ(mem->seq_pos_max(0), 2);
  mem->check_invariants();
}

TEST(AbiVersions, PluginOfAFutureMinorVersionLoads) {  // PL-16
  const log_capture logs;
  const auto reg = memory_registry::with_builtins();
  ASSERT_EQ(reg->load_plugin(BABE_KV_PLUGIN_babe_kv_test_future_v1_1),
            std::vector<std::string>{"babe_test.future_v1_1"});
  const factory_ptr f = reg->find("babe_test.future_v1_1");
  // the unknown capability bit (1 << 40) is ignored
  EXPECT_EQ(f->caps, BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_SEQ_CP);
  const auto lib = plugin_library::open(BABE_KV_PLUGIN_babe_kv_test_future_v1_1);
  EXPECT_EQ(lib->descriptors()[0]->abi_minor, BABE_KV_ABI_MINOR + 1u);  // one minor ahead
  EXPECT_GT(lib->descriptors()[0]->struct_size, BABE_KV_PLUGIN_V1_0_SIZE);
  memory_params p = f32_params(16, 2, true);
  p.impl = "babe_test.future_v1_1";
  const auto mem = reg->create(small_spec(), p);
  EXPECT_EQ(mem->info().caps, f->caps);
  // the plugin saw a 1.0 host API and did not use the 1.1 services
  const std::string expected =
      "host API struct_size " + std::to_string(sizeof(babe_kv_host_api)) + ", 1.1 services absent";
  EXPECT_EQ(logs.count(expected), 1u) << expected;
  batch_allocr balloc;
  EXPECT_EQ(decode_run(*mem, small_spec(), balloc, 0, 0, 5, 2), memory_status::success);
  EXPECT_EQ(decode_run(*mem, small_spec(), balloc, 1, 0, 2, 2), memory_status::success);
  mem->seq_keep(1);
  EXPECT_EQ(mem->seq_pos_max(0), -1);
  mem->check_invariants();
}

}  // namespace
}  // namespace babe::kv::test
