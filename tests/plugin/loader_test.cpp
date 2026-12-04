// Plugin loader tests with real shared objects (docs/plan.md 11.4, 13.6):
// loopback registration (PL-02 without the state part), missing / broken
// files (PL-05 entry, PL-06/07), duplicate names (PL-09), instance lifetime
// beyond the registry (PL-10), the process cache (PL-11) and parallel use
// (PL-12).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/registry.hpp>

#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "plugin_util.hpp"

namespace babe::kv::test {
namespace {

const std::filesystem::path loopback_path{BABE_KV_LOOPBACK_PLUGIN};
const std::filesystem::path counter_path{BABE_KV_COUNTER_PLUGIN};
const std::filesystem::path smoke_path{BABE_KV_LINK_SMOKE_PLUGIN};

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
  [[nodiscard]] const std::vector<std::string>& lines() const { return lines_; }

 private:
  std::vector<std::string> lines_;
};

TEST(PluginLoader, LoopbackRegistersUnderItsName) {  // PL-02 (registration)
  const log_capture logs;
  const auto reg = memory_registry::with_builtins();
  const std::vector<std::string> names = reg->load_plugin(loopback_path);
  ASSERT_EQ(names, (std::vector<std::string>{"babe.loopback.kv", "babe.loopback.kv_iswa",
                                             "babe.loopback.recurrent", "babe.loopback.hybrid"}));
  for (const char* builtin : {"kv", "kv_iswa", "recurrent", "hybrid"}) {
    const factory_ptr f = reg->find("babe.loopback." + std::string(builtin));
    ASSERT_NE(f, nullptr) << builtin;
    EXPECT_EQ(f->origin, std::filesystem::canonical(loopback_path).string());
    EXPECT_NE(f->lib, nullptr);
    EXPECT_EQ(f->state_format_id, reg->find(builtin)->state_format_id);  // same format id
    EXPECT_EQ(f->caps, reg->find(builtin)->caps);
    EXPECT_TRUE(f->arch_bindings.empty());
  }
  // all implementations share one library handle
  EXPECT_EQ(reg->find("babe.loopback.kv")->lib, reg->find("babe.loopback.kv_iswa")->lib);
  EXPECT_EQ(reg->find("babe.loopback.kv")->lib, reg->find("babe.loopback.recurrent")->lib);
  EXPECT_EQ(reg->find("babe.loopback.kv")->lib, reg->find("babe.loopback.hybrid")->lib);
  // every load is logged with the canonical path (decision "plugin trust")
  EXPECT_GE(logs.count("plugin: "), 1u);

  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  memory_params p = f32_params(32, 2, false);
  p.impl = "babe.loopback.kv";
  const auto mem = reg->create(spec, p);
  EXPECT_EQ(mem->info().name, "babe.loopback.kv");
  EXPECT_EQ(mem->info().origin, reg->find("babe.loopback.kv")->origin);
  EXPECT_EQ(mem->info().state_format_id, "babe.kv.1");
  EXPECT_EQ(mem->info().n_stream, 2u);
  EXPECT_EQ(mem->info().kind, memory_kind::attention);
  batch_allocr balloc;
  EXPECT_EQ(decode_run(*mem, spec, balloc, 0, 0, 5, 2), memory_status::success);
  EXPECT_EQ(decode_run(*mem, spec, balloc, 1, 0, 3, 2), memory_status::success);
  EXPECT_EQ(mem->seq_pos_max(0), 4);
  EXPECT_EQ(mem->seq_pos_max(1), 2);
  EXPECT_TRUE(mem->seq_rm(0, 2, -1));
  EXPECT_EQ(mem->seq_pos_max(0), 1);
  EXPECT_EQ(mem->get_breakdown().cells_used, 5u);
}

TEST(PluginLoader, FirstLoadIsLoggedWithTheCanonicalPath) {
  // the default registry used by this test is fresh, but the library may
  // already be in the process cache: then the cache hit is logged
  const log_capture logs;
  static_cast<void>(plugin_library::open(loopback_path));
  const std::string canon = std::filesystem::canonical(loopback_path).string();
  EXPECT_GE(logs.count(canon), 1u);
}

TEST(PluginLoader, MissingFileGivesTheDlerrorText) {  // PL-07
  const log_capture logs;
  const std::filesystem::path missing = temp_dir("missing") / "no_such_plugin.so";
  const std::string msg = what_of([&] { static_cast<void>(plugin_library::open(missing)); });
  EXPECT_NE(msg.find("No such file"), std::string::npos) << msg;
  EXPECT_EQ(code_of([&] { static_cast<void>(plugin_library::open(missing)); }), errc::io);
  EXPECT_GE(logs.count("warn: plugin: cannot load"), 1u);
  EXPECT_EQ(code_of([] { static_cast<void>(plugin_library::open("")); }), errc::invalid_arg);
}

TEST(PluginLoader, NotAnElfGivesTheDlerrorText) {  // PL-07
  const std::filesystem::path dir = temp_dir("not_elf");
  const std::filesystem::path file = dir / "text.so";
  std::ofstream(file) << "this is not a shared object\n";
  const std::string msg = what_of([&] { static_cast<void>(plugin_library::open(file)); });
  EXPECT_NE(msg.find("cannot load plugin"), std::string::npos) << msg;
  EXPECT_NE(msg.find(file.filename().string()), std::string::npos) << msg;
  EXPECT_EQ(code_of([&] { static_cast<void>(plugin_library::open(file)); }), errc::io);
  std::filesystem::remove_all(dir);
}

TEST(PluginLoader, LibraryWithoutEntryIsNotAV1Plugin) {  // PL-05 (entry missing)
  // libm is a real shared object without babe_kv_plugin_entry_v1
  Dl_info info{};
  ASSERT_NE(dladdr(reinterpret_cast<void*>(static_cast<double (*)(double)>(&std::cos)), &info), 0);
  ASSERT_NE(info.dli_fname, nullptr);
  const std::filesystem::path libm = info.dli_fname;
  if (!libm.is_absolute() || libm.filename().string().find("libm") == std::string::npos) {
    GTEST_SKIP() << "cos() is not in a separate libm: " << libm;
  }
  const std::string msg = what_of([&] { static_cast<void>(plugin_library::open(libm)); });
  EXPECT_NE(msg.find("is not a v1 plugin"), std::string::npos) << msg;
  // the failure is cached: the same reason again, the library is not reopened
  EXPECT_EQ(code_of([&] { static_cast<void>(plugin_library::open(libm)); }), errc::abi);
}

TEST(PluginLoader, EntryReturningNullIsRejected) {  // PL-05 (entry returns NULL)
  const std::string msg = what_of([] { static_cast<void>(plugin_library::open(smoke_path)); });
  EXPECT_NE(msg.find("returned NULL"), std::string::npos) << msg;
  const auto reg = memory_registry::with_builtins();
  EXPECT_EQ(code_of([&] { static_cast<void>(reg->load_plugin(smoke_path)); }), errc::abi);
  EXPECT_EQ(reg->list().size(), memory_registry::with_builtins()->list().size());
}

TEST(PluginLoader, DuplicateNameInOneRegistryIsRejected) {  // PL-09 (duplicate name)
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(loopback_path));
  const std::string msg = what_of([&] { static_cast<void>(reg->load_plugin(loopback_path)); });
  EXPECT_NE(msg.find("already registered"), std::string::npos) << msg;
  // the built-ins and the loopback's implementations once (all or nothing)
  EXPECT_EQ(reg->list().size(), memory_registry::with_builtins()->list().size() + 4);
}

TEST(PluginLoader, InstanceOutlivesTheRegistry) {  // PL-10
  const model_memory_spec spec = model_memory_spec::transformer(1, 2, 4);
  std::unique_ptr<memory_i> mem;
  {
    auto reg = memory_registry::with_builtins();
    static_cast<void>(reg->load_plugin(loopback_path));
    memory_params p = f32_params(16, 1, true);
    p.impl = "babe.loopback.kv";
    mem = reg->create(spec, p);
  }  // registry (and its factories) destroyed
  batch_allocr balloc;
  EXPECT_EQ(decode_run(*mem, spec, balloc, 0, 0, 6, 1), memory_status::success);
  EXPECT_EQ(mem->seq_pos_max(0), 5);
  mem->clear(true);
  EXPECT_EQ(mem->seq_pos_max(0), -1);
  mem.reset();
}

TEST(PluginLoader, SameFileTwiceRunsTheEntryOnce) {  // PL-11
  const log_capture logs;
  const std::filesystem::path dir = temp_dir("symlink");
  const std::filesystem::path link = dir / "counter_link.so";
  std::filesystem::create_symlink(std::filesystem::canonical(counter_path), link);

  const auto reg1 = memory_registry::with_builtins();
  const auto reg2 = memory_registry::with_builtins();
  EXPECT_EQ(reg1->load_plugin(counter_path), std::vector<std::string>{"babe_test.counter.kv"});
  EXPECT_EQ(reg2->load_plugin(link), std::vector<std::string>{"babe_test.counter.kv"});
  EXPECT_EQ(plugin_library::open(counter_path), plugin_library::open(link));
  EXPECT_EQ(logs.count("babe_test.counter: entry called"), 1u);
  EXPECT_EQ(logs.count("info: babe_test.counter: entry called"), 1u);  // level passed through

  // both registries work
  const model_memory_spec spec = model_memory_spec::transformer(1, 2, 4);
  memory_params p = f32_params();
  p.impl = "babe_test.counter.kv";
  for (const auto* reg : {reg1.get(), reg2.get()}) {
    const auto mem = reg->create(spec, p);
    batch_allocr balloc;
    EXPECT_EQ(decode_run(*mem, spec, balloc, 0, 0, 3, 1), memory_status::success);
    EXPECT_EQ(mem->info().origin, std::filesystem::canonical(counter_path).string());
  }
  std::filesystem::remove_all(dir);
}

TEST(PluginLoader, FileReplacedAtALoadedPathIsNotLoadedAndTheEntryRunsOnce) {  // PL-11
  // dlopen deduplicates by path name: after an atomic replace of the file
  // (rebuild, mv over it) dlopen returns the object mapped before. The
  // loader must return that library (keyed by handle), not run its entry a
  // second time, and say that the new file is not loaded.
  const std::filesystem::path dir = temp_dir("replace");
  const std::filesystem::path live = dir / "live.so";
  std::filesystem::copy_file(counter_path, live);
  const log_capture logs;
  const auto reg1 = memory_registry::with_builtins();
  EXPECT_EQ(reg1->load_plugin(live), std::vector<std::string>{"babe_test.counter.kv"});
  const std::shared_ptr<plugin_library> first = plugin_library::open(live);
  EXPECT_EQ(logs.count("babe_test.counter: entry called"), 1u);

  const std::filesystem::path next = dir / "live.so.new";
  std::filesystem::copy_file(loopback_path, next);
  std::filesystem::rename(next, live);  // a new inode at the same path

  const auto reg2 = memory_registry::with_builtins();
  EXPECT_EQ(reg2->load_plugin(live), std::vector<std::string>{"babe_test.counter.kv"});
  EXPECT_EQ(plugin_library::open(live), first);
  EXPECT_EQ(reg2->find("babe.loopback.kv"), nullptr);
  EXPECT_EQ(logs.count("babe_test.counter: entry called"), 1u);  // never twice
  EXPECT_GE(logs.count("is NOT loaded"), 1u);
  std::filesystem::remove_all(dir);
}

TEST(PluginLoader, EnvironmentVariableLoadsExplicitPaths) {
  const std::string value = ":" + std::filesystem::canonical(loopback_path).string() + ":";
  ::setenv("BABE_KV_TEST_PLUGINS", value.c_str(), 1);
  const auto reg = memory_registry::with_builtins();
  // kv, kv_iswa, recurrent and hybrid
  EXPECT_EQ(reg->load_plugins_from_env("BABE_KV_TEST_PLUGINS"), 4u);
  EXPECT_NE(reg->find("babe.loopback.kv"), nullptr);
  ::unsetenv("BABE_KV_TEST_PLUGINS");
  // the default variable is only read on explicit request
  EXPECT_EQ(memory_registry::with_builtins()->find("babe.loopback.kv"), nullptr);
}

TEST(PluginLoader, ParallelLoadCreateAndOperate) {  // PL-12
  constexpr int n_threads = 6;
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(n_threads);
  for (int t = 0; t < n_threads; ++t) {
    threads.emplace_back([t, &failures] {
      try {
        const auto reg = memory_registry::with_builtins();
        static_cast<void>(reg->load_plugin(loopback_path));
        const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
        memory_params p = f32_params(24, 2, t % 2 == 0);
        const auto direct = reg->create(spec, p);
        p.impl = "babe.loopback.kv";
        const auto plugin = reg->create(spec, p);
        batch_allocr b1;
        batch_allocr b2;
        for (int i = 0; i < 30; ++i) {
          const seq_id_t s = (i + t) % 2;
          const pos_t p0 = direct->seq_pos_max(s) + 1;
          const memory_status s1 = decode_run(*direct, spec, b1, s, p0, 3, 2);
          const memory_status s2 = decode_run(*plugin, spec, b2, s, p0, 3, 2);
          if (s1 != s2) {
            ++failures;
          }
          if (i % 5 == 4) {
            if (direct->seq_rm(s, 0, p0) != plugin->seq_rm(s, 0, p0)) {
              ++failures;
            }
          }
          if (direct->state_digest() != plugin->state_digest()) {
            ++failures;
          }
        }
      } catch (const std::exception& e) {
        ADD_FAILURE() << e.what();
        ++failures;
      }
    });
  }
  for (std::thread& th : threads) {
    th.join();
  }
  EXPECT_EQ(failures.load(), 0);
}

}  // namespace
}  // namespace babe::kv::test
