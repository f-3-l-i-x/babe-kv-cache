// In-process tests of the C ABI adapters (docs/plan.md 11.4, 13.6): descriptor
// checks (PL-03, PL-04, PL-05, PL-09, PL-16), exceptions in the plugin
// (PL-08), throwing host callbacks (PL-15) and the error mapping of
// cabi_memory / cabi_mctx. The descriptors come from the SDK without dlopen
// (sdk::descriptor<Def>()), i.e. the in-process ABI path.
#include <gtest/gtest.h>

#include <babe_kv/abi.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/plugin_sdk.hpp>
#include <babe_kv/registry.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "loopback.hpp"
#include "plugin_util.hpp"

namespace babe::kv::test {
namespace {

// ---------------------------------------------------------------------------
// probe plugin: kv_cache plus programmable failures (option "probe.mode")

class probe_memory final : public memory_i, public detail::composable_i {
 public:
  probe_memory(const model_memory_spec& spec, const memory_params& params, std::string mode)
      : kv_(spec, params), mode_(std::move(mode)) {}

  [[nodiscard]] const memory_info& info() const override { return kv_.info(); }
  memory_context_ptr init_batch(batch_allocr& balloc, uint32_t n_ubatch, bool embd_all) override {
    if (mode_ == "split_twice") {
      // splits once on its own, then lets the cache split again: the cache
      // resets the splitter, so the ubatch indices restart at 0
      balloc.split_reset();
      static_cast<void>(balloc.split_simple(1));
    }
    return kv_.init_batch(balloc, n_ubatch, embd_all);
  }
  memory_context_ptr init_full() override { return kv_.init_full(); }
  memory_context_ptr init_update(const shift_fn* fn, bool optimize) override {
    return kv_.init_update(fn, optimize);
  }
  [[nodiscard]] bool get_can_shift() const override { return kv_.get_can_shift(); }
  void clear(bool data) override { kv_.clear(data); }
  [[nodiscard]] bool can_seq_rm(seq_id_t s, pos_t p0, pos_t p1) const override {
    return kv_.can_seq_rm(s, p0, p1);
  }
  bool seq_rm(seq_id_t s, pos_t p0, pos_t p1) override { return kv_.seq_rm(s, p0, p1); }
  void seq_cp(seq_id_t a, seq_id_t b, pos_t p0, pos_t p1) override { kv_.seq_cp(a, b, p0, p1); }
  void seq_keep(seq_id_t s) override {
    if (mode_ == "throw_runtime") {
      throw std::runtime_error("boom in seq_keep");
    }
    if (mode_ == "throw_int") {
      throw 42;
    }
    if (mode_ == "throw_bad_alloc") {
      throw std::bad_alloc();
    }
    kv_.seq_keep(s);
  }
  void seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t d) override { kv_.seq_add(s, p0, p1, d); }
  void seq_div(seq_id_t s, pos_t p0, pos_t p1, int d) override { kv_.seq_div(s, p0, p1, d); }
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const override { return kv_.seq_pos_min(s); }
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const override { return kv_.seq_pos_max(s); }
  void state_write(io_write_i& io, seq_id_t /*seq*/, uint32_t /*flags*/) const override {
    const char payload[] = "probe-state-0123";  // 16 bytes + NUL
    io.write(payload, 16);
    io.write(payload, 4);
  }
  void state_read(io_read_i& io, seq_id_t /*seq*/, uint32_t /*flags*/) override {
    std::array<char, 20> buf{};
    io.read_to(buf.data(), buf.size());
    if (std::memcmp(buf.data(), "probe-state-0123prob", 20) != 0) {
      throw error(errc::state_format, "probe: unexpected state bytes");
    }
  }
  [[nodiscard]] uint64_t state_digest() const override { return kv_.state_digest(); }
  [[nodiscard]] memory_breakdown get_breakdown() const override { return kv_.get_breakdown(); }
  void check_invariants() const override {
    if (mode_ == "broken_invariants") {
      throw error(errc::internal, "probe: invariant I0 violated");
    }
    kv_.check_invariants();
  }
  void dump(std::ostream& os) const override { kv_.dump(os); }
  memory_context_ptr init_ubatches(std::span<const ubatch> ubs) override {
    return kv_.init_ubatches(ubs);
  }
  [[nodiscard]] errc check_seq_op(const detail::seq_op& op) const override {
    return kv_.check_seq_op(op);
  }

 private:
  kv_cache kv_;
  std::string mode_;
};

std::unique_ptr<memory_i> probe_create(const model_memory_spec& spec, const memory_params& params) {
  const auto it = params.options.find("probe.mode");
  const std::string mode = it != params.options.end() ? it->second : "";
  if (mode == "create_throws") {
    throw error(errc::invalid_arg, "probe: create refused");
  }
  if (mode == "alloc_huge") {
    static_cast<void>(params.alloc->allocate(size_t{1} << 62, 64));  // PL-15 (alloc)
  }
  return std::make_unique<probe_memory>(spec, params, mode);
}

bool probe_supports(const model_memory_spec& spec, const memory_params& /*params*/,
                    std::string* why) {
  if (spec.arch == "unsupported-arch") {
    *why = "probe does not like this arch";
    return false;
  }
  if (spec.arch == "throwing-arch") {
    throw std::runtime_error("supports exploded");
  }
  return true;
}

constexpr const char* probe_arch[] = {"probe-arch"};

constexpr sdk::plugin_def probe_def{
    .name = "babe_test.probe",
    .version = "2.0",
    .description = "kv_cache with failure injection",
    .caps = loopback::kv_caps | BABE_KV_CAP_STATE_IO,
    .state_format_id = nullptr,  // -> "babe_test.probe/1"
    .arch_bindings = probe_arch,
    .supports = &probe_supports,
    .create = &probe_create,
};

memory_factory probe_factory() {
  return make_plugin_factory(sdk::descriptor<probe_def>(), nullptr, "in-process");
}

std::unique_ptr<memory_i> make_probe(
    const std::string& mode, uint32_t n_seq_max = 1,
    const model_memory_spec& spec = model_memory_spec::transformer(1, 2, 4)) {
  memory_params p = f32_params(16, n_seq_max, false);
  if (!mode.empty()) {
    p.options["probe.mode"] = mode;
  }
  return probe_factory().create(spec, p);
}

// A writable copy of the loopback descriptor and its vtables.
struct desc_copy {
  babe_kv_plugin d{};
  babe_kv_memory_vtbl m{};
  babe_kv_mctx_vtbl c{};
  desc_copy() {
    const babe_kv_plugin* src = sdk::descriptor<loopback::kv_def>();
    d = *src;
    m = *src->memory_vtbl;
    c = *src->mctx_vtbl;
    d.memory_vtbl = &m;
    d.mctx_vtbl = &c;
  }
  desc_copy(const desc_copy&) = delete;
  desc_copy& operator=(const desc_copy&) = delete;
  desc_copy(desc_copy&&) = delete;
  desc_copy& operator=(desc_copy&&) = delete;
  ~desc_copy() = default;
  [[nodiscard]] std::string check() const {
    return what_of([&] { check_descriptor(&d); });
  }
};

// ---------------------------------------------------------------------------
// descriptor checks

TEST(CabiDescriptor, SdkDescriptorsPass) {
  check_descriptor(sdk::descriptor<loopback::kv_def>());
  check_descriptor(sdk::descriptor<probe_def>());
  const memory_factory f = probe_factory();
  EXPECT_EQ(f.name, "babe_test.probe");
  EXPECT_EQ(f.version, "2.0");
  EXPECT_EQ(f.state_format_id, "babe_test.probe/1");
  EXPECT_EQ(f.origin, "in-process");
  EXPECT_EQ(f.arch_bindings, std::vector<std::string>{"probe-arch"});
  EXPECT_EQ(f.lib, nullptr);
  // the SDK derives the cap-bound pointers from the caps
  const babe_kv_plugin* d = sdk::descriptor<loopback::kv_def>();
  EXPECT_NE(d->memory_vtbl->state_write, nullptr);  // CAP_STATE_IO (M7)
  EXPECT_NE(d->memory_vtbl->state_size, nullptr);
  EXPECT_NE(d->memory_vtbl->init_ubatches, nullptr);
  EXPECT_EQ(d->mctx_vtbl->get_rs, nullptr);  // no CAP_RECURRENT
  EXPECT_NE(sdk::descriptor<probe_def>()->memory_vtbl->state_write, nullptr);
}

TEST(CabiDescriptor, AbiMajorMismatch) {  // PL-03
  desc_copy x;
  x.d.abi_major = 2;
  const std::string msg = x.check();
  EXPECT_NE(msg.find("ABI major mismatch"), std::string::npos) << msg;
  EXPECT_EQ(code_of([&] { check_descriptor(&x.d); }), errc::abi);
  // another major has another layout: no field beyond abi_minor is read
  // (a v1 name pointer that is really an integer must not be dereferenced)
  desc_copy y;
  y.d.abi_major = 2;
  // NOLINTNEXTLINE(performance-no-int-to-ptr): a deliberately invalid pointer
  y.d.name = reinterpret_cast<const char*>(uintptr_t{0x1234});
  // NOLINTNEXTLINE(performance-no-int-to-ptr): likewise
  y.d.memory_vtbl = reinterpret_cast<const babe_kv_memory_vtbl*>(uintptr_t{0x1234});
  const std::string msg2 = y.check();
  EXPECT_NE(msg2.find("ABI major mismatch"), std::string::npos) << msg2;
}

TEST(CabiDescriptor, StructSizes) {  // PL-04 (v1.0 sizes are the minimum)
  {
    desc_copy x;
    x.d.struct_size = BABE_KV_PLUGIN_V1_0_SIZE;  // exactly v1.0: accepted
    x.m.struct_size = BABE_KV_MEMORY_VTBL_V1_0_SIZE;
    x.c.struct_size = BABE_KV_MCTX_VTBL_V1_0_SIZE;
    EXPECT_EQ(x.check(), "");
  }
  {
    desc_copy x;
    x.d.struct_size = BABE_KV_PLUGIN_V1_0_SIZE - 8;
    EXPECT_NE(x.check().find("smaller than the v1.0 size"), std::string::npos) << x.check();
  }
  {
    desc_copy x;
    x.m.struct_size = 16;
    EXPECT_NE(x.check().find("memory_vtbl struct_size"), std::string::npos) << x.check();
  }
  {
    desc_copy x;
    x.c.struct_size = 16;
    EXPECT_NE(x.check().find("mctx_vtbl struct_size"), std::string::npos) << x.check();
  }
  EXPECT_NE(what_of([] { check_descriptor(nullptr); }).find("NULL"), std::string::npos);
}

TEST(CabiDescriptor, RequiredPointersAndCapConsistency) {  // PL-05
  const auto expect = [](const std::function<void(desc_copy&)>& mutate, const std::string& what) {
    desc_copy x;
    mutate(x);
    const std::string msg = x.check();
    EXPECT_NE(msg.find(what), std::string::npos) << "expected '" << what << "' in: " << msg;
  };
  expect([](desc_copy& x) { x.d.supports = nullptr; }, "supports is NULL");
  expect([](desc_copy& x) { x.d.create = nullptr; }, "create is NULL");
  expect([](desc_copy& x) { x.d.memory_vtbl = nullptr; }, "memory_vtbl is NULL");
  expect([](desc_copy& x) { x.d.mctx_vtbl = nullptr; }, "mctx_vtbl is NULL");
  expect([](desc_copy& x) { x.d.name = nullptr; }, "name is NULL");
  // a state_format_id the envelope could not write or read is rejected at
  // load time, not on the first save (also the default "<name>/1")
  expect([](desc_copy& x) { x.d.state_format_id = ""; }, "state_format_id must be 1..255");
  expect([](desc_copy& x) { x.d.state_format_id = "kv-\xC3\xBC/1"; }, "printable ASCII");
  expect([](desc_copy& x) { x.d.state_format_id = "fmt\tv1"; }, "printable ASCII");
  static const std::string long_id(256, 'x');
  expect([](desc_copy& x) { x.d.state_format_id = long_id.c_str(); }, "state_format_id");
  expect(
      [](desc_copy& x) {
        x.d.state_format_id = nullptr;
        x.d.name = "acme.k\xC3\xBC";
      },
      "state_format_id (<name>/1) must be");
  expect([](desc_copy& x) { x.m.init_batch = nullptr; }, "memory_vtbl.init_batch");
  expect([](desc_copy& x) { x.m.seq_pos_range = nullptr; }, "memory_vtbl.seq_pos_range");
  expect([](desc_copy& x) { x.c.ubatch_index = nullptr; }, "mctx_vtbl.ubatch_index");
  expect([](desc_copy& x) { x.c.apply = nullptr; }, "mctx_vtbl.apply");
  // capability without function
  expect([](desc_copy& x) { x.m.seq_cp = nullptr; }, "capability SEQ_CP is set but seq_cp");
  expect([](desc_copy& x) { x.m.seq_div = nullptr; }, "SEQ_ADD is set but seq_div");
  expect([](desc_copy& x) { x.c.get_kv = nullptr; }, "is set but get_kv is NULL");
  expect([](desc_copy& x) { x.m.state_write = nullptr; },
         "capability STATE_IO is set but state_write is NULL");
  expect([](desc_copy& x) { x.m.state_read = nullptr; },
         "capability STATE_IO is set but state_read is NULL");
  expect([](desc_copy& x) { x.d.caps |= BABE_KV_CAP_RECURRENT; }, "RECURRENT is set but");
  // function without capability
  expect([](desc_copy& x) { x.d.caps &= ~BABE_KV_CAP_SHIFT; }, "init_update is set without");
  expect([](desc_copy& x) { x.d.caps &= ~BABE_KV_CAP_STATE_IO; },
         "state_write is set without capability STATE_IO");
  expect([](desc_copy& x) { x.d.caps &= ~BABE_KV_CAP_COMPOSABLE; },
         "init_ubatches is set without capability COMPOSABLE");
  expect([](desc_copy& x) { x.d.caps &= ~(BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_ATTN_SWA); },
         "has_attn_layer is set without");
  // bindings
  expect(
      [](desc_copy& x) {
        x.d.n_arch_bindings = 1;
        x.d.arch_bindings = nullptr;
      },
      "arch_bindings is NULL");
  expect(
      [](desc_copy& x) {
        static const uint32_t kinds[] = {BABE_KV_LAYER_ATTN_FULL};
        x.d.n_layer_kind_bindings = 1;
        x.d.layer_kind_bindings = kinds;
      },
      "is not a vendor kind");
}

TEST(CabiDescriptor, RegistryNameRules) {  // PL-09 for plugin descriptors
  const auto reg = memory_registry::with_builtins();
  {
    desc_copy x;
    x.d.name = "kv";  // a built-in name
    EXPECT_EQ(code_of([&] { reg->add(make_plugin_factory(&x.d, nullptr, "in-process")); }),
              errc::invalid_arg);
  }
  {
    desc_copy x;
    x.d.name = "paged";  // no vendor prefix
    EXPECT_EQ(code_of([&] { reg->add(make_plugin_factory(&x.d, nullptr, "in-process")); }),
              errc::invalid_arg);
  }
  reg->add(probe_factory());
  {
    desc_copy x;
    static const char* const arch[] = {"probe-arch"};  // binding conflict with the probe
    x.d.arch_bindings = arch;
    x.d.n_arch_bindings = 1;
    const std::string msg =
        what_of([&] { reg->add(make_plugin_factory(&x.d, nullptr, "in-process")); });
    EXPECT_NE(msg.find("conflicts with 'babe_test.probe'"), std::string::npos) << msg;
  }
  EXPECT_EQ(reg->list().size(), memory_registry::with_builtins()->list().size() + 1);
}

struct future_plugin {  // a v1.1 descriptor: one appended field
  babe_kv_plugin d;
  void (*new_hook)(void);
};
struct future_memory_vtbl {
  babe_kv_memory_vtbl v;
  void* new_fn;
};
struct future_mctx_vtbl {
  babe_kv_mctx_vtbl v;
  void* new_fn;
};

TEST(CabiDescriptor, FutureMinorVersionLoads) {  // PL-16 (in-process)
  static future_memory_vtbl m{};
  static future_mctx_vtbl c{};
  static future_plugin f{};
  const babe_kv_plugin* src = sdk::descriptor<loopback::kv_def>();
  m.v = *src->memory_vtbl;
  m.v.struct_size = sizeof(m);
  m.new_fn = &m;  // garbage for a v1.0 host: must not be read
  c.v = *src->mctx_vtbl;
  c.v.struct_size = sizeof(c);
  c.new_fn = &c;
  f.d = *src;
  f.d.struct_size = sizeof(f);
  f.d.abi_minor = 1;
  f.d.name = "babe_test.future";
  f.d.caps |= uint64_t{1} << 40;  // a capability bit of v1.1
  f.d.memory_vtbl = &m.v;
  f.d.mctx_vtbl = &c.v;
  f.new_hook = +[] { std::abort(); };
  const memory_factory fac = make_plugin_factory(&f.d, nullptr, "in-process");
  EXPECT_EQ(fac.caps, loopback::kv_caps);  // the unknown bit is ignored
  const model_memory_spec spec = model_memory_spec::transformer(1, 2, 4);
  const auto mem = fac.create(spec, f32_params());
  batch_allocr balloc;
  EXPECT_EQ(decode_run(*mem, spec, balloc, 0, 0, 4, 1), memory_status::success);
  EXPECT_EQ(mem->info().caps, loopback::kv_caps);
}

TEST(CabiDescriptor, SupportsReasonsAndExceptions) {
  const memory_factory f = probe_factory();
  model_memory_spec spec = model_memory_spec::transformer(1, 2, 4);
  std::string why;
  EXPECT_TRUE(f.supports(spec, f32_params(), &why));
  spec.arch = "unsupported-arch";
  EXPECT_FALSE(f.supports(spec, f32_params(), &why));
  EXPECT_EQ(why, "probe does not like this arch");
  spec.arch = "throwing-arch";
  EXPECT_FALSE(f.supports(spec, f32_params(), &why));
  EXPECT_EQ(why, "supports exploded");
}

// ---------------------------------------------------------------------------
// exceptions inside the plugin (PL-08) and host callbacks (PL-15)

TEST(CabiErrors, PluginExceptionsBecomeErrors) {  // PL-08
  {
    const auto mem = make_probe("throw_runtime");
    const std::string msg = what_of([&] { mem->seq_keep(0); });
    EXPECT_EQ(code_of([&] { mem->seq_keep(0); }), errc::internal);
    EXPECT_NE(msg.find("babe_test.probe: seq_keep failed (E_INTERNAL): boom in seq_keep"),
              std::string::npos)
        << msg;
  }
  {
    const auto mem = make_probe("throw_int");
    EXPECT_NE(what_of([&] { mem->seq_keep(0); }).find("unknown exception"), std::string::npos);
  }
  {
    const auto mem = make_probe("throw_bad_alloc");
    EXPECT_EQ(code_of([&] { mem->seq_keep(0); }), errc::oom);
  }
  {
    const auto mem = make_probe("broken_invariants");
    EXPECT_NE(what_of([&] { mem->check_invariants(); }).find("invariant I0 violated"),
              std::string::npos);
  }
  // create
  memory_params p = f32_params();
  p.options["probe.mode"] = "create_throws";
  const std::string msg = what_of([&] {
    static_cast<void>(probe_factory().create(model_memory_spec::transformer(1, 2, 4), p));
  });
  EXPECT_NE(msg.find("create failed (E_INVALID): probe: create refused"), std::string::npos) << msg;
  // the process keeps running and a fresh instance works
  const auto ok = make_probe("");
  ok->seq_keep(0);
}

TEST(CabiErrors, ErrorsOfTheCacheKeepTheirCode) {
  const auto mem = make_probe("", 2);
  EXPECT_EQ(code_of([&] { mem->seq_keep(7); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(mem->can_seq_rm(9, 0, -1)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(mem->seq_pos_max(-3)); }), errc::invalid_arg);
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 2);
  balloc.init(b.view(), mem.get(), 2, false);
  EXPECT_EQ(code_of([&] { static_cast<void>(mem->init_batch(balloc, 0, false)); }),
            errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(mem->init_batch(balloc, 999, false)); }),
            errc::invalid_arg);
}

TEST(CabiErrors, HostAllocatorFailureIsOom) {  // PL-15 (alloc)
  const std::string msg = what_of([] { static_cast<void>(make_probe("alloc_huge")); });
  EXPECT_EQ(code_of([] { static_cast<void>(make_probe("alloc_huge")); }), errc::oom);
  EXPECT_NE(msg.find("E_OOM"), std::string::npos) << msg;
}

class failing_writer final : public io_write_i {
 public:
  explicit failing_writer(size_t ok_bytes) : ok_(ok_bytes) {}
  void write(const void* /*src*/, size_t n) override {
    if (n_ + n > ok_) {
      throw error(errc::io, "sink full after " + std::to_string(n_) + " bytes");
    }
    n_ += n;
  }
  [[nodiscard]] size_t n_bytes() const override { return n_; }

 private:
  size_t ok_;
  size_t n_ = 0;
};

TEST(CabiErrors, StateIoThroughTheAbi) {  // PL-15 (io); the state format itself is M7
  const auto mem = make_probe("");
  buffer_writer w;
  mem->state_write(w);
  EXPECT_EQ(w.n_bytes(), 20u);
  EXPECT_EQ(mem->state_size(-1, state_all), 20u);
  buffer_reader r(w.data());
  mem->state_read(r);
  EXPECT_EQ(r.n_bytes(), 20u);
  // a throwing host sink: error(io) with the host's message, no exception
  // through the C frames of the plugin
  failing_writer bad(16);
  const std::string msg = what_of([&] { mem->state_write(bad); });
  EXPECT_EQ(code_of([&] { mem->state_write(bad); }), errc::io);
  EXPECT_NE(msg.find("[host: sink full after 16 bytes]"), std::string::npos) << msg;
  // truncated input
  const std::vector<std::byte> few(w.data().begin(), w.data().begin() + 5);
  buffer_reader short_r(few);
  EXPECT_EQ(code_of([&] { mem->state_read(short_r); }), errc::io);
  // the loopback kv has CAP_STATE_IO since M7 (the payload itself:
  // loopback_test.cpp, PL-02)
  const auto lb = make_plugin_factory(sdk::descriptor<loopback::kv_def>(), nullptr, "in-process")
                      .create(model_memory_spec::transformer(1, 2, 4), f32_params());
  buffer_writer lw;
  lb->state_write(lw);
  EXPECT_EQ(lb->state_size(-1, state_all), lw.n_bytes());
}

TEST(CabiErrors, ThrowingShiftFunction) {  // PL-15 (shift)
  model_memory_spec spec = model_memory_spec::transformer(1, 2, 4);
  spec.rope = rope_spec{4, 0, 10000.0F, 1.0F};
  const auto mem = make_plugin_factory(sdk::descriptor<loopback::kv_def>(), nullptr, "in-process")
                       .create(spec, f32_params());
  batch_allocr balloc;
  ASSERT_EQ(decode_run(*mem, spec, balloc, 0, 0, 6, 1), memory_status::success);
  mem->seq_add(0, 2, -1, 4);  // positions 2..5 -> 6..9; leaves a K-shift pending
  ASSERT_EQ(mem->seq_pos_max(0), 9);
  EXPECT_EQ(decode_run(*mem, spec, balloc, 0, 10, 1, 1), memory_status::failed_prepare);  // V5
  const shift_fn bad = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>,
                          const rope_spec&) { throw std::runtime_error("rope failed"); };
  auto ctx = mem->init_update(&bad, false);
  EXPECT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_FALSE(ctx->apply());  // the cache's update fails, nothing escapes
  ctx.reset();
  // a working function completes the shift with the host's rope parameters
  int calls = 0;
  rope_spec seen{};
  const shift_fn good = [&](int32_t, uint32_t, tensor_view k, std::span<const pos_t> delta,
                            const rope_spec& rope) {
    ++calls;
    seen = rope;
    EXPECT_EQ(static_cast<uint32_t>(delta.size()), 32u);
    EXPECT_NE(k.data, nullptr);
  };
  ctx = mem->init_update(&good, false);
  EXPECT_TRUE(ctx->apply());
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(seen.n_rot, 4);
  ctx.reset();
  EXPECT_EQ(mem->init_update(&good, false)->get_status(), memory_status::no_update);
  EXPECT_EQ(decode_run(*mem, spec, balloc, 0, 10, 1, 1), memory_status::success);
}

// ---------------------------------------------------------------------------
// host-side error mapping with a hand-modified vtable

babe_kv_status refuse(const babe_kv_memory*, babe_kv_seq_id, babe_kv_pos, babe_kv_pos) {
  return BABE_KV_E_REFUSED;
}
babe_kv_status pending(babe_kv_memory*, babe_kv_seq_id, babe_kv_pos, babe_kv_pos,
                       babe_kv_error* err) {
  cabi::set_error(err, BABE_KV_E_PENDING, "shift first");
  return BABE_KV_E_PENDING;
}
babe_kv_status no_slot(babe_kv_memory*, const babe_kv_splitter*, uint32_t, uint32_t,
                       babe_kv_mctx** out, babe_kv_error*) {
  *out = nullptr;
  return BABE_KV_E_NO_SLOT;
}
babe_kv_status ok_without_ctx(babe_kv_memory*, babe_kv_mctx** out, babe_kv_error*) {
  *out = nullptr;
  return BABE_KV_OK;
}
babe_kv_status range_invalid(const babe_kv_memory*, babe_kv_seq_id, babe_kv_pos*, babe_kv_pos*) {
  return BABE_KV_E_INVALID;
}
babe_kv_status unsupported_cp(babe_kv_memory*, babe_kv_seq_id, babe_kv_seq_id, babe_kv_pos,
                              babe_kv_pos, babe_kv_error*) {
  return BABE_KV_E_UNSUPPORTED;
}

TEST(CabiErrors, StatusMappingOfTheHostAdapter) {
  desc_copy x;
  x.d.name = "babe_test.mapped";
  x.m.can_seq_rm = &refuse;
  x.m.seq_rm = &pending;
  x.m.init_batch = &no_slot;
  x.m.init_full = &ok_without_ctx;
  x.m.seq_pos_range = &range_invalid;
  x.m.seq_cp = &unsupported_cp;
  const memory_factory f = make_plugin_factory(&x.d, nullptr, "in-process");
  const auto mem = f.create(model_memory_spec::transformer(1, 2, 4), f32_params());
  EXPECT_FALSE(mem->can_seq_rm(0, 0, -1));  // E_REFUSED -> false
  const std::string msg = what_of([&] { static_cast<void>(mem->seq_rm(0, 0, -1)); });
  EXPECT_EQ(code_of([&] { static_cast<void>(mem->seq_rm(0, 0, -1)); }), errc::pending_update);
  EXPECT_EQ(msg, "babe_test.mapped: seq_rm failed (E_PENDING): shift first");
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 2);
  balloc.init(b.view(), nullptr, 1, false);
  auto ctx = mem->init_batch(balloc, 4, false);  // E_NO_SLOT -> failed_prepare
  EXPECT_EQ(ctx->get_status(), memory_status::failed_prepare);
  EXPECT_FALSE(ctx->apply());
  EXPECT_FALSE(ctx->next());
  EXPECT_TRUE(ctx->get_ubatch().empty());
  EXPECT_EQ(ctx->attn(), nullptr);
  EXPECT_EQ(code_of([&] { static_cast<void>(mem->init_full()); }), errc::abi);
  EXPECT_EQ(code_of([&] { static_cast<void>(mem->seq_pos_min(0)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { mem->seq_cp(0, 0, 0, -1); }), errc::unsupported);
}

TEST(CabiErrors, MissingCapabilitiesAreUnsupportedOnTheHost) {
  // the counter-like subset: no SEQ_ADD, SHIFT, COMPOSABLE, STATE_IO
  desc_copy x;
  x.d.name = "babe_test.subset";
  x.d.caps = BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_MULTI_STREAM;
  x.m.seq_cp = nullptr;
  x.m.seq_add = nullptr;
  x.m.seq_div = nullptr;
  x.m.init_update = nullptr;
  x.m.get_can_shift = nullptr;
  x.m.init_ubatches = nullptr;
  x.m.state_write = nullptr;
  x.m.state_read = nullptr;
  x.m.state_size = nullptr;
  const auto mem = make_plugin_factory(&x.d, nullptr, "in-process")
                       .create(model_memory_spec::transformer(1, 2, 4), f32_params());
  buffer_writer w;
  EXPECT_EQ(code_of([&] { mem->state_write(w); }), errc::unsupported);
  EXPECT_EQ(code_of([&] { static_cast<void>(mem->state_size(-1, state_all)); }), errc::unsupported);
  const std::vector<std::byte> none;
  buffer_reader r(none);
  EXPECT_EQ(code_of([&] { mem->state_read(r); }), errc::unsupported);
  EXPECT_EQ(code_of([&] { mem->seq_cp(0, 0, 0, -1); }), errc::unsupported);
  EXPECT_EQ(code_of([&] { mem->seq_add(0, 0, -1, 1); }), errc::unsupported);  // C-09
  EXPECT_EQ(code_of([&] { mem->seq_div(0, 0, -1, 2); }), errc::unsupported);
  EXPECT_FALSE(mem->get_can_shift());
  EXPECT_EQ(mem->init_update(nullptr, false)->get_status(), memory_status::no_update);
  auto* comp = dynamic_cast<detail::composable_i*>(mem.get());
  ASSERT_NE(comp, nullptr);
  EXPECT_EQ(code_of([&] { static_cast<void>(comp->init_ubatches({})); }), errc::unsupported);
}

// ---------------------------------------------------------------------------
// contexts through the ABI

TEST(CabiContext, UbatchIndicesFollowTheLastSplitReset) {
  const auto mem = make_probe("split_twice");
  const model_memory_spec spec = model_memory_spec::transformer(1, 2, 4);
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 7, true);
  balloc.init(b.view(), mem.get(), 1, false);
  auto ctx = mem->init_batch(balloc, 3, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  std::vector<pos_t> seen;
  do {
    ASSERT_TRUE(ctx->apply());
    const ubatch& u = ctx->get_ubatch();
    seen.insert(seen.end(), u.pos.begin(), u.pos.end());
    EXPECT_TRUE(write_kv(*ctx, spec));
  } while (ctx->next());
  EXPECT_EQ(seen, (std::vector<pos_t>{0, 1, 2, 3, 4, 5, 6}));
}

TEST(CabiContext, StaleBatchAllocatorIsRefused) {  // L2 on the host side
  const auto mem = make_plugin_factory(sdk::descriptor<loopback::kv_def>(), nullptr, "in-process")
                       .create(model_memory_spec::transformer(1, 2, 4), f32_params());
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 3, true);
  balloc.init(b.view(), mem.get(), 1, false);
  auto ctx = mem->init_batch(balloc, 4, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_EQ(ctx->get_ubatch().n_tokens, 3u);
  balloc.init(b.view(), mem.get(), 1, false);  // invalidates the ubatches
  EXPECT_TRUE(ctx->get_ubatch().empty());
  EXPECT_FALSE(ctx->apply());
  EXPECT_EQ(mem->seq_pos_max(0), -1);
}

// L2 for the views of an applied context kept beyond a re-initialisation of
// its allocator: the host refuses them like the built-in kv_cache does,
// although the plugin's own (forwarding) allocator never ends.
TEST(CabiContext, ViewsOfAKeptContextEndWithTheAllocator) {
  const model_memory_spec spec = model_memory_spec::transformer(1, 2, 4);
  const auto abi = make_plugin_factory(sdk::descriptor<loopback::kv_def>(), nullptr, "in-process")
                       .create(spec, f32_params());
  kv_cache direct(spec, f32_params());
  for (memory_i* mem : {static_cast<memory_i*>(abi.get()), static_cast<memory_i*>(&direct)}) {
    SCOPED_TRACE(mem->info().name);
    batch_allocr balloc;
    batch_builder b;
    b.add_run(0, 0, 3, true);
    balloc.init(b.view(), mem, 1, false);
    auto ctx = mem->init_batch(balloc, 4, false);
    ASSERT_TRUE(ctx->apply());
    attn_context_i* a = ctx->attn();
    ASSERT_NE(a, nullptr);
    ASSERT_NE(a->get_k(0, 0).data, nullptr);
    ASSERT_NE(a->get_v(0, 0).data, nullptr);
    batch_builder c;
    c.add(3, {0}, true);
    balloc.init(c.view(), mem, 1, false);  // L2
    EXPECT_EQ(a->get_k(0, 0).data, nullptr);
    EXPECT_EQ(a->get_v(0, 0).data, nullptr);
    EXPECT_TRUE(ctx->get_ubatch().empty());
  }
}

TEST(CabiContext, InitUbatchesAndInitFullThroughTheAbi) {
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = f32_params(16, 2, false);
  const auto mem = make_plugin_factory(sdk::descriptor<loopback::kv_def>(), nullptr, "in-process")
                       .create(spec, p);
  kv_cache direct(spec, p);
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 4).add_run(1, 0, 4, true);
  balloc.init(b.view(), nullptr, 2, false);
  std::vector<ubatch> ubs;
  while (true) {
    const ubatch u = balloc.split_equal(2, true);
    if (u.empty()) {
      break;
    }
    ubs.push_back(u);
  }
  ASSERT_EQ(ubs.size(), 4u);
  auto* comp = dynamic_cast<detail::composable_i*>(mem.get());
  ASSERT_NE(comp, nullptr);
  auto c1 = comp->init_ubatches(ubs);
  auto c2 = direct.init_ubatches(ubs);
  ASSERT_EQ(c1->get_status(), memory_status::success);
  size_t i = 0;
  do {
    ASSERT_TRUE(c1->apply());
    ASSERT_TRUE(c2->apply());
    EXPECT_EQ(c1->get_ubatch().pos.data(), ubs[i].pos.data());  // the caller's ubatches
    for (uint32_t s = 0; s < 2; ++s) {
      const auto t1 = c1->attn()->slot_indices(s);
      const auto t2 = c2->attn()->slot_indices(s);
      EXPECT_EQ(std::vector<uint32_t>(t1.begin(), t1.end()),
                std::vector<uint32_t>(t2.begin(), t2.end()));
    }
    EXPECT_TRUE(write_kv(*c1, spec));
    EXPECT_TRUE(write_kv(*c2, spec));
    ++i;
    EXPECT_EQ(c1->next(), c2->next());
  } while (i < ubs.size());
  EXPECT_EQ(mem->state_digest(), direct.state_digest());
  // the composable dry run is not part of the ABI (plugin children: v0.2)
  EXPECT_EQ(comp->check_seq_op(detail::seq_op{}), errc::unsupported);

  auto full = mem->init_full();
  ASSERT_EQ(full->get_status(), memory_status::success);
  ASSERT_NE(full->attn(), nullptr);
  EXPECT_EQ(full->attn()->get_n_kv(0), 16u);
  EXPECT_TRUE(full->get_ubatch().empty());  // the reservation ubatch is the plugin's
  EXPECT_FALSE(full->apply());
}

TEST(CabiContext, ViewsMasksAndDump) {
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const memory_params p = f32_params(8, 1, true);
  const auto mem = make_plugin_factory(sdk::descriptor<loopback::kv_def>(), nullptr, "in-process")
                       .create(spec, p);
  kv_cache direct(spec, p);
  batch_allocr b1;
  batch_allocr b2;
  batch_builder bb;
  bb.add_run(0, 0, 5, true);
  b1.init(bb.view(), mem.get(), 1, false);
  b2.init(bb.view(), &direct, 1, false);
  auto c1 = mem->init_batch(b1, 8, false);
  auto c2 = direct.init_batch(b2, 8, false);
  ASSERT_TRUE(c1->apply());
  ASSERT_TRUE(c2->apply());
  ASSERT_TRUE(write_kv(*c1, spec));
  ASSERT_TRUE(write_kv(*c2, spec));
  attn_context_i* a1 = c1->attn();
  attn_context_i* a2 = c2->attn();
  ASSERT_NE(a1, nullptr);
  EXPECT_EQ(c1->recr(), nullptr);
  EXPECT_TRUE(a1->has_layer(1));
  EXPECT_FALSE(a1->has_layer(2));
  EXPECT_EQ(a1->n_stream(), 1u);
  EXPECT_EQ(a1->get_n_kv(0), a2->get_n_kv(0));
  for (int32_t il = 0; il < 2; ++il) {
    for (const bool v : {false, true}) {
      const tensor_view t1 = v ? a1->get_v(il, 0) : a1->get_k(il, 0);
      const tensor_view t2 = v ? a2->get_v(il, 0) : a2->get_k(il, 0);
      ASSERT_NE(t1.data, nullptr);
      EXPECT_EQ(t1.ne, t2.ne);
      EXPECT_EQ(t1.nb, t2.nb);
      EXPECT_EQ(std::memcmp(t1.data, t2.data, t1.nb[2] * static_cast<size_t>(t1.ne[2])), 0);
    }
  }
  EXPECT_EQ(a1->get_k(0, 3).data, nullptr);  // bad stream
  EXPECT_EQ(a1->get_k(7, 0).data, nullptr);  // bad layer
  const uint32_t n_kv = a1->get_n_kv(0);
  std::vector<float> m1(size_t{5} * n_kv);
  std::vector<float> m2(size_t{5} * n_kv);
  ASSERT_TRUE(a1->set_input_kq_mask(0, 0, m1.data(), n_kv, mask_flags{true, true}));
  ASSERT_TRUE(a2->set_input_kq_mask(0, 0, m2.data(), n_kv, mask_flags{true, true}));
  EXPECT_EQ(std::memcmp(m1.data(), m2.data(), m1.size() * sizeof(float)), 0);
  // non-causal (embedding models): the flag crosses the C ABI in both
  // directions (host -> BABE_KV_MASK_CAUSAL -> SDK mask_flags); the mask of
  // a 5-token ubatch differs from the causal one
  for (const bool alibi : {false, true}) {
    std::vector<float> n1(size_t{5} * n_kv);
    std::vector<float> n2(size_t{5} * n_kv);
    std::vector<float> causal(size_t{5} * n_kv);
    ASSERT_TRUE(a1->set_input_kq_mask(0, 0, n1.data(), n_kv, mask_flags{false, alibi}));
    ASSERT_TRUE(a2->set_input_kq_mask(0, 0, n2.data(), n_kv, mask_flags{false, alibi}));
    ASSERT_TRUE(a2->set_input_kq_mask(0, 0, causal.data(), n_kv, mask_flags{true, alibi}));
    EXPECT_EQ(std::memcmp(n1.data(), n2.data(), n1.size() * sizeof(float)), 0) << alibi;
    EXPECT_NE(std::memcmp(n1.data(), causal.data(), n1.size() * sizeof(float)), 0) << alibi;
  }
  EXPECT_FALSE(a1->set_input_kq_mask(0, 0, nullptr, n_kv, mask_flags{}));
  // a K row of the wrong width is refused, nothing is written
  std::vector<float> wrong(15);
  EXPECT_FALSE(a1->cpy_k(0, tensor_view::contiguous(wrong.data(), dtype::f32, {3, 5, 1, 1})));
  EXPECT_FALSE(a1->cpy_k(0, tensor_view{}));
  EXPECT_EQ(mem->state_digest(), direct.state_digest());
  std::ostringstream os;
  mem->dump(os);
  EXPECT_NE(os.str().find("cabi_memory babe.loopback.kv"), std::string::npos) << os.str();
  EXPECT_NE(os.str().find("cells_used=5"), std::string::npos) << os.str();
  EXPECT_EQ(mem->get_breakdown().k_bytes,
            direct.get_breakdown().k_bytes + direct.get_breakdown().v_bytes);
}

}  // namespace
}  // namespace babe::kv::test
