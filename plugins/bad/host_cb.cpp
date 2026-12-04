// Test plugin (PL-15): calls every host callback, so that the tests can make
// the host's side throw or fail through a real dlopen boundary:
//   log    create() logs through babe_kv_host_api::log;
//   alloc  with option babe_test.alloc_huge=1, create() asks the host
//          allocator for 2^62 bytes (the host returns NULL -> E_OOM);
//          with babe_test.alloc_align_huge=1, for 16 bytes aligned to 2^62
//          and 2^63 (likewise NULL -> E_OOM, never an abort);
//   io     state_write / state_read move 3 chunks of bytes through the host
//          stream ("host-cb-" + 8 + 4 bytes);
//   shift  init_update calls the host's shift_fn (kv_cache with RoPE);
//   split  init_batch uses the host's splitter (kv_cache).
// No exception of the host may reach the plugin's frames: the host's
// trampolines turn them into statuses.
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/plugin_sdk.hpp>

#include <array>
#include <cstring>
#include <memory>
#include <string>

#include "kv_wrapper.hpp"

namespace {

using namespace babe::kv;  // NOLINT(google-build-using-namespace): test plugin

constexpr char k_state[] = "host-cb-01234567abcd";  // 20 bytes + NUL

class host_cb_memory final : public bad::kv_wrapper {
 public:
  using kv_wrapper::kv_wrapper;
  void state_write(io_write_i& io, seq_id_t /*seq*/, uint32_t /*flags*/) const override {
    io.write(k_state, 8);
    io.write(k_state + 8, 8);
    io.write(k_state + 16, 4);
  }
  void state_read(io_read_i& io, seq_id_t /*seq*/, uint32_t /*flags*/) override {
    std::array<char, 20> buf{};
    io.read_to(buf.data(), 8);
    io.read_to(buf.data() + 8, 12);
    if (std::memcmp(buf.data(), k_state, buf.size()) != 0) {
      throw error(errc::state_format, "host_cb: unexpected state bytes");
    }
  }
};

std::unique_ptr<memory_i> create(const model_memory_spec& spec, const memory_params& params) {
  sdk::log(log_level::info, "host_cb: create");
  const auto it = params.options.find("babe_test.alloc_huge");
  if (it != params.options.end() && it->second == "1") {
    static_cast<void>(params.alloc->allocate(size_t{1} << 62, 64));
  }
  const auto ia = params.options.find("babe_test.alloc_align_huge");
  if (ia != params.options.end()) {
    const size_t align = ia->second == "63" ? size_t{1} << 63 : size_t{1} << 62;
    static_cast<void>(params.alloc->allocate(16, align));
  }
  return std::make_unique<host_cb_memory>(spec, params);
}

constexpr sdk::plugin_def host_cb_def{
    .name = "babe_test.host_cb",
    .version = "1.0.0",
    .description = "kv_cache that exercises every host callback",
    .caps = bad::kv_wrapper_caps | BABE_KV_CAP_STATE_IO,
    .create = &create,
};

}  // namespace

BABE_KV_DEFINE_PLUGINS(babe::kv::sdk::descriptor<host_cb_def>())
