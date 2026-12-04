// Host side of the install example: loads the plugin given on the command
// line (explicit path), lets the registry select it through its architecture
// binding, runs a decode and prints the result; then the same through the C
// facade. Exit code 0 on success.
#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/c/babe_kv_host.h>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/registry.hpp>

#include <cstdio>
#include <exception>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: example_host <plugin.so>\n";
    return 2;
  }
  try {
    const auto reg = babe::kv::memory_registry::with_builtins();
    const auto names = reg->load_plugin(argv[1]);
    babe::kv::model_memory_spec spec = babe::kv::model_memory_spec::transformer(2, 2, 8);
    spec.arch = "acme-arch";
    babe::kv::memory_params params;
    params.kv_size = 32;
    const babe::kv::selection sel = reg->select(spec, params);
    std::cout << "selected: " << sel.describe() << "\n";
    const auto mem = reg->create(spec, params);
    std::vector<babe::kv::pos_t> pos{0, 1, 2, 3, 4};
    babe::kv::batch_view v;
    v.n_tokens = 5;
    v.pos = pos.data();
    babe::kv::batch_allocr balloc;
    balloc.init(v, mem.get(), params.n_seq_max, false);
    auto ctx = mem->init_batch(balloc, 8, false);
    if (ctx->get_status() != babe::kv::memory_status::success || !ctx->apply()) {
      std::cerr << "decode failed\n";
      return 1;
    }
    std::cout << mem->info().name << ": seq 0 holds " << mem->seq_pos_min(0) << ".."
              << mem->seq_pos_max(0) << "\n";
    if (names.size() != 1 || mem->info().name != "acme.ring_kv" || mem->seq_pos_max(0) != 4) {
      return 1;
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  // the same through the C facade
  babe_kv_error err{};
  err.struct_size = sizeof(err);
  babe_kv_registry* creg = nullptr;
  uint32_t n = 0;
  if (babe_kv_registry_create(&creg, &err) != BABE_KV_OK ||
      babe_kv_registry_load_plugin(creg, argv[1], &n, &err) != BABE_KV_OK || n != 1) {
    std::cerr << "facade: " << err.message << "\n";
    babe_kv_registry_destroy(creg);
    return 1;
  }
  std::cout << "facade: " << babe_kv_registry_count(creg) << " implementations\n";
  babe_kv_registry_destroy(creg);
  return 0;
}
