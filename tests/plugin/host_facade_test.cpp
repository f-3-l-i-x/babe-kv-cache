// Host C facade (include/babe_kv/c/babe_kv_host.h, docs/plan.md 11.5):
// registry, selection, instances from the registry or a plugin path, the
// decode flow with its views (board numbers G-07 / G-08), sequence
// operations, the K-shift with a C callback, state I/O through C streams,
// error statuses and messages, lifetimes, numerics and the C11 caller.
#include <gtest/gtest.h>

#include <babe_kv/c/babe_kv_host.h>
#include <babe_kv/dtype.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/q8_0.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv/version.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

extern "C" int babe_kv_facade_c_smoke(const char* plugin_path, char* msg, size_t msg_len);

namespace {

babe_kv_error make_err() {
  babe_kv_error e{};
  e.struct_size = sizeof(e);
  return e;
}

// spec / params owned by the test
struct c_spec {
  std::vector<babe_kv_layer_spec> layers;
  babe_kv_model_spec spec{};
  babe_kv_params params{};

  c_spec(uint32_t n_layer, uint32_t n_head_kv, uint32_t head_dim, uint32_t kv_size,
         uint32_t n_seq_max, uint32_t type = BABE_KV_DTYPE_F32, uint32_t flags = 0) {
    for (uint32_t i = 0; i < n_layer; ++i) {
      babe_kv_layer_spec l{};
      l.struct_size = sizeof(l);
      l.kind = BABE_KV_LAYER_ATTN_FULL;
      l.n_head_kv = n_head_kv;
      l.head_dim_k = head_dim;
      l.head_dim_v = head_dim;
      l.kv_reuse_from = -1;
      layers.push_back(l);
    }
    spec.struct_size = sizeof(spec);
    spec.arch = "facade-test";
    spec.n_layer = n_layer;
    spec.layer_spec_size = sizeof(babe_kv_layer_spec);
    spec.layers = layers.data();
    spec.n_pos_per_token = 1;
    spec.flags = BABE_KV_MODEL_CAUSAL | BABE_KV_MODEL_HAS_ROPE;
    spec.rope_n_rot = static_cast<int32_t>(head_dim);
    spec.rope_freq_base = 10000.0F;
    spec.rope_freq_scale = 1.0F;
    params.struct_size = sizeof(params);
    params.kv_size = kv_size;
    params.n_seq_max = n_seq_max;
    params.n_ubatch = 512;
    params.type_k = type;
    params.type_v = type;
    params.flags = flags;
    params.n_kv_pad = 1;
    params.option_size = sizeof(babe_kv_option);
  }
};

struct registry_guard {
  babe_kv_registry* r = nullptr;
  registry_guard() {
    babe_kv_error err = make_err();
    EXPECT_EQ(babe_kv_registry_create(&r, &err), BABE_KV_OK) << err.message;
  }
  ~registry_guard() { babe_kv_registry_destroy(r); }
  registry_guard(const registry_guard&) = delete;
  registry_guard& operator=(const registry_guard&) = delete;
};

// decodes tokens of seq 0 at the given positions; writes K and V rows with
// value pos + 0.01 * element
babe_kv_status decode(babe_kv_handle* h, const std::vector<babe_kv_pos>& pos, uint32_t n_embd,
                      uint32_t n_ubatch = 512) {
  babe_kv_error err = make_err();
  babe_kv_decode* d = nullptr;
  const babe_kv_status st = babe_kv_decode_begin(h, static_cast<uint32_t>(pos.size()), pos.data(),
                                                 nullptr, nullptr, nullptr, n_ubatch, &d, &err);
  if (st != BABE_KV_OK) {
    return st;
  }
  do {
    EXPECT_EQ(babe_kv_decode_apply(d, &err), BABE_KV_OK) << err.message;
    babe_kv_ubatch ub{};
    ub.struct_size = sizeof(ub);
    EXPECT_EQ(babe_kv_decode_ubatch(d, &ub), BABE_KV_OK);
    std::vector<float> rows(static_cast<size_t>(n_embd) * ub.n_tokens);
    for (uint32_t t = 0; t < ub.n_tokens; ++t) {
      for (uint32_t e = 0; e < n_embd; ++e) {
        rows[t * n_embd + e] = static_cast<float>(ub.pos[t]) + 0.01F * static_cast<float>(e);
      }
    }
    babe_kv_tensor_view src{};
    src.struct_size = sizeof(src);
    src.dtype = BABE_KV_DTYPE_F32;
    src.data = rows.data();
    src.ne[0] = n_embd;
    src.ne[1] = ub.n_tokens;
    src.ne[2] = 1;
    src.ne[3] = 1;
    src.nb[0] = sizeof(float);
    src.nb[1] = n_embd * sizeof(float);
    src.nb[2] = src.nb[1] * ub.n_tokens;
    src.nb[3] = src.nb[2];
    for (int32_t il = 0; babe_kv_decode_has_attn_layer(d, il) != 0U; ++il) {
      EXPECT_EQ(babe_kv_decode_cpy_kv(d, il, BABE_KV_WHICH_K, &src), BABE_KV_OK);
      EXPECT_EQ(babe_kv_decode_cpy_kv(d, il, BABE_KV_WHICH_V, &src), BABE_KV_OK);
    }
  } while (babe_kv_decode_next(d) == 1);
  babe_kv_decode_end(d);
  return BABE_KV_OK;
}

std::vector<babe_kv_pos> range(babe_kv_pos from, babe_kv_pos to) {
  std::vector<babe_kv_pos> v;
  for (babe_kv_pos p = from; p < to; ++p) {
    v.push_back(p);
  }
  return v;
}

TEST(HostFacade, VersionsAndStatusNames) {
  // the release literal is pinned once, in Version.ReleaseIs010
  EXPECT_STREQ(babe_kv_version(), BABE_KV_VERSION_STRING);
  EXPECT_EQ(babe_kv_abi_version(), (uint32_t{BABE_KV_ABI_MAJOR} << 16U) | BABE_KV_ABI_MINOR);
  EXPECT_STREQ(babe_kv_status_name(BABE_KV_OK), "OK");
  EXPECT_STREQ(babe_kv_status_name(BABE_KV_E_NO_SLOT), "E_NO_SLOT");
  EXPECT_STREQ(babe_kv_status_name(-1000), "E_UNKNOWN");
}

TEST(HostFacade, SpecHelpers) {
  // board setup: 32 layers 8 x 128, f16, unified 4096 cells = 512 MiB (G-01a)
  c_spec s(32, 8, 128, 4096, 2, BABE_KV_DTYPE_F16, BABE_KV_PARAM_UNIFIED);
  babe_kv_error err = make_err();
  uint32_t kind = 99;
  ASSERT_EQ(babe_kv_spec_classify(&s.spec, &kind, &err), BABE_KV_OK) << err.message;
  EXPECT_EQ(kind, uint32_t{BABE_KV_KIND_ATTENTION});
  uint64_t bytes = 0;
  ASSERT_EQ(babe_kv_estimate_bytes(&s.spec, &s.params, &bytes, &err), BABE_KV_OK) << err.message;
  EXPECT_EQ(bytes, 536870912u);
  uint64_t caps = 0;
  ASSERT_EQ(babe_kv_required_caps(&s.spec, &s.params, &caps, &err), BABE_KV_OK);
  EXPECT_EQ(caps, BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_F16);
  // a short struct is an ABI error with a message
  s.spec.struct_size = 8;
  EXPECT_EQ(babe_kv_spec_classify(&s.spec, &kind, &err), BABE_KV_E_ABI);
  EXPECT_NE(std::string(err.message).find("struct_size"), std::string::npos) << err.message;
  EXPECT_EQ(babe_kv_spec_classify(nullptr, &kind, nullptr), BABE_KV_E_ABI);  // err may be NULL
}

TEST(HostFacade, RegistryInfoAndSelection) {
  const registry_guard reg;
  babe_kv_error err = make_err();
  uint32_t n = 0;
  ASSERT_EQ(babe_kv_registry_load_plugin(reg.r, BABE_KV_LOOPBACK_PLUGIN, &n, &err), BABE_KV_OK)
      << err.message;
  // babe.loopback.kv, babe.loopback.kv_iswa, babe.loopback.recurrent and babe.loopback.hybrid
  EXPECT_EQ(n, 4u);
  ASSERT_EQ(babe_kv_registry_count(reg.r), 8u);
  babe_kv_factory_info fi{};
  fi.struct_size = sizeof(fi);
  ASSERT_EQ(babe_kv_registry_info(reg.r, 0, &fi, &err), BABE_KV_OK);
  EXPECT_STREQ(fi.name, "kv");
  EXPECT_STREQ(fi.origin, "builtin");
  ASSERT_EQ(babe_kv_registry_info(reg.r, 1, &fi, &err), BABE_KV_OK);
  EXPECT_STREQ(fi.name, "kv_iswa");
  EXPECT_STREQ(fi.origin, "builtin");
  EXPECT_STREQ(fi.state_format_id, "babe.kv_iswa.1");
  ASSERT_EQ(babe_kv_registry_info(reg.r, 2, &fi, &err), BABE_KV_OK);
  EXPECT_STREQ(fi.name, "recurrent");
  EXPECT_STREQ(fi.origin, "builtin");
  EXPECT_STREQ(fi.state_format_id, "babe.recurrent.1");
  EXPECT_NE((fi.caps & BABE_KV_CAP_RECURRENT), 0u);
  ASSERT_EQ(babe_kv_registry_info(reg.r, 3, &fi, &err), BABE_KV_OK);
  EXPECT_STREQ(fi.name, "hybrid");
  EXPECT_STREQ(fi.origin, "builtin");
  EXPECT_STREQ(fi.state_format_id, "babe.hybrid.1");
  EXPECT_NE((fi.caps & BABE_KV_CAP_RECURRENT), 0u);
  EXPECT_NE((fi.caps & BABE_KV_CAP_ATTN_FULL), 0u);
  ASSERT_EQ(babe_kv_registry_info(reg.r, 4, &fi, &err), BABE_KV_OK);
  EXPECT_STREQ(fi.name, "babe.loopback.kv");
  EXPECT_STREQ(fi.state_format_id, "babe.kv.1");
  EXPECT_NE((fi.caps & BABE_KV_CAP_ATTN_FULL), 0u);
  ASSERT_EQ(babe_kv_registry_info(reg.r, 5, &fi, &err), BABE_KV_OK);
  EXPECT_STREQ(fi.name, "babe.loopback.kv_iswa");
  EXPECT_STREQ(fi.state_format_id, "babe.kv_iswa.1");
  ASSERT_EQ(babe_kv_registry_info(reg.r, 6, &fi, &err), BABE_KV_OK);
  EXPECT_STREQ(fi.name, "babe.loopback.recurrent");
  EXPECT_STREQ(fi.state_format_id, "babe.recurrent.1");
  ASSERT_EQ(babe_kv_registry_info(reg.r, 7, &fi, &err), BABE_KV_OK);
  EXPECT_STREQ(fi.name, "babe.loopback.hybrid");
  EXPECT_STREQ(fi.state_format_id, "babe.hybrid.1");
  EXPECT_EQ(babe_kv_registry_info(reg.r, 8, &fi, &err), BABE_KV_E_INVALID);
  // out-parameter rule: a caller with a smaller struct gets only that much
  babe_kv_factory_info small{};
  small.struct_size = offsetof(babe_kv_factory_info, version);
  ASSERT_EQ(babe_kv_registry_info(reg.r, 0, &small, &err), BABE_KV_OK);
  EXPECT_EQ(small.struct_size, offsetof(babe_kv_factory_info, version));
  EXPECT_EQ(small.version, nullptr);

  c_spec s(2, 2, 4, 32, 2);
  std::vector<char> name(64);
  std::vector<char> why(512);
  EXPECT_EQ(babe_kv_registry_select(reg.r, &s.spec, &s.params, nullptr, name.data(),
                                    static_cast<uint32_t>(name.size()), why.data(),
                                    static_cast<uint32_t>(why.size()), &err),
            BABE_KV_OK);
  EXPECT_STREQ(name.data(), "kv");
  EXPECT_NE(std::string(why.data()).find("builtin default"), std::string::npos) << why.data();
  EXPECT_EQ(babe_kv_registry_select(reg.r, &s.spec, &s.params, "babe.loopback.kv", name.data(),
                                    static_cast<uint32_t>(name.size()), nullptr, 0, &err),
            BABE_KV_OK);
  EXPECT_STREQ(name.data(), "babe.loopback.kv");
  EXPECT_EQ(babe_kv_registry_select(reg.r, &s.spec, &s.params, "no.such_impl", name.data(),
                                    static_cast<uint32_t>(name.size()), why.data(),
                                    static_cast<uint32_t>(why.size()), &err),
            BABE_KV_E_INVALID);
  EXPECT_STREQ(name.data(), "");
  EXPECT_NE(std::string(err.message).find("no.such_impl"), std::string::npos) << err.message;
  // loading errors carry the loader's message
  EXPECT_EQ(babe_kv_registry_load_plugin(reg.r, "/no/such/plugin.so", nullptr, &err), BABE_KV_E_IO);
  EXPECT_NE(std::string(err.message).find("No such file"), std::string::npos) << err.message;
}

// M9: a model with only recurrent layers selects the built-in "recurrent";
// decode exposes the state cells and rows (copy-on-write after seq_cp),
// seq_rm follows the recurrent rule, and the loopback plugin agrees.
TEST(HostFacade, RecurrentSelectionAndDecode) {
  const registry_guard reg;
  babe_kv_error err = make_err();
  c_spec s(2, 0, 0, 16, 2);
  for (babe_kv_layer_spec& l : s.layers) {
    l.kind = BABE_KV_LAYER_RECURRENT;
    l.n_embd_r = 3;
    l.n_embd_s = 4;
  }
  s.spec.flags = BABE_KV_MODEL_CAUSAL;
  uint32_t kind = 99;
  ASSERT_EQ(babe_kv_spec_classify(&s.spec, &kind, &err), BABE_KV_OK) << err.message;
  EXPECT_EQ(kind, static_cast<uint32_t>(BABE_KV_KIND_RECURRENT));
  for (const char* impl : {static_cast<const char*>(nullptr), "babe.loopback.recurrent"}) {
    if (impl != nullptr) {
      ASSERT_EQ(babe_kv_registry_load_plugin(reg.r, BABE_KV_LOOPBACK_PLUGIN, nullptr, &err),
                BABE_KV_OK)
          << err.message;
    }
    babe_kv_handle* h = nullptr;
    ASSERT_EQ(babe_kv_create(reg.r, &s.spec, &s.params, impl, &h, &err), BABE_KV_OK) << err.message;
    babe_kv_memory_info info{};
    info.struct_size = sizeof(info);
    ASSERT_EQ(babe_kv_info(h, &info, &err), BABE_KV_OK);
    EXPECT_STREQ(info.name, impl == nullptr ? "recurrent" : impl);
    EXPECT_EQ(info.kind, static_cast<uint32_t>(BABE_KV_KIND_RECURRENT));
    EXPECT_EQ(info.can_shift, 1u);
    ASSERT_EQ(decode(h, range(0, 6), 0), BABE_KV_OK);
    babe_kv_pos lo = 0;
    babe_kv_pos hi = 0;
    ASSERT_EQ(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err), BABE_KV_OK);
    EXPECT_EQ(lo, 5);
    EXPECT_EQ(hi, 5);
    EXPECT_EQ(babe_kv_seq_rm(h, 0, 3, -1, &err), BABE_KV_E_REFUSED);  // partial: refused
    ASSERT_EQ(babe_kv_seq_cp(h, 0, 1, -1, -1, &err), BABE_KV_OK);
    // one token of sequence 1: its shared state is copied on write
    const babe_kv_pos p = 6;
    const int32_t n1 = 1;
    const babe_kv_seq_id one = 1;
    const babe_kv_seq_id* ids[] = {&one};
    babe_kv_decode* d = nullptr;
    ASSERT_EQ(babe_kv_decode_begin(h, 1, &p, &n1, ids, nullptr, 16, &d, &err), BABE_KV_OK)
        << err.message;
    ASSERT_EQ(babe_kv_decode_apply(d, &err), BABE_KV_OK);
    EXPECT_EQ(babe_kv_decode_has_recr_layer(d, 1), 1u);
    EXPECT_EQ(babe_kv_decode_has_attn_layer(d, 1), 0u);
    int32_t cell = -1;
    int32_t copy = -2;
    ASSERT_EQ(babe_kv_decode_recr_cell(d, 0, &cell, &copy), BABE_KV_OK);
    EXPECT_EQ(cell, 1);
    EXPECT_EQ(copy, 0);
    EXPECT_EQ(babe_kv_decode_recr_cell(d, 1, &cell, &copy), BABE_KV_E_INVALID);
    babe_kv_tensor_view v{};
    v.struct_size = sizeof(v);
    ASSERT_EQ(babe_kv_decode_get_rs(d, 0, BABE_KV_WHICH_S, &v), BABE_KV_OK);
    EXPECT_EQ(v.dtype, static_cast<uint32_t>(BABE_KV_DTYPE_F32));
    EXPECT_EQ(v.ne[0], 4);
    EXPECT_EQ(v.ne[1], 2);
    babe_kv_decode_end(d);
    ASSERT_EQ(babe_kv_seq_pos_range(h, 1, &lo, &hi, &err), BABE_KV_OK);
    EXPECT_EQ(hi, 6);
    EXPECT_EQ(babe_kv_seq_rm(h, -1, -1, -1, &err), BABE_KV_OK);  // S-07
    ASSERT_EQ(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err), BABE_KV_OK);
    EXPECT_EQ(hi, -1);
    babe_kv_destroy(h);
  }
}

TEST(HostFacade, HybridSelectionAndDecode) {  // M10: registry "hybrid", plan 9
  const registry_guard reg;
  babe_kv_error err = make_err();
  // layer 0 attention (2 x 4), layer 1 recurrent
  c_spec s(2, 2, 4, 16, 2);
  s.layers[1].kind = BABE_KV_LAYER_RECURRENT;
  s.layers[1].n_head_kv = 0;
  s.layers[1].head_dim_k = 0;
  s.layers[1].head_dim_v = 0;
  s.layers[1].n_embd_r = 3;
  s.layers[1].n_embd_s = 4;
  uint32_t kind = 99;
  ASSERT_EQ(babe_kv_spec_classify(&s.spec, &kind, &err), BABE_KV_OK) << err.message;
  EXPECT_EQ(kind, static_cast<uint32_t>(BABE_KV_KIND_HYBRID));
  for (const char* impl : {static_cast<const char*>(nullptr), "babe.loopback.hybrid"}) {
    if (impl != nullptr) {
      ASSERT_EQ(babe_kv_registry_load_plugin(reg.r, BABE_KV_LOOPBACK_PLUGIN, nullptr, &err),
                BABE_KV_OK)
          << err.message;
    }
    babe_kv_handle* h = nullptr;
    ASSERT_EQ(babe_kv_create(reg.r, &s.spec, &s.params, impl, &h, &err), BABE_KV_OK) << err.message;
    babe_kv_memory_info info{};
    info.struct_size = sizeof(info);
    ASSERT_EQ(babe_kv_info(h, &info, &err), BABE_KV_OK);
    EXPECT_STREQ(info.name, impl == nullptr ? "hybrid" : impl);
    EXPECT_EQ(info.kind, static_cast<uint32_t>(BABE_KV_KIND_HYBRID));
    EXPECT_STREQ(info.state_format_id, "babe.hybrid.1");
    EXPECT_EQ(info.can_shift, 1u);
    ASSERT_EQ(decode(h, range(0, 6), 8), BABE_KV_OK);
    babe_kv_pos lo = 0;
    babe_kv_pos hi = 0;
    ASSERT_EQ(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err), BABE_KV_OK);
    EXPECT_EQ(lo, 5);  // max(attention 0, recurrent 5) (C4)
    EXPECT_EQ(hi, 5);
    // C3: the recurrent part refuses a suffix cut, a middle range is removed
    // from the attention part only; an id >= n_seq_max is refused
    EXPECT_EQ(babe_kv_seq_rm(h, 0, 3, -1, &err), BABE_KV_E_REFUSED);
    EXPECT_EQ(babe_kv_seq_rm(h, 5, -1, -1, &err), BABE_KV_E_REFUSED);
    EXPECT_EQ(babe_kv_seq_rm(h, 0, 1, 3, &err), BABE_KV_OK);
    ASSERT_EQ(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err), BABE_KV_OK);
    EXPECT_EQ(hi, 5);
    // a partial seq_cp is refused (the recurrent state is copied whole)
    EXPECT_EQ(babe_kv_seq_cp(h, 0, 1, 0, 2, &err), BABE_KV_E_UNSUPPORTED);
    ASSERT_EQ(babe_kv_seq_cp(h, 0, 1, -1, -1, &err), BABE_KV_OK);
    // one token of sequence 1: attention and recurrent views of one context
    const babe_kv_pos p = 6;
    const int32_t n1 = 1;
    const babe_kv_seq_id one = 1;
    const babe_kv_seq_id* ids[] = {&one};
    babe_kv_decode* d = nullptr;
    ASSERT_EQ(babe_kv_decode_begin(h, 1, &p, &n1, ids, nullptr, 16, &d, &err), BABE_KV_OK)
        << err.message;
    ASSERT_EQ(babe_kv_decode_apply(d, &err), BABE_KV_OK);
    EXPECT_EQ(babe_kv_decode_has_attn_layer(d, 0), 1u);
    EXPECT_EQ(babe_kv_decode_has_attn_layer(d, 1), 0u);
    EXPECT_EQ(babe_kv_decode_has_recr_layer(d, 0), 0u);
    EXPECT_EQ(babe_kv_decode_has_recr_layer(d, 1), 1u);
    int32_t cell = -1;
    int32_t copy = -2;
    ASSERT_EQ(babe_kv_decode_recr_cell(d, 0, &cell, &copy), BABE_KV_OK);
    EXPECT_EQ(cell, 1);
    EXPECT_EQ(copy, 0);  // copy on write of the shared state
    babe_kv_tensor_view v{};
    v.struct_size = sizeof(v);
    ASSERT_EQ(babe_kv_decode_get_rs(d, 1, BABE_KV_WHICH_R, &v), BABE_KV_OK);
    EXPECT_EQ(v.ne[0], 3);
    EXPECT_EQ(v.ne[1], 2);
    babe_kv_decode_end(d);
    ASSERT_EQ(babe_kv_seq_pos_range(h, 1, &lo, &hi, &err), BABE_KV_OK);
    EXPECT_EQ(hi, 6);
    EXPECT_EQ(babe_kv_seq_rm(h, -1, 0, 3, &err), BABE_KV_E_REFUSED);  // D3: all or nothing
    EXPECT_EQ(babe_kv_seq_rm(h, -1, -1, -1, &err), BABE_KV_OK);
    ASSERT_EQ(babe_kv_seq_pos_range(h, 1, &lo, &hi, &err), BABE_KV_OK);
    EXPECT_EQ(hi, -1);
    babe_kv_destroy(h);
  }
}

TEST(HostFacade, BoardDecodeG07AndMaskG08) {
  const registry_guard reg;
  babe_kv_error err = make_err();
  c_spec s(2, 2, 4, 4096, 2);  // non-unified, 4096 cells per stream
  babe_kv_handle* h = nullptr;
  ASSERT_EQ(babe_kv_create(reg.r, &s.spec, &s.params, nullptr, &h, &err), BABE_KV_OK)
      << err.message;
  babe_kv_memory_info info{};
  info.struct_size = sizeof(info);
  ASSERT_EQ(babe_kv_info(h, &info, &err), BABE_KV_OK);
  EXPECT_STREQ(info.name, "kv");
  EXPECT_EQ(info.n_stream, 2u);
  EXPECT_EQ(info.n_seq_max, 2u);
  EXPECT_EQ(info.can_shift, 1u);
  // cache pos 0..8 (G-06 state), then the prefill 9..20 with one output (G-07)
  ASSERT_EQ(decode(h, range(0, 9), 8), BABE_KV_OK);
  const std::vector<babe_kv_pos> pos = range(9, 21);
  std::vector<int8_t> out(pos.size(), 0);
  out.back() = 1;
  babe_kv_decode* d = nullptr;
  ASSERT_EQ(babe_kv_decode_begin(h, 12, pos.data(), nullptr, nullptr, out.data(), 512, &d, &err),
            BABE_KV_OK)
      << err.message;
  ASSERT_EQ(babe_kv_decode_apply(d, &err), BABE_KV_OK);
  EXPECT_EQ(babe_kv_decode_n_stream(d), 2u);
  const uint32_t* idx = nullptr;
  uint32_t n = 0;
  ASSERT_EQ(babe_kv_decode_slot_indices(d, 0, &idx, &n), BABE_KV_OK);
  ASSERT_EQ(n, 12u);
  for (uint32_t i = 0; i < n; ++i) {
    EXPECT_EQ(idx[i], 9 + i);
  }
  ASSERT_EQ(babe_kv_decode_stream_tokens(d, 1, &idx, &n), BABE_KV_OK);
  EXPECT_EQ(n, 0u);
  EXPECT_EQ(babe_kv_decode_stream_tokens(d, 2, &idx, &n), BABE_KV_E_INVALID);
  EXPECT_EQ(babe_kv_decode_get_n_kv(d, 0), 21u);
  std::vector<float> mask(size_t{12} * 21);
  ASSERT_EQ(babe_kv_decode_set_input_kq_mask(d, 0, 0, mask.data(), 21, BABE_KV_MASK_CAUSAL),
            BABE_KV_OK);
  int visible = 0;
  int masked = 0;
  for (const float m : mask) {
    visible += m == 0.0F ? 1 : 0;
    masked += std::isinf(m) && m < 0 ? 1 : 0;
  }
  EXPECT_EQ(visible, 186);  // G-08
  EXPECT_EQ(masked, 66);
  EXPECT_EQ(babe_kv_decode_set_input_kq_mask(d, 0, 0, mask.data(), 20, BABE_KV_MASK_CAUSAL),
            BABE_KV_E_INVALID);  // row_stride < n_kv
  babe_kv_ubatch ub{};
  ub.struct_size = sizeof(ub);
  ASSERT_EQ(babe_kv_decode_ubatch(d, &ub), BABE_KV_OK);
  EXPECT_EQ(ub.n_tokens, 12u);
  EXPECT_EQ(ub.output[11], 1);
  EXPECT_EQ(ub.output[0], 0);
  // K view of the pre-filled cells
  babe_kv_tensor_view k{};
  k.struct_size = sizeof(k);
  ASSERT_EQ(babe_kv_decode_get_kv(d, 0, BABE_KV_WHICH_K, 0, &k), BABE_KV_OK);
  EXPECT_EQ(k.ne[0], 4);
  EXPECT_EQ(k.ne[1], 2);
  EXPECT_EQ(k.ne[2], 21);
  float x = 0.0F;
  std::memcpy(&x, static_cast<const char*>(k.data) + 5 * k.nb[2] + 1 * k.nb[1], sizeof(x));
  EXPECT_FLOAT_EQ(x, 5.0F + 0.01F * 4.0F);  // cell 5, head 1, element 0 = row element 4
  EXPECT_EQ(babe_kv_decode_has_recr_layer(d, 0), 0u);
  int32_t cell = 0;
  EXPECT_EQ(babe_kv_decode_recr_cell(d, 0, &cell, nullptr), BABE_KV_E_UNSUPPORTED);
  EXPECT_EQ(babe_kv_decode_next(d), 0);
  babe_kv_decode_end(d);
  babe_kv_pos lo = 0;
  babe_kv_pos hi = 0;
  ASSERT_EQ(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err), BABE_KV_OK);
  EXPECT_EQ(lo, 0);
  EXPECT_EQ(hi, 20);
  babe_kv_breakdown b{};
  b.struct_size = sizeof(b);
  ASSERT_EQ(babe_kv_breakdown_get(h, &b, &err), BABE_KV_OK);
  EXPECT_EQ(b.cells_used, 21u);
  EXPECT_EQ(b.cells_total, 8192u);
  babe_kv_destroy(h);
}

TEST(HostFacade, ErrorsAreStatusesWithMessages) {
  const registry_guard reg;
  babe_kv_error err = make_err();
  c_spec s(1, 2, 4, 8, 1);
  s.params.n_ubatch = 4;
  babe_kv_handle* h = nullptr;
  ASSERT_EQ(babe_kv_create(reg.r, &s.spec, &s.params, nullptr, &h, &err), BABE_KV_OK);
  ASSERT_EQ(decode(h, range(0, 3), 8, 4), BABE_KV_OK);
  uint64_t d0 = 0;
  ASSERT_EQ(babe_kv_state_digest(h, &d0, &err), BABE_KV_OK);
  babe_kv_decode* d = nullptr;
  const std::vector<babe_kv_pos> pos = range(3, 9);
  // n_ubatch above params.n_ubatch
  EXPECT_EQ(babe_kv_decode_begin(h, 6, pos.data(), nullptr, nullptr, nullptr, 5, &d, &err),
            BABE_KV_E_INVALID);
  EXPECT_EQ(d, nullptr);
  // 6 tokens into 5 free cells: failed_prepare -> E_NO_SLOT, nothing changed (V1)
  EXPECT_EQ(babe_kv_decode_begin(h, 6, pos.data(), nullptr, nullptr, nullptr, 4, &d, &err),
            BABE_KV_E_NO_SLOT);
  EXPECT_EQ(d, nullptr);
  uint64_t d1 = 0;
  ASSERT_EQ(babe_kv_state_digest(h, &d1, &err), BABE_KV_OK);
  EXPECT_EQ(d1, d0);
  // a batch that breaks the batch rules (gap in the positions)
  const babe_kv_pos gap[2] = {5, 6};
  EXPECT_EQ(babe_kv_decode_begin(h, 2, gap, nullptr, nullptr, nullptr, 4, &d, &err),
            BABE_KV_E_INVALID_BATCH);
  EXPECT_NE(std::string(err.message).size(), 0u);
  // sequence operations
  EXPECT_EQ(babe_kv_seq_keep(h, 3, &err), BABE_KV_E_INVALID);
  EXPECT_EQ(err.code, BABE_KV_E_INVALID);
  EXPECT_EQ(babe_kv_seq_cp(h, 0, 0, -1, -1, &err), BABE_KV_OK);
  EXPECT_EQ(babe_kv_seq_pos_range(h, -2, nullptr, nullptr, &err), BABE_KV_E_INVALID);
  // NULL objects
  EXPECT_EQ(babe_kv_seq_rm(nullptr, 0, 0, -1, &err), BABE_KV_E_INVALID);
  EXPECT_NE(std::string(err.message).find("handle is NULL"), std::string::npos) << err.message;
  EXPECT_EQ(babe_kv_decode_apply(nullptr, nullptr), BABE_KV_E_INVALID);
  EXPECT_EQ(babe_kv_decode_next(nullptr), BABE_KV_E_INVALID);
  EXPECT_EQ(babe_kv_decode_n_stream(nullptr), 0u);
  EXPECT_EQ(babe_kv_get_can_shift(nullptr), 0u);
  EXPECT_EQ(babe_kv_registry_count(nullptr), 0u);
  babe_kv_decode_end(nullptr);
  babe_kv_destroy(nullptr);
  babe_kv_registry_destroy(nullptr);
  // a failing C sink is an E_IO status; a NULL io is E_INVALID or E_ABI
  babe_kv_io io{};
  io.struct_size = sizeof(io);
  io.write = [](void*, const void*, uint64_t) -> babe_kv_status { return BABE_KV_E_IO; };
  EXPECT_EQ(babe_kv_state_write(h, &io, -1, BABE_KV_STATE_ALL, &err), BABE_KV_E_IO);
  EXPECT_NE(babe_kv_state_write(h, nullptr, -1, BABE_KV_STATE_ALL, &err), BABE_KV_OK);
  // an error buffer that is too small for a message stays untouched
  babe_kv_error tiny{};
  tiny.struct_size = 4;
  tiny.code = 77;
  EXPECT_EQ(babe_kv_seq_keep(h, 3, &tiny), BABE_KV_E_INVALID);
  EXPECT_EQ(tiny.code, 77);
  ASSERT_EQ(babe_kv_check_invariants(h, &err), BABE_KV_OK);
  babe_kv_destroy(h);
}

struct shift_counter {
  int calls = 0;
  int nonzero = 0;
};

// babe_kv_update_rope: the built-in RoPE K-shift, for the built-in kv and the
// loopback plugin (through the C ABI's shift callback). The rows read back
// equal babe::kv::rope_shift_rows of the written rows.
// kv_iswa through the facade (M8): selected by the architecture (mixed full
// and sliding-window layers) and created from the loopback plugin; the
// window applies to the SWA layer only.
TEST(HostFacade, IswaThroughTheRegistryAndTheLoopback) {
  for (const bool plugin : {false, true}) {
    SCOPED_TRACE(plugin ? "loopback" : "registry");
    const registry_guard reg;
    babe_kv_error err = make_err();
    c_spec s(2, 2, 4, 32, 1);
    s.layers[1].kind = BABE_KV_LAYER_ATTN_SWA;
    s.spec.swa_type = BABE_KV_SWA_STANDARD;
    s.spec.n_swa = 4;
    s.params.n_ubatch = 8;  // SWA child: min(32, 4 + 8) = 12 cells
    uint32_t kind = 0;
    ASSERT_EQ(babe_kv_spec_classify(&s.spec, &kind, &err), BABE_KV_OK);
    EXPECT_EQ(kind, static_cast<uint32_t>(BABE_KV_KIND_ATTENTION_SWA));
    babe_kv_handle* h = nullptr;
    if (plugin) {
      ASSERT_EQ(babe_kv_create_from_plugin(BABE_KV_LOOPBACK_PLUGIN, "babe.loopback.kv_iswa",
                                           &s.spec, &s.params, &h, &err),
                BABE_KV_OK)
          << err.message;
    } else {
      std::vector<char> name(64);
      ASSERT_EQ(babe_kv_registry_select(reg.r, &s.spec, &s.params, nullptr, name.data(),
                                        static_cast<uint32_t>(name.size()), nullptr, 0, &err),
                BABE_KV_OK);
      EXPECT_STREQ(name.data(), "kv_iswa");
      ASSERT_EQ(babe_kv_create(reg.r, &s.spec, &s.params, nullptr, &h, &err), BABE_KV_OK)
          << err.message;
    }
    babe_kv_memory_info info{};
    info.struct_size = sizeof(info);
    ASSERT_EQ(babe_kv_info(h, &info, &err), BABE_KV_OK);
    EXPECT_STREQ(info.name, plugin ? "babe.loopback.kv_iswa" : "kv_iswa");
    EXPECT_STREQ(info.state_format_id, "babe.kv_iswa.1");
    EXPECT_EQ(info.kind, static_cast<uint32_t>(BABE_KV_KIND_ATTENTION_SWA));
    EXPECT_EQ(info.swa_type, static_cast<uint32_t>(BABE_KV_SWA_STANDARD));
    EXPECT_EQ(info.n_swa, 4u);
    EXPECT_EQ(info.can_shift, 0u);  // the children differ in size
    ASSERT_EQ(decode(h, range(0, 20), 8, 8), BABE_KV_OK);
    babe_kv_pos lo = 0;
    babe_kv_pos hi = 0;
    ASSERT_EQ(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err), BABE_KV_OK);
    EXPECT_EQ(hi, 19);
    EXPECT_GE(lo, 20 - 12);  // the SWA child's positions
    EXPECT_LE(lo, 20 - 4);
    // the next token sees 21 cells in the full layer and its window of 4 in
    // the SWA layer
    babe_kv_decode* d = nullptr;
    const babe_kv_pos p20 = 20;
    ASSERT_EQ(babe_kv_decode_begin(h, 1, &p20, nullptr, nullptr, nullptr, 8, &d, &err), BABE_KV_OK)
        << err.message;
    ASSERT_EQ(babe_kv_decode_apply(d, &err), BABE_KV_OK);
    EXPECT_EQ(babe_kv_decode_get_n_kv(d, 0), 21u);
    EXPECT_EQ(babe_kv_decode_get_n_kv(d, 1), 12u);
    for (const int32_t il : {0, 1}) {
      const uint32_t n_kv = babe_kv_decode_get_n_kv(d, il);
      std::vector<float> mask(n_kv);
      ASSERT_EQ(babe_kv_decode_set_input_kq_mask(d, il, 0, mask.data(), n_kv, BABE_KV_MASK_CAUSAL),
                BABE_KV_OK);
      int visible = 0;
      for (const float m : mask) {
        visible += m == 0.0F ? 1 : 0;
      }
      EXPECT_EQ(visible, il == 0 ? 21 : 4) << "layer " << il;
    }
    babe_kv_decode_end(d);
    babe_kv_destroy(h);
  }
}

TEST(HostFacade, UpdateRopeRotatesTheStoredK) {
  for (const bool plugin : {false, true}) {
    const registry_guard reg;
    babe_kv_error err = make_err();
    c_spec s(2, 2, 4, 32, 1);
    babe_kv_handle* h = nullptr;
    if (plugin) {
      ASSERT_EQ(babe_kv_create_from_plugin(BABE_KV_LOOPBACK_PLUGIN, "babe.loopback.kv", &s.spec,
                                           &s.params, &h, &err),
                BABE_KV_OK)
          << err.message;
    } else {
      ASSERT_EQ(babe_kv_create(reg.r, &s.spec, &s.params, nullptr, &h, &err), BABE_KV_OK)
          << err.message;
    }
    ASSERT_EQ(decode(h, range(0, 8), 8), BABE_KV_OK);
    int32_t status = -1;
    ASSERT_EQ(babe_kv_update_rope(h, 0, &status, &err), BABE_KV_OK) << err.message;
    EXPECT_EQ(status, BABE_KV_MS_NO_UPDATE);
    ASSERT_EQ(babe_kv_seq_add(h, 0, 0, -1, 5, &err), BABE_KV_OK) << err.message;
    ASSERT_EQ(babe_kv_update_rope(h, 0, &status, &err), BABE_KV_OK) << err.message;
    EXPECT_EQ(status, BABE_KV_MS_SUCCESS);
    // read the K rows through the view of the next ubatch
    babe_kv_decode* d = nullptr;
    const babe_kv_pos p13 = 13;
    ASSERT_EQ(babe_kv_decode_begin(h, 1, &p13, nullptr, nullptr, nullptr, 8, &d, &err), BABE_KV_OK)
        << err.message;
    ASSERT_EQ(babe_kv_decode_apply(d, &err), BABE_KV_OK);
    babe_kv_tensor_view k{};
    k.struct_size = sizeof(k);
    ASSERT_EQ(babe_kv_decode_get_kv(d, 0, BABE_KV_WHICH_K, 0, &k), BABE_KV_OK);
    ASSERT_GE(k.ne[2], 8);
    for (int64_t c = 0; c < 8; ++c) {
      std::vector<float> want(8);
      for (uint32_t e = 0; e < 8; ++e) {
        want[e] = static_cast<float>(c) + 0.01F * static_cast<float>(e);
      }
      const std::vector<babe::kv::pos_t> delta{5};
      babe::kv::rope_shift_rows(
          babe::kv::tensor_view::contiguous(want.data(), babe::kv::dtype::f32, {8, 1, 1, 1}), 4,
          delta, babe::kv::rope_spec{4, 0, 10000.0F, 1.0F});
      for (int64_t hd = 0; hd < 2; ++hd) {
        for (int64_t j = 0; j < 4; ++j) {
          float got = 0.0F;
          std::memcpy(&got,
                      static_cast<const std::byte*>(k.data) + c * static_cast<int64_t>(k.nb[2]) +
                          hd * static_cast<int64_t>(k.nb[1]) + j * static_cast<int64_t>(k.nb[0]),
                      sizeof(got));
          EXPECT_EQ(got, want[static_cast<size_t>(hd * 4 + j)])
              << (plugin ? "plugin" : "builtin") << " cell " << c << " " << hd << " " << j;
        }
      }
    }
    babe_kv_decode_end(d);
    EXPECT_EQ(babe_kv_update_rope(nullptr, 0, &status, &err), BABE_KV_E_INVALID);
    babe_kv_destroy(h);
  }
}

TEST(HostFacade, SequenceOperationsAndKShiftWithACCallback) {
  const registry_guard reg;
  babe_kv_error err = make_err();
  c_spec s(2, 2, 4, 32, 1);
  babe_kv_handle* h = nullptr;
  ASSERT_EQ(babe_kv_create(reg.r, &s.spec, &s.params, nullptr, &h, &err), BABE_KV_OK);
  ASSERT_EQ(decode(h, range(0, 8), 8), BABE_KV_OK);
  EXPECT_EQ(babe_kv_get_can_shift(h), 1u);
  ASSERT_EQ(babe_kv_seq_add(h, 0, 4, -1, 3, &err), BABE_KV_OK) << err.message;
  // V5: a pending shift blocks the next batch
  babe_kv_decode* d = nullptr;
  const babe_kv_pos p11 = 11;
  EXPECT_EQ(babe_kv_decode_begin(h, 1, &p11, nullptr, nullptr, nullptr, 8, &d, &err),
            BABE_KV_E_NO_SLOT);
  shift_counter counter;
  babe_kv_shift_cb cb{};
  cb.struct_size = sizeof(cb);
  cb.user = &counter;
  cb.shift_k = [](void* user, int32_t /*il*/, uint32_t /*stream*/,
                  const babe_kv_tensor_view* k_rows, const babe_kv_pos* delta,
                  uint32_t n_cells) -> babe_kv_status {
    auto* c = static_cast<shift_counter*>(user);
    ++c->calls;
    for (uint32_t i = 0; i < n_cells; ++i) {
      c->nonzero += delta[i] != 0 ? 1 : 0;
    }
    return k_rows->data != nullptr ? BABE_KV_OK : BABE_KV_E_INVALID;
  };
  int32_t status = -1;
  ASSERT_EQ(babe_kv_update(h, &cb, 0, &status, &err), BABE_KV_OK) << err.message;
  EXPECT_EQ(status, BABE_KV_MS_SUCCESS);
  EXPECT_EQ(counter.calls, 2);    // one call per layer and stream
  EXPECT_EQ(counter.nonzero, 8);  // 4 shifted cells x 2 layers
  ASSERT_EQ(babe_kv_update(h, &cb, 0, &status, &err), BABE_KV_OK);
  EXPECT_EQ(status, BABE_KV_MS_NO_UPDATE);
  ASSERT_EQ(decode(h, {11}, 8), BABE_KV_OK);
  babe_kv_pos lo = 0;
  babe_kv_pos hi = 0;
  ASSERT_EQ(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err), BABE_KV_OK);
  EXPECT_EQ(hi, 11);
  // a failing callback: the update is refused, nothing escapes
  ASSERT_EQ(babe_kv_seq_div(h, 0, 0, -1, 2, &err), BABE_KV_OK);
  cb.shift_k = [](void*, int32_t, uint32_t, const babe_kv_tensor_view*, const babe_kv_pos*,
                  uint32_t) -> babe_kv_status { return BABE_KV_E_INTERNAL; };
  EXPECT_EQ(babe_kv_update(h, &cb, 0, &status, &err), BABE_KV_E_INTERNAL);
  EXPECT_EQ(babe_kv_can_seq_rm(h, 0, 0, 2, &err), BABE_KV_OK);
  EXPECT_EQ(babe_kv_seq_rm(h, -1, -1, -1, &err), BABE_KV_OK);
  EXPECT_EQ(babe_kv_clear(h, 1, &err), BABE_KV_OK);
  ASSERT_EQ(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err), BABE_KV_OK);
  EXPECT_EQ(hi, -1);
  babe_kv_destroy(h);
}

TEST(HostFacade, CreateFromPluginAndLifetimes) {
  babe_kv_error err = make_err();
  c_spec s(1, 2, 4, 16, 2, BABE_KV_DTYPE_F32, BABE_KV_PARAM_UNIFIED);
  babe_kv_handle* h = nullptr;
  ASSERT_EQ(
      babe_kv_create_from_plugin(BABE_KV_C_MINIMAL_PLUGIN, nullptr, &s.spec, &s.params, &h, &err),
      BABE_KV_OK)
      << err.message;
  babe_kv_memory_info info{};
  info.struct_size = sizeof(info);
  ASSERT_EQ(babe_kv_info(h, &info, &err), BABE_KV_OK);
  EXPECT_STREQ(info.name, "babe.c_minimal_kv");
  EXPECT_NE(std::string(info.origin).find("c_minimal_kv"), std::string::npos);
  // a live decode keeps the memory alive after babe_kv_destroy
  const std::vector<babe_kv_pos> pos = range(0, 4);
  babe_kv_decode* d = nullptr;
  ASSERT_EQ(babe_kv_decode_begin(h, 4, pos.data(), nullptr, nullptr, nullptr, 8, &d, &err),
            BABE_KV_OK);
  babe_kv_destroy(h);
  EXPECT_EQ(babe_kv_decode_apply(d, &err), BABE_KV_OK);
  EXPECT_EQ(babe_kv_decode_get_n_kv(d, 0), 4u);
  babe_kv_decode_end(d);
  // wrong implementation names
  EXPECT_EQ(babe_kv_create_from_plugin(BABE_KV_C_MINIMAL_PLUGIN, "babe.other", &s.spec, &s.params,
                                       &h, &err),
            BABE_KV_E_INVALID);
  // a built-in name is not an implementation of the library: no silent
  // built-in instead of the plugin
  h = nullptr;
  EXPECT_EQ(
      babe_kv_create_from_plugin(BABE_KV_C_MINIMAL_PLUGIN, "kv", &s.spec, &s.params, &h, &err),
      BABE_KV_E_INVALID);
  EXPECT_EQ(h, nullptr);
  EXPECT_NE(std::string(err.message).find("no implementation 'kv'"), std::string::npos)
      << err.message;
  // an unsupported configuration names the reason (f16)
  s.params.type_k = BABE_KV_DTYPE_F16;
  s.params.type_v = BABE_KV_DTYPE_F16;
  EXPECT_EQ(
      babe_kv_create_from_plugin(BABE_KV_C_MINIMAL_PLUGIN, nullptr, &s.spec, &s.params, &h, &err),
      BABE_KV_E_UNSUPPORTED);
  EXPECT_NE(std::string(err.message).find("f16"), std::string::npos) << err.message;
}

TEST(HostFacade, StateIoThroughCStreams) {
  babe_kv_error err = make_err();
  c_spec s(1, 2, 4, 16, 1);
  babe_kv_handle* h = nullptr;
  ASSERT_EQ(babe_kv_create_from_plugin(BABE_KV_PLUGIN_babe_kv_test_host_cb, nullptr, &s.spec,
                                       &s.params, &h, &err),
            BABE_KV_OK)
      << err.message;
  std::vector<unsigned char> buf;
  babe_kv_io w{};
  w.struct_size = sizeof(w);
  w.user = &buf;
  w.write = [](void* user, const void* src, uint64_t n) -> babe_kv_status {
    auto* b = static_cast<std::vector<unsigned char>*>(user);
    const auto* p = static_cast<const unsigned char*>(src);
    b->insert(b->end(), p, p + n);
    return BABE_KV_OK;
  };
  ASSERT_EQ(babe_kv_state_write(h, &w, -1, BABE_KV_STATE_ALL, &err), BABE_KV_OK) << err.message;
  // the host envelope around the plugin's 20 payload bytes: header, payload,
  // trailer (docs/state-format.md)
  ASSERT_GT(buf.size(), 20u + 12u);
  EXPECT_EQ(std::memcmp(buf.data(), "BABEKV", 6), 0);
  const std::string payload(reinterpret_cast<const char*>(buf.data()) + buf.size() - 32, 20);
  EXPECT_EQ(payload, "host-cb-01234567abcd");
  uint64_t size = 0;
  ASSERT_EQ(babe_kv_state_size(h, -1, BABE_KV_STATE_ALL, &size, &err), BABE_KV_OK);
  EXPECT_EQ(size, buf.size());
  struct reader {
    std::vector<unsigned char>* buf;
    size_t at;
  } rd{&buf, 0};
  babe_kv_io r{};
  r.struct_size = sizeof(r);
  r.user = &rd;
  r.read = [](void* user, void* dst, uint64_t n) -> babe_kv_status {
    auto* x = static_cast<reader*>(user);
    if (x->at + n > x->buf->size()) {
      return BABE_KV_E_IO;
    }
    std::memcpy(dst, x->buf->data() + x->at, n);
    x->at += n;
    return BABE_KV_OK;
  };
  ASSERT_EQ(babe_kv_state_read(h, &r, -1, BABE_KV_STATE_ALL, &err), BABE_KV_OK) << err.message;
  EXPECT_EQ(rd.at, buf.size());
  // an exhausted C stream: a truncated state (E_STATE)
  EXPECT_EQ(babe_kv_state_read(h, &r, -1, BABE_KV_STATE_ALL, &err), BABE_KV_E_STATE);
  EXPECT_NE(std::string(err.message).find("truncated"), std::string::npos) << err.message;
  // a damaged trailer: this plugin never reaches a commit point, so the host
  // checks the trailer afterwards and reports E_STATE
  buf.back() ^= 0x01U;
  rd.at = 0;
  EXPECT_EQ(babe_kv_state_read(h, &r, -1, BABE_KV_STATE_ALL, &err), BABE_KV_E_STATE);
  EXPECT_NE(std::string(err.message).find("CRC"), std::string::npos) << err.message;
  // another sequence layout: a whole-memory state into sequence 0
  buf.back() ^= 0x01U;
  rd.at = 0;
  EXPECT_EQ(babe_kv_state_read(h, &r, 0, BABE_KV_STATE_ALL, &err), BABE_KV_E_STATE_MISMATCH);
  babe_kv_destroy(h);
}

TEST(HostFacade, Numerics) {
  const std::vector<float> x = {0.0F, -0.0F, 1.0F, -2.5F, 65504.0F, 1e-8F, 70000.0F, 0.333F};
  std::vector<uint16_t> h(x.size());
  babe_kv_fp32_to_fp16_row(x.data(), h.data(), static_cast<int64_t>(x.size()));
  for (size_t i = 0; i < x.size(); ++i) {
    EXPECT_EQ(h[i], babe::kv::fp32_to_fp16(x[i])) << i;
  }
  std::vector<float> back(x.size());
  babe_kv_fp16_to_fp32_row(h.data(), back.data(), static_cast<int64_t>(h.size()));
  EXPECT_EQ(back[2], 1.0F);
  EXPECT_TRUE(std::isinf(back[6]));
  std::vector<float> v(64);
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = std::sin(static_cast<float>(i)) * 3.0F;
  }
  std::vector<unsigned char> q(size_t{2} * 34);
  std::vector<babe::kv::block_q8_0> ref(2);
  ASSERT_EQ(babe_kv_quantize_row_q8_0(v.data(), q.data(), 64), BABE_KV_OK);
  babe::kv::quantize_row_q8_0(v.data(), ref.data(), 64);
  EXPECT_EQ(std::memcmp(q.data(), ref.data(), q.size()), 0);
  std::vector<float> dq(64);
  ASSERT_EQ(babe_kv_dequantize_row_q8_0(q.data(), dq.data(), 64), BABE_KV_OK);
  EXPECT_NEAR(dq[5], v[5], 0.02F);
  EXPECT_EQ(babe_kv_quantize_row_q8_0(v.data(), q.data(), 33), BABE_KV_E_INVALID);
}

struct log_lines {
  std::vector<std::string> lines;
};

TEST(HostFacade, LogCallbackSeesPluginLoads) {
  log_lines logs;
  babe_kv_set_log_callback(
      [](void* user, int32_t level, const char* msg) {
        static_cast<log_lines*>(user)->lines.push_back(std::to_string(level) + " " + msg);
      },
      &logs);
  {
    const registry_guard reg;
    ASSERT_EQ(babe_kv_registry_load_plugin(reg.r, BABE_KV_C_MINIMAL_PLUGIN, nullptr, nullptr),
              BABE_KV_OK);
  }
  babe_kv_set_log_callback(nullptr, nullptr);
  bool seen = false;
  for (const std::string& l : logs.lines) {
    seen = seen || l.find("c_minimal_kv") != std::string::npos;
  }
  EXPECT_TRUE(seen);
}

TEST(HostFacade, UsableFromC11) {
  std::vector<char> msg(256, '\0');
  EXPECT_EQ(babe_kv_facade_c_smoke(BABE_KV_C_MINIMAL_PLUGIN, msg.data(), msg.size()), 0)
      << msg.data();
}

}  // namespace
