// Host C facade (include/babe_kv/c/babe_kv_host.h, docs/plan.md 11.5): thin
// C wrappers over memory_registry, memory_i and memory_context_i. Every
// function catches all exceptions and reports them as a status plus an
// optional error buffer (cabi::status_from_exception); nothing throws
// through a C frame.
#include <babe_kv/abi.hpp>
#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/c/babe_kv_host.h>
#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/q8_0.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/version.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// opaque objects

struct babe_kv_registry {
  // the strings and arrays handed out by babe_kv_registry_info
  struct cached_info {
    babe::kv::factory_ptr f;
    std::vector<const char*> arch;
  };

  std::unique_ptr<babe::kv::memory_registry> reg;
  std::mutex mu;
  std::map<const babe::kv::memory_factory*, cached_info> infos;
};

struct babe_kv_handle {
  std::shared_ptr<babe::kv::memory_i> mem;
  uint32_t n_seq_max = 1;
  // what the memory was created from: the state envelope records both
  babe::kv::model_memory_spec spec;
  babe::kv::memory_params params;
};

struct babe_kv_decode {
  // declaration order matters: the context is destroyed before the batch
  // allocator it uses (contract L2), and the memory outlives both
  std::shared_ptr<babe::kv::memory_i> mem;
  babe::kv::batch_allocr balloc;
  babe::kv::memory_context_ptr ctx;
};

namespace {

using namespace babe::kv;  // NOLINT(google-build-using-namespace): implementation file

// Runs f and turns every exception into a status (and err).
template <class F>
babe_kv_status run(babe_kv_error* err, F&& f) {
  return cabi::guarded(err, std::forward<F>(f));
}

babe_kv_status fail(babe_kv_error* err, babe_kv_status st, std::string_view msg) noexcept {
  cabi::set_error(err, st, msg);
  return st;
}

template <class T>
void require(const T* p, const char* what) {
  if (p == nullptr) {
    throw error(errc::invalid_arg, std::string(what) + " is NULL");
  }
}

uint32_t to_c_kind(memory_kind k) noexcept {
  switch (k) {
    case memory_kind::attention:
      return BABE_KV_KIND_ATTENTION;
    case memory_kind::attention_swa:
      return BABE_KV_KIND_ATTENTION_SWA;
    case memory_kind::recurrent:
      return BABE_KV_KIND_RECURRENT;
    case memory_kind::hybrid:
      return BABE_KV_KIND_HYBRID;
    case memory_kind::custom:
      break;
  }
  return BABE_KV_KIND_CUSTOM;
}

memory_params params_with_impl(const babe_kv_params* params, const char* impl) {
  memory_params p = cabi::from_c(params);
  if (impl != nullptr) {
    p.impl = impl;
  }
  return p;
}

// NUL-terminated copy of s into buf[len], cut to fit.
void copy_str(char* buf, uint32_t len, std::string_view s) noexcept {
  if (buf == nullptr || len == 0) {
    return;
  }
  const size_t n = std::min<size_t>(s.size(), len - 1U);
  std::memcpy(buf, s.data(), n);
  buf[n] = '\0';
}

attn_context_i* attn_of(const babe_kv_decode* d) noexcept {
  return d != nullptr && d->ctx ? d->ctx->attn() : nullptr;
}

recr_context_i* recr_of(const babe_kv_decode* d) noexcept {
  return d != nullptr && d->ctx ? d->ctx->recr() : nullptr;
}

babe_kv_status write_span(std::span<const uint32_t> s, const uint32_t** idx, uint32_t* n) noexcept {
  if (idx == nullptr || n == nullptr) {
    return BABE_KV_E_INVALID;
  }
  *idx = s.data();
  *n = static_cast<uint32_t>(s.size());
  return BABE_KV_OK;
}

}  // namespace

// ---------------------------------------------------------------------------
// library

extern "C" {

const char* babe_kv_version(void) {
  return BABE_KV_VERSION_STRING;
}

uint32_t babe_kv_abi_version(void) {
  return (uint32_t{BABE_KV_ABI_MAJOR} << 16U) | uint32_t{BABE_KV_ABI_MINOR};
}

const char* babe_kv_status_name(babe_kv_status st) {
  // status_name returns views of string literals
  return cabi::status_name(st).data();
}

void babe_kv_set_log_callback(babe_kv_log_fn fn, void* user) {
  try {
    if (fn == nullptr) {
      static_cast<void>(set_log_callback({}));
      return;
    }
    static_cast<void>(set_log_callback([fn, user](log_level l, std::string_view msg) {
      const std::string s(msg);
      fn(user, static_cast<int32_t>(l), s.c_str());
    }));
  } catch (...) {  // NOLINT(bugprone-empty-catch): allocation failed, keep the previous sink
  }
}

// ---------------------------------------------------------------------------
// spec helpers

babe_kv_status babe_kv_spec_classify(const babe_kv_model_spec* spec, uint32_t* kind,
                                     babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(kind, "kind");
    *kind = to_c_kind(cabi::from_c(spec).classify());
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_estimate_bytes(const babe_kv_model_spec* spec, const babe_kv_params* params,
                                      uint64_t* bytes, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(bytes, "bytes");
    *bytes = cabi::from_c(spec).estimate_bytes(cabi::from_c(params));
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_required_caps(const babe_kv_model_spec* spec, const babe_kv_params* params,
                                     uint64_t* caps, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(caps, "caps");
    *caps = memory_registry::required_caps(cabi::from_c(spec), cabi::from_c(params));
    return BABE_KV_OK;
  });
}

// ---------------------------------------------------------------------------
// registry

babe_kv_status babe_kv_registry_create(babe_kv_registry** out, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(out, "out");
    auto r = std::make_unique<babe_kv_registry>();
    r->reg = memory_registry::with_builtins();
    *out = r.release();
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_registry_load_plugin(babe_kv_registry* reg, const char* path,
                                            uint32_t* n_loaded, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(reg, "registry");
    require(path, "path");
    const std::vector<std::string> names = reg->reg->load_plugin(path);
    if (n_loaded != nullptr) {
      *n_loaded = static_cast<uint32_t>(names.size());
    }
    return BABE_KV_OK;
  });
}

void babe_kv_registry_destroy(babe_kv_registry* reg) {
  delete reg;  // NOLINT(cppcoreguidelines-owning-memory): C ownership transfer
}

uint32_t babe_kv_registry_count(const babe_kv_registry* reg) {
  if (reg == nullptr) {
    return 0;
  }
  try {
    return static_cast<uint32_t>(reg->reg->list().size());
  } catch (...) {
    return 0;
  }
}

babe_kv_status babe_kv_registry_info(const babe_kv_registry* reg, uint32_t i,
                                     babe_kv_factory_info* out, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(reg, "registry");
    require(out, "out");
    const std::vector<factory_ptr> all = reg->reg->list();
    if (i >= all.size()) {
      throw error(errc::invalid_arg, "registry index " + std::to_string(i) + " out of range (" +
                                         std::to_string(all.size()) + " implementations)");
    }
    const factory_ptr& f = all[i];
    auto* self = const_cast<babe_kv_registry*>(reg);  // NOLINT: cache of a logically const object
    const std::lock_guard<std::mutex> lock(self->mu);
    auto& c = self->infos[f.get()];
    if (!c.f) {
      c.f = f;  // keeps the strings alive
      for (const std::string& a : f->arch_bindings) {
        c.arch.push_back(a.c_str());
      }
    }
    babe_kv_factory_info info{};
    info.struct_size = sizeof(info);
    info.name = f->name.c_str();
    info.version = f->version.c_str();
    info.description = f->description.c_str();
    info.origin = f->origin.c_str();
    info.state_format_id = f->state_format_id.c_str();
    info.caps = f->caps;
    info.n_arch_bindings = static_cast<uint32_t>(c.arch.size());
    info.arch_bindings = c.arch.empty() ? nullptr : c.arch.data();
    info.n_layer_kind_bindings = static_cast<uint32_t>(f->layer_kind_bindings.size());
    info.layer_kind_bindings =
        f->layer_kind_bindings.empty() ? nullptr : f->layer_kind_bindings.data();
    cabi::write_out(out, info);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_registry_select(const babe_kv_registry* reg, const babe_kv_model_spec* spec,
                                       const babe_kv_params* params, const char* impl, char* name,
                                       uint32_t name_len, char* why, uint32_t why_len,
                                       babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(reg, "registry");
    const selection sel = reg->reg->select(cabi::from_c(spec), params_with_impl(params, impl));
    copy_str(name, name_len, sel.chosen ? std::string_view(sel.chosen->name) : "");
    const std::string d = sel.describe();
    copy_str(why, why_len, d);
    if (sel.chosen) {
      return BABE_KV_OK;
    }
    return fail(err, cabi::to_status(sel.code == errc::ok ? errc::unsupported : sel.code), d);
  });
}

// ---------------------------------------------------------------------------
// memory instances

babe_kv_status babe_kv_create(const babe_kv_registry* reg, const babe_kv_model_spec* spec,
                              const babe_kv_params* params, const char* impl, babe_kv_handle** out,
                              babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(reg, "registry");
    require(out, "out");
    const memory_params p = params_with_impl(params, impl);
    auto h = std::make_unique<babe_kv_handle>();
    h->spec = cabi::from_c(spec);
    h->mem = reg->reg->create(h->spec, p);
    h->n_seq_max = p.n_seq_max;
    h->params = p;
    *out = h.release();
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_create_from_plugin(const char* path, const char* name,
                                          const babe_kv_model_spec* spec,
                                          const babe_kv_params* params, babe_kv_handle** out,
                                          babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(path, "path");
    require(out, "out");
    const auto reg = memory_registry::with_builtins();
    const std::vector<std::string> names = reg->load_plugin(path);
    std::string impl;
    if (name != nullptr) {
      // only an implementation of this library: the private registry also
      // holds the built-ins, which must not be created by this function
      if (std::find(names.begin(), names.end(), name) == names.end()) {
        throw error(errc::invalid_arg, std::string(path) + " has no implementation '" + name + "'");
      }
      impl = name;
    } else if (names.size() == 1) {
      impl = names.front();
    } else {
      throw error(errc::invalid_arg, std::string(path) + " contains " +
                                         std::to_string(names.size()) +
                                         " implementations; pass a name");
    }
    memory_params p = cabi::from_c(params);
    p.impl = impl;
    auto h = std::make_unique<babe_kv_handle>();
    h->spec = cabi::from_c(spec);
    h->mem = reg->create(h->spec, p);  // keeps the library alive
    h->n_seq_max = p.n_seq_max;
    h->params = p;
    *out = h.release();
    return BABE_KV_OK;
  });
}

void babe_kv_destroy(babe_kv_handle* h) {
  delete h;  // NOLINT(cppcoreguidelines-owning-memory): C ownership transfer
}

babe_kv_status babe_kv_info(const babe_kv_handle* h, babe_kv_memory_info* out, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    require(out, "out");
    const memory_info& mi = h->mem->info();
    babe_kv_memory_info info{};
    info.struct_size = sizeof(info);
    info.kind = to_c_kind(mi.kind);
    info.name = mi.name.c_str();
    info.version = mi.version.c_str();
    info.origin = mi.origin.c_str();
    info.state_format_id = mi.state_format_id.c_str();
    info.caps = mi.caps;
    info.n_stream = mi.n_stream;
    info.unified = mi.unified ? 1U : 0U;
    info.swa_type = static_cast<uint32_t>(mi.swa);
    info.n_swa = mi.n_swa;
    info.n_seq_max = h->n_seq_max;
    info.can_shift = h->mem->get_can_shift() ? 1U : 0U;
    cabi::write_out(out, info);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_breakdown_get(const babe_kv_handle* h, babe_kv_breakdown* out,
                                     babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    require(out, "out");
    const memory_breakdown b = h->mem->get_breakdown();
    babe_kv_breakdown c{};
    c.struct_size = sizeof(c);
    c.cells_used = b.cells_used;
    c.cells_total = b.cells_total;
    c.k_bytes = b.k_bytes;
    c.v_bytes = b.v_bytes;
    c.r_bytes = b.r_bytes;
    c.s_bytes = b.s_bytes;
    cabi::write_out(out, c);
    return BABE_KV_OK;
  });
}

// ---------------------------------------------------------------------------
// decode

babe_kv_status babe_kv_decode_begin(babe_kv_handle* h, uint32_t n_tokens, const babe_kv_pos* pos,
                                    const int32_t* n_seq_id, const babe_kv_seq_id* const* seq_id,
                                    const int8_t* output, uint32_t n_ubatch, babe_kv_decode** out,
                                    babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    require(out, "out");
    *out = nullptr;
    auto d = std::make_unique<babe_kv_decode>();
    d->mem = h->mem;
    batch_view v;
    v.n_tokens = n_tokens;
    v.pos = pos;
    v.n_seq_id = n_seq_id;
    v.seq_id = seq_id;
    v.output = output;
    d->balloc.init(v, d->mem.get(), h->n_seq_max, false);  // copies the batch
    d->ctx = d->mem->init_batch(d->balloc, n_ubatch, false);
    const memory_status st = d->ctx->get_status();
    if (st == memory_status::failed_prepare) {
      return fail(err, BABE_KV_E_NO_SLOT,
                  "init_batch: failed to find a memory slot (no room or a pending K-shift)");
    }
    if (st != memory_status::success) {
      return fail(err, BABE_KV_E_INTERNAL,
                  "init_batch returned status " + std::string(to_string(st)));
    }
    *out = d.release();
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_decode_apply(babe_kv_decode* d, babe_kv_error* err) {
  if (d == nullptr || !d->ctx) {
    return fail(err, BABE_KV_E_INVALID, "decode is NULL");
  }
  if (!d->ctx->apply()) {
    return fail(err, BABE_KV_E_INVALID, "apply refused (failed or stale context)");
  }
  return BABE_KV_OK;
}

int32_t babe_kv_decode_next(babe_kv_decode* d) {
  if (d == nullptr || !d->ctx) {
    return BABE_KV_E_INVALID;
  }
  return run(nullptr, [&] { return d->ctx->next() ? 1 : 0; });
}

void babe_kv_decode_end(babe_kv_decode* d) {
  delete d;  // NOLINT(cppcoreguidelines-owning-memory): C ownership transfer
}

babe_kv_status babe_kv_decode_ubatch(const babe_kv_decode* d, babe_kv_ubatch* out) {
  if (d == nullptr || !d->ctx || out == nullptr) {
    return BABE_KV_E_INVALID;
  }
  if (out->struct_size < BABE_KV_UBATCH_V1_0_SIZE) {
    return BABE_KV_E_ABI;
  }
  cabi::write_out(out, cabi::to_c(d->ctx->get_ubatch()));
  return BABE_KV_OK;
}

uint32_t babe_kv_decode_has_attn_layer(const babe_kv_decode* d, int32_t il) {
  const attn_context_i* a = attn_of(d);
  return a != nullptr && a->has_layer(il) ? 1U : 0U;
}

uint32_t babe_kv_decode_n_stream(const babe_kv_decode* d) {
  const attn_context_i* a = attn_of(d);
  return a != nullptr ? a->n_stream() : 0U;
}

babe_kv_status babe_kv_decode_stream_tokens(const babe_kv_decode* d, uint32_t s,
                                            const uint32_t** idx, uint32_t* n) {
  const attn_context_i* a = attn_of(d);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (s >= a->n_stream()) {
    return BABE_KV_E_INVALID;
  }
  return write_span(a->stream_tokens(s), idx, n);
}

babe_kv_status babe_kv_decode_slot_indices(const babe_kv_decode* d, uint32_t s,
                                           const uint32_t** idx, uint32_t* n) {
  const attn_context_i* a = attn_of(d);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (s >= a->n_stream()) {
    return BABE_KV_E_INVALID;
  }
  return write_span(a->slot_indices(s), idx, n);
}

uint32_t babe_kv_decode_get_n_kv(const babe_kv_decode* d, int32_t il) {
  const attn_context_i* a = attn_of(d);
  return a != nullptr ? a->get_n_kv(il) : 0U;
}

babe_kv_status babe_kv_decode_cpy_kv(babe_kv_decode* d, int32_t il, uint32_t which,
                                     const babe_kv_tensor_view* src) {
  attn_context_i* a = attn_of(d);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (which > BABE_KV_WHICH_V) {
    return BABE_KV_E_INVALID;
  }
  const tensor_view v = cabi::from_c(src);
  if (v.data == nullptr) {
    return BABE_KV_E_INVALID;
  }
  const bool ok = which == BABE_KV_WHICH_K ? a->cpy_k(il, v) : a->cpy_v(il, v);
  return ok ? BABE_KV_OK : BABE_KV_E_INVALID;
}

babe_kv_status babe_kv_decode_get_kv(const babe_kv_decode* d, int32_t il, uint32_t which,
                                     uint32_t s, babe_kv_tensor_view* out) {
  const attn_context_i* a = attn_of(d);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (which > BABE_KV_WHICH_V || out == nullptr) {
    return BABE_KV_E_INVALID;
  }
  const tensor_view v = which == BABE_KV_WHICH_K ? a->get_k(il, s) : a->get_v(il, s);
  if (v.data == nullptr) {
    return BABE_KV_E_INVALID;
  }
  cabi::write_out(out, cabi::to_c(v));
  return BABE_KV_OK;
}

babe_kv_status babe_kv_decode_set_input_kq_mask(const babe_kv_decode* d, int32_t il, uint32_t s,
                                                float* dst, uint64_t row_stride, uint32_t flags) {
  const attn_context_i* a = attn_of(d);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (!cabi::fits_size(row_stride)) {
    return BABE_KV_E_INVALID;
  }
  mask_flags mf;
  mf.causal = (flags & BABE_KV_MASK_CAUSAL) != 0U;
  mf.alibi = (flags & BABE_KV_MASK_ALIBI) != 0U;
  return a->set_input_kq_mask(il, s, dst, static_cast<size_t>(row_stride), mf) ? BABE_KV_OK
                                                                               : BABE_KV_E_INVALID;
}

uint32_t babe_kv_decode_has_recr_layer(const babe_kv_decode* d, int32_t il) {
  const recr_context_i* r = recr_of(d);
  return r != nullptr && r->has_layer(il) ? 1U : 0U;
}

babe_kv_status babe_kv_decode_recr_cell(const babe_kv_decode* d, uint32_t i_seq, int32_t* cell,
                                        int32_t* s_copy) {
  const recr_context_i* r = recr_of(d);
  if (r == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (i_seq >= r->n_seqs() || cell == nullptr) {
    return BABE_KV_E_INVALID;
  }
  *cell = r->cell(i_seq);
  if (s_copy != nullptr) {
    *s_copy = r->s_copy(i_seq);
  }
  return BABE_KV_OK;
}

babe_kv_status babe_kv_decode_get_rs(const babe_kv_decode* d, int32_t il, uint32_t which,
                                     babe_kv_tensor_view* out) {
  const recr_context_i* r = recr_of(d);
  if (r == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (which > BABE_KV_WHICH_S || out == nullptr) {
    return BABE_KV_E_INVALID;
  }
  const tensor_view v = which == BABE_KV_WHICH_R ? r->get_r(il) : r->get_s(il);
  if (v.data == nullptr) {
    return BABE_KV_E_INVALID;
  }
  cabi::write_out(out, cabi::to_c(v));
  return BABE_KV_OK;
}

// ---------------------------------------------------------------------------
// update

babe_kv_status babe_kv_update(babe_kv_handle* h, const babe_kv_shift_cb* shift, uint32_t optimize,
                              int32_t* status, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    shift_fn fn;
    if (shift != nullptr) {
      fn = cabi::make_shift_fn(shift);
    }
    const memory_context_ptr ctx = h->mem->init_update(fn ? &fn : nullptr, optimize != 0U);
    const memory_status st = ctx->get_status();
    if (status != nullptr) {
      *status = static_cast<int32_t>(st);
    }
    if (st == memory_status::success && !ctx->apply()) {
      return fail(err, BABE_KV_E_INTERNAL, "init_update: apply failed");
    }
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_update_rope(babe_kv_handle* h, uint32_t optimize, int32_t* status,
                                   babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    const shift_fn fn = rope_shift_fn(h->spec);
    const memory_context_ptr ctx = h->mem->init_update(&fn, optimize != 0U);
    const memory_status st = ctx->get_status();
    if (status != nullptr) {
      *status = static_cast<int32_t>(st);
    }
    if (st == memory_status::success && !ctx->apply()) {
      return fail(err, BABE_KV_E_INTERNAL, "init_update: apply failed");
    }
    return BABE_KV_OK;
  });
}

uint32_t babe_kv_get_can_shift(const babe_kv_handle* h) {
  if (h == nullptr) {
    return 0;
  }
  try {
    return h->mem->get_can_shift() ? 1U : 0U;
  } catch (...) {
    return 0;
  }
}

// ---------------------------------------------------------------------------
// sequences

babe_kv_status babe_kv_clear(babe_kv_handle* h, uint32_t data, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    h->mem->clear(data != 0U);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_can_seq_rm(const babe_kv_handle* h, babe_kv_seq_id seq, babe_kv_pos p0,
                                  babe_kv_pos p1, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    return h->mem->can_seq_rm(seq, p0, p1) ? BABE_KV_OK : BABE_KV_E_REFUSED;
  });
}

babe_kv_status babe_kv_seq_rm(babe_kv_handle* h, babe_kv_seq_id seq, babe_kv_pos p0, babe_kv_pos p1,
                              babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    return h->mem->seq_rm(seq, p0, p1) ? BABE_KV_OK : BABE_KV_E_REFUSED;
  });
}

babe_kv_status babe_kv_seq_cp(babe_kv_handle* h, babe_kv_seq_id src, babe_kv_seq_id dst,
                              babe_kv_pos p0, babe_kv_pos p1, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    h->mem->seq_cp(src, dst, p0, p1);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_seq_keep(babe_kv_handle* h, babe_kv_seq_id seq, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    h->mem->seq_keep(seq);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_seq_add(babe_kv_handle* h, babe_kv_seq_id seq, babe_kv_pos p0,
                               babe_kv_pos p1, babe_kv_pos shift, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    h->mem->seq_add(seq, p0, p1, shift);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_seq_div(babe_kv_handle* h, babe_kv_seq_id seq, babe_kv_pos p0,
                               babe_kv_pos p1, int32_t d, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    h->mem->seq_div(seq, p0, p1, d);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_seq_pos_range(const babe_kv_handle* h, babe_kv_seq_id seq, babe_kv_pos* pmin,
                                     babe_kv_pos* pmax, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    const pos_t lo = h->mem->seq_pos_min(seq);
    const pos_t hi = h->mem->seq_pos_max(seq);
    if (pmin != nullptr) {
      *pmin = lo;
    }
    if (pmax != nullptr) {
      *pmax = hi;
    }
    return BABE_KV_OK;
  });
}

// ---------------------------------------------------------------------------
// state and diagnostics

babe_kv_status babe_kv_state_write(const babe_kv_handle* h, const babe_kv_io* io,
                                   babe_kv_seq_id seq, uint32_t flags, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    cabi::c_io_writer w(io);
    save_state(*h->mem, h->spec, h->params, w, seq, flags);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_state_read(babe_kv_handle* h, const babe_kv_io* io, babe_kv_seq_id seq,
                                  uint32_t flags, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    cabi::c_io_reader r(io);
    load_state(*h->mem, h->spec, h->params, r, seq, flags);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_state_size(const babe_kv_handle* h, babe_kv_seq_id seq, uint32_t flags,
                                  uint64_t* out, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    require(out, "out");
    *out = saved_state_size(*h->mem, h->spec, h->params, seq, flags);
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_state_digest(const babe_kv_handle* h, uint64_t* out, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    require(out, "out");
    *out = h->mem->state_digest();
    return BABE_KV_OK;
  });
}

babe_kv_status babe_kv_check_invariants(const babe_kv_handle* h, babe_kv_error* err) {
  return run(err, [&]() -> babe_kv_status {
    require(h, "handle");
    h->mem->check_invariants();
    return BABE_KV_OK;
  });
}

void babe_kv_fp32_to_fp16_row(const float* x, uint16_t* y, int64_t n) {
  if (x != nullptr && y != nullptr && n > 0) {
    fp32_to_fp16_row(x, y, n);
  }
}

void babe_kv_fp16_to_fp32_row(const uint16_t* x, float* y, int64_t n) {
  if (x != nullptr && y != nullptr && n > 0) {
    fp16_to_fp32_row(x, y, n);
  }
}

babe_kv_status babe_kv_quantize_row_q8_0(const float* x, void* y, int64_t n) {
  if (x == nullptr || y == nullptr || n < 0 || n % qk8_0 != 0) {
    return BABE_KV_E_INVALID;
  }
  quantize_row_q8_0(x, static_cast<block_q8_0*>(y), n);
  return BABE_KV_OK;
}

babe_kv_status babe_kv_dequantize_row_q8_0(const void* x, float* y, int64_t n) {
  if (x == nullptr || y == nullptr || n < 0 || n % qk8_0 != 0) {
    return BABE_KV_E_INVALID;
  }
  dequantize_row_q8_0(static_cast<const block_q8_0*>(x), y, n);
  return BABE_KV_OK;
}

babe_kv_status babe_kv_rope_shift_rows(const babe_kv_tensor_view* k_rows, uint32_t head_dim,
                                       const babe_kv_pos* delta, uint32_t n_cells, int32_t n_rot,
                                       int32_t mode, float freq_base, float freq_scale) {
  if (k_rows == nullptr || (delta == nullptr && n_cells > 0)) {
    return BABE_KV_E_INVALID;
  }
  try {
    const tensor_view v = cabi::from_c(k_rows);
    rope_shift_rows(v, head_dim, std::span<const pos_t>(delta, n_cells),
                    rope_spec{n_rot, mode, freq_base, freq_scale});
    return BABE_KV_OK;
  } catch (const error&) {
    return BABE_KV_E_INVALID;
  } catch (...) {
    return BABE_KV_E_INTERNAL;
  }
}

}  // extern "C"
