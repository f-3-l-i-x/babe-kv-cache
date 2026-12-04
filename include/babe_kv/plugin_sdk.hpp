// Plugin SDK (docs/plan.md 11.4 "SDK", docs/abi.md): wraps C++ memory_i
// implementations into the C ABI v1.
//
// A plugin describes each implementation with a constexpr plugin_def and
// exports the entry point with BABE_KV_DEFINE_PLUGINS:
//
//   std::unique_ptr<babe::kv::memory_i> create_paged(const babe::kv::model_memory_spec&,
//                                                    const babe::kv::memory_params&);
//   inline constexpr babe::kv::sdk::plugin_def paged_def{
//       .name = "acme.paged_kv", .version = "1.0", .description = "paged KV cache",
//       .caps = BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | ..., .create = &create_paged};
//   BABE_KV_DEFINE_PLUGINS(babe::kv::sdk::descriptor<paged_def>())
//
// and is built with babe_kv_add_plugin() (cmake/BabeKvPlugin.cmake), which
// links babe_kv::plugin_sdk (= babe_kv_static_pic) and exports only the entry.
//
// The vtables are derived from plugin_def::caps: a pointer tied to a
// capability (plan 11.4, step 5) is set exactly when the bit is set, so the
// host's caps <-> pointer check holds by construction. Every trampoline
// catches all exceptions (std::bad_alloc -> E_OOM, babe::kv::error -> its
// code, anything else -> E_INTERNAL with what()) and rethrows only
// abi::__forced_unwind. Inputs from the host are converted with struct_size
// and stride checks (cabi::from_c). Memory of the instances comes from the
// host allocator (babe_kv_host_api::alloc) unless the host provides none.
#pragma once

#include <babe_kv/abi.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>
#include <babe_kv/error.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace babe::kv::sdk {

/// Description of one memory implementation of a plugin. All strings and
/// arrays must have static lifetime.
struct plugin_def {
  const char* name = nullptr;  // "<vendor>.<name>"
  const char* version = "";
  const char* description = "";
  uint64_t caps = 0;                      // BABE_KV_CAP_*
  const char* state_format_id = nullptr;  // nullptr = "<name>/1"
  std::span<const char* const> arch_bindings{};
  std::span<const uint32_t> layer_kind_bindings{};
  /// nullptr: everything the caps allow is supported. A false result should
  /// set *why (if why != nullptr).
  bool (*supports)(const model_memory_spec&, const memory_params&, std::string* why) = nullptr;
  /// Required. params.alloc is set to the host allocator.
  std::unique_ptr<memory_i> (*create)(const model_memory_spec&, const memory_params&) = nullptr;
};

namespace detail {

inline std::atomic<const babe_kv_host_api*> g_host{nullptr};

/// Allocator of all instances: the host's (set by the entry point) or the
/// process default (in-process use without an entry call).
inline allocator_i& instance_allocator() {
  static cabi::host_allocator alloc(g_host.load());
  return alloc;
}

struct memory_handle {
  std::unique_ptr<memory_i> impl;
};

struct mctx_handle {
  memory_context_ptr ctx;
  std::unique_ptr<cabi::c_split_source> source;  // init_batch: ubatch indices
  std::unique_ptr<batch_allocr> balloc;          // forwarding allocator over source
  std::vector<ubatch> ubatches;                  // init_ubatches: ubatch indices
  std::optional<shift_fn> shift;                 // init_update
};

inline memory_handle* mem(babe_kv_memory* m) noexcept {
  return reinterpret_cast<memory_handle*>(m);
}
inline const memory_handle* mem(const babe_kv_memory* m) noexcept {
  return reinterpret_cast<const memory_handle*>(m);
}
inline mctx_handle* ctx(babe_kv_mctx* c) noexcept {
  return reinterpret_cast<mctx_handle*>(c);
}
inline const mctx_handle* ctx(const babe_kv_mctx* c) noexcept {
  return reinterpret_cast<const mctx_handle*>(c);
}

template <class T>
void require(const T* p, const char* what) {
  if (p == nullptr) {
    throw error(errc::invalid_arg, std::string(what) + " is NULL");
  }
}

inline int32_t to_ms(memory_status s) noexcept {
  switch (s) {
    case memory_status::success:
      return BABE_KV_MS_SUCCESS;
    case memory_status::no_update:
      return BABE_KV_MS_NO_UPDATE;
    case memory_status::failed_prepare:
      return BABE_KV_MS_FAILED_PREPARE;
    case memory_status::failed_compute:
      return BABE_KV_MS_FAILED_COMPUTE;
  }
  return BABE_KV_MS_FAILED_COMPUTE;
}

// Hands a new context to the host. A context with status failed_prepare is
// reported as E_NO_SLOT without a handle (plan 11.4 error mapping).
inline babe_kv_status publish(std::unique_ptr<mctx_handle> h, babe_kv_mctx** out) {
  require(out, "out");
  if (h->ctx == nullptr) {
    throw error(errc::internal, "memory returned no context");
  }
  if (h->ctx->get_status() == memory_status::failed_prepare) {
    return BABE_KV_E_NO_SLOT;
  }
  *out = reinterpret_cast<babe_kv_mctx*>(h.release());
  return BABE_KV_OK;
}

// --- memory vtable

inline void m_destroy(babe_kv_memory* m) {
  delete mem(m);  // NOLINT(cppcoreguidelines-owning-memory)
}

inline babe_kv_status m_init_batch(babe_kv_memory* m, const babe_kv_splitter* splitter,
                                   uint32_t n_ubatch, uint32_t embd_all, babe_kv_mctx** out,
                                   babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    require(out, "out");
    *out = nullptr;
    auto h = std::make_unique<mctx_handle>();
    h->source = std::make_unique<cabi::c_split_source>(splitter);
    h->balloc = std::make_unique<batch_allocr>(*h->source);
    h->ctx = mem(m)->impl->init_batch(*h->balloc, n_ubatch, embd_all != 0);
    return publish(std::move(h), out);
  });
}

inline babe_kv_status m_clear(babe_kv_memory* m, uint32_t data, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    mem(m)->impl->clear(data != 0);
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_can_seq_rm(const babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0,
                                   babe_kv_pos p1) {
  return cabi::guarded(nullptr, [&]() -> babe_kv_status {
    return mem(m)->impl->can_seq_rm(seq, p0, p1) ? BABE_KV_OK : BABE_KV_E_REFUSED;
  });
}

inline babe_kv_status m_seq_rm(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0,
                               babe_kv_pos p1, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    return mem(m)->impl->seq_rm(seq, p0, p1) ? BABE_KV_OK : BABE_KV_E_REFUSED;
  });
}

inline babe_kv_status m_seq_keep(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    mem(m)->impl->seq_keep(seq);
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_seq_pos_range(const babe_kv_memory* m, babe_kv_seq_id seq,
                                      babe_kv_pos* pmin, babe_kv_pos* pmax) {
  return cabi::guarded(nullptr, [&]() -> babe_kv_status {
    require(pmin, "pmin");
    require(pmax, "pmax");
    const pos_t lo = mem(m)->impl->seq_pos_min(seq);
    const pos_t hi = mem(m)->impl->seq_pos_max(seq);
    *pmin = lo;
    *pmax = hi;
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_get_info(const babe_kv_memory* m, uint32_t* n_stream, uint64_t* bytes_total,
                                 uint32_t* cells_used) {
  return cabi::guarded(nullptr, [&]() -> babe_kv_status {
    const memory_i& impl = *mem(m)->impl;
    const memory_breakdown b = impl.get_breakdown();
    if (n_stream != nullptr) {
      *n_stream = impl.info().n_stream;
    }
    if (bytes_total != nullptr) {
      *bytes_total = static_cast<uint64_t>(b.k_bytes) + b.v_bytes + b.r_bytes + b.s_bytes;
    }
    if (cells_used != nullptr) {
      *cells_used = b.cells_used;
    }
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_init_ubatches(babe_kv_memory* m, const babe_kv_ubatch* ubatches, uint32_t n,
                                      babe_kv_mctx** out, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    require(out, "out");
    *out = nullptr;
    if (n > 0) {
      require(ubatches, "ubatches");
    }
    auto* comp = dynamic_cast<babe::kv::detail::composable_i*>(mem(m)->impl.get());
    if (comp == nullptr) {
      throw error(errc::unsupported, "init_ubatches: the memory is not composable");
    }
    auto h = std::make_unique<mctx_handle>();
    h->ubatches.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
      h->ubatches.push_back(cabi::from_c(&ubatches[i]));
    }
    h->ctx = comp->init_ubatches(h->ubatches);
    return publish(std::move(h), out);
  });
}

inline babe_kv_status m_seq_cp(babe_kv_memory* m, babe_kv_seq_id src, babe_kv_seq_id dst,
                               babe_kv_pos p0, babe_kv_pos p1, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    mem(m)->impl->seq_cp(src, dst, p0, p1);
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_seq_add(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0,
                                babe_kv_pos p1, babe_kv_pos shift, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    mem(m)->impl->seq_add(seq, p0, p1, shift);
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_seq_div(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0,
                                babe_kv_pos p1, int32_t d, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    mem(m)->impl->seq_div(seq, p0, p1, d);
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_init_update(babe_kv_memory* m, const babe_kv_shift_cb* shift,
                                    uint32_t optimize, babe_kv_mctx** out, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    require(out, "out");
    *out = nullptr;
    auto h = std::make_unique<mctx_handle>();
    if (shift != nullptr) {
      h->shift = cabi::make_shift_fn(shift);
    }
    h->ctx = mem(m)->impl->init_update(h->shift ? &*h->shift : nullptr, optimize != 0);
    return publish(std::move(h), out);
  });
}

inline uint32_t m_get_can_shift(const babe_kv_memory* m) {
  try {
    return mem(m)->impl->get_can_shift() ? 1U : 0U;
  } catch (...) {
    cabi::detail::rethrow_if_forced_unwind();
    return 0;
  }
}

inline babe_kv_status m_state_write(const babe_kv_memory* m, const babe_kv_io* io,
                                    babe_kv_seq_id seq, uint32_t flags, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    cabi::c_io_writer w(io);
    mem(m)->impl->state_write(w, seq, flags);
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_state_read(babe_kv_memory* m, const babe_kv_io* io, babe_kv_seq_id seq,
                                   uint32_t flags, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    cabi::c_io_reader r(io);
    mem(m)->impl->state_read(r, seq, flags);
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_init_full(babe_kv_memory* m, babe_kv_mctx** out, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    require(out, "out");
    *out = nullptr;
    auto h = std::make_unique<mctx_handle>();
    h->ctx = mem(m)->impl->init_full();
    return publish(std::move(h), out);
  });
}

inline babe_kv_status m_state_size(const babe_kv_memory* m, babe_kv_seq_id seq, uint32_t flags,
                                   uint64_t* out) {
  return cabi::guarded(nullptr, [&]() -> babe_kv_status {
    require(out, "out");
    *out = mem(m)->impl->state_size(seq, flags);
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_state_digest(const babe_kv_memory* m, uint64_t* out) {
  return cabi::guarded(nullptr, [&]() -> babe_kv_status {
    require(out, "out");
    *out = mem(m)->impl->state_digest();
    return BABE_KV_OK;
  });
}

inline babe_kv_status m_check_invariants(const babe_kv_memory* m, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    mem(m)->impl->check_invariants();
    return BABE_KV_OK;
  });
}

// --- context vtable

inline void c_destroy(babe_kv_mctx* c) {
  delete ctx(c);  // NOLINT(cppcoreguidelines-owning-memory)
}

inline int32_t c_status(const babe_kv_mctx* c) {
  try {
    return to_ms(ctx(c)->ctx->get_status());
  } catch (...) {
    cabi::detail::rethrow_if_forced_unwind();
    return BABE_KV_MS_FAILED_COMPUTE;
  }
}

inline babe_kv_status c_apply(babe_kv_mctx* c, babe_kv_error* err) {
  if (ctx(c)->ctx->apply()) {
    return BABE_KV_OK;
  }
  cabi::set_error(err, BABE_KV_E_INVALID, "apply failed");
  return BABE_KV_E_INVALID;
}

inline int32_t c_next(babe_kv_mctx* c) {
  return cabi::guarded(nullptr, [&]() -> babe_kv_status { return ctx(c)->ctx->next() ? 1 : 0; });
}

inline int32_t c_ubatch_index(const babe_kv_mctx* c) {
  try {
    const mctx_handle& h = *ctx(c);
    const ubatch& u = h.ctx->get_ubatch();
    if (u.n_tokens == 0) {
      return -1;
    }
    if (h.source) {
      return h.source->index_of(u);
    }
    for (size_t i = 0; i < h.ubatches.size(); ++i) {
      if (h.ubatches[i].pos.data() == u.pos.data()) {
        return static_cast<int32_t>(i);
      }
    }
    return -1;
  } catch (...) {
    cabi::detail::rethrow_if_forced_unwind();
    return -1;
  }
}

inline attn_context_i* attn(const babe_kv_mctx* c) noexcept {
  try {
    return const_cast<mctx_handle*>(ctx(c))->ctx->attn();  // NOLINT: attn() is non-const in C++
  } catch (...) {
    return nullptr;
  }
}

inline recr_context_i* recr(const babe_kv_mctx* c) noexcept {
  try {
    return const_cast<mctx_handle*>(ctx(c))->ctx->recr();  // NOLINT: recr() is non-const in C++
  } catch (...) {
    return nullptr;
  }
}

inline uint32_t c_has_attn_layer(const babe_kv_mctx* c, int32_t il) {
  const attn_context_i* a = attn(c);
  return a != nullptr && a->has_layer(il) ? 1U : 0U;
}

inline uint32_t c_n_stream(const babe_kv_mctx* c) {
  const attn_context_i* a = attn(c);
  return a != nullptr ? a->n_stream() : 0U;
}

inline babe_kv_status span_out(std::span<const uint32_t> s, const uint32_t** idx, uint32_t* n) {
  if (idx == nullptr || n == nullptr) {
    return BABE_KV_E_INVALID;
  }
  *idx = s.data();
  *n = static_cast<uint32_t>(s.size());
  return BABE_KV_OK;
}

inline babe_kv_status c_stream_tokens(const babe_kv_mctx* c, uint32_t s, const uint32_t** idx,
                                      uint32_t* n) {
  const attn_context_i* a = attn(c);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  return span_out(a->stream_tokens(s), idx, n);
}

inline babe_kv_status c_slot_indices(const babe_kv_mctx* c, uint32_t s, const uint32_t** idx,
                                     uint32_t* n) {
  const attn_context_i* a = attn(c);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  return span_out(a->slot_indices(s), idx, n);
}

inline uint32_t c_get_n_kv(const babe_kv_mctx* c, int32_t il) {
  const attn_context_i* a = attn(c);
  return a != nullptr ? a->get_n_kv(il) : 0U;
}

inline babe_kv_status c_cpy_kv(babe_kv_mctx* c, int32_t il, uint32_t which,
                               const babe_kv_tensor_view* src) {
  attn_context_i* a = attn(c);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  const tensor_view v = cabi::from_c(src);
  if (v.data == nullptr || which > BABE_KV_WHICH_V) {
    return BABE_KV_E_INVALID;
  }
  const bool ok = which == BABE_KV_WHICH_K ? a->cpy_k(il, v) : a->cpy_v(il, v);
  return ok ? BABE_KV_OK : BABE_KV_E_INVALID;
}

inline babe_kv_status c_get_kv(const babe_kv_mctx* c, int32_t il, uint32_t which, uint32_t s,
                               babe_kv_tensor_view* out) {
  const attn_context_i* a = attn(c);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (out == nullptr || which > BABE_KV_WHICH_V) {
    return BABE_KV_E_INVALID;
  }
  const tensor_view v = which == BABE_KV_WHICH_K ? a->get_k(il, s) : a->get_v(il, s);
  if (v.data == nullptr) {
    return BABE_KV_E_INVALID;
  }
  cabi::write_out(out, cabi::to_c(v));
  return BABE_KV_OK;
}

inline babe_kv_status c_set_input_kq_mask(const babe_kv_mctx* c, int32_t il, uint32_t s, float* dst,
                                          uint64_t row_stride, uint32_t flags) {
  const attn_context_i* a = attn(c);
  if (a == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (!cabi::fits_size(row_stride)) {
    return BABE_KV_E_INVALID;
  }
  mask_flags mf;
  mf.causal = (flags & BABE_KV_MASK_CAUSAL) != 0;
  mf.alibi = (flags & BABE_KV_MASK_ALIBI) != 0;
  return a->set_input_kq_mask(il, s, dst, static_cast<size_t>(row_stride), mf) ? BABE_KV_OK
                                                                               : BABE_KV_E_INVALID;
}

inline uint32_t c_has_recr_layer(const babe_kv_mctx* c, int32_t il) {
  const recr_context_i* r = recr(c);
  return r != nullptr && r->has_layer(il) ? 1U : 0U;
}

inline babe_kv_status c_recr_cell(const babe_kv_mctx* c, uint32_t i_seq, int32_t* cell,
                                  int32_t* s_copy) {
  const recr_context_i* r = recr(c);
  if (r == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (i_seq >= r->n_seqs()) {
    return BABE_KV_E_INVALID;
  }
  if (cell != nullptr) {
    *cell = r->cell(i_seq);
  }
  if (s_copy != nullptr) {
    *s_copy = r->s_copy(i_seq);
  }
  return BABE_KV_OK;
}

inline babe_kv_status c_get_rs(const babe_kv_mctx* c, int32_t il, uint32_t which,
                               babe_kv_tensor_view* out) {
  const recr_context_i* r = recr(c);
  if (r == nullptr) {
    return BABE_KV_E_UNSUPPORTED;
  }
  if (out == nullptr || which > BABE_KV_WHICH_S) {
    return BABE_KV_E_INVALID;
  }
  const tensor_view v = which == BABE_KV_WHICH_R ? r->get_r(il) : r->get_s(il);
  if (v.data == nullptr) {
    return BABE_KV_E_INVALID;
  }
  cabi::write_out(out, cabi::to_c(v));
  return BABE_KV_OK;
}

// --- descriptor

constexpr bool has(uint64_t caps, uint64_t bit) noexcept {
  return (caps & bit) != 0;
}

template <uint64_t Caps>
inline constexpr babe_kv_memory_vtbl memory_vtbl_v = {
    sizeof(babe_kv_memory_vtbl),
    0,
    &m_destroy,
    &m_init_batch,
    &m_clear,
    &m_can_seq_rm,
    &m_seq_rm,
    &m_seq_keep,
    &m_seq_pos_range,
    &m_get_info,
    has(Caps, BABE_KV_CAP_COMPOSABLE) ? &m_init_ubatches : nullptr,
    has(Caps, BABE_KV_CAP_SEQ_CP) ? &m_seq_cp : nullptr,
    has(Caps, BABE_KV_CAP_SEQ_ADD) ? &m_seq_add : nullptr,
    has(Caps, BABE_KV_CAP_SEQ_ADD) ? &m_seq_div : nullptr,
    has(Caps, BABE_KV_CAP_SHIFT) ? &m_init_update : nullptr,
    has(Caps, BABE_KV_CAP_SHIFT) ? &m_get_can_shift : nullptr,
    has(Caps, BABE_KV_CAP_STATE_IO) ? &m_state_write : nullptr,
    has(Caps, BABE_KV_CAP_STATE_IO) ? &m_state_read : nullptr,
    &m_init_full,
    has(Caps, BABE_KV_CAP_STATE_IO) ? &m_state_size : nullptr,
    &m_state_digest,
    &m_check_invariants,
};

constexpr uint64_t k_attn_caps = BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_ATTN_SWA;

template <uint64_t Caps>
inline constexpr babe_kv_mctx_vtbl mctx_vtbl_v = {
    sizeof(babe_kv_mctx_vtbl),
    0,
    &c_destroy,
    &c_status,
    &c_apply,
    &c_next,
    &c_ubatch_index,
    has(Caps, k_attn_caps) ? &c_has_attn_layer : nullptr,
    has(Caps, k_attn_caps) ? &c_n_stream : nullptr,
    has(Caps, k_attn_caps) ? &c_stream_tokens : nullptr,
    has(Caps, k_attn_caps) ? &c_slot_indices : nullptr,
    has(Caps, k_attn_caps) ? &c_get_n_kv : nullptr,
    has(Caps, k_attn_caps) ? &c_cpy_kv : nullptr,
    has(Caps, k_attn_caps) ? &c_get_kv : nullptr,
    has(Caps, k_attn_caps) ? &c_set_input_kq_mask : nullptr,
    has(Caps, BABE_KV_CAP_RECURRENT) ? &c_has_recr_layer : nullptr,
    has(Caps, BABE_KV_CAP_RECURRENT) ? &c_recr_cell : nullptr,
    has(Caps, BABE_KV_CAP_RECURRENT) ? &c_get_rs : nullptr,
};

inline void write_why(char* why, uint32_t why_len, std::string_view msg) noexcept {
  if (why == nullptr || why_len == 0) {
    return;
  }
  const size_t n = std::min<size_t>(why_len - 1, msg.size());
  std::memcpy(why, msg.data(), n);
  why[n] = '\0';
}

template <const plugin_def& Def>
int32_t supports_tr(const babe_kv_model_spec* spec, const babe_kv_params* params, char* why,
                    uint32_t why_len) {
  try {
    const model_memory_spec s = cabi::from_c(spec);
    const memory_params p = cabi::from_c(params);
    if (Def.supports == nullptr) {
      return 1;
    }
    std::string reason;
    if (Def.supports(s, p, &reason)) {
      return 1;
    }
    write_why(why, why_len, reason);
    return 0;
  } catch (const std::exception& e) {
    write_why(why, why_len, e.what());
    return 0;
  } catch (...) {
    cabi::detail::rethrow_if_forced_unwind();
    write_why(why, why_len, "unknown exception");
    return 0;
  }
}

template <const plugin_def& Def>
babe_kv_status create_tr(const babe_kv_model_spec* spec, const babe_kv_params* params,
                         babe_kv_memory** out, babe_kv_error* err) {
  return cabi::guarded(err, [&]() -> babe_kv_status {
    require(out, "out");
    *out = nullptr;
    if (Def.create == nullptr) {
      throw error(errc::internal, "plugin_def::create is not set");
    }
    const model_memory_spec s = cabi::from_c(spec);
    memory_params p = cabi::from_c(params);
    p.alloc = &instance_allocator();
    auto h = std::make_unique<memory_handle>();
    h->impl = Def.create(s, p);
    if (h->impl == nullptr) {
      throw error(errc::internal, "plugin_def::create returned nullptr");
    }
    *out = reinterpret_cast<babe_kv_memory*>(h.release());
    return BABE_KV_OK;
  });
}

template <const plugin_def& Def>
inline constexpr babe_kv_plugin plugin_v = {
    sizeof(babe_kv_plugin),
    BABE_KV_ABI_MAJOR,
    BABE_KV_ABI_MINOR,
    0,
    Def.name,
    Def.version,
    Def.description,
    Def.caps,
    Def.state_format_id,
    Def.arch_bindings.data(),
    static_cast<uint32_t>(Def.arch_bindings.size()),
    static_cast<uint32_t>(Def.layer_kind_bindings.size()),
    Def.layer_kind_bindings.data(),
    &supports_tr<Def>,
    &create_tr<Def>,
    &memory_vtbl_v<Def.caps>,
    &mctx_vtbl_v<Def.caps>,
    nullptr,
};

inline const babe_kv_plugin* const* entry(const babe_kv_host_api* host, uint32_t* n,
                                          const babe_kv_plugin* const* list,
                                          size_t count) noexcept {
  if (host != nullptr && host->struct_size >= BABE_KV_HOST_API_V1_0_SIZE) {
    g_host.store(host);
  }
  if (n == nullptr) {
    return nullptr;
  }
  *n = static_cast<uint32_t>(count);
  return list;
}

}  // namespace detail

/// Descriptor of the implementation `Def` (static storage). Also the
/// in-process ABI path: make_plugin_factory(descriptor<Def>(), ...) runs a
/// memory through the C ABI without dlopen (plan 11.4 "as_c_vtable").
template <const plugin_def& Def>
const babe_kv_plugin* descriptor() noexcept {
  return &detail::plugin_v<Def>;
}

/// Vtables of an implementation with the capabilities Caps.
template <uint64_t Caps>
const babe_kv_memory_vtbl* make_memory_vtbl() noexcept {
  return &detail::memory_vtbl_v<Caps>;
}
template <uint64_t Caps>
const babe_kv_mctx_vtbl* make_mctx_vtbl() noexcept {
  return &detail::mctx_vtbl_v<Caps>;
}

/// Host services passed to the entry point (nullptr before the entry ran or
/// in-process).
inline const babe_kv_host_api* host() noexcept {
  return detail::g_host.load();
}

/// Logs through the host (babe_kv_host_api::log); without a host, through
/// babe::kv::log of the plugin's own copy of the library.
inline void log(log_level level, std::string_view msg) noexcept {
  const babe_kv_host_api* h = host();
  if (h != nullptr && h->log != nullptr) {
    try {
      const std::string s(msg);
      h->log(h->log_user, static_cast<int32_t>(level), s.c_str());
    } catch (...) {  // NOLINT(bugprone-empty-catch): logging must not fail the caller
    }
    return;
  }
  babe::kv::log(level, msg);
}

}  // namespace babe::kv::sdk

/// Defines the entry point babe_kv_plugin_entry_v1 returning the given
/// descriptors (const babe_kv_plugin* expressions, e.g.
/// babe::kv::sdk::descriptor<def>()).
#define BABE_KV_DEFINE_PLUGINS(...)                                                                \
  extern "C" BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(           \
      const babe_kv_host_api* host, uint32_t* n) {                                                 \
    static const babe_kv_plugin* const babe_kv_sdk_list[] = {__VA_ARGS__};                         \
    return ::babe::kv::sdk::detail::entry(host, n, babe_kv_sdk_list,                               \
                                          sizeof(babe_kv_sdk_list) / sizeof(babe_kv_sdk_list[0])); \
  }
