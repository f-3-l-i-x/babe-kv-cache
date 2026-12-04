// C++ helpers around the C ABI v1 (docs/abi.md, docs/plan.md 11.2-11.4),
// shared by the host (cabi_memory, loader, C facade) and the plugin SDK
// (plugin_sdk.hpp):
//   - status <-> errc mapping and error buffers,
//   - struct_size handling (reading inputs, writing out parameters),
//   - conversions of specs, params, ubatches and tensor views,
//   - host side: babe_kv_splitter / babe_kv_io / babe_kv_shift_cb over the
//     C++ objects, with noexcept trampolines (no exception crosses the ABI),
//   - plugin side: the C callbacks back as batch_allocr::split_source,
//     io_write_i / io_read_i, shift_fn and allocator_i.
#pragma once

#include <babe_kv/allocator.hpp>
#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>
#include <babe_kv/error.hpp>
#include <babe_kv/export.h>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace babe::kv::cabi {

// ---------------------------------------------------------------------------
// status and errors

/// true if a 64-bit size or count of the ABI fits into size_t.
constexpr bool fits_size(uint64_t v) noexcept {
  if constexpr (sizeof(size_t) >= sizeof(uint64_t)) {
    static_cast<void>(v);
    return true;
  } else {
    return v <= static_cast<uint64_t>(SIZE_MAX);
  }
}

/// errc -> status (one-to-one; errc::ok -> BABE_KV_OK).
BABE_KV_EXPORT babe_kv_status to_status(errc code) noexcept;
/// status -> errc: BABE_KV_OK and positive values -> errc::ok, unknown
/// negative values -> errc::internal.
BABE_KV_EXPORT errc to_errc(babe_kv_status st) noexcept;
/// "OK", "E_INVALID", ...; "E_UNKNOWN" for other values.
BABE_KV_EXPORT std::string_view status_name(babe_kv_status st) noexcept;

/// Fills an error buffer: nothing if err == nullptr or err->struct_size does
/// not cover code and at least one message byte; the message is cut to the
/// buffer and always NUL-terminated.
BABE_KV_EXPORT void set_error(babe_kv_error* err, babe_kv_status code,
                              std::string_view msg) noexcept;

/// Call inside a catch block only: maps the active exception to a status and
/// fills err. std::bad_alloc -> E_OOM, babe::kv::error -> its code (with
/// what()), any other std::exception -> E_INTERNAL with what(), anything else
/// -> E_INTERNAL "unknown exception". Never throws.
BABE_KV_EXPORT babe_kv_status status_from_exception(babe_kv_error* err) noexcept;

/// Runs f() (returning babe_kv_status) and turns every exception into a
/// status (status_from_exception). abi::__forced_unwind (thread
/// cancellation) is rethrown, as required for unwinding to work.
template <class F>
babe_kv_status guarded(babe_kv_error* err, F&& f) noexcept(false);

// ---------------------------------------------------------------------------
// struct_size handling

/// Non-throwing variant for structs read once at setup (the host API on the
/// plugin side): copies min(p->struct_size, sizeof(T)) bytes of *p into a
/// zero-initialised out, so fields the sender does not have read as zero and
/// nothing beyond the sender's struct_size is read. out.struct_size keeps the
/// sender's value (for later field-presence checks). Returns false, with out
/// zeroed, if p == nullptr or p->struct_size < min_size.
template <class T>
[[nodiscard]] bool read_prefix(const T* p, uint32_t min_size, T& out) noexcept {
  static_assert(std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>);
  out = T{};
  if (p == nullptr || p->struct_size < min_size) {
    return false;
  }
  std::memcpy(&out, p, std::min<size_t>(p->struct_size, sizeof(T)));
  return true;
}

/// Copy of *p: reads only min(p->struct_size, sizeof(T)) bytes, the rest of
/// the result is zero (fields of a newer minor version that the sender does
/// not know). Throws error(abi) if p == nullptr or p->struct_size <
/// min_size. The result's struct_size is sizeof(T).
template <class T>
T read_struct(const T* p, uint32_t min_size, const char* what) {
  static_assert(std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>);
  if (p == nullptr) {
    throw error(errc::abi, std::string(what) + " is NULL");
  }
  const uint32_t size = p->struct_size;
  if (size < min_size) {
    throw error(errc::abi, std::string(what) + ": struct_size " + std::to_string(size) +
                               " is smaller than the v1.0 size " + std::to_string(min_size));
  }
  T out{};
  std::memcpy(&out, p, std::min<size_t>(size, sizeof(T)));
  out.struct_size = static_cast<uint32_t>(sizeof(T));
  return out;
}

/// Out-parameter rule: writes the first min(out->struct_size, sizeof(T))
/// bytes of value into *out and stores that size in out->struct_size; bytes
/// beyond it stay untouched. No-op for out == nullptr or a struct_size too
/// small to hold struct_size itself.
template <class T>
void write_out(T* out, T value) noexcept {
  static_assert(std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>);
  if (out == nullptr || out->struct_size < sizeof(uint32_t)) {
    return;
  }
  const auto n = std::min<size_t>(out->struct_size, sizeof(T));
  value.struct_size = static_cast<uint32_t>(n);
  std::memcpy(out, &value, n);
}

// ---------------------------------------------------------------------------
// conversions

BABE_KV_EXPORT babe_kv_tensor_view to_c(const tensor_view& v) noexcept;
/// A view with data == nullptr if v is NULL or too small, buffer_kind != 0
/// (rejected by a v1 host, plan 11.2 rule 9), the dtype is unknown, a
/// dimension is negative or a stride does not fit into size_t.
BABE_KV_EXPORT tensor_view from_c(const babe_kv_tensor_view* v) noexcept;

BABE_KV_EXPORT babe_kv_ubatch to_c(const ubatch& u) noexcept;
/// Spans over the arrays of *u (no copy). Throws error(abi) for a short
/// struct and error(invalid_batch) for NULL arrays or inconsistent counts.
BABE_KV_EXPORT ubatch from_c(const babe_kv_ubatch* u);

/// model_memory_spec as babe_kv_model_spec; owns the arrays it points to.
class BABE_KV_EXPORT c_model_spec {
 public:
  explicit c_model_spec(const model_memory_spec& spec);
  c_model_spec(const c_model_spec&) = delete;
  c_model_spec& operator=(const c_model_spec&) = delete;
  ~c_model_spec();
  [[nodiscard]] const babe_kv_model_spec* get() const noexcept { return &spec_; }

 private:
  std::string arch_;
  std::vector<babe_kv_layer_spec> layers_;
  babe_kv_model_spec spec_{};
};

/// memory_params as babe_kv_params (impl and alloc are not part of the ABI);
/// owns the option array and strings.
class BABE_KV_EXPORT c_params {
 public:
  explicit c_params(const memory_params& params);
  c_params(const c_params&) = delete;
  c_params& operator=(const c_params&) = delete;
  ~c_params();
  [[nodiscard]] const babe_kv_params* get() const noexcept { return &params_; }

 private:
  option_bag options_;
  std::vector<babe_kv_option> opts_;
  babe_kv_params params_{};
};

/// Throws error(abi) for a short struct, a stride below the v1.0 size or
/// NULL arrays with a non-zero count; error(invalid_arg) for an invalid
/// layer kind or swa type.
BABE_KV_EXPORT model_memory_spec from_c(const babe_kv_model_spec* spec);
/// Same rules; impl stays empty and alloc nullptr.
BABE_KV_EXPORT memory_params from_c(const babe_kv_params* params);

// ---------------------------------------------------------------------------
// host side

/// The host's services (logging into babe::kv::log, allocation through
/// default_allocator()); a static object of the process.
BABE_KV_EXPORT const babe_kv_host_api* host_api() noexcept;

/// A batch_allocr as babe_kv_splitter. Records the ubatches handed out since
/// the last split_reset, in order (ubatch_index of a plugin context refers to
/// them). Exceptions of the allocator become negative statuses.
class BABE_KV_EXPORT host_splitter {
 public:
  explicit host_splitter(batch_allocr& balloc) noexcept;
  host_splitter(const host_splitter&) = delete;
  host_splitter& operator=(const host_splitter&) = delete;
  ~host_splitter();

  [[nodiscard]] const babe_kv_splitter* get() const noexcept { return &c_; }
  [[nodiscard]] const std::vector<ubatch>& ubatches() const noexcept { return ubatches_; }
  [[nodiscard]] std::vector<ubatch> take_ubatches() noexcept { return std::move(ubatches_); }
  /// Message of the last failed callback ("" if none).
  [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

 private:
  static void tr_split_reset(void* self) noexcept;
  static int32_t tr_split_simple(void* self, uint32_t n_ubatch, babe_kv_ubatch* out) noexcept;
  static int32_t tr_split_equal(void* self, uint32_t n_ubatch, uint32_t sequential,
                                uint32_t n_keep_tail, babe_kv_ubatch* out) noexcept;
  static int32_t tr_split_seq(void* self, uint32_t n_ubatch, babe_kv_ubatch* out) noexcept;
  static uint32_t tr_n_tokens(void* self) noexcept;
  static uint32_t tr_n_used(void* self) noexcept;
  template <class F>
  int32_t split(babe_kv_ubatch* out, F&& f) noexcept;

  batch_allocr* balloc_;
  std::vector<ubatch> ubatches_;
  std::string last_error_;
  babe_kv_splitter c_{};
};

/// An io_write_i as babe_kv_io (write only; read returns E_UNSUPPORTED).
class BABE_KV_EXPORT host_io_writer {
 public:
  explicit host_io_writer(io_write_i& io) noexcept;
  host_io_writer(const host_io_writer&) = delete;
  host_io_writer& operator=(const host_io_writer&) = delete;
  ~host_io_writer();
  [[nodiscard]] const babe_kv_io* get() const noexcept { return &c_; }
  [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

 private:
  static babe_kv_status tr_write(void* user, const void* src, uint64_t n) noexcept;
  static babe_kv_status tr_read(void* user, void* dst, uint64_t n) noexcept;
  io_write_i* io_;
  std::string last_error_;
  babe_kv_io c_{};
};

/// An io_read_i as babe_kv_io (read only; write returns E_UNSUPPORTED). A
/// read of 0 bytes with dst == NULL is the commit point of state_read
/// (io_read_i::commit_point, docs/abi.md "State I/O").
class BABE_KV_EXPORT host_io_reader {
 public:
  explicit host_io_reader(io_read_i& io) noexcept;
  host_io_reader(const host_io_reader&) = delete;
  host_io_reader& operator=(const host_io_reader&) = delete;
  ~host_io_reader();
  [[nodiscard]] const babe_kv_io* get() const noexcept { return &c_; }
  [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

 private:
  static babe_kv_status tr_write(void* user, const void* src, uint64_t n) noexcept;
  static babe_kv_status tr_read(void* user, void* dst, uint64_t n) noexcept;
  io_read_i* io_;
  std::string last_error_;
  babe_kv_io c_{};
};

/// A shift_fn as babe_kv_shift_cb; `rope` is passed to the function (the
/// host's copy of the spec's RoPE parameters).
class BABE_KV_EXPORT host_shift {
 public:
  host_shift(shift_fn fn, rope_spec rope);
  host_shift(const host_shift&) = delete;
  host_shift& operator=(const host_shift&) = delete;
  ~host_shift();
  [[nodiscard]] const babe_kv_shift_cb* get() const noexcept { return &c_; }
  [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

 private:
  static babe_kv_status tr_shift_k(void* user, int32_t il, uint32_t stream,
                                   const babe_kv_tensor_view* k_rows, const babe_kv_pos* delta,
                                   uint32_t n_cells) noexcept;
  shift_fn fn_;
  rope_spec rope_;
  std::string last_error_;
  babe_kv_shift_cb c_{};
};

// ---------------------------------------------------------------------------
// plugin side

/// babe_kv_splitter as the split source of a forwarding batch_allocr. A
/// negative callback result throws error(to_errc(status)). Records the
/// ubatches handed out since the last split_reset (index_of).
class BABE_KV_EXPORT c_split_source final : public batch_allocr::split_source {
 public:
  /// Throws error(abi) for a short struct or missing callbacks.
  explicit c_split_source(const babe_kv_splitter* s);

  void split_reset() noexcept override;
  ubatch split_simple(uint32_t n_ubatch) override;
  ubatch split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail) override;
  ubatch split_seq(uint32_t n_ubatch) override;
  [[nodiscard]] uint32_t n_tokens() const noexcept override;
  [[nodiscard]] uint32_t n_used() const noexcept override;

  /// Index (since the last split_reset) of the ubatch whose arrays u uses,
  /// -1 if u did not come from this source.
  [[nodiscard]] int32_t index_of(const ubatch& u) const noexcept;
  /// pos arrays of the ubatches handed out since the last split_reset.
  [[nodiscard]] const std::vector<const pos_t*>& handed_out() const noexcept { return keys_; }

 private:
  ubatch take(int32_t rc, const babe_kv_ubatch& out, const char* what);
  babe_kv_splitter s_{};
  std::vector<const pos_t*> keys_;
};

/// babe_kv_io as io_write_i; a failing callback throws error(to_errc(status)).
class BABE_KV_EXPORT c_io_writer final : public io_write_i {
 public:
  explicit c_io_writer(const babe_kv_io* io);
  void write(const void* src, size_t n) override;
  [[nodiscard]] size_t n_bytes() const override { return n_; }

 private:
  babe_kv_io io_{};
  size_t n_ = 0;
};

/// babe_kv_io as io_read_i; a failing callback throws error(to_errc(status)).
/// Reads of 0 bytes are not forwarded; commit_point() calls read(user, NULL,
/// 0), the commit-point convention of the ABI.
class BABE_KV_EXPORT c_io_reader final : public io_read_i {
 public:
  explicit c_io_reader(const babe_kv_io* io);
  void read_to(void* dst, size_t n) override;
  void commit_point() override;
  [[nodiscard]] size_t n_bytes() const override { return n_; }

 private:
  babe_kv_io io_{};
  size_t n_ = 0;
};

/// babe_kv_shift_cb (copied) as shift_fn; a failing callback throws
/// error(to_errc(status)). Throws error(abi) for a short struct or a NULL
/// shift_k.
BABE_KV_EXPORT shift_fn make_shift_fn(const babe_kv_shift_cb* cb);

/// allocator_i over babe_kv_host_api::alloc / free (zero-filled memory);
/// falls back to default_allocator() if the host provides no allocator.
class BABE_KV_EXPORT host_allocator final : public allocator_i {
 public:
  explicit host_allocator(const babe_kv_host_api* host) noexcept;
  void* allocate(size_t bytes, size_t align) override;
  void release(void* p, size_t bytes) noexcept override;
  [[nodiscard]] bool returns_zeroed() const noexcept override { return true; }

 private:
  babe_kv_host_api host_{};
  bool has_alloc_ = false;
};

// ---------------------------------------------------------------------------

namespace detail {
/// Rethrows abi::__forced_unwind if that is the active exception.
BABE_KV_EXPORT void rethrow_if_forced_unwind();
}  // namespace detail

template <class F>
babe_kv_status guarded(babe_kv_error* err, F&& f) noexcept(false) {
  try {
    return std::forward<F>(f)();
  } catch (...) {
    detail::rethrow_if_forced_unwind();
    return status_from_exception(err);
  }
}

}  // namespace babe::kv::cabi
