// C++ helpers around the C ABI v1 (include/babe_kv/abi.hpp).
#include <babe_kv/abi.hpp>
#include <babe_kv/allocator.hpp>
#include <babe_kv/log.hpp>

#include <cxxabi.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <utility>

namespace babe::kv::cabi {

// ---------------------------------------------------------------------------
// status and errors

babe_kv_status to_status(errc code) noexcept {
  switch (code) {
    case errc::ok:
      return BABE_KV_OK;
    case errc::invalid_arg:
      return BABE_KV_E_INVALID;
    case errc::invalid_batch:
      return BABE_KV_E_INVALID_BATCH;
    case errc::no_slot:
      return BABE_KV_E_NO_SLOT;
    case errc::unsupported:
      return BABE_KV_E_UNSUPPORTED;
    case errc::refused:
      return BABE_KV_E_REFUSED;
    case errc::pending_update:
      return BABE_KV_E_PENDING;
    case errc::state_format:
      return BABE_KV_E_STATE;
    case errc::state_mismatch:
      return BABE_KV_E_STATE_MISMATCH;
    case errc::io:
      return BABE_KV_E_IO;
    case errc::oom:
      return BABE_KV_E_OOM;
    case errc::abi:
      return BABE_KV_E_ABI;
    case errc::internal:
      return BABE_KV_E_INTERNAL;
  }
  return BABE_KV_E_INTERNAL;
}

errc to_errc(babe_kv_status st) noexcept {
  if (st >= 0) {
    return errc::ok;
  }
  switch (st) {
    case BABE_KV_E_INVALID:
      return errc::invalid_arg;
    case BABE_KV_E_NO_SLOT:
      return errc::no_slot;
    case BABE_KV_E_UNSUPPORTED:
      return errc::unsupported;
    case BABE_KV_E_REFUSED:
      return errc::refused;
    case BABE_KV_E_OOM:
      return errc::oom;
    case BABE_KV_E_STATE:
      return errc::state_format;
    case BABE_KV_E_ABI:
      return errc::abi;
    case BABE_KV_E_INTERNAL:
      return errc::internal;
    case BABE_KV_E_PENDING:
      return errc::pending_update;
    case BABE_KV_E_IO:
      return errc::io;
    case BABE_KV_E_INVALID_BATCH:
      return errc::invalid_batch;
    case BABE_KV_E_STATE_MISMATCH:
      return errc::state_mismatch;
    default:
      return errc::internal;
  }
}

std::string_view status_name(babe_kv_status st) noexcept {
  switch (st) {
    case BABE_KV_OK:
      return "OK";
    case BABE_KV_E_INVALID:
      return "E_INVALID";
    case BABE_KV_E_NO_SLOT:
      return "E_NO_SLOT";
    case BABE_KV_E_UNSUPPORTED:
      return "E_UNSUPPORTED";
    case BABE_KV_E_REFUSED:
      return "E_REFUSED";
    case BABE_KV_E_OOM:
      return "E_OOM";
    case BABE_KV_E_STATE:
      return "E_STATE";
    case BABE_KV_E_ABI:
      return "E_ABI";
    case BABE_KV_E_INTERNAL:
      return "E_INTERNAL";
    case BABE_KV_E_PENDING:
      return "E_PENDING";
    case BABE_KV_E_IO:
      return "E_IO";
    case BABE_KV_E_INVALID_BATCH:
      return "E_INVALID_BATCH";
    case BABE_KV_E_STATE_MISMATCH:
      return "E_STATE_MISMATCH";
    default:
      return "E_UNKNOWN";
  }
}

void set_error(babe_kv_error* err, babe_kv_status code, std::string_view msg) noexcept {
  constexpr size_t msg_off = offsetof(babe_kv_error, message);
  if (err == nullptr || err->struct_size <= msg_off) {
    return;
  }
  err->code = code;
  const size_t cap = std::min<size_t>(err->struct_size - msg_off, sizeof(err->message));
  const size_t n = std::min(cap - 1, msg.size());
  std::memcpy(err->message, msg.data(), n);
  err->message[n] = '\0';
}

babe_kv_status status_from_exception(babe_kv_error* err) noexcept {
  babe_kv_status st = BABE_KV_E_INTERNAL;
  try {
    throw;
  } catch (const std::bad_alloc& e) {
    st = BABE_KV_E_OOM;
    set_error(err, st, e.what());
  } catch (const error& e) {
    st = to_status(e.code());
    if (st == BABE_KV_OK) {
      st = BABE_KV_E_INTERNAL;  // error(ok) is a bug of the thrower
    }
    set_error(err, st, e.what());
  } catch (const std::exception& e) {
    set_error(err, st, e.what());
  } catch (...) {
    set_error(err, st, "unknown exception");
  }
  return st;
}

namespace detail {
void rethrow_if_forced_unwind() {
  try {
    throw;
  } catch (::abi::__forced_unwind&) {
    throw;
  } catch (...) {  // NOLINT(bugprone-empty-catch): every other exception is mapped by the caller
  }
}
}  // namespace detail

// ---------------------------------------------------------------------------
// conversions

babe_kv_tensor_view to_c(const tensor_view& v) noexcept {
  babe_kv_tensor_view c{};
  c.struct_size = sizeof(c);
  c.dtype = static_cast<uint32_t>(v.type);
  c.buffer_kind = 0;
  c.data = v.data;
  for (size_t i = 0; i < 4; ++i) {
    c.ne[i] = v.ne[i];
    c.nb[i] = v.nb[i];
  }
  return c;
}

tensor_view from_c(const babe_kv_tensor_view* v) noexcept {
  tensor_view out;
  if (v == nullptr || v->struct_size < BABE_KV_TENSOR_VIEW_V1_0_SIZE || v->buffer_kind != 0 ||
      !is_valid(static_cast<dtype>(v->dtype))) {
    return out;
  }
  for (size_t i = 0; i < 4; ++i) {
    if (v->ne[i] < 0 || !fits_size(v->nb[i])) {
      return out;
    }
  }
  out.type = static_cast<dtype>(v->dtype);
  for (size_t i = 0; i < 4; ++i) {
    out.ne[i] = v->ne[i];
    out.nb[i] = static_cast<size_t>(v->nb[i]);
  }
  out.data = v->data;
  return out;
}

babe_kv_ubatch to_c(const ubatch& u) noexcept {
  babe_kv_ubatch c{};
  c.struct_size = sizeof(c);
  c.n_tokens = u.n_tokens;
  c.n_seq_tokens = u.n_seq_tokens;
  c.n_seqs = u.n_seqs;
  c.n_seqs_unq = u.n_seqs_unq;
  c.equal_seqs = u.equal_seqs ? 1U : 0U;
  c.n_seq_idx = static_cast<uint32_t>(u.seq_idx.size());
  c.pos = u.pos.data();
  c.n_seq_id = u.n_seq_id.data();
  c.seq_id = u.seq_id.data();
  c.seq_id_unq = u.seq_id_unq.data();
  c.seq_idx = u.seq_idx.data();
  c.output = u.output.data();
  c.batch_idx = u.batch_idx.data();
  return c;
}

ubatch from_c(const babe_kv_ubatch* p) {
  const babe_kv_ubatch c = read_struct(p, BABE_KV_UBATCH_V1_0_SIZE, "babe_kv_ubatch");
  const auto bad = [](const char* what) {
    throw error(errc::invalid_batch, std::string("babe_kv_ubatch: ") + what);
  };
  if (c.n_tokens > 0 && (c.pos == nullptr || c.n_seq_id == nullptr || c.seq_id == nullptr ||
                         c.output == nullptr || c.batch_idx == nullptr)) {
    bad("NULL token array");
  }
  if (c.n_seqs_unq > 0 && c.seq_id_unq == nullptr) {
    bad("NULL seq_id_unq");
  }
  if (c.n_seq_idx > 0 && c.seq_idx == nullptr) {
    bad("NULL seq_idx");
  }
  if (c.n_tokens > 0 && c.n_seq_idx != BABE_KV_MAX_SEQ) {
    bad("n_seq_idx must be BABE_KV_MAX_SEQ");
  }
  if (static_cast<uint64_t>(c.n_seq_tokens) * c.n_seqs != c.n_tokens) {
    bad("n_tokens != n_seq_tokens * n_seqs");
  }
  if (c.n_seqs_unq > static_cast<uint32_t>(BABE_KV_MAX_SEQ)) {
    bad("n_seqs_unq > BABE_KV_MAX_SEQ");
  }
  ubatch u;
  u.n_tokens = c.n_tokens;
  u.n_seq_tokens = c.n_seq_tokens;
  u.n_seqs = c.n_seqs;
  u.n_seqs_unq = c.n_seqs_unq;
  u.equal_seqs = c.equal_seqs != 0;
  if (c.n_tokens > 0) {
    u.pos = {c.pos, c.n_tokens};
    u.n_seq_id = {c.n_seq_id, c.n_tokens};
    u.seq_id = {c.seq_id, c.n_tokens};
    u.output = {c.output, c.n_tokens};
    u.batch_idx = {c.batch_idx, c.n_tokens};
  }
  if (c.n_seqs_unq > 0) {
    u.seq_id_unq = {c.seq_id_unq, c.n_seqs_unq};
  }
  if (c.n_seq_idx > 0) {
    u.seq_idx = {c.seq_idx, c.n_seq_idx};
  }
  return u;
}

c_model_spec::c_model_spec(const model_memory_spec& spec) : arch_(spec.arch) {
  layers_.reserve(spec.layers.size());
  for (const layer_spec& l : spec.layers) {
    babe_kv_layer_spec c{};
    c.struct_size = sizeof(c);
    c.kind = static_cast<uint32_t>(l.kind);
    c.n_head_kv = l.n_head_kv;
    c.head_dim_k = l.head_dim_k;
    c.head_dim_v = l.head_dim_v;
    c.n_embd_r = l.n_embd_r;
    c.n_embd_s = l.n_embd_s;
    c.kv_reuse_from = l.kv_reuse_from;
    layers_.push_back(c);
  }
  spec_.struct_size = sizeof(spec_);
  spec_.arch = arch_.c_str();
  spec_.n_layer = static_cast<uint32_t>(layers_.size());
  spec_.layer_spec_size = sizeof(babe_kv_layer_spec);
  spec_.layers = layers_.empty() ? nullptr : layers_.data();
  spec_.swa_type = static_cast<uint32_t>(spec.swa);
  spec_.n_swa = spec.n_swa;
  spec_.n_pos_per_token = spec.n_pos_per_token;
  spec_.flags = (spec.causal ? BABE_KV_MODEL_CAUSAL : 0U) |
                (spec.alibi ? BABE_KV_MODEL_ALIBI : 0U) | (spec.rope ? BABE_KV_MODEL_HAS_ROPE : 0U);
  if (spec.rope) {
    spec_.rope_n_rot = spec.rope->n_rot;
    spec_.rope_mode = spec.rope->mode;
    spec_.rope_freq_base = spec.rope->freq_base;
    spec_.rope_freq_scale = spec.rope->freq_scale;
  }
  spec_.fingerprint = spec.fingerprint();
}

c_model_spec::~c_model_spec() = default;

c_params::c_params(const memory_params& params) : options_(params.options) {
  opts_.reserve(options_.size());
  for (const auto& [key, value] : options_) {
    babe_kv_option o{};
    o.struct_size = sizeof(o);
    o.key = key.c_str();
    o.value = value.c_str();
    opts_.push_back(o);
  }
  params_.struct_size = sizeof(params_);
  params_.kv_size = params.kv_size;
  params_.n_seq_max = params.n_seq_max;
  params_.n_ubatch = params.n_ubatch;
  params_.type_k = static_cast<uint32_t>(params.type_k);
  params_.type_v = static_cast<uint32_t>(params.type_v);
  params_.flags = (params.unified ? BABE_KV_PARAM_UNIFIED : 0U) |
                  (params.v_trans ? BABE_KV_PARAM_V_TRANS : 0U) |
                  (params.swa_full ? BABE_KV_PARAM_SWA_FULL : 0U) |
                  (params.require_contiguous ? BABE_KV_PARAM_REQUIRE_CONTIG : 0U);
  params_.n_kv_pad = params.n_kv_pad;
  params_.rs_size = params.rs_size;
  params_.n_options = static_cast<uint32_t>(opts_.size());
  params_.option_size = sizeof(babe_kv_option);
  params_.options = opts_.empty() ? nullptr : opts_.data();
}

c_params::~c_params() = default;

model_memory_spec from_c(const babe_kv_model_spec* p) {
  const babe_kv_model_spec c = read_struct(p, BABE_KV_MODEL_SPEC_V1_0_SIZE, "babe_kv_model_spec");
  if (c.n_layer > 0 && c.layers == nullptr) {
    throw error(errc::abi, "babe_kv_model_spec: layers is NULL");
  }
  if (c.n_layer > 0 && c.layer_spec_size < BABE_KV_LAYER_SPEC_V1_0_SIZE) {
    throw error(errc::abi, "babe_kv_model_spec: layer_spec_size " +
                               std::to_string(c.layer_spec_size) + " is below the v1.0 size");
  }
  model_memory_spec s;
  s.arch = c.arch != nullptr ? c.arch : "";
  s.layers.reserve(c.n_layer);
  const auto* base = reinterpret_cast<const unsigned char*>(c.layers);
  for (uint32_t i = 0; i < c.n_layer; ++i) {
    const auto* lp = reinterpret_cast<const babe_kv_layer_spec*>(base + static_cast<size_t>(i) *
                                                                            c.layer_spec_size);
    babe_kv_layer_spec l{};
    std::memcpy(&l, lp, std::min<size_t>(c.layer_spec_size, sizeof(l)));
    layer_spec ls;
    ls.kind = static_cast<layer_kind>(l.kind);
    if (!is_valid(ls.kind)) {
      throw error(errc::invalid_arg,
                  "babe_kv_model_spec: layer " + std::to_string(i) + " has an invalid kind");
    }
    ls.n_head_kv = l.n_head_kv;
    ls.head_dim_k = l.head_dim_k;
    ls.head_dim_v = l.head_dim_v;
    ls.n_embd_r = l.n_embd_r;
    ls.n_embd_s = l.n_embd_s;
    ls.kv_reuse_from = l.kv_reuse_from;
    s.layers.push_back(ls);
  }
  s.swa = static_cast<swa_type>(c.swa_type);
  if (!is_valid(s.swa)) {
    throw error(errc::invalid_arg, "babe_kv_model_spec: invalid swa_type");
  }
  s.n_swa = c.n_swa;
  s.n_pos_per_token = c.n_pos_per_token;
  s.causal = (c.flags & BABE_KV_MODEL_CAUSAL) != 0;
  s.alibi = (c.flags & BABE_KV_MODEL_ALIBI) != 0;
  if ((c.flags & BABE_KV_MODEL_HAS_ROPE) != 0) {
    s.rope = rope_spec{c.rope_n_rot, c.rope_mode, c.rope_freq_base, c.rope_freq_scale};
  }
  return s;
}

memory_params from_c(const babe_kv_params* p) {
  const babe_kv_params c = read_struct(p, BABE_KV_PARAMS_V1_0_SIZE, "babe_kv_params");
  if (c.n_options > 0 && c.options == nullptr) {
    throw error(errc::abi, "babe_kv_params: options is NULL");
  }
  if (c.n_options > 0 && c.option_size < BABE_KV_OPTION_V1_0_SIZE) {
    throw error(errc::abi, "babe_kv_params: option_size " + std::to_string(c.option_size) +
                               " is below the v1.0 size");
  }
  memory_params m;
  m.kv_size = c.kv_size;
  m.n_seq_max = c.n_seq_max;
  m.n_ubatch = c.n_ubatch;
  m.type_k = static_cast<dtype>(c.type_k);
  m.type_v = static_cast<dtype>(c.type_v);
  m.unified = (c.flags & BABE_KV_PARAM_UNIFIED) != 0;
  m.v_trans = (c.flags & BABE_KV_PARAM_V_TRANS) != 0;
  m.swa_full = (c.flags & BABE_KV_PARAM_SWA_FULL) != 0;
  m.require_contiguous = (c.flags & BABE_KV_PARAM_REQUIRE_CONTIG) != 0;
  m.n_kv_pad = c.n_kv_pad;
  m.rs_size = c.rs_size;
  const auto* base = reinterpret_cast<const unsigned char*>(c.options);
  for (uint32_t i = 0; i < c.n_options; ++i) {
    babe_kv_option o{};
    std::memcpy(&o, base + static_cast<size_t>(i) * c.option_size,
                std::min<size_t>(c.option_size, sizeof(o)));
    if (o.key == nullptr || o.value == nullptr) {
      throw error(errc::abi, "babe_kv_params: option " + std::to_string(i) + " has a NULL string");
    }
    m.options[o.key] = o.value;
  }
  return m;
}

// ---------------------------------------------------------------------------
// host side

namespace {

void host_log(void* /*user*/, int32_t level, const char* msg) noexcept {
  if (msg == nullptr) {
    return;
  }
  const int32_t l = std::clamp<int32_t>(level, BABE_KV_LOG_DEBUG, BABE_KV_LOG_ERROR);
  log(static_cast<log_level>(l), std::string_view(msg));
}

void* host_alloc(void* /*user*/, uint64_t bytes, uint64_t align) noexcept {
  try {
    // the alignment comes from a plugin: reject what the allocator cannot
    // honour before any size arithmetic (a NULL, never an abort)
    if (!fits_size(bytes) || !fits_size(align) || align > max_alignment ||
        (align & (align - 1)) != 0) {
      return nullptr;
    }
    return default_allocator().allocate(static_cast<size_t>(bytes), static_cast<size_t>(align));
  } catch (...) {
    detail::rethrow_if_forced_unwind();
    return nullptr;
  }
}

void host_free(void* /*user*/, void* p, uint64_t bytes) noexcept {
  if (p != nullptr) {
    default_allocator().release(p, static_cast<size_t>(bytes));
  }
}

constexpr babe_kv_host_api k_host_api = {
    sizeof(babe_kv_host_api),
    BABE_KV_ABI_MAJOR,
    BABE_KV_ABI_MINOR,
    0,
    &host_log,
    nullptr,
    &host_alloc,
    &host_free,
    nullptr,
};

// Runs f inside a callback trampoline: exceptions become a status and the
// message is kept in last_error.
template <class F>
babe_kv_status callback(std::string& last_error, F&& f) noexcept {
  try {
    return std::forward<F>(f)();
  } catch (...) {
    detail::rethrow_if_forced_unwind();
    babe_kv_error err{};
    err.struct_size = sizeof(err);
    const babe_kv_status st = status_from_exception(&err);
    try {
      last_error = err.message;
    } catch (...) {  // NOLINT(bugprone-empty-catch): keep the status if the copy fails
    }
    return st;
  }
}

}  // namespace

const babe_kv_host_api* host_api() noexcept {
  return &k_host_api;
}

host_splitter::host_splitter(batch_allocr& balloc) noexcept : balloc_(&balloc) {
  c_.struct_size = sizeof(c_);
  c_.self = this;
  c_.split_reset = &tr_split_reset;
  c_.split_simple = &tr_split_simple;
  c_.split_equal = &tr_split_equal;
  c_.split_seq = &tr_split_seq;
  c_.n_tokens = &tr_n_tokens;
  c_.n_used = &tr_n_used;
}

host_splitter::~host_splitter() = default;

template <class F>
int32_t host_splitter::split(babe_kv_ubatch* out, F&& f) noexcept {
  return callback(last_error_, [&]() -> babe_kv_status {
    if (out == nullptr) {
      throw error(errc::invalid_arg, "splitter: out is NULL");
    }
    const ubatch u = std::forward<F>(f)();
    if (u.n_tokens == 0) {
      return 0;
    }
    ubatches_.push_back(u);
    write_out(out, to_c(u));
    return 1;
  });
}

void host_splitter::tr_split_reset(void* self) noexcept {
  auto* s = static_cast<host_splitter*>(self);
  s->balloc_->split_reset();
  s->ubatches_.clear();
}

int32_t host_splitter::tr_split_simple(void* self, uint32_t n_ubatch,
                                       babe_kv_ubatch* out) noexcept {
  auto* s = static_cast<host_splitter*>(self);
  return s->split(out, [&] { return s->balloc_->split_simple(n_ubatch); });
}

int32_t host_splitter::tr_split_equal(void* self, uint32_t n_ubatch, uint32_t sequential,
                                      uint32_t n_keep_tail, babe_kv_ubatch* out) noexcept {
  auto* s = static_cast<host_splitter*>(self);
  return s->split(out,
                  [&] { return s->balloc_->split_equal(n_ubatch, sequential != 0, n_keep_tail); });
}

int32_t host_splitter::tr_split_seq(void* self, uint32_t n_ubatch, babe_kv_ubatch* out) noexcept {
  auto* s = static_cast<host_splitter*>(self);
  return s->split(out, [&] { return s->balloc_->split_seq(n_ubatch); });
}

uint32_t host_splitter::tr_n_tokens(void* self) noexcept {
  return static_cast<host_splitter*>(self)->balloc_->n_tokens();
}

uint32_t host_splitter::tr_n_used(void* self) noexcept {
  return static_cast<host_splitter*>(self)->balloc_->n_used();
}

host_io_writer::host_io_writer(io_write_i& io) noexcept : io_(&io) {
  c_.struct_size = sizeof(c_);
  c_.user = this;
  c_.write = &tr_write;
  c_.read = &tr_read;
}

host_io_writer::~host_io_writer() = default;

babe_kv_status host_io_writer::tr_write(void* user, const void* src, uint64_t n) noexcept {
  auto* w = static_cast<host_io_writer*>(user);
  return callback(w->last_error_, [&]() -> babe_kv_status {
    if (!fits_size(n) || (src == nullptr && n > 0)) {
      throw error(errc::invalid_arg, "io write: bad arguments");
    }
    w->io_->write(src, static_cast<size_t>(n));
    return BABE_KV_OK;
  });
}

babe_kv_status host_io_writer::tr_read(void* /*user*/, void* /*dst*/, uint64_t /*n*/) noexcept {
  return BABE_KV_E_UNSUPPORTED;
}

host_io_reader::host_io_reader(io_read_i& io) noexcept : io_(&io) {
  c_.struct_size = sizeof(c_);
  c_.user = this;
  c_.write = &tr_write;
  c_.read = &tr_read;
}

host_io_reader::~host_io_reader() = default;

babe_kv_status host_io_reader::tr_write(void* /*user*/, const void* /*src*/,
                                        uint64_t /*n*/) noexcept {
  return BABE_KV_E_UNSUPPORTED;
}

babe_kv_status host_io_reader::tr_read(void* user, void* dst, uint64_t n) noexcept {
  auto* r = static_cast<host_io_reader*>(user);
  return callback(r->last_error_, [&]() -> babe_kv_status {
    if (dst == nullptr && n == 0) {
      r->io_->commit_point();  // the plugin's commit point (docs/abi.md "State I/O")
      return BABE_KV_OK;
    }
    if (!fits_size(n) || dst == nullptr) {
      throw error(errc::invalid_arg, "io read: bad arguments");
    }
    r->io_->read_to(dst, static_cast<size_t>(n));
    return BABE_KV_OK;
  });
}

host_shift::host_shift(shift_fn fn, rope_spec rope) : fn_(std::move(fn)), rope_(rope) {
  c_.struct_size = sizeof(c_);
  c_.user = this;
  c_.shift_k = &tr_shift_k;
}

host_shift::~host_shift() = default;

babe_kv_status host_shift::tr_shift_k(void* user, int32_t il, uint32_t stream,
                                      const babe_kv_tensor_view* k_rows, const babe_kv_pos* delta,
                                      uint32_t n_cells) noexcept {
  auto* h = static_cast<host_shift*>(user);
  return callback(h->last_error_, [&]() -> babe_kv_status {
    const tensor_view v = from_c(k_rows);
    if (v.data == nullptr || (delta == nullptr && n_cells > 0)) {
      throw error(errc::invalid_arg, "shift_k: invalid view or delta");
    }
    if (!h->fn_) {
      throw error(errc::invalid_arg, "shift_k: no shift function");
    }
    h->fn_(il, stream, v, std::span<const pos_t>(delta, n_cells), h->rope_);
    return BABE_KV_OK;
  });
}

// ---------------------------------------------------------------------------
// plugin side

c_split_source::c_split_source(const babe_kv_splitter* s)
    : s_(read_struct(s, BABE_KV_SPLITTER_V1_0_SIZE, "babe_kv_splitter")) {
  if (s_.split_reset == nullptr || s_.split_simple == nullptr || s_.split_equal == nullptr ||
      s_.split_seq == nullptr || s_.n_tokens == nullptr || s_.n_used == nullptr) {
    throw error(errc::abi, "babe_kv_splitter: a callback is NULL");
  }
}

void c_split_source::split_reset() noexcept {
  s_.split_reset(s_.self);
  keys_.clear();
}

ubatch c_split_source::take(int32_t rc, const babe_kv_ubatch& out, const char* what) {
  if (rc < 0) {
    throw error(to_errc(rc), std::string("host splitter: ") + what + " failed (" +
                                 std::string(status_name(rc)) + ")");
  }
  if (rc == 0) {
    return {};
  }
  ubatch u = from_c(&out);
  keys_.push_back(u.pos.data());
  return u;
}

ubatch c_split_source::split_simple(uint32_t n_ubatch) {
  babe_kv_ubatch out{};
  out.struct_size = sizeof(out);
  const int32_t rc = s_.split_simple(s_.self, n_ubatch, &out);
  return take(rc, out, "split_simple");
}

ubatch c_split_source::split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail) {
  babe_kv_ubatch out{};
  out.struct_size = sizeof(out);
  const int32_t rc = s_.split_equal(s_.self, n_ubatch, sequential ? 1U : 0U, n_keep_tail, &out);
  return take(rc, out, "split_equal");
}

ubatch c_split_source::split_seq(uint32_t n_ubatch) {
  babe_kv_ubatch out{};
  out.struct_size = sizeof(out);
  const int32_t rc = s_.split_seq(s_.self, n_ubatch, &out);
  return take(rc, out, "split_seq");
}

uint32_t c_split_source::n_tokens() const noexcept {
  return s_.n_tokens(s_.self);
}

uint32_t c_split_source::n_used() const noexcept {
  return s_.n_used(s_.self);
}

int32_t c_split_source::index_of(const ubatch& u) const noexcept {
  if (u.n_tokens == 0) {
    return -1;
  }
  for (size_t i = 0; i < keys_.size(); ++i) {
    if (keys_[i] == u.pos.data()) {
      return static_cast<int32_t>(i);
    }
  }
  return -1;
}

c_io_writer::c_io_writer(const babe_kv_io* io)
    : io_(read_struct(io, BABE_KV_IO_V1_0_SIZE, "babe_kv_io")) {
  if (io_.write == nullptr) {
    throw error(errc::abi, "babe_kv_io: write is NULL");
  }
}

void c_io_writer::write(const void* src, size_t n) {
  const babe_kv_status st = io_.write(io_.user, src, n);
  if (st < 0) {
    throw error(to_errc(st), "host io: write of " + std::to_string(n) + " bytes failed (" +
                                 std::string(status_name(st)) + ")");
  }
  n_ += n;
}

c_io_reader::c_io_reader(const babe_kv_io* io)
    : io_(read_struct(io, BABE_KV_IO_V1_0_SIZE, "babe_kv_io")) {
  if (io_.read == nullptr) {
    throw error(errc::abi, "babe_kv_io: read is NULL");
  }
}

void c_io_reader::read_to(void* dst, size_t n) {
  if (n == 0) {
    return;  // a 0-byte read with dst == NULL would be the commit point
  }
  const babe_kv_status st = io_.read(io_.user, dst, n);
  if (st < 0) {
    throw error(to_errc(st), "host io: read of " + std::to_string(n) + " bytes failed (" +
                                 std::string(status_name(st)) + ")");
  }
  n_ += n;
}

void c_io_reader::commit_point() {
  const babe_kv_status st = io_.read(io_.user, nullptr, 0);
  if (st < 0) {
    throw error(to_errc(st), "host io: the commit point was refused (" +
                                 std::string(status_name(st)) + ")");
  }
}

shift_fn make_shift_fn(const babe_kv_shift_cb* cb) {
  const babe_kv_shift_cb c = read_struct(cb, BABE_KV_SHIFT_CB_V1_0_SIZE, "babe_kv_shift_cb");
  if (c.shift_k == nullptr) {
    throw error(errc::abi, "babe_kv_shift_cb: shift_k is NULL");
  }
  return [c](int32_t il, uint32_t stream, tensor_view k_rows, std::span<const pos_t> delta,
             const rope_spec& /*rope*/) {
    const babe_kv_tensor_view v = to_c(k_rows);
    const babe_kv_status st =
        c.shift_k(c.user, il, stream, &v, delta.data(), static_cast<uint32_t>(delta.size()));
    if (st < 0) {
      throw error(to_errc(st), "host shift callback failed for layer " + std::to_string(il) + " (" +
                                   std::string(status_name(st)) + ")");
    }
  };
}

host_allocator::host_allocator(const babe_kv_host_api* host) noexcept {
  // only up to the host's struct_size: a plugin built against a newer minor
  // version must not read past the struct of an older host (docs/abi.md)
  if (read_prefix(host, BABE_KV_HOST_API_V1_0_SIZE, host_)) {
    has_alloc_ = host_.alloc != nullptr && host_.free != nullptr;
  }
}

void* host_allocator::allocate(size_t bytes, size_t align) {
  if (!has_alloc_) {
    return default_allocator().allocate(bytes, align);
  }
  if (align == 0 || (align & (align - 1)) != 0) {
    throw error(errc::invalid_arg, "host_allocator: alignment must be a power of two");
  }
  void* p = host_.alloc(host_.alloc_user, bytes, align);
  if (p == nullptr) {
    throw error(errc::oom, "host allocator: " + std::to_string(bytes) + " bytes failed");
  }
  return p;
}

void host_allocator::release(void* p, size_t bytes) noexcept {
  if (!has_alloc_) {
    default_allocator().release(p, bytes);
    return;
  }
  host_.free(host_.alloc_user, p, bytes);
}

}  // namespace babe::kv::cabi
