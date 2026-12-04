// cabi_memory / cabi_mctx: memory_i over the C ABI v1 (src/plugin/cabi_memory.hpp).
#include "cabi_memory.hpp"

#include <babe_kv/abi.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv/state.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace babe::kv::plugin {

namespace {

constexpr uint64_t k_attn_caps = BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_ATTN_SWA;

[[noreturn]] void abi_fail(std::string_view name, const std::string& msg) {
  throw error(errc::abi, "plugin '" + std::string(name) + "': " + msg);
}

// Copies a struct of the plugin up to its struct_size (rest zero); the
// struct_size must be at least the v1.0 size.
template <class T>
T copy_struct(const T* p, uint32_t min_size, std::string_view name, const char* what) {
  if (p == nullptr) {
    abi_fail(name, std::string(what) + " is NULL");
  }
  if (p->struct_size < min_size) {
    abi_fail(name, std::string(what) + " struct_size " + std::to_string(p->struct_size) +
                       " is smaller than the v1.0 size " + std::to_string(min_size));
  }
  T out{};
  std::memcpy(&out, p, std::min<size_t>(p->struct_size, sizeof(T)));
  return out;
}

void check_tied(std::string_view name, bool cap, bool ptr, const char* cap_name,
                const char* fn_name) {
  if (cap && !ptr) {
    abi_fail(name, std::string("capability ") + cap_name + " is set but " + fn_name + " is NULL");
  }
  if (!cap && ptr) {
    abi_fail(name, std::string(fn_name) + " is set without capability " + cap_name);
  }
}

babe_kv_error make_error() noexcept {
  babe_kv_error e{};
  e.struct_size = sizeof(e);
  return e;
}

memory_status from_ms(int32_t ms) noexcept {
  switch (ms) {
    case BABE_KV_MS_SUCCESS:
      return memory_status::success;
    case BABE_KV_MS_NO_UPDATE:
      return memory_status::no_update;
    case BABE_KV_MS_FAILED_PREPARE:
      return memory_status::failed_prepare;
    default:
      return memory_status::failed_compute;
  }
}

// A context without plugin state (failed_prepare after E_NO_SLOT, no_update
// of a memory without CAP_SHIFT).
class status_context final : public memory_context_i {
 public:
  explicit status_context(memory_status s) noexcept : status_(s) {}
  [[nodiscard]] memory_status get_status() const override { return status_; }
  [[nodiscard]] bool apply() noexcept override { return false; }
  bool next() override { return false; }
  [[nodiscard]] const ubatch& get_ubatch() const override { return empty_; }

 private:
  memory_status status_;
  ubatch empty_;
};

// FNV-1a over everything written (state_digest without the optional vtable
// function).
class hashing_writer final : public io_write_i {
 public:
  void write(const void* src, size_t n) override {
    const auto* p = static_cast<const unsigned char*>(src);
    for (size_t i = 0; i < n; ++i) {
      h_ ^= p[i];
      h_ *= 0x100000001B3ULL;
    }
    n_ += n;
  }
  [[nodiscard]] size_t n_bytes() const override { return n_; }
  [[nodiscard]] uint64_t hash() const noexcept { return h_; }

 private:
  uint64_t h_ = 0xCBF29CE484222325ULL;
  size_t n_ = 0;
};

// ---------------------------------------------------------------------------

class cabi_mctx final : public memory_context_i {
 public:
  cabi_mctx(std::shared_ptr<const plugin_binding> b, babe_kv_mctx* c,
            std::unique_ptr<cabi::host_splitter> splitter, std::vector<ubatch> ubatches,
            batch_allocr::epoch_token epoch, std::unique_ptr<cabi::host_shift> shift) noexcept
      : b_(std::move(b)),
        splitter_(std::move(splitter)),
        shift_(std::move(shift)),
        ubatches_(std::move(ubatches)),
        epoch_(std::move(epoch)),
        c_(c),
        attn_(this),
        recr_(this) {}

  ~cabi_mctx() override { plugin_call(b_->cvt.destroy, c_); }
  cabi_mctx(const cabi_mctx&) = delete;
  cabi_mctx& operator=(const cabi_mctx&) = delete;

  [[nodiscard]] memory_status get_status() const override {
    return from_ms(plugin_call(b_->cvt.status, c_));
  }

  [[nodiscard]] bool apply() noexcept override {
    if (epoch_.expired()) {
      return false;  // L2: the ubatches of this context are gone
    }
    babe_kv_error err = make_error();
    return plugin_call(b_->cvt.apply, c_, &err) == BABE_KV_OK;
  }

  bool next() override {
    const int32_t rc = plugin_call(b_->cvt.next, c_);
    if (rc < 0) {
      throw error(cabi::to_errc(rc),
                  b_->name + ": next failed (" + std::string(cabi::status_name(rc)) + ")");
    }
    return rc > 0;
  }

  [[nodiscard]] const ubatch& get_ubatch() const override {
    if (epoch_.expired()) {
      return empty_;
    }
    const int32_t idx = plugin_call(b_->cvt.ubatch_index, c_);
    const std::vector<ubatch>& list = splitter_ ? splitter_->ubatches() : ubatches_;
    if (idx < 0 || static_cast<size_t>(idx) >= list.size()) {
      return empty_;
    }
    return list[static_cast<size_t>(idx)];
  }

  [[nodiscard]] attn_context_i* attn() override {
    return b_->cvt.has_attn_layer != nullptr ? &attn_ : nullptr;
  }
  [[nodiscard]] recr_context_i* recr() override {
    return b_->cvt.has_recr_layer != nullptr ? &recr_ : nullptr;
  }

 private:
  class attn_view final : public attn_context_i {
   public:
    explicit attn_view(cabi_mctx* o) noexcept : o_(o) {}
    [[nodiscard]] bool has_layer(int32_t il) const noexcept override {
      return plugin_call(vt().has_attn_layer, c(), il) != 0;
    }
    [[nodiscard]] uint32_t n_stream() const noexcept override {
      return plugin_call(vt().n_stream, c());
    }
    [[nodiscard]] std::span<const uint32_t> stream_tokens(uint32_t s) const noexcept override {
      return list(vt().stream_tokens, s);
    }
    [[nodiscard]] std::span<const uint32_t> slot_indices(uint32_t s) const noexcept override {
      return list(vt().slot_indices, s);
    }
    [[nodiscard]] uint32_t get_n_kv(int32_t il) const noexcept override {
      return plugin_call(vt().get_n_kv, c(), il);
    }
    [[nodiscard]] bool cpy_k(int32_t il, const tensor_view& k_cur) noexcept override {
      return cpy(il, BABE_KV_WHICH_K, k_cur);
    }
    [[nodiscard]] bool cpy_v(int32_t il, const tensor_view& v_cur) noexcept override {
      return cpy(il, BABE_KV_WHICH_V, v_cur);
    }
    [[nodiscard]] tensor_view get_k(int32_t il, uint32_t s) const noexcept override {
      return get(il, BABE_KV_WHICH_K, s);
    }
    [[nodiscard]] tensor_view get_v(int32_t il, uint32_t s) const noexcept override {
      return get(il, BABE_KV_WHICH_V, s);
    }
    [[nodiscard]] bool set_input_kq_mask(int32_t il, uint32_t s, float* dst, size_t row_stride,
                                         mask_flags flags) const noexcept override {
      if (o_->epoch_.expired()) {
        return false;
      }
      const uint32_t f =
          (flags.causal ? BABE_KV_MASK_CAUSAL : 0U) | (flags.alibi ? BABE_KV_MASK_ALIBI : 0U);
      return plugin_call(vt().set_input_kq_mask, c(), il, s, dst, row_stride, f) == BABE_KV_OK;
    }

   private:
    using list_fn = babe_kv_status (*)(const babe_kv_mctx*, uint32_t, const uint32_t**, uint32_t*);
    [[nodiscard]] const babe_kv_mctx_vtbl& vt() const noexcept { return o_->b_->cvt; }
    [[nodiscard]] babe_kv_mctx* c() const noexcept { return o_->c_; }
    [[nodiscard]] std::span<const uint32_t> list(list_fn fn, uint32_t s) const noexcept {
      const uint32_t* idx = nullptr;
      uint32_t n = 0;
      if (plugin_call(fn, c(), s, &idx, &n) != BABE_KV_OK || (idx == nullptr && n > 0)) {
        return {};
      }
      return {idx, n};
    }
    [[nodiscard]] bool cpy(int32_t il, uint32_t which, const tensor_view& v) noexcept {
      if (o_->epoch_.expired()) {
        return false;
      }
      const babe_kv_tensor_view cv = cabi::to_c(v);
      return plugin_call(vt().cpy_kv, c(), il, which, &cv) == BABE_KV_OK;
    }
    [[nodiscard]] tensor_view get(int32_t il, uint32_t which, uint32_t s) const noexcept {
      babe_kv_tensor_view out{};
      out.struct_size = sizeof(out);
      if (o_->epoch_.expired() || plugin_call(vt().get_kv, c(), il, which, s, &out) != BABE_KV_OK) {
        return {};
      }
      return cabi::from_c(&out);  // buffer_kind != 0 -> data == nullptr
    }
    cabi_mctx* o_;
  };

  class recr_view final : public recr_context_i {
   public:
    explicit recr_view(cabi_mctx* o) noexcept : o_(o) {}
    [[nodiscard]] bool has_layer(int32_t il) const noexcept override {
      return plugin_call(vt().has_recr_layer, c(), il) != 0;
    }
    [[nodiscard]] uint32_t n_seqs() const noexcept override {
      try {
        return o_->get_ubatch().n_seqs_unq;
      } catch (...) {
        return 0;
      }
    }
    [[nodiscard]] int32_t cell(uint32_t i_seq) const noexcept override {
      return cell_and_copy(i_seq).first;
    }
    [[nodiscard]] tensor_view get_r(int32_t il) const noexcept override {
      return get(il, BABE_KV_WHICH_R);
    }
    [[nodiscard]] tensor_view get_s(int32_t il) const noexcept override {
      return get(il, BABE_KV_WHICH_S);
    }
    [[nodiscard]] int32_t s_copy(uint32_t i_seq) const noexcept override {
      return cell_and_copy(i_seq).second;
    }

   private:
    // L2 is enforced by the host: the plugin's context forwards to its own
    // allocator, whose epoch never ends while the context lives.
    [[nodiscard]] std::pair<int32_t, int32_t> cell_and_copy(uint32_t i_seq) const noexcept {
      int32_t cell = -1;
      int32_t copy = -1;
      if (o_->epoch_.expired() ||
          plugin_call(vt().recr_cell, c(), i_seq, &cell, &copy) != BABE_KV_OK) {
        return {-1, -1};
      }
      return {cell, copy};
    }
    [[nodiscard]] const babe_kv_mctx_vtbl& vt() const noexcept { return o_->b_->cvt; }
    [[nodiscard]] babe_kv_mctx* c() const noexcept { return o_->c_; }
    [[nodiscard]] tensor_view get(int32_t il, uint32_t which) const noexcept {
      babe_kv_tensor_view out{};
      out.struct_size = sizeof(out);
      if (o_->epoch_.expired() || plugin_call(vt().get_rs, c(), il, which, &out) != BABE_KV_OK) {
        return {};
      }
      return cabi::from_c(&out);
    }
    cabi_mctx* o_;
  };

  // Destruction order: the plugin context (destructor body) first, then the
  // host adapters it may still reference, the binding (library) last.
  std::shared_ptr<const plugin_binding> b_;
  std::unique_ptr<cabi::host_splitter> splitter_;
  std::unique_ptr<cabi::host_shift> shift_;
  std::vector<ubatch> ubatches_;
  batch_allocr::epoch_token epoch_;
  babe_kv_mctx* c_;
  attn_view attn_;
  recr_view recr_;
  ubatch empty_;
};

// ---------------------------------------------------------------------------

class cabi_memory final : public memory_i, public detail::composable_i {
 public:
  cabi_memory(std::shared_ptr<const plugin_binding> b, const model_memory_spec& spec,
              const memory_params& params)
      : b_(std::move(b)), spec_(spec), params_(params) {
    params_.alloc = nullptr;  // not part of the ABI; the plugin uses the host allocator
    // everything that may throw happens before the instance exists
    info_.kind = spec_.classify();
    info_.name = b_->name;
    info_.version = b_->version;
    info_.origin = b_->origin;
    info_.state_format_id = b_->state_format_id;
    info_.caps = b_->caps;
    info_.unified = params_.unified;
    info_.swa = spec_.swa;
    info_.n_swa = spec_.n_swa;
    const cabi::c_model_spec cs(spec_);
    const cabi::c_params cp(params_);
    babe_kv_error err = make_error();
    const babe_kv_status st = plugin_call(b_->desc.create, cs.get(), cp.get(), &m_, &err);
    if (st != BABE_KV_OK) {
      if (m_ != nullptr) {
        plugin_call(b_->mvt.destroy, m_);
        m_ = nullptr;
      }
      fail(st, err, "create");
    }
    if (m_ == nullptr) {
      throw error(errc::abi, b_->name + ": create returned OK without an instance");
    }
    uint32_t n_stream = 1;
    uint64_t bytes = 0;
    uint32_t used = 0;
    if (plugin_call(b_->mvt.get_info, m_, &n_stream, &bytes, &used) == BABE_KV_OK) {
      info_.n_stream = n_stream;
    }
  }

  ~cabi_memory() override { plugin_call(b_->mvt.destroy, m_); }
  cabi_memory(const cabi_memory&) = delete;
  cabi_memory& operator=(const cabi_memory&) = delete;

  [[nodiscard]] const memory_info& info() const override { return info_; }

  memory_context_ptr init_batch(batch_allocr& balloc, uint32_t n_ubatch, bool embd_all) override {
    auto splitter = std::make_unique<cabi::host_splitter>(balloc);
    babe_kv_error err = make_error();
    babe_kv_mctx* c = nullptr;
    const babe_kv_status st = plugin_call(b_->mvt.init_batch, m_, splitter->get(), n_ubatch,
                                          embd_all ? 1U : 0U, &c, &err);
    return finish(st, c, err, "init_batch", std::move(splitter), {}, balloc.epoch(), nullptr);
  }

  memory_context_ptr init_full() override {
    if (b_->mvt.init_full == nullptr) {
      throw error(errc::unsupported, b_->name + ": init_full is not provided");
    }
    babe_kv_error err = make_error();
    babe_kv_mctx* c = nullptr;
    const babe_kv_status st = plugin_call(b_->mvt.init_full, m_, &c, &err);
    return finish(st, c, err, "init_full", nullptr, {}, {}, nullptr);
  }

  memory_context_ptr init_update(const shift_fn* fn, bool optimize) override {
    if (!b_->has(BABE_KV_CAP_SHIFT)) {
      return std::make_unique<status_context>(memory_status::no_update);
    }
    std::unique_ptr<cabi::host_shift> shift;
    if (fn != nullptr && *fn) {
      shift = std::make_unique<cabi::host_shift>(*fn, spec_.rope.value_or(rope_spec{}));
    }
    babe_kv_error err = make_error();
    babe_kv_mctx* c = nullptr;
    const babe_kv_status st = plugin_call(b_->mvt.init_update, m_, shift ? shift->get() : nullptr,
                                          optimize ? 1U : 0U, &c, &err);
    return finish(st, c, err, "init_update", nullptr, {}, {}, std::move(shift));
  }

  [[nodiscard]] bool get_can_shift() const override {
    return b_->has(BABE_KV_CAP_SHIFT) && plugin_call(b_->mvt.get_can_shift, m_) != 0;
  }

  void clear(bool data) override {
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.clear, m_, data ? 1U : 0U, &err), err, "clear");
  }

  [[nodiscard]] bool can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const override {
    const babe_kv_status st = plugin_call(b_->mvt.can_seq_rm, m_, seq, p0, p1);
    if (st == BABE_KV_E_REFUSED) {
      return false;
    }
    babe_kv_error err = make_error();
    check(st, err, "can_seq_rm");
    return true;
  }

  bool seq_rm(seq_id_t seq, pos_t p0, pos_t p1) override {
    babe_kv_error err = make_error();
    const babe_kv_status st = plugin_call(b_->mvt.seq_rm, m_, seq, p0, p1, &err);
    if (st == BABE_KV_E_REFUSED) {
      return false;
    }
    check(st, err, "seq_rm");
    return true;
  }

  void seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) override {
    require(BABE_KV_CAP_SEQ_CP, "seq_cp");
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.seq_cp, m_, src, dst, p0, p1, &err), err, "seq_cp");
  }

  void seq_keep(seq_id_t seq) override {
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.seq_keep, m_, seq, &err), err, "seq_keep");
  }

  void seq_add(seq_id_t seq, pos_t p0, pos_t p1, pos_t shift) override {
    require(BABE_KV_CAP_SEQ_ADD, "seq_add");
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.seq_add, m_, seq, p0, p1, shift, &err), err, "seq_add");
  }

  void seq_div(seq_id_t seq, pos_t p0, pos_t p1, int d) override {
    require(BABE_KV_CAP_SEQ_ADD, "seq_div");
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.seq_div, m_, seq, p0, p1, d, &err), err, "seq_div");
  }

  [[nodiscard]] pos_t seq_pos_min(seq_id_t seq) const override { return pos_range(seq).first; }
  [[nodiscard]] pos_t seq_pos_max(seq_id_t seq) const override { return pos_range(seq).second; }

  [[nodiscard]] size_t state_size(seq_id_t seq, uint32_t flags) const override {
    require(BABE_KV_CAP_STATE_IO, "state_size");
    if (b_->mvt.state_size == nullptr) {
      return memory_i::state_size(seq, flags);  // counts a state_write
    }
    uint64_t n = 0;
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.state_size, m_, seq, flags, &n), err, "state_size");
    if (!cabi::fits_size(n)) {
      throw error(errc::internal, b_->name + ": state_size does not fit into size_t");
    }
    return static_cast<size_t>(n);
  }

  void state_write(io_write_i& io, seq_id_t seq, uint32_t flags) const override {
    require(BABE_KV_CAP_STATE_IO, "state_write");
    const cabi::host_io_writer w(io);
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.state_write, m_, w.get(), seq, flags, &err), err, "state_write",
          w.last_error());
  }

  void state_read(io_read_i& io, seq_id_t seq, uint32_t flags) override {
    require(BABE_KV_CAP_STATE_IO, "state_read");
    const cabi::host_io_reader r(io);
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.state_read, m_, r.get(), seq, flags, &err), err, "state_read",
          r.last_error());
  }

  [[nodiscard]] uint64_t state_digest() const override {
    if (b_->mvt.state_digest != nullptr) {
      uint64_t h = 0;
      babe_kv_error err = make_error();
      check(plugin_call(b_->mvt.state_digest, m_, &h), err, "state_digest");
      return h;
    }
    if (b_->has(BABE_KV_CAP_STATE_IO)) {
      hashing_writer w;
      state_write(w, -1, state_all);
      return w.hash();
    }
    throw error(errc::unsupported,
                b_->name + ": state_digest needs the optional state_digest or CAP_STATE_IO");
  }

  [[nodiscard]] memory_breakdown get_breakdown() const override {
    uint32_t n_stream = 0;
    uint64_t bytes = 0;
    uint32_t used = 0;
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.get_info, m_, &n_stream, &bytes, &used), err, "get_info");
    memory_breakdown b;
    if (!cabi::fits_size(bytes)) {
      throw error(errc::internal, b_->name + ": get_info bytes do not fit into size_t");
    }
    b.k_bytes = static_cast<size_t>(bytes);  // the ABI reports only the total
    b.cells_used = used;
    return b;
  }

  void check_invariants() const override {
    if (b_->mvt.check_invariants == nullptr) {
      return;
    }
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.check_invariants, m_, &err), err, "check_invariants");
  }

  void dump(std::ostream& os) const override {
    uint32_t n_stream = 0;
    uint64_t bytes = 0;
    uint32_t used = 0;
    const babe_kv_status st = plugin_call(b_->mvt.get_info, m_, &n_stream, &bytes, &used);
    os << "cabi_memory " << b_->name << " " << b_->version << " (" << b_->origin
       << ") caps=" << caps_to_string(b_->caps);
    if (st == BABE_KV_OK) {
      os << " n_stream=" << n_stream << " bytes=" << bytes << " cells_used=" << used;
    }
    os << "\n";
  }

  // --- detail::composable_i
  memory_context_ptr init_ubatches(std::span<const ubatch> ubatches) override {
    require(BABE_KV_CAP_COMPOSABLE, "init_ubatches");
    std::vector<babe_kv_ubatch> cub;
    cub.reserve(ubatches.size());
    for (const ubatch& u : ubatches) {
      cub.push_back(cabi::to_c(u));
    }
    // copied before the plugin call: nothing may throw between the call and
    // finish(), which owns the plugin's context
    std::vector<ubatch> kept(ubatches.begin(), ubatches.end());
    babe_kv_error err = make_error();
    babe_kv_mctx* c = nullptr;
    const babe_kv_status st = plugin_call(b_->mvt.init_ubatches, m_, cub.data(),
                                          static_cast<uint32_t>(cub.size()), &c, &err);
    return finish(st, c, err, "init_ubatches", nullptr, std::move(kept), {}, nullptr);
  }

  /// The ABI has no dry run of the sequence operations; plugin children of
  /// composites arrive in v0.2 (plan section 15), so every operation reports
  /// unsupported and a composite refuses it before changing anything.
  [[nodiscard]] errc check_seq_op(const detail::seq_op& /*op*/) const override {
    return errc::unsupported;
  }

 private:
  [[noreturn]] void fail(babe_kv_status st, const babe_kv_error& err, const char* op,
                         const std::string& host_msg = {}) const {
    std::string msg = b_->name + ": " + op + " failed (" + std::string(cabi::status_name(st)) + ")";
    const size_t len = strnlen(err.message, sizeof(err.message));
    if (len > 0) {
      msg += ": " + std::string(err.message, len);
    }
    if (!host_msg.empty()) {
      msg += " [host: " + host_msg + "]";
    }
    errc code = cabi::to_errc(st);
    if (code == errc::ok) {
      code = errc::internal;
    }
    throw error(code, msg);
  }

  void check(babe_kv_status st, const babe_kv_error& err, const char* op,
             const std::string& host_msg = {}) const {
    if (st != BABE_KV_OK) {
      fail(st, err, op, host_msg);
    }
  }

  void require(uint64_t cap, const char* op) const {
    if (!b_->has(cap)) {
      throw error(errc::unsupported,
                  b_->name + ": " + op + " is not supported (" + caps_to_string(cap) + ")");
    }
  }

  [[nodiscard]] std::pair<pos_t, pos_t> pos_range(seq_id_t seq) const {
    babe_kv_pos lo = -1;
    babe_kv_pos hi = -1;
    babe_kv_error err = make_error();
    check(plugin_call(b_->mvt.seq_pos_range, m_, seq, &lo, &hi), err, "seq_pos_range");
    return {lo, hi};
  }

  memory_context_ptr finish(babe_kv_status st, babe_kv_mctx* c, const babe_kv_error& err,
                            const char* op, std::unique_ptr<cabi::host_splitter> splitter,
                            std::vector<ubatch> ubatches, batch_allocr::epoch_token epoch,
                            std::unique_ptr<cabi::host_shift> shift) {
    if (st == BABE_KV_E_NO_SLOT) {
      if (c != nullptr) {
        plugin_call(b_->cvt.destroy, c);
      }
      return std::make_unique<status_context>(memory_status::failed_prepare);
    }
    if (st != BABE_KV_OK) {
      if (c != nullptr) {
        plugin_call(b_->cvt.destroy, c);
      }
      fail(st, err, op, splitter ? splitter->last_error() : std::string());
    }
    if (c == nullptr) {
      throw error(errc::abi, b_->name + ": " + op + " returned OK without a context");
    }
    // The host owns c from here on: if the adapter cannot be allocated, c is
    // destroyed while the splitter and shift it may reference still live
    // (make_unique moves the arguments only once the allocation succeeded).
    try {
      return std::make_unique<cabi_mctx>(b_, c, std::move(splitter), std::move(ubatches),
                                         std::move(epoch), std::move(shift));
    } catch (...) {
      plugin_call(b_->cvt.destroy, c);
      throw;
    }
  }

  std::shared_ptr<const plugin_binding> b_;
  babe_kv_memory* m_ = nullptr;
  model_memory_spec spec_;
  memory_params params_;
  memory_info info_;
};

}  // namespace

// ---------------------------------------------------------------------------

std::shared_ptr<const plugin_binding> bind_descriptor(const babe_kv_plugin* desc,
                                                      std::shared_ptr<plugin_library> lib,
                                                      std::string origin) {
  if (desc == nullptr) {
    throw error(errc::abi, "plugin descriptor is NULL");
  }
  if (desc->struct_size < 3 * sizeof(uint32_t)) {
    throw error(errc::abi, "plugin descriptor struct_size " + std::to_string(desc->struct_size) +
                               " is too small");
  }
  // Only the three leading uint32_t fields are common to every ABI major;
  // another major has another layout, so nothing beyond them (not even the
  // name) is read before the major is known to be ours.
  if (desc->abi_major != BABE_KV_ABI_MAJOR) {
    abi_fail("?", "ABI major mismatch: plugin has " + std::to_string(desc->abi_major) +
                      ", host has " + std::to_string(BABE_KV_ABI_MAJOR));
  }
  const std::string_view early_name =
      desc->struct_size >= BABE_KV_PLUGIN_V1_0_SIZE && desc->name != nullptr
          ? std::string_view(desc->name)
          : std::string_view("?");
  auto b = std::make_shared<plugin_binding>();
  b->desc = copy_struct(desc, BABE_KV_PLUGIN_V1_0_SIZE, early_name, "descriptor");
  const babe_kv_plugin& d = b->desc;
  if (d.name == nullptr || *d.name == '\0') {
    abi_fail(early_name, "name is NULL or empty");
  }
  b->name = d.name;
  const std::string_view name = b->name;
  b->version = d.version != nullptr ? d.version : "";
  b->description = d.description != nullptr ? d.description : "";
  b->state_format_id =
      d.state_format_id != nullptr ? std::string(d.state_format_id) : b->name + "/1";
  // the envelope writes and reads only such ids; reject the plugin now
  // rather than fail on every save or load later
  if (!is_valid_state_format_id(b->state_format_id)) {
    abi_fail(name, std::string("state_format_id") +
                       (d.state_format_id == nullptr ? " (<name>/1)" : "") + " must be 1.." +
                       std::to_string(state_max_format_id) + " printable ASCII characters");
  }
  b->caps = d.caps & BABE_KV_CAP_ALL_V1_0;  // unknown bits are ignored (rule 4)
  if (d.supports == nullptr) {
    abi_fail(name, "supports is NULL");
  }
  if (d.create == nullptr) {
    abi_fail(name, "create is NULL");
  }
  b->mvt = copy_struct(d.memory_vtbl, BABE_KV_MEMORY_VTBL_V1_0_SIZE, name, "memory_vtbl");
  b->cvt = copy_struct(d.mctx_vtbl, BABE_KV_MCTX_VTBL_V1_0_SIZE, name, "mctx_vtbl");
  const babe_kv_memory_vtbl& m = b->mvt;
  const babe_kv_mctx_vtbl& c = b->cvt;

  const std::pair<bool, const char*> required[] = {
      {m.destroy != nullptr, "memory_vtbl.destroy"},
      {m.init_batch != nullptr, "memory_vtbl.init_batch"},
      {m.clear != nullptr, "memory_vtbl.clear"},
      {m.can_seq_rm != nullptr, "memory_vtbl.can_seq_rm"},
      {m.seq_rm != nullptr, "memory_vtbl.seq_rm"},
      {m.seq_keep != nullptr, "memory_vtbl.seq_keep"},
      {m.seq_pos_range != nullptr, "memory_vtbl.seq_pos_range"},
      {m.get_info != nullptr, "memory_vtbl.get_info"},
      {c.destroy != nullptr, "mctx_vtbl.destroy"},
      {c.status != nullptr, "mctx_vtbl.status"},
      {c.apply != nullptr, "mctx_vtbl.apply"},
      {c.next != nullptr, "mctx_vtbl.next"},
      {c.ubatch_index != nullptr, "mctx_vtbl.ubatch_index"},
  };
  for (const auto& [present, what] : required) {
    if (!present) {
      abi_fail(name, std::string("required pointer ") + what + " is NULL");
    }
  }

  const uint64_t caps = b->caps;
  const auto cap = [caps](uint64_t bit) { return (caps & bit) != 0; };
  check_tied(name, cap(BABE_KV_CAP_SEQ_CP), m.seq_cp != nullptr, "SEQ_CP", "seq_cp");
  check_tied(name, cap(BABE_KV_CAP_SEQ_ADD), m.seq_add != nullptr, "SEQ_ADD", "seq_add");
  check_tied(name, cap(BABE_KV_CAP_SEQ_ADD), m.seq_div != nullptr, "SEQ_ADD", "seq_div");
  check_tied(name, cap(BABE_KV_CAP_SHIFT), m.init_update != nullptr, "SHIFT", "init_update");
  check_tied(name, cap(BABE_KV_CAP_SHIFT), m.get_can_shift != nullptr, "SHIFT", "get_can_shift");
  check_tied(name, cap(BABE_KV_CAP_STATE_IO), m.state_write != nullptr, "STATE_IO", "state_write");
  check_tied(name, cap(BABE_KV_CAP_STATE_IO), m.state_read != nullptr, "STATE_IO", "state_read");
  check_tied(name, cap(BABE_KV_CAP_COMPOSABLE), m.init_ubatches != nullptr, "COMPOSABLE",
             "init_ubatches");
  const bool attn = cap(k_attn_caps);
  const std::pair<bool, const char*> attn_fns[] = {
      {c.has_attn_layer != nullptr, "has_attn_layer"},
      {c.n_stream != nullptr, "n_stream"},
      {c.stream_tokens != nullptr, "stream_tokens"},
      {c.slot_indices != nullptr, "slot_indices"},
      {c.get_n_kv != nullptr, "get_n_kv"},
      {c.cpy_kv != nullptr, "cpy_kv"},
      {c.get_kv != nullptr, "get_kv"},
      {c.set_input_kq_mask != nullptr, "set_input_kq_mask"},
  };
  for (const auto& [present, what] : attn_fns) {
    check_tied(name, attn, present, "ATTN_FULL/ATTN_SWA", what);
  }
  const bool recr = cap(BABE_KV_CAP_RECURRENT);
  const std::pair<bool, const char*> recr_fns[] = {
      {c.has_recr_layer != nullptr, "has_recr_layer"},
      {c.recr_cell != nullptr, "recr_cell"},
      {c.get_rs != nullptr, "get_rs"},
  };
  for (const auto& [present, what] : recr_fns) {
    check_tied(name, recr, present, "RECURRENT", what);
  }

  if (d.n_arch_bindings > 0 && d.arch_bindings == nullptr) {
    abi_fail(name, "arch_bindings is NULL");
  }
  for (uint32_t i = 0; i < d.n_arch_bindings; ++i) {
    const char* a = d.arch_bindings[i];
    if (a == nullptr || *a == '\0') {
      abi_fail(name, "arch binding " + std::to_string(i) + " is NULL or empty");
    }
    b->arch_bindings.emplace_back(a);
  }
  if (d.n_layer_kind_bindings > 0 && d.layer_kind_bindings == nullptr) {
    abi_fail(name, "layer_kind_bindings is NULL");
  }
  for (uint32_t i = 0; i < d.n_layer_kind_bindings; ++i) {
    const uint32_t k = d.layer_kind_bindings[i];
    if (k < BABE_KV_LAYER_VENDOR_BEGIN) {
      abi_fail(name, "layer-kind binding " + std::to_string(k) +
                         " is not a vendor kind (>= BABE_KV_LAYER_VENDOR_BEGIN)");
    }
    b->layer_kind_bindings.push_back(k);
  }
  b->lib = std::move(lib);
  b->origin = std::move(origin);
  return b;
}

bool plugin_supports(const plugin_binding& b, const model_memory_spec& spec,
                     const memory_params& params, std::string* why) {
  const cabi::c_model_spec cs(spec);
  const cabi::c_params cp(params);
  std::array<char, 512> buf{};
  const int32_t rc = plugin_call(b.desc.supports, cs.get(), cp.get(), buf.data(),
                                 static_cast<uint32_t>(buf.size()));
  if (rc == 1) {
    return true;
  }
  if (why != nullptr) {
    buf.back() = '\0';
    *why = buf[0] != '\0' ? std::string(buf.data()) : std::string("supports() returned 0");
  }
  return false;
}

std::unique_ptr<memory_i> make_cabi_memory(std::shared_ptr<const plugin_binding> b,
                                           const model_memory_spec& spec,
                                           const memory_params& params) {
  return std::make_unique<cabi_memory>(std::move(b), spec, params);
}

}  // namespace babe::kv::plugin

namespace babe::kv {

void check_descriptor(const babe_kv_plugin* desc) {
  static_cast<void>(plugin::bind_descriptor(desc, nullptr, ""));
}

memory_factory make_plugin_factory(const babe_kv_plugin* desc, std::shared_ptr<plugin_library> lib,
                                   std::string origin) {
  auto b = plugin::bind_descriptor(desc, lib, std::move(origin));
  memory_factory f;
  f.name = b->name;
  f.version = b->version;
  f.description = b->description;
  f.caps = b->caps;
  f.origin = b->origin;
  f.state_format_id = b->state_format_id;
  f.arch_bindings = b->arch_bindings;
  f.layer_kind_bindings = b->layer_kind_bindings;
  f.supports = [b](const model_memory_spec& spec, const memory_params& params, std::string* why) {
    return plugin::plugin_supports(*b, spec, params, why);
  };
  f.create = [b](const model_memory_spec& spec, const memory_params& params) {
    return plugin::make_cabi_memory(b, spec, params);
  };
  f.lib = std::move(lib);
  return f;
}

}  // namespace babe::kv
