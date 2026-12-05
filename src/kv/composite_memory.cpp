// composite_memory: base of kv_cache_iswa (M8) and memory_hybrid (M10), see
// include/babe_kv/composite_memory.hpp. Deviations: docs/semantics.md S-52 ff.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/composite_memory.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_recurrent.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "digest.hpp"

namespace babe::kv {

namespace {

static_assert(std::endian::native == std::endian::little,
              "the state format assumes a little-endian host");

// A split policy that keeps proposing attempts is cut off here.
constexpr uint32_t max_split_attempts = 16;

void put_u32(io_write_i& io, uint32_t v) {
  io.write(&v, sizeof v);
}
void put_u64(io_write_i& io, uint64_t v) {
  io.write(&v, sizeof v);
}
uint32_t get_u32(io_read_i& io) {
  uint32_t v = 0;
  io.read_to(&v, sizeof v);
  return v;
}
uint64_t get_u64(io_read_i& io) {
  uint64_t v = 0;
  io.read_to(&v, sizeof v);
  return v;
}

// Forwards the payload of one section and counts it.
class section_writer final : public io_write_i {
 public:
  explicit section_writer(io_write_i& out) noexcept : out_(out) {}
  void write(const void* src, size_t n) override {
    out_.write(src, n);
    n_ += n;
  }
  [[nodiscard]] size_t n_bytes() const override { return n_; }

 private:
  io_write_i& out_;
  size_t n_ = 0;
};

// Reads one section of `len` bytes; reading past its end is a malformed
// payload. The commit point belongs to the composite (announced once, after
// every section was staged), so it is not forwarded.
class section_reader final : public io_read_i {
 public:
  section_reader(io_read_i& in, uint64_t len, std::string name) noexcept
      : in_(in), left_(len), name_(std::move(name)) {}
  void read_to(void* dst, size_t n) override {
    if (n > left_) {
      throw error(errc::state_format, "state section '" + name_ + "' is shorter than its payload");
    }
    in_.read_to(dst, n);
    left_ -= n;
    n_ += n;
  }
  [[nodiscard]] size_t n_bytes() const override { return n_; }
  [[nodiscard]] uint64_t left() const noexcept { return left_; }

 private:
  io_read_i& in_;
  uint64_t left_;
  size_t n_ = 0;
  std::string name_;
};

}  // namespace

// A composite state_read, every child staged, not applied yet.
struct composite_memory::composite_stage final : detail::state_stage {
  struct trim {
    size_t child;
    seq_id_t seq;
    pos_t p0;
  };
  const composite_memory* owner = nullptr;
  uint64_t gen = 0;
  bool committed = false;
  std::vector<std::pair<size_t, std::unique_ptr<detail::state_stage>>> stages;
  std::vector<trim> trims;  // state_partial_only: seq_rm(seq, p0, -1) on the other children

  [[nodiscard]] pos_t seq_pos_max(seq_id_t q) const override {
    if (stages.empty()) {
      return owner->seq_pos_max(q);
    }
    pos_t p = stages.front().second->seq_pos_max(q);
    for (const auto& [i, st] : stages) {
      p = std::min(p, st->seq_pos_max(q));
    }
    return p;
  }
};

// ---------------------------------------------------------------------------
// construction

composite_memory::composite_memory(const model_memory_spec& spec, const memory_params& params,
                                   std::vector<child> children, split_policy split,
                                   memory_info info)
    : spec_(spec),
      params_(params),
      children_(std::move(children)),
      split_(std::move(split)),
      info_(std::move(info)) {
  const auto bad = [&](const std::string& why) {
    throw error(errc::invalid_arg, info_.name + ": " + why);
  };
  if (children_.empty()) {
    bad("a composite needs at least one child");
  }
  if (!split_) {
    bad("no split policy");
  }
  for (size_t i = 0; i < children_.size(); ++i) {
    const child& c = children_[i];
    if (!c.mem || c.comp == nullptr || !c.layers || c.name.empty()) {
      bad("child " + std::to_string(i) + " is incomplete");
    }
    for (size_t j = 0; j < i; ++j) {
      if (children_[j].name == c.name || children_[j].tag == c.tag) {
        bad("children " + std::to_string(j) + " and " + std::to_string(i) +
            " share a name or a state tag");
      }
    }
  }
  order_.resize(children_.size());
  for (size_t i = 0; i < order_.size(); ++i) {
    order_[i] = i;
  }
  layer_owner_.assign(spec_.layers.size(), -1);
  for (size_t il = 0; il < spec_.layers.size(); ++il) {
    for (size_t i = 0; i < children_.size(); ++i) {
      if (!children_[i].layers(static_cast<int32_t>(il))) {
        continue;
      }
      if (layer_owner_[il] >= 0) {
        bad("layer " + std::to_string(il) + " is held by two children");
      }
      layer_owner_[il] = static_cast<int32_t>(i);
    }
  }
}

composite_memory::~composite_memory() = default;

void composite_memory::set_batch_order(std::vector<size_t> order) {
  std::vector<bool> seen(children_.size(), false);
  bool ok = order.size() == children_.size();
  for (const size_t i : order) {
    ok = ok && i < seen.size() && !seen[i];
    if (ok) {
      seen[i] = true;
    }
  }
  if (!ok) {
    throw error(errc::invalid_arg, info_.name + ": the batch order is not a permutation of the " +
                                       std::to_string(children_.size()) + " children");
  }
  order_ = std::move(order);
}

std::optional<pos_t> composite_memory::staged_seq_pos_max(const detail::state_stage& stage,
                                                          size_t i, seq_id_t seq) const {
  const auto* st = dynamic_cast<const composite_stage*>(&stage);
  if (st == nullptr || st->owner != this) {
    return std::nullopt;
  }
  for (const auto& [c, s] : st->stages) {
    if (c == i) {
      return s->seq_pos_max(seq);
    }
  }
  return std::nullopt;
}

memory_i& composite_memory::child_memory(size_t i) const {
  if (i >= children_.size()) {
    throw error(errc::invalid_arg, info_.name + ": child " + std::to_string(i) + " out of range");
  }
  return *children_[i].mem;
}

std::string_view composite_memory::child_name(size_t i) const {
  if (i >= children_.size()) {
    throw error(errc::invalid_arg, info_.name + ": child " + std::to_string(i) + " out of range");
  }
  return children_[i].name;
}

int32_t composite_memory::layer_child(int32_t il) const noexcept {
  if (il < 0 || static_cast<size_t>(il) >= layer_owner_.size()) {
    return -1;
  }
  return layer_owner_[static_cast<size_t>(il)];
}

void composite_memory::fail(errc code, const std::string& what) const {
  throw error(code, info_.name + "::" + what);
}

void composite_memory::check_flags(uint32_t flags, const char* what) const {
  if ((flags & ~static_cast<uint32_t>(state_partial_only)) != 0) {
    fail(errc::invalid_arg, std::string(what) + ": unknown state flags " + std::to_string(flags));
  }
}

std::vector<size_t> composite_memory::sections(uint32_t flags) const {
  std::vector<size_t> sel;
  for (size_t i = 0; i < children_.size(); ++i) {
    if ((flags & state_partial_only) == 0 || children_[i].partial) {
      sel.push_back(i);
    }
  }
  return sel;
}

uint64_t composite_memory::generation() const noexcept {
  uint64_t g = 0;
  for (const child& c : children_) {
    g += c.comp->generation();
  }
  return g;
}

// ---------------------------------------------------------------------------
// batch / update contexts

memory_context_ptr composite_memory::make_batch_context(std::span<const ubatch> ubatches,
                                                        batch_allocr::epoch_token epoch) {
  // prepared in the batch order, stored in child order (attn() forwards by
  // the child index of a layer)
  std::vector<memory_context_ptr> ctxs(children_.size());
  for (const size_t i : order_) {
    memory_context_ptr ctx = children_[i].comp->init_ubatches(ubatches);
    if (ctx->get_status() != memory_status::success) {
      return std::make_unique<composite_context>(ctx->get_status());
    }
    ctxs[i] = std::move(ctx);
  }
  auto res = std::make_unique<composite_context>(
      this, std::move(ctxs), std::vector<ubatch>(ubatches.begin(), ubatches.end()),
      composite_context::kind_t::batch, memory_status::success);
  res->set_epoch(std::move(epoch));
  return res;
}

memory_context_ptr composite_memory::init_batch(batch_allocr& balloc, uint32_t n_ubatch,
                                                bool embd_all) {
  if (n_ubatch == 0 || n_ubatch > params_.n_ubatch) {
    fail(errc::invalid_arg,
         "init_batch: n_ubatch " + std::to_string(n_ubatch) +
             " outside [1, params.n_ubatch = " + std::to_string(params_.n_ubatch) + "]");
  }
  for (uint32_t attempt = 0; attempt < max_split_attempts; ++attempt) {
    balloc.split_reset();
    std::optional<std::vector<ubatch>> ubatches = split_(balloc, n_ubatch, embd_all, attempt);
    if (!ubatches) {
      break;
    }
    if (ubatches->empty() || balloc.n_used() < balloc.n_tokens()) {
      continue;  // this split does not apply or cannot take the whole batch
    }
    memory_context_ptr ctx = make_batch_context(*ubatches, balloc.epoch());
    if (ctx->get_status() == memory_status::success) {
      return ctx;
    }
  }
  return std::make_unique<composite_context>(memory_status::failed_prepare);
}

memory_context_ptr composite_memory::init_ubatches(std::span<const ubatch> ubatches) {
  if (ubatches.empty()) {
    return std::make_unique<composite_context>(memory_status::failed_prepare);
  }
  return make_batch_context(ubatches, {});
}

memory_context_ptr composite_memory::init_full() {
  std::vector<memory_context_ptr> ctxs;
  memory_status st = memory_status::success;
  for (const child& c : children_) {
    ctxs.push_back(c.mem->init_full());
    st = ctxs.size() == 1 ? ctxs.back()->get_status() : combine(st, ctxs.back()->get_status());
  }
  return std::make_unique<composite_context>(this, std::move(ctxs), std::vector<ubatch>{},
                                             composite_context::kind_t::full, st);
}

memory_context_ptr composite_memory::init_update(const shift_fn* fn, bool optimize) {
  std::vector<memory_context_ptr> ctxs;
  memory_status st = memory_status::no_update;
  for (const child& c : children_) {
    ctxs.push_back(c.mem->init_update(fn, optimize));
    st = ctxs.size() == 1 ? ctxs.back()->get_status() : combine(st, ctxs.back()->get_status());
  }
  if (st == memory_status::success && !get_can_shift() && !pending_shift_is_noop()) {
    // a pending shift that this composite cannot perform (V5: it stays
    // pending, init_batch keeps failing; semantics.md S-53); a shift that
    // moves no occupied cell any more is performed (S-63)
    return std::make_unique<composite_context>(memory_status::failed_compute);
  }
  return std::make_unique<composite_context>(this, std::move(ctxs), std::vector<ubatch>{},
                                             composite_context::kind_t::update, st);
}

bool composite_memory::pending_shift_is_noop() const noexcept {
  return std::all_of(children_.begin(), children_.end(),
                     [](const child& c) { return c.comp->pending_shift_is_noop(); });
}

bool composite_memory::get_can_shift() const {
  return std::all_of(children_.begin(), children_.end(),
                     [](const child& c) { return c.mem->get_can_shift(); });
}

// ---------------------------------------------------------------------------
// sequence operations

void composite_memory::clear(bool data) {
  for (const child& c : children_) {
    c.mem->clear(data);
  }
}

bool composite_memory::can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const {
  bool ok = true;
  for (const child& c : children_) {
    ok = c.mem->can_seq_rm(seq, p0, p1) && ok;  // every child checks the ids
  }
  return ok;
}

bool composite_memory::seq_rm(seq_id_t seq, pos_t p0, pos_t p1) {
  if (!can_seq_rm(seq, p0, p1)) {
    return false;  // no child changes (V2)
  }
  bool ok = true;
  for (const child& c : children_) {
    ok = c.mem->seq_rm(seq, p0, p1) && ok;
  }
  return ok;
}

errc composite_memory::check_seq_op(const detail::seq_op& op) const {
  for (const child& c : children_) {
    const errc code = c.comp->check_seq_op(op);
    if (code != errc::ok) {
      return code;
    }
  }
  return errc::ok;
}

void composite_memory::validate_seq_op(const detail::seq_op& op) const {
  for (const child& c : children_) {
    try {
      c.comp->validate_seq_op(op);
    } catch (const error& e) {
      throw error(e.code(), info_.name + ": child '" + c.name + "': " + e.what());
    }
  }
}

bool composite_memory::prepare_apply(memory_context_i& ctx) {
  auto* cc = dynamic_cast<composite_context*>(&ctx);
  return cc != nullptr && cc->owner() == this && cc->prepare_apply();
}

void composite_memory::run_seq_op(const detail::seq_op& op) {
  validate_seq_op(op);  // every child first: an error changes no child (P-ATOM)
  // every child allocates what its operation needs before the first child
  // changes, so that running out of memory changes no child either (V2,
  // semantics.md S-87)
  for (const child& c : children_) {
    c.comp->prepare_seq_op(op);
  }
  for (const child& c : children_) {
    switch (op.kind) {
      case detail::seq_op::cp:
        c.mem->seq_cp(op.seq, op.dst, op.p0, op.p1);
        break;
      case detail::seq_op::keep:
        c.mem->seq_keep(op.seq);
        break;
      case detail::seq_op::add:
        c.mem->seq_add(op.seq, op.p0, op.p1, op.arg);
        break;
      case detail::seq_op::div:
        c.mem->seq_div(op.seq, op.p0, op.p1, op.arg);
        break;
    }
  }
}

void composite_memory::seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) {
  run_seq_op({detail::seq_op::cp, src, dst, p0, p1, 0});
}

void composite_memory::seq_keep(seq_id_t seq) {
  run_seq_op({detail::seq_op::keep, seq, 0, -1, -1, 0});
}

void composite_memory::seq_add(seq_id_t seq, pos_t p0, pos_t p1, pos_t shift) {
  run_seq_op({detail::seq_op::add, seq, 0, p0, p1, shift});
}

void composite_memory::seq_div(seq_id_t seq, pos_t p0, pos_t p1, int d) {
  run_seq_op({detail::seq_op::div, seq, 0, p0, p1, d});
}

pos_t composite_memory::seq_pos_min(seq_id_t seq) const {
  pos_t p = -1;
  for (const child& c : children_) {
    const pos_t q = c.mem->seq_pos_min(seq);
    if (q < 0) {
      return -1;
    }
    p = std::max(p, q);
  }
  return p;
}

pos_t composite_memory::seq_pos_max(seq_id_t seq) const {
  pos_t p = -1;
  for (size_t i = 0; i < children_.size(); ++i) {
    const pos_t q = children_[i].mem->seq_pos_max(seq);
    if (q < 0) {
      return -1;
    }
    p = i == 0 ? q : std::min(p, q);
  }
  return p;
}

// ---------------------------------------------------------------------------
// state: u32 n_sections, then per section u32 tag, u64 n_bytes, payload

size_t composite_memory::state_size(seq_id_t seq, uint32_t flags) const {
  check_flags(flags, "state_size");
  const std::vector<size_t> sel = sections(flags);
  size_t n = sizeof(uint32_t);
  for (size_t i = 0; i < children_.size(); ++i) {
    const size_t s = children_[i].mem->state_size(seq, flags);  // V5 for every child
    if (std::find(sel.begin(), sel.end(), i) != sel.end()) {
      n += sizeof(uint32_t) + sizeof(uint64_t) + s;
    }
  }
  return n;
}

void composite_memory::state_write(io_write_i& io, seq_id_t seq, uint32_t flags) const {
  check_flags(flags, "state_write");
  // every child is asked first: a pending shift (V5) or an invalid id throws
  // before the first byte is written
  std::vector<size_t> sizes(children_.size());
  for (size_t i = 0; i < children_.size(); ++i) {
    sizes[i] = children_[i].mem->state_size(seq, flags);
  }
  const std::vector<size_t> sel = sections(flags);
  put_u32(io, static_cast<uint32_t>(sel.size()));
  for (const size_t i : sel) {
    put_u32(io, children_[i].tag);
    put_u64(io, sizes[i]);
    section_writer w(io);
    children_[i].mem->state_write(w, seq, flags);
    if (w.n_bytes() != sizes[i]) {
      fail(errc::internal, "state_write: child '" + children_[i].name + "' wrote " +
                               std::to_string(w.n_bytes()) + " bytes, its state_size is " +
                               std::to_string(sizes[i]));
    }
  }
}

std::unique_ptr<detail::state_stage> composite_memory::stage_state_read(io_read_i& io, seq_id_t seq,
                                                                        uint32_t flags) {
  check_flags(flags, "state_read");
  if (seq != -1 && (seq < 0 || static_cast<uint32_t>(seq) >= params_.n_seq_max)) {
    fail(errc::invalid_arg, "state_read: sequence id " + std::to_string(seq) + " outside [0, " +
                                std::to_string(params_.n_seq_max) + ")");
  }
  auto st = std::make_unique<composite_stage>();
  st->owner = this;
  st->gen = generation();
  const std::vector<size_t> sel = sections(flags);
  const uint32_t n = get_u32(io);
  if (n != sel.size()) {
    fail(errc::state_format, "state_read: the state has " + std::to_string(n) +
                                 " sections, expected " + std::to_string(sel.size()));
  }
  for (const size_t i : sel) {
    const child& c = children_[i];
    const uint32_t tag = get_u32(io);
    if (tag != c.tag) {
      fail(errc::state_format, "state_read: section tag " + std::to_string(tag) + ", expected " +
                                   std::to_string(c.tag) + " ('" + c.name + "')");
    }
    const uint64_t len = get_u64(io);
    section_reader r(io, len, c.name);
    st->stages.emplace_back(i, c.comp->stage_state_read(r, seq, flags));
    if (r.left() != 0) {
      fail(errc::state_format, "state_read: section '" + c.name + "' has " +
                                   std::to_string(r.left()) + " bytes after its payload");
    }
  }
  // state_partial_only: the other children are truncated behind the restored
  // position of every affected sequence, in the same call (plan section 7)
  if ((flags & state_partial_only) != 0 && !st->stages.empty()) {
    std::vector<seq_id_t> seqs;
    if (seq >= 0) {
      seqs.push_back(seq);
    } else {
      for (uint32_t s = 0; s < params_.n_seq_max; ++s) {
        seqs.push_back(static_cast<seq_id_t>(s));
      }
    }
    for (size_t i = 0; i < children_.size(); ++i) {
      if (std::find(sel.begin(), sel.end(), i) != sel.end()) {
        continue;
      }
      for (const seq_id_t s : seqs) {
        const pos_t p0 = st->seq_pos_max(s) + 1;
        if (p0 > 0 && children_[i].mem->seq_pos_max(s) < p0 - 1) {
          // the child does not hold the sequence up to the restored position
          // (e.g. a checkpoint read into an emptied or shorter sequence): the
          // children would disagree about the history (semantics.md S-63)
          fail(errc::state_mismatch,
               "state_read: child '" + children_[i].name + "' holds sequence " + std::to_string(s) +
                   " only up to position " + std::to_string(children_[i].mem->seq_pos_max(s)) +
                   ", before the restored position " + std::to_string(p0 - 1));
        }
        if (!children_[i].mem->can_seq_rm(s, p0, -1)) {
          fail(errc::state_mismatch, "state_read: child '" + children_[i].name +
                                         "' cannot be truncated to the restored position " +
                                         std::to_string(p0 - 1) + " of sequence " +
                                         std::to_string(s));
        }
        st->trims.push_back({i, s, p0});
      }
    }
  }
  return st;
}

bool composite_memory::commit_state_read(detail::state_stage& stage) noexcept {
  auto* st = dynamic_cast<composite_stage*>(&stage);
  if (st == nullptr || st->owner != this || st->committed || st->gen != generation()) {
    return false;
  }
  st->committed = true;
  for (auto& [i, s] : st->stages) {
    if (!children_[i].comp->commit_state_read(*s)) {
      return false;  // unreachable: no child changed since staging
    }
  }
  // The trims cannot fail once the sections are committed: the ids and the
  // ranges were checked at stage time (can_seq_rm), and the trimmed children
  // are attention caches (the base child of kv_iswa, the attention child of
  // a hybrid without a window), whose seq_rm only erases index nodes and
  // never allocates (kv_cells::seq_rm, semantics.md S-87).
  try {
    for (const composite_stage::trim& t : st->trims) {
      (void)children_[t.child].mem->seq_rm(t.seq, t.p0, -1);
    }
  } catch (...) {
    return false;  // unreachable, see above
  }
  return true;
}

void composite_memory::state_read(io_read_i& io, seq_id_t seq, uint32_t flags) {
  const std::unique_ptr<detail::state_stage> st = stage_state_read(io, seq, flags);
  io.commit_point();
  if (!commit_state_read(*st)) {
    fail(errc::internal, "state_read: the staged state could not be committed");
  }
}

// ---------------------------------------------------------------------------
// diagnostics

uint64_t composite_memory::state_digest() const {
  detail::digest_hasher h;
  h.u64(children_.size());
  for (const child& c : children_) {
    h.u32(c.tag);
    h.u64(c.mem->state_digest());
  }
  return h.value();
}

memory_breakdown composite_memory::get_breakdown() const {
  memory_breakdown b;
  std::vector<memory_breakdown> parts;
  parts.reserve(children_.size());
  for (const child& c : children_) {
    parts.push_back(c.mem->get_breakdown());
    const memory_breakdown& p = parts.back();
    b.k_bytes += p.k_bytes;
    b.v_bytes += p.v_bytes;
    b.r_bytes += p.r_bytes;
    b.s_bytes += p.s_bytes;
    b.cells_used += p.cells_used;
    b.cells_total += p.cells_total;
    b.head_per_stream.insert(b.head_per_stream.end(), p.head_per_stream.begin(),
                             p.head_per_stream.end());
  }
  // every child lists its layers in ascending order: merge in global order
  std::vector<size_t> next(children_.size(), 0);
  for (const int32_t o : layer_owner_) {
    if (o < 0) {
      continue;
    }
    const auto i = static_cast<size_t>(o);
    if (next[i] < parts[i].per_layer.size()) {
      b.per_layer.push_back(parts[i].per_layer[next[i]++]);
    }
  }
  return b;
}

void composite_memory::check_invariants() const {
  for (const child& c : children_) {
    try {
      c.mem->check_invariants();
    } catch (const std::exception& e) {
      throw error(errc::internal,
                  info_.name + " invariant violated: child '" + c.name + "': " + e.what());
    }
  }
}

void composite_memory::dump(std::ostream& os) const {
  os << info_.name << ": " << children_.size() << " children, n_stream " << info_.n_stream << '\n';
  for (const child& c : children_) {
    os << "child '" << c.name << "':\n";
    c.mem->dump(os);
  }
}

// ---------------------------------------------------------------------------
// composite_context

composite_context::composite_context(memory_status status) : status_(status) {}

composite_context::composite_context(composite_memory* mem,
                                     std::vector<memory_context_ptr> children,
                                     std::vector<ubatch> ubatches, kind_t kind,
                                     memory_status status)
    : status_(status),
      mem_(mem),
      children_(std::move(children)),
      ubatches_(std::move(ubatches)),
      kind_(kind),
      gens_(mem->children_.size(), 0),
      done_(children_.size(), false) {
  record_generations();
}

composite_context::~composite_context() = default;

void composite_context::record_generations() noexcept {
  for (size_t i = 0; i < gens_.size(); ++i) {
    gens_[i] = mem_->children_[i].comp->generation();
  }
}

bool composite_context::valid() const noexcept {
  if (mem_ == nullptr || epoch_.expired()) {
    return false;
  }
  for (size_t i = 0; i < gens_.size(); ++i) {
    if (gens_[i] != mem_->children_[i].comp->generation()) {
      return false;
    }
  }
  return true;
}

const memory_context_i* composite_context::child_context(size_t i) const noexcept {
  return i < children_.size() ? children_[i].get() : nullptr;
}

void composite_context::set_epoch(batch_allocr::epoch_token epoch) noexcept {
  // the child contexts of init_ubatches observe no allocator of their own:
  // they share this one, so that none of them outlives its ubatches (L2)
  for (const memory_context_ptr& c : children_) {
    if (auto* kc = dynamic_cast<kv_cache_context*>(c.get()); kc != nullptr) {
      kc->set_epoch(epoch);
    } else if (auto* rc = dynamic_cast<memory_recurrent_context*>(c.get()); rc != nullptr) {
      rc->set_epoch(epoch);
    } else if (auto* cc = dynamic_cast<composite_context*>(c.get()); cc != nullptr) {
      cc->set_epoch(epoch);
    }
  }
  epoch_ = std::move(epoch);
}

bool composite_context::apply() noexcept {
  if (mem_ == nullptr || is_fail(status_) || status_ == memory_status::no_update ||
      kind_ == kind_t::full || broken_ || !valid()) {
    return false;
  }
  if (kind_ == kind_t::update) {
    // a child that failed resumes on a retry of this context or on the next
    // update (S-47); a child that completed its shift is not asked again
    bool any = false;
    bool ok = true;
    for (size_t i = 0; i < children_.size(); ++i) {
      if (children_[i]->get_status() != memory_status::success || done_[i]) {
        continue;
      }
      any = true;
      if (children_[i]->apply()) {
        done_[i] = true;
      } else {
        ok = false;
      }
    }
    record_generations();
    return any && ok;
  }
  if (applied_ || i_cur_ >= ubatches_.size()) {
    return false;
  }
  // every child reserves what its apply allocates before the first child
  // applies, so that running out of memory changes no child (S-79, S-87)
  try {
    if (!prepare_apply()) {
      return false;
    }
  } catch (...) {
    return false;
  }
  const std::vector<size_t>& order = mem_->order_;
  for (size_t k = 0; k < order.size(); ++k) {
    if (!children_[order[k]]->apply()) {
      // unreachable for built-in children once they are prepared; a child
      // that cannot prepare (a C ABI plugin) may still fail here: a child
      // that applied before stays applied, and the context is unusable
      // (semantics.md S-52, S-79)
      broken_ = k > 0;
      record_generations();
      return false;
    }
  }
  applied_ = true;
  record_generations();
  return true;
}

bool composite_context::prepare_apply() {
  if (mem_ == nullptr || kind_ != kind_t::batch || is_fail(status_) ||
      status_ == memory_status::no_update || broken_ || !valid() || applied_ ||
      i_cur_ >= ubatches_.size()) {
    return false;
  }
  for (const size_t i : mem_->order_) {
    if (!mem_->children_[i].comp->prepare_apply(*children_[i])) {
      return false;
    }
  }
  return true;
}

bool composite_context::next() {
  if (mem_ == nullptr || kind_ != kind_t::batch || i_cur_ >= ubatches_.size()) {
    return false;
  }
  for (const memory_context_ptr& c : children_) {
    (void)c->next();
  }
  if (++i_cur_ >= ubatches_.size()) {
    return false;
  }
  applied_ = false;
  return true;
}

const ubatch& composite_context::get_ubatch() const {
  if (kind_ == kind_t::batch && i_cur_ < ubatches_.size() && !epoch_.expired()) {
    return ubatches_[i_cur_];
  }
  if (kind_ == kind_t::full && !children_.empty()) {
    return children_.front()->get_ubatch();
  }
  return empty_ubatch_;
}

attn_context_i* composite_context::first_attn() const noexcept {
  for (const memory_context_ptr& c : children_) {
    if (attn_context_i* a = c->attn(); a != nullptr) {
      return a;
    }
  }
  return nullptr;
}

attn_context_i* composite_context::attn_of(int32_t il) const noexcept {
  if (mem_ == nullptr) {
    return nullptr;
  }
  const int32_t i = mem_->layer_child(il);
  if (i < 0 || static_cast<size_t>(i) >= children_.size()) {
    return nullptr;
  }
  return children_[static_cast<size_t>(i)]->attn();
}

attn_context_i* composite_context::attn() {
  if (mem_ == nullptr || kind_ == kind_t::update) {
    return nullptr;
  }
  return first_attn() != nullptr ? this : nullptr;
}

recr_context_i* composite_context::recr() {
  if (mem_ == nullptr || kind_ == kind_t::update) {
    return nullptr;
  }
  for (const memory_context_ptr& c : children_) {
    if (recr_context_i* r = c->recr(); r != nullptr) {
      return r;
    }
  }
  return nullptr;
}

bool composite_context::has_layer(int32_t il) const noexcept {
  const attn_context_i* a = attn_of(il);
  return a != nullptr && a->has_layer(il);
}

uint32_t composite_context::n_stream() const noexcept {
  const attn_context_i* a = first_attn();
  return a != nullptr ? a->n_stream() : 0;
}

std::span<const uint32_t> composite_context::stream_tokens(uint32_t s) const noexcept {
  const attn_context_i* a = first_attn();
  return a != nullptr ? a->stream_tokens(s) : std::span<const uint32_t>{};
}

std::span<const uint32_t> composite_context::slot_indices(uint32_t s) const noexcept {
  const attn_context_i* a = first_attn();
  return a != nullptr ? a->slot_indices(s) : std::span<const uint32_t>{};
}

uint32_t composite_context::get_n_kv(int32_t il) const noexcept {
  const attn_context_i* a = attn_of(il);
  return a != nullptr ? a->get_n_kv(il) : 0;
}

bool composite_context::cpy_k(int32_t il, const tensor_view& k_cur) noexcept {
  attn_context_i* a = epoch_.expired() ? nullptr : attn_of(il);
  return a != nullptr && a->cpy_k(il, k_cur);
}

bool composite_context::cpy_v(int32_t il, const tensor_view& v_cur) noexcept {
  attn_context_i* a = epoch_.expired() ? nullptr : attn_of(il);
  return a != nullptr && a->cpy_v(il, v_cur);
}

tensor_view composite_context::get_k(int32_t il, uint32_t s) const noexcept {
  const attn_context_i* a = epoch_.expired() ? nullptr : attn_of(il);
  return a != nullptr ? a->get_k(il, s) : tensor_view{};
}

tensor_view composite_context::get_v(int32_t il, uint32_t s) const noexcept {
  const attn_context_i* a = epoch_.expired() ? nullptr : attn_of(il);
  return a != nullptr ? a->get_v(il, s) : tensor_view{};
}

bool composite_context::set_input_kq_mask(int32_t il, uint32_t s, float* dst, size_t row_stride,
                                          mask_flags flags) const noexcept {
  const attn_context_i* a = epoch_.expired() ? nullptr : attn_of(il);
  return a != nullptr && a->set_input_kq_mask(il, s, dst, row_stride, flags);
}

}  // namespace babe::kv
