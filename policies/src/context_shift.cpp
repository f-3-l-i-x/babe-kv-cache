#include <babe_kv/error.hpp>
#include <babe_kv/policies/checkpoint_store.hpp>
#include <babe_kv/policies/context_shift.hpp>

#include <algorithm>
#include <cstdint>
#include <string>

namespace babe::kv::policies {

namespace {

void apply_update(memory_i& mem, const shift_fn& fn) {
  const memory_context_ptr u = mem.init_update(&fn, false);
  const memory_status st = u->get_status();
  if (st == memory_status::failed_compute || (st == memory_status::success && !u->apply())) {
    throw error(errc::internal,
                "policies::context_shift: the K-shift failed; the shift is pending (V5)");
  }
}

}  // namespace

pos_t context_shift_discard(pos_t n_tokens, pos_t n_keep, pos_t n_discard) {
  if (n_tokens < 0 || n_keep < 0 || n_discard < 0) {
    throw error(errc::invalid_arg,
                "policies::context_shift: negative n_tokens, n_keep or n_discard");
  }
  const pos_t n_left = n_tokens - n_keep;
  const pos_t nd = n_discard != 0 ? n_discard : n_left / 2;
  return std::clamp<pos_t>(nd, 0, std::max<pos_t>(0, n_left - 1));
}

bool context_shift(memory_i& mem, seq_id_t seq, pos_t n_keep, pos_t n_discard, const shift_fn& fn,
                   checkpoint_store* ckpt) {
  if (seq < 0) {
    throw error(errc::invalid_arg,
                "policies::context_shift: invalid sequence id " + std::to_string(seq));
  }
  if (n_keep < 0 || n_discard < 0) {
    throw error(errc::invalid_arg, "policies::context_shift: negative n_keep or n_discard");
  }
  if (!mem.get_can_shift()) {
    return false;
  }
  const pos_t n_tokens = mem.seq_pos_max(seq) + 1;
  const pos_t nd = context_shift_discard(n_tokens, n_keep, n_discard);
  if (nd == 0) {
    apply_update(mem, fn);  // a shift that was already pending
    return true;
  }
  const pos_t p_rest = n_keep + nd;
  if (!mem.can_seq_rm(seq, n_keep, p_rest)) {
    return false;  // V3: seq_rm would refuse
  }
  // The seq_add must not fail after the seq_rm. A memory refuses a seq_add
  // (shared cells, S-21) before it changes anything (V2), but not every
  // memory has a dry run (the C ABI has none), so the tail is first lifted
  // out of the way: if that is refused, nothing has changed. The second
  // seq_add moves the same cells and cannot be refused. The accumulated
  // shift of every cell is -nd, as with llama-server's two calls.
  const pos_t lift = n_tokens;
  if (static_cast<int64_t>(n_tokens) + lift > max_pos) {
    throw error(errc::invalid_arg, "policies::context_shift: positions too large");
  }
  try {
    mem.seq_add(seq, p_rest, n_tokens, lift);
  } catch (const error&) {
    return false;
  }
  if (!mem.seq_rm(seq, n_keep, p_rest)) {
    throw error(errc::internal, "policies::context_shift: seq_rm refused after can_seq_rm");
  }
  mem.seq_add(seq, p_rest + lift, n_tokens + lift, -(nd + lift));
  if (ckpt != nullptr) {
    ckpt->clear(seq);
  }
  apply_update(mem, fn);
  return true;
}

}  // namespace babe::kv::policies
