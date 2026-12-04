#include <babe_kv/error.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/policies/checkpoint_store.hpp>
#include <babe_kv/policies/prompt_cache.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace babe::kv::policies {

namespace {

bool is_recurrent_kind(memory_kind k) noexcept {
  return k == memory_kind::recurrent || k == memory_kind::hybrid;
}

pos_t to_pos(size_t n) noexcept {
  return static_cast<pos_t>(std::min<size_t>(n, static_cast<size_t>(max_pos)));
}

void check_seq(seq_id_t seq, const char* what) {
  if (seq < 0) {
    throw error(errc::invalid_arg,
                std::string("policies::") + what + ": invalid sequence id " + std::to_string(seq));
  }
}

// llama-server's n_cache_reuse (server-context.cpp:4135-4190): moves chunks
// of >= n_cache_reuse cached tokens that reappear in the prompt after the
// common prefix to their new positions. Returns the new n_past.
size_t reuse_chunks(memory_i& mem, seq_id_t seq, std::span<const int32_t> cached,
                    std::span<const int32_t> prompt, size_t n_past, const reuse_options& opts,
                    reuse_result& res) {
  size_t head_c = n_past;  // cache
  size_t head_p = n_past;  // prompt
  while (head_c < cached.size() && head_p < prompt.size()) {
    size_t n_match = 0;
    while (head_c + n_match < cached.size() && head_p + n_match < prompt.size() &&
           cached[head_c + n_match] == prompt[head_p + n_match]) {
      ++n_match;
    }
    if (n_match < opts.n_cache_reuse) {
      ++head_c;
      continue;
    }
    const pos_t p = to_pos(head_p);
    const pos_t c = to_pos(head_c);
    const pos_t c_end = to_pos(head_c + n_match);
    if (!mem.seq_rm(seq, p, c)) {
      break;
    }
    try {
      mem.seq_add(seq, c, c_end, p - c);
    } catch (const error&) {
      // seq_add refused before any change (V2): [0, n_past) is intact, the
      // chunk stays behind and is trimmed with the rest
      break;
    }
    n_past += n_match;
    head_c += n_match;
    head_p += n_match;
    ++res.n_chunks;
    res.n_chunk_tokens += static_cast<uint32_t>(n_match);
  }
  return n_past;
}

}  // namespace

size_t common_prefix(std::span<const int32_t> cached, std::span<const int32_t> prompt) noexcept {
  size_t n = 0;
  while (n < cached.size() && n < prompt.size() && cached[n] == prompt[n]) {
    ++n;
  }
  return n;
}

float similarity(size_t n_common, size_t n_prompt) noexcept {
  if (n_prompt == 0) {
    return 0.0f;
  }
  return static_cast<float>(n_common) / static_cast<float>(n_prompt);
}

pos_t first_visible(const memory_info& info, pos_t p) noexcept {
  if (info.swa == swa_type::none || p <= 0) {
    return 0;
  }
  // masking is monotone in the cell position for cells at or before p:
  // binary search for the first visible one in [0, p]
  pos_t lo = 0;
  pos_t hi = p + 1;  // p itself if every earlier cell is masked (p is always kept)
  while (lo < hi) {
    const pos_t mid = lo + (hi - lo) / 2;
    if (kv_cache::is_masked_swa(info.n_swa, info.swa, mid, p)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return std::min(lo, p);
}

bool can_continue_at(const memory_info& info, pos_t pos_min, pos_t pos_max, pos_t n_past) noexcept {
  if (n_past <= 0) {
    return true;
  }
  if (pos_min < 0 || pos_max < pos_min) {
    return false;
  }
  if (is_recurrent_kind(info.kind)) {
    return static_cast<int64_t>(pos_max) + 1 == n_past;
  }
  return pos_max >= n_past - 1 && pos_min <= first_visible(info, n_past);
}

bool can_reuse_prefix(const memory_i& mem, seq_id_t seq, pos_t n_past) {
  check_seq(seq, "can_reuse_prefix");
  if (n_past <= 0) {
    return true;
  }
  return can_continue_at(mem.info(), mem.seq_pos_min(seq), mem.seq_pos_max(seq), n_past);
}

reuse_result prompt_cache_reuse(memory_i& mem, seq_id_t seq, std::span<const int32_t> cached,
                                std::span<const int32_t> prompt, checkpoint_store* ckpt,
                                const reuse_options& opts) {
  check_seq(seq, "prompt_cache_reuse");
  reuse_result res;
  res.n_prefix = common_prefix(cached, prompt);
  size_t n_past = res.n_prefix;

  // 1b. chunk reuse (n_cache_reuse): only for attention memories that hold
  //     every cached position and can shift, with a shift function
  const memory_info& info = mem.info();
  if (opts.n_cache_reuse > 0 && opts.shift != nullptr && *opts.shift &&
      !is_recurrent_kind(info.kind) && n_past < cached.size() && n_past < prompt.size() &&
      mem.get_can_shift() && mem.seq_pos_min(seq) == 0 &&
      static_cast<int64_t>(mem.seq_pos_max(seq)) + 1 == static_cast<int64_t>(cached.size())) {
    n_past = reuse_chunks(mem, seq, cached, prompt, n_past, opts, res);
    if (res.n_chunks > 0) {
      (void)mem.seq_rm(seq, to_pos(n_past), -1);
      const memory_context_ptr u = mem.init_update(opts.shift, false);
      const memory_status st = u->get_status();
      if (st == memory_status::failed_compute || (st == memory_status::success && !u->apply())) {
        throw error(errc::internal,
                    "policies::prompt_cache_reuse: the K-shift of the reused chunks failed; the "
                    "shift is pending");
      }
    }
  }

  // full hit: evaluate at least one token (server [TAG_PROMPT_LOGITS])
  if (n_past == prompt.size() && n_past > 0) {
    --n_past;
  }
  res.n_past = to_pos(n_past);

  // 2. keep the live state
  if (can_reuse_prefix(mem, seq, res.n_past) && mem.seq_rm(seq, res.n_past, -1)) {
    // keep
  } else if (const std::optional<pos_t> r = ckpt != nullptr
                                                ? ckpt->restore_at_or_before(mem, seq, res.n_past)
                                                : std::nullopt) {
    // 3. a checkpoint
    res.n_past = *r;
    res.from_checkpoint = true;
  } else {
    // 4. full re-processing
    if (!mem.seq_rm(seq, -1, -1)) {
      throw error(errc::internal, "policies::prompt_cache_reuse: seq_rm(seq, -1, -1) refused");
    }
    res.full_reprocess = res.n_past > 0;
    res.n_past = 0;
  }
  if (ckpt != nullptr) {
    // server: erase checkpoints with pos_max > pos_next or n_tokens > n_prefix
    const int64_t keep_below =
        std::min<int64_t>(static_cast<int64_t>(res.n_past) + 1, static_cast<int64_t>(res.n_prefix));
    ckpt->invalidate_after(seq, static_cast<pos_t>(std::max<int64_t>(keep_below, 0)));
  }
  return res;
}

pos_t prompt_cache_reuse(memory_i& mem, seq_id_t seq, std::span<const int32_t> cached,
                         std::span<const int32_t> prompt, checkpoint_store* ckpt) {
  return prompt_cache_reuse(mem, seq, cached, prompt, ckpt, reuse_options{}).n_past;
}

}  // namespace babe::kv::policies
