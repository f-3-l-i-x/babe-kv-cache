#include <babe_kv/error.hpp>
#include <babe_kv/policies/context_shift.hpp>
#include <babe_kv/policies/prompt_cache.hpp>
#include <babe_kv/policies/rollback.hpp>
#include <babe_kv_testkit/engine_sim.hpp>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace babe::kv::testkit {

using policies::common_prefix;

engine_sim::engine_sim(memory_i& mem, const engine_config& cfg, const shift_fn* fn)
    : mem_(mem),
      cfg_(cfg),
      slots_(cfg.n_slots),
      ckpt_(cfg.n_ctx_checkpoints, cfg.checkpoint_min_step) {
  if (cfg.n_slots == 0 || cfg.n_batch == 0 || cfg.n_ubatch == 0) {
    throw error(errc::invalid_arg, "engine_sim: n_slots, n_batch and n_ubatch must be >= 1");
  }
  if (fn != nullptr && *fn) {
    fn_ = *fn;
  }
}

const std::vector<int32_t>& engine_sim::tokens(int slot) const {
  return slots_.at(static_cast<size_t>(slot)).tokens;
}

bool engine_sim::processing(int slot) const {
  return slots_.at(static_cast<size_t>(slot)).processing;
}

int engine_sim::select_slot(std::span<const int32_t> prompt, float* sim, bool* by_sim) const {
  int best = -1;
  float f_best = 0.0f;
  if (cfg_.slot_prompt_similarity != 0.0f && !prompt.empty()) {
    for (size_t i = 0; i < slots_.size(); ++i) {
      const slot_state& s = slots_[i];
      if (s.processing || s.tokens.empty()) {
        continue;
      }
      const size_t lcp = common_prefix(s.tokens, prompt);
      const float f = static_cast<float>(lcp) / static_cast<float>(prompt.size());
      if (f > f_best && f > cfg_.slot_prompt_similarity) {  // strict, ties keep the first
        f_best = f;
        best = static_cast<int>(i);
      }
    }
  }
  if (by_sim != nullptr) {
    *by_sim = best >= 0;
  }
  if (best < 0) {
    // idle slots: empty ones first, then the least recently used (stable)
    std::vector<size_t> idle;
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (!slots_[i].processing) {
        idle.push_back(i);
      }
    }
    std::stable_sort(idle.begin(), idle.end(), [&](size_t a, size_t b) {
      const bool ea = slots_[a].tokens.empty();
      const bool eb = slots_[b].tokens.empty();
      if (ea != eb) {
        return ea;
      }
      return slots_[a].t_last_used < slots_[b].t_last_used;
    });
    if (!idle.empty()) {
      best = static_cast<int>(idle.front());
      f_best = prompt.empty()
                   ? 0.0f
                   : static_cast<float>(common_prefix(slots_[idle.front()].tokens, prompt)) /
                         static_cast<float>(prompt.size());
    }
  }
  if (sim != nullptr) {
    *sim = f_best;
  }
  return best;
}

int engine_sim::decode(seq_id_t seq, pos_t p0, uint32_t n, bool last_output) {
  ++n_decode_;
  // llama_context::decode applies pending updates (K-shift) first
  {
    memory_context_ptr u = mem_.init_update(fn_ ? &*fn_ : nullptr, false);
    if (u->get_status() == memory_status::success) {
      if (!u->apply()) {
        return -2;
      }
    } else if (u->get_status() == memory_status::failed_compute) {
      return -2;
    }
  }
  std::vector<pos_t> pos(n);
  std::vector<int32_t> n_seq_id(n, 1);
  std::vector<const seq_id_t*> seq_ptr(n, &seq);
  std::vector<int8_t> out(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    pos[i] = p0 + static_cast<pos_t>(i);
  }
  if (last_output && n > 0) {
    out.back() = 1;
  }
  batch_view v;
  v.n_tokens = n;
  v.pos = pos.data();
  v.n_seq_id = n_seq_id.data();
  v.seq_id = seq_ptr.data();
  v.output = out.data();
  try {
    balloc_.init(v, &mem_, cfg_.n_slots, false);
  } catch (const error&) {
    return -1;
  }
  memory_context_ptr ctx = mem_.init_batch(balloc_, std::min(cfg_.n_ubatch, n), false);
  if (ctx->get_status() == memory_status::failed_prepare) {
    return 1;  // "failed to find a memory slot"
  }
  if (ctx->get_status() != memory_status::success) {
    return -2;
  }
  rollback_refused_.clear();
  do {
    const bool ok = ctx->apply();
    const ubatch& ub = ctx->get_ubatch();
    if (!ok || (compute_ && !compute_(*ctx, ub))) {
      // llama_context::decode: remove the positions of the failed ubatch
      rollback_refused_ = policies::rollback_ubatch(mem_, ub);
      return -3;
    }
  } while (ctx->next());
  return 0;
}

bool engine_sim::try_clear_idle_slots() {
  if (!cfg_.unified) {
    return false;
  }
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (!slots_[i].processing && !slots_[i].tokens.empty()) {
      prompt_clear(static_cast<int>(i));
      return true;  // one slot at a time
    }
  }
  return false;
}

void engine_sim::prompt_clear(int slot) {
  (void)mem_.seq_rm(slot, -1, -1);
  slots_.at(static_cast<size_t>(slot)).tokens.clear();
}

void engine_sim::release(int slot) {
  slot_state& s = slots_.at(static_cast<size_t>(slot));
  s.processing = false;
  s.t_last_used = ++clock_;
}

prompt_result engine_sim::process_prompt(std::span<const int32_t> prompt, int id_slot) {
  prompt_result res;
  res.slot = id_slot >= 0 ? id_slot : select_slot(prompt, &res.similarity, &res.by_similarity);
  if (res.slot < 0 || static_cast<size_t>(res.slot) >= slots_.size()) {
    res.error = "no slot available";
    res.slot = -1;
    return res;
  }
  slot_state& s = slots_[static_cast<size_t>(res.slot)];
  if (id_slot >= 0 && !prompt.empty()) {
    res.similarity =
        static_cast<float>(common_prefix(s.tokens, prompt)) / static_cast<float>(prompt.size());
  }
  s.processing = true;

  if (prompt.size() >= cfg_.n_ctx_slot) {
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "request (%zu tokens) exceeds the available context size (%u tokens), try "
                  "increasing it",
                  prompt.size(), cfg_.n_ctx_slot);
    res.error = buf;
    release(res.slot);
    return res;
  }

  // reuse what the slot holds (common prefix, chunks, checkpoints); a full
  // hit recomputes the last token (logits)
  policies::reuse_options ro;
  ro.n_cache_reuse = cfg_.n_cache_reuse;
  ro.shift = fn_ ? &*fn_ : nullptr;
  const policies::reuse_result rr = policies::prompt_cache_reuse(
      mem_, res.slot, s.tokens, prompt, cfg_.n_ctx_checkpoints > 0 ? &ckpt_ : nullptr, ro);
  const auto n_past = static_cast<size_t>(rr.n_past);
  s.tokens.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(n_past));
  s.n_prompt = prompt.size();
  res.n_past = rr.n_past;
  res.from_checkpoint = rr.from_checkpoint;
  res.full_reprocess = rr.full_reprocess;
  res.n_chunks = rr.n_chunks;

  // prompt processing in n_batch rounds (server update_slots / decode)
  size_t off = n_past;
  uint32_t n_batch = cfg_.n_batch;
  while (off < prompt.size()) {
    const auto n = static_cast<uint32_t>(std::min<size_t>(n_batch, prompt.size() - off));
    if (cfg_.n_ctx_checkpoints > 0 && !s.tokens.empty()) {
      // the server checkpoints what the slot holds before llama_decode
      (void)ckpt_.maybe_checkpoint(mem_, res.slot, mem_.seq_pos_max(res.slot));
    }
    decode_attempt a;
    a.off = static_cast<uint32_t>(off);
    a.n_batch = n_batch;
    a.n_tokens = n;
    a.ret = decode(res.slot, static_cast<pos_t>(off), n, off + n == prompt.size());
    if (a.ret == 0) {
      res.attempts.push_back(a);
      s.tokens.insert(s.tokens.end(), prompt.begin() + static_cast<std::ptrdiff_t>(off),
                      prompt.begin() + static_cast<std::ptrdiff_t>(off + n));
      off += n;
      n_batch = cfg_.n_batch;  // restored after every successful round
      continue;
    }
    std::string err;
    if (n_batch == 1 && a.ret == 1) {
      err = "Context size has been exceeded.";
    }
    if (a.ret == -1) {
      err = "Invalid input batch.";
    }
    if (a.ret < -1) {
      err = "Compute error.";
    }
    if (!err.empty()) {
      res.attempts.push_back(a);
      for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].processing) {
          release(static_cast<int>(i));
          prompt_clear(static_cast<int>(i));
        }
      }
      res.error = err;
      return res;
    }
    // retry: purge an idle slot, otherwise halve the batch
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (cfg_.unified && !slots_[i].processing && !slots_[i].tokens.empty()) {
        a.cleared_slot = static_cast<int>(i);
        break;
      }
    }
    if (!try_clear_idle_slots()) {
      a.cleared_slot = -1;
      n_batch /= 2;
    }
    res.attempts.push_back(a);
  }
  s.t_last_used = ++clock_;
  res.ok = true;
  return res;
}

int engine_sim::generate(int slot, int32_t token) {
  slot_state& s = slots_.at(static_cast<size_t>(slot));
  if (s.tokens.size() + 1 >= cfg_.n_ctx_slot) {
    // server pre_decode: context shift of a full generating slot
    bool shifted = false;
    if (cfg_.ctx_shift) {
      const auto n_ctx = static_cast<int64_t>(cfg_.n_ctx_slot);
      int64_t n_keep = cfg_.n_keep < 0 ? static_cast<int64_t>(s.n_prompt) : cfg_.n_keep;
      n_keep = std::max<int64_t>(0, std::min<int64_t>(n_ctx - 4, n_keep));
      const auto n_tokens = static_cast<pos_t>(s.tokens.size());
      const pos_t nd =
          policies::context_shift_discard(n_tokens, static_cast<pos_t>(n_keep), cfg_.n_discard);
      const shift_fn none;
      shifted = policies::context_shift(mem_, slot, static_cast<pos_t>(n_keep), cfg_.n_discard,
                                        fn_ ? *fn_ : none, &ckpt_);
      if (shifted) {
        const auto first = s.tokens.begin() + static_cast<std::ptrdiff_t>(n_keep);
        s.tokens.erase(first, first + nd);
        ++n_shift_;
      }
    }
    if (!shifted || s.tokens.size() + 1 >= cfg_.n_ctx_slot) {
      release(slot);
      return ret_ctx_full;  // "context shift is disabled"
    }
  }
  const int ret = decode(slot, static_cast<pos_t>(s.tokens.size()), 1, true);
  if (ret == 0) {
    s.tokens.push_back(token);
  }
  return ret;
}

}  // namespace babe::kv::testkit
