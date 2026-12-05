// Running example (docs/plan.md section 12): the board example end to end on
// a small model, with the public API only.
//
//   1. history: slot 0 (sequence 0) holds 60 tokens, slot 1 (sequence 1) 30,
//      one KV stream per slot;
//   2. a new prompt of 21 tokens for slot 0 shares 9 tokens with its cache:
//      policies::prompt_cache_reuse keeps cells 0..8 (seq_rm(0, 9, -1));
//   3. prefill of tokens 9..20 in one ubatch: K/V into the cache, the KQ mask
//      and an attention over the cached K/V of every layer;
//   4. decode of the first generated token (position 21);
//   5. the slot is saved with the host envelope, removed and loaded again.
//
// After every step the cell table of the memory is printed (memory_i::dump:
// '.' empty, the sequence id, 'M' shared). The program checks the board
// numbers on the way and exits with 0 on success, 1 otherwise.
//
// Built by the babe_kv build (BABE_KV_BUILD_EXAMPLES) and against an
// installed package (examples/CMakeLists.txt, find_package(babe_kv)).
#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/prompt_cache.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv/version.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace {

namespace kv = babe::kv;

// small model: 2 layers, 2 KV heads of 8 dimensions (n_embd_k_gqa = 16)
constexpr uint32_t n_layer = 2;
constexpr uint32_t n_head_kv = 2;
constexpr uint32_t head_dim = 8;
constexpr uint32_t n_embd = n_head_kv * head_dim;

struct check_failed {
  std::string what;
};

void check(bool ok, const std::string& what) {
  if (!ok) {
    throw check_failed{what};
  }
}

// Deterministic K, V and Q of a token: a function of layer, position and
// element only, so a reused prefix holds exactly what a recomputation would
// write.
float value(uint32_t which, uint32_t il, kv::pos_t pos, uint32_t e) {
  return std::sin(0.05f * static_cast<float>((pos + 1) * static_cast<int32_t>(e + 1 + which)) +
                  static_cast<float>(il));
}

// Element d of head h in cell c of a K or V view of one stream. Both views
// have ne = {head_dim, n_head_kv, n_kv, 1} with ggml strides in bytes; a
// transposed V (v_trans) only has other strides (nb[0] > nb[2]).
float element(const kv::tensor_view& t, uint32_t c, uint32_t h, uint32_t d) {
  const std::byte* p = static_cast<const std::byte*>(t.data) + d * t.nb[0] + h * t.nb[1] +
                       static_cast<size_t>(c) * t.nb[2];
  if (t.type == kv::dtype::f16) {
    uint16_t x = 0;
    std::memcpy(&x, p, sizeof(x));
    return kv::fp16_to_fp32(x);
  }
  float f = 0.0f;
  std::memcpy(&f, p, sizeof(f));
  return f;
}

struct step_result {
  uint32_t n_kv = 0;              // get_n_kv of the last ubatch
  std::vector<uint32_t> visible;  // visible cells per token of stream 0 (last ubatch)
  double checksum = 0.0;          // sum of all attention outputs
};

// One decode call like an engine: batch -> init_batch -> per ubatch apply,
// K/V of every layer into the cache, KQ mask and attention per stream.
step_result decode(kv::memory_i& mem, const kv::memory_params& mp, kv::seq_id_t seq, kv::pos_t p0,
                   uint32_t n) {
  std::vector<kv::pos_t> pos(n);
  std::iota(pos.begin(), pos.end(), p0);
  std::vector<int32_t> n_seq_id(n, 1);
  const kv::seq_id_t seq_ids[1] = {seq};
  std::vector<const kv::seq_id_t*> seq_id(n, seq_ids);
  std::vector<int8_t> output(n, 0);
  output.back() = 1;
  kv::batch_view bv;
  bv.n_tokens = n;
  bv.pos = pos.data();
  bv.n_seq_id = n_seq_id.data();
  bv.seq_id = seq_id.data();
  bv.output = output.data();

  kv::batch_allocr balloc;  // outlives the memory context (contract L2)
  balloc.init(bv, &mem, mp.n_seq_max, /*output_all*/ false);
  const kv::memory_context_ptr mctx = mem.init_batch(balloc, mp.n_ubatch, /*embd_all*/ false);
  check(mctx->get_status() == kv::memory_status::success, "failed to find a memory slot");

  step_result res;
  do {
    check(mctx->apply(), "apply");
    const kv::ubatch& ub = mctx->get_ubatch();
    kv::attn_context_i* a = mctx->attn();
    check(a != nullptr, "attention views");
    std::vector<float> k_cur(static_cast<size_t>(n_embd) * ub.n_tokens);
    std::vector<float> v_cur(k_cur.size());
    std::vector<float> q_cur(k_cur.size());
    for (uint32_t il = 0; il < n_layer; ++il) {
      const auto layer = static_cast<int32_t>(il);
      for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        for (uint32_t e = 0; e < n_embd; ++e) {
          const size_t at = static_cast<size_t>(i) * n_embd + e;
          k_cur[at] = value(0, il, ub.pos[i], e);
          v_cur[at] = value(1, il, ub.pos[i], e);
          q_cur[at] = value(2, il, ub.pos[i], e);
        }
      }
      const std::array<int64_t, 4> ne{n_embd, ub.n_tokens, 1, 1};
      check(a->cpy_k(layer, kv::tensor_view::contiguous(k_cur.data(), kv::dtype::f32, ne)) &&
                a->cpy_v(layer, kv::tensor_view::contiguous(v_cur.data(), kv::dtype::f32, ne)),
            "cpy_k / cpy_v");
      const uint32_t n_kv = a->get_n_kv(layer);
      res.n_kv = n_kv;
      for (uint32_t s = 0; s < a->n_stream(); ++s) {
        const std::span<const uint32_t> toks = a->stream_tokens(s);
        if (toks.empty()) {
          continue;
        }
        std::vector<float> mask(toks.size() * n_kv);
        check(a->set_input_kq_mask(layer, s, mask.data(), n_kv, kv::mask_flags{}), "mask");
        const kv::tensor_view k = a->get_k(layer, s);
        const kv::tensor_view v = a->get_v(layer, s);
        check(k.data != nullptr && v.data != nullptr && k.ne[0] == head_dim &&
                  k.ne[1] == n_head_kv && k.ne[2] == n_kv && v.ne == k.ne,
              "K / V views {head_dim, n_head_kv, n_kv}");
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        if (il == 0) {
          res.visible.clear();
        }
        for (size_t r = 0; r < toks.size(); ++r) {
          const float* mrow = mask.data() + r * n_kv;
          if (il == 0) {
            res.visible.push_back(static_cast<uint32_t>(
                std::count_if(mrow, mrow + n_kv, [](float m) { return std::isfinite(m); })));
          }
          const float* q = q_cur.data() + static_cast<size_t>(toks[r]) * n_embd;
          for (uint32_t h = 0; h < n_head_kv; ++h) {
            // softmax(q k^T * scale + mask) v over the n_kv cells
            std::vector<float> w(n_kv, 0.0f);
            float w_max = -std::numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < n_kv; ++c) {
              if (!std::isfinite(mrow[c])) {
                continue;
              }
              float dot = 0.0f;
              for (uint32_t d = 0; d < head_dim; ++d) {
                dot += q[h * head_dim + d] * element(k, c, h, d);
              }
              w[c] = dot * scale + mrow[c];
              w_max = std::max(w_max, w[c]);
            }
            float w_sum = 0.0f;
            for (uint32_t c = 0; c < n_kv; ++c) {
              w[c] = std::isfinite(mrow[c]) ? std::exp(w[c] - w_max) : 0.0f;
              w_sum += w[c];
            }
            for (uint32_t d = 0; d < head_dim; ++d) {
              float out = 0.0f;
              for (uint32_t c = 0; c < n_kv; ++c) {
                if (w[c] != 0.0f) {
                  out += w[c] * element(v, c, h, d);
                }
              }
              res.checksum += static_cast<double>(out / w_sum);
            }
          }
        }
      }
    }
  } while (mctx->next());
  return res;
}

void print_cells(const kv::memory_i& mem, const std::string& title) {
  std::cout << "\n--- " << title << "\n";
  mem.dump(std::cout);
}

int run() {
  std::cout << "babe_kv " << kv::version_string << ": running example (docs/plan.md section 12)\n";

  const auto reg = kv::memory_registry::with_builtins();  // plugins only from explicit paths
  kv::model_memory_spec spec = kv::model_memory_spec::transformer(n_layer, n_head_kv, head_dim);
  spec.rope = kv::rope_spec{static_cast<int32_t>(head_dim), 0, 10000.0f, 1.0f};
  kv::memory_params mp;
  mp.n_seq_max = 2;    // two slots
  mp.unified = false;  // one KV stream per slot
  mp.kv_size = 64;     // cells per stream
  mp.n_ubatch = 512;
  mp.type_k = kv::dtype::f16;
  mp.type_v = kv::dtype::f16;
  mp.v_trans = true;  // V transposed, as without flash attention

  std::cout << "selection: " << reg->select(spec, mp).describe() << "\n";
  const std::unique_ptr<kv::memory_i> mem = reg->create(spec, mp);
  const kv::memory_breakdown bd = mem->get_breakdown();
  std::cout << mem->info().name << " " << mem->info().version << ": " << mem->info().n_stream
            << " streams, K " << bd.k_bytes << " B, V " << bd.v_bytes << " B\n";
  check(mem->info().name == "kv" && mem->info().n_stream == 2, "kv with 2 streams");

  // 1. history
  (void)decode(*mem, mp, 0, 0, 60);
  (void)decode(*mem, mp, 1, 0, 30);
  print_cells(*mem, "history: slot 0 = seq 0 (pos 0..59), slot 1 = seq 1 (pos 0..29)");
  check(mem->seq_pos_max(0) == 59 && mem->seq_pos_max(1) == 29, "history positions");

  // 2. prompt cache reuse: 9 common tokens
  std::vector<int32_t> cached(60);
  std::iota(cached.begin(), cached.end(), 1000);
  std::vector<int32_t> prompt(cached.begin(), cached.begin() + 9);
  for (int32_t t = 0; t < 12; ++t) {
    prompt.push_back(2000 + t);
  }
  const kv::pos_t n_past = kv::policies::prompt_cache_reuse(*mem, 0, cached, prompt);
  print_cells(*mem, "prompt cache reuse of slot 0: n_past = " + std::to_string(n_past));
  check(n_past == 9 && mem->seq_pos_max(0) == 8, "the common prefix of 9 tokens is kept");

  // 3. prefill of tokens 9..20 (one ubatch): token at pos 9 sees 10 cells,
  //    the one at pos 20 sees 21
  const step_result pre = decode(*mem, mp, 0, n_past, 12);
  print_cells(*mem, "prefill of pos 9..20");
  std::cout << "prefill: n_kv " << pre.n_kv << ", visible cells per token";
  for (const uint32_t v : pre.visible) {
    std::cout << " " << v;
  }
  std::cout << ", attention checksum " << pre.checksum << "\n";
  check(pre.visible.size() == 12 && pre.visible.front() == 10 && pre.visible.back() == 21,
        "causal mask of the prefill");
  check(std::isfinite(pre.checksum), "finite attention output");

  // 4. decode of the first generated token: 22 visible cells
  const step_result dec = decode(*mem, mp, 0, 21, 1);
  print_cells(*mem, "decode of pos 21");
  std::cout << "decode: n_kv " << dec.n_kv << ", visible cells " << dec.visible.front() << "\n";
  check(dec.visible.size() == 1 && dec.visible.front() == 22, "the decoded token sees 22 cells");

  // 5. save the slot (host envelope), remove it, load it again
  const uint64_t digest = mem->state_digest();
  kv::buffer_writer w;
  kv::save_state(*mem, spec, mp, w, 0);
  std::cout << "\nsaved slot 0: " << w.data().size() << " bytes\n";
  check(mem->seq_rm(0, -1, -1), "seq_rm");
  check(mem->seq_pos_max(0) == -1, "slot 0 is empty");
  kv::buffer_reader r(w.data());
  kv::load_state(*mem, spec, mp, r, 0);
  print_cells(*mem, "slot 0 loaded");
  check(mem->seq_pos_max(0) == 21, "slot 0 holds pos 0..21 again");
  mem->check_invariants();
  check(mem->state_digest() == digest, "the state digest after the round trip");
  std::cout << "state digest unchanged after the round trip\n";
  return 0;
}

}  // namespace

int main() {
  try {
    return run();
  } catch (const check_failed& e) {
    std::cerr << "check failed: " << e.what << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
  }
  return 1;
}
