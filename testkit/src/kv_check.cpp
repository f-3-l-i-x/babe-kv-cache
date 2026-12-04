#include "kv_check.hpp"

#include <babe_kv/dtype.hpp>
#include <babe_kv/kv_cells.hpp>
#include <babe_kv_testkit/ggml_oracle.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <sstream>
#include <utility>

namespace babe::kv::testkit::check {

namespace {

std::string seq_list(const seq_set& s) {
  std::string r = "{";
  bool first = true;
  s.for_each([&](seq_id_t q) {
    r += (first ? "" : ",") + std::to_string(q);
    first = false;
  });
  return r + "}";
}

}  // namespace

std::string vec_str(std::span<const uint32_t> v) {
  std::string r = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    r += (i != 0 ? "," : "") + std::to_string(v[i]);
  }
  return r + "]";
}

std::string diff_kv_state(const kv_cache& kv, const shadow_kv& sh) {
  std::ostringstream os;
  if (kv.has_pending_shift() != sh.pending_shift()) {
    os << "pending shift: cache " << kv.has_pending_shift() << ", model " << sh.pending_shift();
    return os.str();
  }
  for (uint32_t s = 0; s < sh.n_stream(); ++s) {
    const kv_cells& c = kv.cells(s);
    if (kv.head(s) != sh.head(s)) {
      os << "stream " << s << ": head " << kv.head(s) << ", model " << sh.head(s);
      return os.str();
    }
    if (c.get_used() != sh.used(s) || c.used_max_p1() != sh.used_max_p1(s)) {
      os << "stream " << s << ": used " << c.get_used() << "/" << c.used_max_p1() << ", model "
         << sh.used(s) << "/" << sh.used_max_p1(s);
      return os.str();
    }
    if (c.get_has_shift() != sh.has_shift(s)) {
      os << "stream " << s << ": has_shift " << c.get_has_shift() << ", model " << sh.has_shift(s);
      return os.str();
    }
    for (uint32_t i = 0; i < sh.size(); ++i) {
      const shadow_cell& m = sh.cell(s, i);
      std::vector<seq_id_t> seqs;
      c.seq_get_all(i).for_each([&](seq_id_t q) { seqs.push_back(q); });
      if (c.pos_get(i) != m.pos || seqs != m.seqs || c.get_shift(i) != m.shift) {
        os << "stream " << s << " cell " << i << ": cache pos " << c.pos_get(i) << " seqs "
           << seq_list(c.seq_get_all(i)) << " shift " << c.get_shift(i) << ", model pos " << m.pos
           << " shift " << m.shift;
        return os.str();
      }
    }
  }
  for (seq_id_t q = 0; q < static_cast<seq_id_t>(sh.config().n_seq_max); ++q) {
    if (kv.seq_pos_min(q) != sh.seq_pos_min(q) || kv.seq_pos_max(q) != sh.seq_pos_max(q)) {
      os << "seq " << q << ": pos [" << kv.seq_pos_min(q) << ", " << kv.seq_pos_max(q)
         << "], model [" << sh.seq_pos_min(q) << ", " << sh.seq_pos_max(q) << "]";
      return os.str();
    }
  }
  const memory_breakdown b = kv.get_breakdown();
  uint32_t used = 0;
  for (uint32_t s = 0; s < sh.n_stream(); ++s) {
    used += sh.used(s);
  }
  if (b.cells_used != used || b.cells_total != sh.size() * sh.n_stream()) {
    os << "breakdown: used " << b.cells_used << " of " << b.cells_total << ", model " << used;
    return os.str();
  }
  return {};
}

const std::vector<std::byte>& kv_rows::expected_row(uint64_t payload, int32_t il, bool is_v) {
  const auto key = std::make_tuple(payload, il, is_v);
  const auto it = expected_.find(key);
  if (it != expected_.end()) {
    return it->second;
  }
  const uint32_t n = n_embd();
  const dtype t = is_v ? cfg_.type_v : cfg_.type_k;
  std::vector<std::byte> bytes(row_bytes(t, n));
  if (payload != 0) {
    std::vector<float> vals(n);
    for (uint32_t d = 0; d < n; ++d) {
      vals[d] = payload_value(payload, il, is_v, d);
    }
    // independent of babe's converters (ops::convert_row / from_f32): the
    // transcribed ggml reference (fp32 -> fp16 float trick, q8_0 _ref)
    switch (t) {
      case dtype::f32:
        std::memcpy(bytes.data(), vals.data(), sizeof(float) * n);
        break;
      case dtype::f16:
        for (uint32_t d = 0; d < n; ++d) {
          const uint16_t h = oracle::ggml_fp32_to_fp16(vals[d]);
          std::memcpy(bytes.data() + sizeof(uint16_t) * d, &h, sizeof h);
        }
        break;
      case dtype::q8_0: {
        static_assert(sizeof(oracle::block_q8_0) == 34);
        std::vector<oracle::block_q8_0> blocks(n / 32);
        oracle::quantize_row_q8_0_ref(vals.data(), blocks.data(), n);
        std::memcpy(bytes.data(), blocks.data(), blocks.size() * sizeof(oracle::block_q8_0));
        break;
      }
    }
  }
  return expected_.emplace(key, std::move(bytes)).first->second;
}

std::vector<std::byte> kv_rows::cell_bytes(const kv_cache& kv, int32_t il, bool is_v, uint32_t s,
                                           uint32_t i) const {
  const tensor_view t = is_v ? kv.v_tensor(il) : kv.k_tensor(il);
  const auto* base = static_cast<const std::byte*>(t.data) + static_cast<size_t>(s) * t.nb[2];
  if (!is_v || !cfg_.v_trans) {
    const size_t rb = row_bytes(t.type, n_embd());
    std::vector<std::byte> r(rb);
    std::memcpy(r.data(), base + static_cast<size_t>(i) * t.nb[1], rb);
    return r;
  }
  const size_t es = t.nb[0];
  std::vector<std::byte> r(es * n_embd());
  for (uint32_t j = 0; j < n_embd(); ++j) {
    std::memcpy(r.data() + j * es, base + j * t.nb[1] + static_cast<size_t>(i) * es, es);
  }
  return r;
}

std::string kv_rows::diff_data(const kv_cache& kv, const shadow_kv& sh) {
  for (const int32_t il : kv.layer_ids()) {
    for (uint32_t s = 0; s < sh.n_stream(); ++s) {
      for (uint32_t i = 0; i < sh.size(); ++i) {
        const uint64_t e = sh.data(s, i);
        const shadow_cell& c = sh.cell(s, i);
        if (!c.empty() && c.payload != e) {
          return "model: stream " + std::to_string(s) + " cell " + std::to_string(i) +
                 " holds token " + std::to_string(c.payload) + " but data of " + std::to_string(e);
        }
        for (const bool is_v : {false, true}) {
          if (cell_bytes(kv, il, is_v, s, i) != expected_row(e, il, is_v)) {
            return std::string(is_v ? "V" : "K") + " bytes of layer " + std::to_string(il) +
                   " stream " + std::to_string(s) + " cell " + std::to_string(i) +
                   " differ from payload " + std::to_string(e);
          }
        }
      }
    }
  }
  return {};
}

std::string kv_rows::diff_view(const tensor_view& v, int32_t il, bool is_v, uint32_t s,
                               uint32_t n_kv, const shadow_kv& sh) {
  const char* what = is_v ? "get_v" : "get_k";
  const dtype t = is_v ? cfg_.type_v : cfg_.type_k;
  const std::array<int64_t, 4> ne{cfg_.head_dim, 2, n_kv, 1};
  if (v.data == nullptr || v.type != t || v.ne != ne) {
    return std::string(what) + " of layer " + std::to_string(il) + " stream " + std::to_string(s) +
           ": no view or wrong shape";
  }
  const bool trans = is_v && cfg_.v_trans;
  const size_t rb = row_bytes(t, cfg_.head_dim);
  const size_t es = traits(t).block_bytes;
  if (!trans && v.nb[0] != es) {
    return std::string(what) + ": nb[0] is not the block size";
  }
  for (uint32_t c = 0; c < n_kv; ++c) {
    const std::vector<std::byte>& er = expected_row(sh.data(s, c), il, is_v);
    for (uint32_t h = 0; h < 2; ++h) {
      bool same = true;
      if (!trans) {
        same = std::memcmp(v.row(h, c), er.data() + h * rb, rb) == 0;
      } else {
        for (uint32_t j = 0; j < cfg_.head_dim && same; ++j) {
          const std::byte* p = v.row(h, c) + static_cast<size_t>(j) * v.nb[0];
          same = std::memcmp(p, er.data() + (h * cfg_.head_dim + j) * es, es) == 0;
        }
      }
      if (!same) {
        return std::string(what) + " of layer " + std::to_string(il) + " stream " +
               std::to_string(s) + ": head " + std::to_string(h) + " of cell " + std::to_string(c) +
               " differs from payload " + std::to_string(sh.data(s, c));
      }
    }
  }
  return {};
}

std::string kv_rows::write_ubatch(attn_context_i& a, std::span<const int32_t> layers,
                                  const shadow_kv& sh, const shadow_ubatch& sub,
                                  const shadow_slot& slot) {
  const size_t n_groups = slot.idxs.size();
  const size_t n_tok = sub.n_tokens();
  const size_t per = n_tok / n_groups;
  const uint32_t n = n_embd();
  std::vector<float> kr(n_tok * n);
  std::vector<float> vr(n_tok * n);
  for (const int32_t il : layers) {
    for (size_t g = 0; g < n_groups; ++g) {
      for (size_t q = 0; q < per; ++q) {
        const uint64_t e = sh.data(slot.strm[g], slot.idxs[g][q]);
        const size_t t = g * per + q;
        for (uint32_t d = 0; d < n; ++d) {
          kr[t * n + d] = payload_value(e, il, false, d);
          vr[t * n + d] = payload_value(e, il, true, d);
        }
      }
    }
    // alternate the two accepted input shapes
    const auto nt = static_cast<int64_t>(n_tok);
    const std::array<int64_t, 4> ne = il % 2 == 0 ? std::array<int64_t, 4>{n, nt, 1, 1}
                                                  : std::array<int64_t, 4>{cfg_.head_dim, 2, nt, 1};
    if (!a.cpy_k(il, tensor_view::contiguous(kr.data(), dtype::f32, ne)) ||
        !a.cpy_v(il, tensor_view::contiguous(vr.data(), dtype::f32, ne))) {
      return "cpy_k / cpy_v refused layer " + std::to_string(il);
    }
  }
  return {};
}

std::string diff_kv_mask(const attn_context_i& a, int32_t il, const shadow_kv& sh,
                         const shadow_ubatch& sub, const shadow_slot& slot,
                         bool check_slot_indices) {
  const uint32_t n_kv = sh.n_kv(slot);
  if (a.get_n_kv(il) != n_kv) {
    return "layer " + std::to_string(il) + ": n_kv " + std::to_string(a.get_n_kv(il)) + ", model " +
           std::to_string(n_kv);
  }
  const size_t n_groups = slot.idxs.size();
  const size_t per = sub.n_tokens() / n_groups;
  for (uint32_t s = 0; s < sh.n_stream(); ++s) {
    std::vector<uint32_t> want_toks;
    std::vector<uint32_t> want_idx;
    for (size_t g = 0; g < n_groups; ++g) {
      if (slot.strm[g] != s) {
        continue;
      }
      for (size_t q = 0; q < per; ++q) {
        want_toks.push_back(static_cast<uint32_t>(g * per + q));
      }
      want_idx = slot.idxs[g];
    }
    const auto toks = a.stream_tokens(s);
    const auto idxs = a.slot_indices(s);
    if (!std::equal(toks.begin(), toks.end(), want_toks.begin(), want_toks.end()) ||
        (check_slot_indices &&
         !std::equal(idxs.begin(), idxs.end(), want_idx.begin(), want_idx.end()))) {
      return "stream " + std::to_string(s) + ": stream_tokens " + vec_str(toks) + " slot_indices " +
             vec_str(idxs) + ", model " + vec_str(want_toks) + " " + vec_str(want_idx);
    }
    if (toks.empty()) {
      continue;
    }
    for (const bool causal : {true, false}) {
      const size_t stride = static_cast<size_t>(n_kv) + 3;  // row_stride > n_kv
      std::vector<float> m(toks.size() * stride, 7.0f);
      if (!a.set_input_kq_mask(il, s, m.data(), stride, mask_flags{causal, false})) {
        return "set_input_kq_mask refused layer " + std::to_string(il) + " stream " +
               std::to_string(s);
      }
      for (size_t r = 0; r < toks.size(); ++r) {
        const uint32_t t = toks[r];
        const seq_id_t seq = sub.seqs[t][0];
        const pos_t p = sub.pos[t];
        for (size_t j = 0; j < stride; ++j) {
          const float v = m[r * stride + j];
          bool good = false;
          if (j >= n_kv) {
            good = v == 7.0f;  // never written beyond n_kv
          } else if (sh.visible(s, static_cast<uint32_t>(j), seq, p, causal)) {
            good = v == 0.0f;
          } else {
            good = std::isinf(v) && v < 0;
          }
          if (!good) {
            return "layer " + std::to_string(il) + " stream " + std::to_string(s) + " token " +
                   std::to_string(t) + " (seq " + std::to_string(seq) + " pos " +
                   std::to_string(p) + ", causal " + std::to_string(causal) + ") cell " +
                   std::to_string(j) + ": mask " + std::to_string(v);
          }
        }
      }
    }
  }
  return {};
}

}  // namespace babe::kv::testkit::check
