// Operations of a model-based test case and the cache configuration they run
// against (docs/plan.md 13.1, op_generator / shrinker).
//
// An op is plain data: the op_generator produces sequences of them, the
// kv_runner executes them against a kv_cache and the shadow_kv oracle, and
// the shrinker prints a minimised sequence as C++ code (to_cpp()) that uses
// exactly the factory functions below.
#pragma once

#include <babe_kv/dtype.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace babe::kv::testkit {

/// The cache a case runs against: a small kv_cache (f32 K/V by default) and
/// every knob the semantics and the data layout depend on.
struct kv_case_config {
  uint32_t kv_size = 16;   // cells per stream
  uint32_t n_seq_max = 2;  // sequences (= streams if !unified)
  bool unified = true;     // one stream for all sequences
  uint32_t n_ubatch = 8;   // params.n_ubatch (upper bound of init_batch)
  swa_type swa = swa_type::none;
  uint32_t n_swa = 0;  // window if swa != none (all layers attn_swa)
  bool require_contiguous = false;
  bool rope = true;  // spec has RoPE: init_update needs a shift_fn
  uint32_t n_layer = 1;
  uint32_t n_kv_pad = 1;
  // data layout (M5): cache dtypes, transposed V, head size (q8_0 needs a
  // multiple of 32)
  dtype type_k = dtype::f32;
  dtype type_v = dtype::f32;
  bool v_trans = false;
  uint32_t head_dim = 4;
  // iSWA (M8): a kv_cache_iswa instead of a kv_cache. Its layers alternate
  // attn_full (even il) and attn_swa (odd il, window swa / n_swa; needs
  // n_layer >= 2 and swa != none); swa_full gives the SWA child kv_size cells.
  bool iswa = false;
  bool swa_full = false;
  // recurrent (M9): a memory_recurrent instead of a kv_cache. Its n_layer
  // layers are recurrent with r / s widths 3 + il / 5 + il (f32); rs_size
  // cells (0: n_seq_max). kv_size, unified, swa, the data layout and rope
  // do not apply.
  bool recurrent = false;
  uint32_t rs_size = 0;
  // hybrid (M10): a memory_hybrid instead of a kv_cache. Its n_layer layers
  // (n_layer >= 2) alternate attention (even il: 2 KV heads of head_dim,
  // attn_swa with the window swa / n_swa if swa != none, so the attention
  // child is one kv_cache with the window) and recurrent (odd il: r / s
  // widths 3 + il / 5 + il, f32). The attention knobs (kv_size, unified,
  // n_kv_pad, require_contiguous, the data layout, rope) describe the
  // attention child, rs_size the recurrent child.
  bool hybrid = false;

  [[nodiscard]] uint32_t n_stream() const noexcept { return unified ? 1 : n_seq_max; }
  /// Spec: n_layer layers with 2 KV heads of dim head_dim (attn_swa if swa !=
  /// none; with iswa only the odd layers); with recurrent n_layer recurrent
  /// layers; with hybrid attention (even il) and recurrent (odd il) layers.
  [[nodiscard]] model_memory_spec spec() const;
  /// iSWA: the configuration a child of the kv_cache_iswa behaves like (the
  /// shadow model of that child): base = kv_size cells without a window,
  /// swa = kv_cache_iswa::swa_size cells with the window.
  [[nodiscard]] kv_case_config iswa_child(bool swa_child) const;
  [[nodiscard]] memory_params params() const;
  /// One-line description ("kv_size=16 n_seq_max=2 unified ...").
  [[nodiscard]] std::string describe() const;
  /// C++ statements that set up a kv_case_config named `var`.
  [[nodiscard]] std::string to_cpp(const std::string& var) const;
};

/// One token of a decode op.
struct token {
  pos_t pos = 0;
  std::vector<seq_id_t> seqs;  // the first one decides the mask row
  bool output = false;
  friend bool operator==(const token&, const token&) = default;
};

struct op {
  enum class kind : uint8_t {
    decode,    // batch_allocr::init + init_batch + apply of n_apply ubatches
    seq_rm,    // seq, p0, p1 (can_seq_rm is checked against it, V3)
    seq_cp,    // seq -> dst, p0, p1
    seq_keep,  // seq
    seq_add,   // seq, p0, p1, arg = shift
    seq_div,   // seq, p0, p1, arg = divisor
    update,    // init_update(with_fn ? fn : nullptr) + apply (if apply)
    clear,     // clear(data)
    // state I/O through the host envelope (save_state / load_state, M7);
    // flags = partial ? state_partial_only : state_all
    state_rt,    // save seq (-1 = whole), load it into dst (-1 for a whole
                 // state); arg = corruption of the saved blob before loading:
                 // 0 none, 1 truncated (last byte missing), 2 damaged CRC
    checkpoint,  // !restore: save seq into slot arg; restore: load slot arg
                 // into dst (an empty slot is a no-op)
  };

  kind k = kind::decode;
  seq_id_t seq = 0;
  seq_id_t dst = 0;
  pos_t p0 = -1;
  pos_t p1 = -1;
  int32_t arg = 0;

  // decode
  std::vector<token> tokens;
  bool auto_pos = false;  // pass pos == nullptr (positions continue in the memory)
  uint32_t n_ubatch = 0;  // 0 = params.n_ubatch
  bool embd_all = false;
  int32_t n_apply = -1;  // ubatches to apply; -1 = all, 0 = drop the context
  // update / clear
  bool with_fn = true;
  bool apply = true;  // update: apply the context
  bool data = false;  // clear(data)
  // state_rt / checkpoint
  bool partial = false;  // state_partial_only
  bool restore = false;  // checkpoint: load instead of save

  // --- factories (also used by the generated reproducers)
  static op decode(std::vector<token> toks);
  static op rm(seq_id_t s, pos_t p0, pos_t p1);
  static op cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1);
  static op keep(seq_id_t s);
  static op add(seq_id_t s, pos_t p0, pos_t p1, pos_t shift);
  static op div(seq_id_t s, pos_t p0, pos_t p1, int32_t d);
  static op update_op(bool with_fn = true, bool apply = true);
  static op clear_op(bool data = false);
  static op state_rt_op(seq_id_t seq, seq_id_t dst, bool partial = false, int32_t corrupt = 0);
  static op ckpt_save(seq_id_t seq, int32_t slot, bool partial = false);
  static op ckpt_load(int32_t slot, seq_id_t dst);

  // --- decode modifiers
  [[nodiscard]] op with_auto_pos() const;
  [[nodiscard]] op with_n_ubatch(uint32_t n) const;
  [[nodiscard]] op with_embd_all() const;
  [[nodiscard]] op with_n_apply(int32_t n) const;

  /// Human-readable form ("seq_rm(0, 3, -1)", "decode[3 tok: 0@5 {0,1} ...]").
  [[nodiscard]] std::string describe() const;
  /// C++ expression that rebuilds the op with the factories above.
  [[nodiscard]] std::string to_cpp() const;

  friend bool operator==(const op&, const op&) = default;
};

[[nodiscard]] const char* to_string(op::kind k) noexcept;

}  // namespace babe::kv::testkit
