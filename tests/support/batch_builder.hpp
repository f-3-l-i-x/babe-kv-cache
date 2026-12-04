// Test helper: owns the arrays of a batch_view.
#pragma once

#include <babe_kv/batch.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <initializer_list>
#include <vector>

namespace babe::kv::test {

class batch_builder {
 public:
  /// Adds one token at position p belonging to the sequences `seqs`.
  batch_builder& add(pos_t p, std::initializer_list<seq_id_t> seqs, bool output = false) {
    pos_.push_back(p);
    seqs_.emplace_back(seqs);
    output_.push_back(output ? 1 : 0);
    return *this;
  }
  /// Adds n tokens of one sequence at positions p0, p0+1, ...
  batch_builder& add_run(seq_id_t s, pos_t p0, uint32_t n, bool last_output = false) {
    for (uint32_t i = 0; i < n; ++i) {
      add(p0 + static_cast<pos_t>(i), {s}, last_output && i + 1 == n);
    }
    return *this;
  }

  /// View with explicit positions, seq ids and outputs.
  [[nodiscard]] batch_view view() {
    n_seq_id_.clear();
    seq_ptr_.clear();
    for (const auto& s : seqs_) {
      n_seq_id_.push_back(static_cast<int32_t>(s.size()));
      seq_ptr_.push_back(s.data());
    }
    batch_view v;
    v.n_tokens = static_cast<uint32_t>(pos_.size());
    v.pos = pos_.data();
    v.n_seq_id = n_seq_id_.data();
    v.seq_id = seq_ptr_.data();
    v.output = output_.data();
    return v;
  }

  [[nodiscard]] uint32_t size() const { return static_cast<uint32_t>(pos_.size()); }

 private:
  std::vector<pos_t> pos_;
  std::vector<std::vector<seq_id_t>> seqs_;
  std::vector<int8_t> output_;
  std::vector<int32_t> n_seq_id_;
  std::vector<const seq_id_t*> seq_ptr_;
};

/// batch_view of n tokens of sequence 0 with only the defaults (auto
/// positions, sequence 0, last token is the output).
inline batch_view default_view(uint32_t n) {
  batch_view v;
  v.n_tokens = n;
  return v;
}

}  // namespace babe::kv::test
