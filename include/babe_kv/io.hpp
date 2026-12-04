// Byte streams for state I/O (docs/plan.md section 5; llama_io_write_i /
// llama_io_read_i in src/llama-io.h).
//
// memory_i::state_write writes into an io_write_i, state_read reads from an
// io_read_i. This header provides the interfaces and the in-memory
// implementations; file streams join with the state format in M7.
#pragma once

#include <babe_kv/export.h>

#include <cstddef>
#include <span>
#include <vector>

namespace babe::kv {

class BABE_KV_EXPORT io_write_i {
 public:
  io_write_i() = default;
  io_write_i(const io_write_i&) = delete;
  io_write_i& operator=(const io_write_i&) = delete;
  virtual ~io_write_i();

  /// Appends n bytes. Throws error(io) if the sink cannot take them.
  virtual void write(const void* src, size_t n) = 0;
  /// Bytes written so far.
  [[nodiscard]] virtual size_t n_bytes() const = 0;
};

class BABE_KV_EXPORT io_read_i {
 public:
  io_read_i() = default;
  io_read_i(const io_read_i&) = delete;
  io_read_i& operator=(const io_read_i&) = delete;
  virtual ~io_read_i();

  /// Reads exactly n bytes into dst. Throws error(io) if fewer are left.
  virtual void read_to(void* dst, size_t n) = 0;
  /// Bytes read so far.
  [[nodiscard]] virtual size_t n_bytes() const = 0;
};

/// Appends to a growing byte vector.
class BABE_KV_EXPORT buffer_writer final : public io_write_i {
 public:
  void write(const void* src, size_t n) override;
  [[nodiscard]] size_t n_bytes() const override { return data_.size(); }
  [[nodiscard]] const std::vector<std::byte>& data() const noexcept { return data_; }
  /// Moves the bytes out; the writer is empty afterwards.
  std::vector<std::byte> take() noexcept;

 private:
  std::vector<std::byte> data_;
};

/// Reads from a caller-owned byte span (which must outlive the reader).
class BABE_KV_EXPORT buffer_reader final : public io_read_i {
 public:
  explicit buffer_reader(std::span<const std::byte> src) noexcept : src_(src) {}
  void read_to(void* dst, size_t n) override;
  [[nodiscard]] size_t n_bytes() const override { return pos_; }
  [[nodiscard]] size_t n_remaining() const noexcept { return src_.size() - pos_; }

 private:
  std::span<const std::byte> src_;
  size_t pos_ = 0;
};

/// Discards the bytes and only counts them (memory_i::state_size).
class BABE_KV_EXPORT counting_writer final : public io_write_i {
 public:
  void write(const void* src, size_t n) override;
  [[nodiscard]] size_t n_bytes() const override { return n_; }

 private:
  size_t n_ = 0;
};

}  // namespace babe::kv
