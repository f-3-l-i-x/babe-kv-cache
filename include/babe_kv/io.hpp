// Byte streams for state I/O (docs/plan.md section 5; llama_io_write_i /
// llama_io_read_i in src/llama-io.h).
//
// memory_i::state_write writes into an io_write_i, state_read reads from an
// io_read_i. This header provides the interfaces and the in-memory, file and
// counting implementations. The host envelope around a payload (header,
// trailer with length and CRC-32) is in state.hpp.
#pragma once

#include <babe_kv/export.h>

#include <cstddef>
#include <cstdio>
#include <filesystem>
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
  /// Commit point of memory_i::state_read: the implementation has read and
  /// validated its complete payload and is about to modify the memory. A
  /// reader that can still reject the input throws here, and the memory then
  /// stays unchanged; the envelope reader (state.hpp) checks the trailer
  /// (length, CRC-32) at this point. Implementations call it exactly once on
  /// every successful path of state_read (also when the payload changes
  /// nothing), after the last read_to. The default does nothing.
  virtual void commit_point() {}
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

/// Writes to a file (binary, truncated on open). Throws error(io) if the file
/// cannot be opened or a write fails; close() reports a failed flush.
class BABE_KV_EXPORT file_writer final : public io_write_i {
 public:
  explicit file_writer(const std::filesystem::path& path);
  file_writer(const file_writer&) = delete;
  file_writer& operator=(const file_writer&) = delete;
  ~file_writer() override;
  void write(const void* src, size_t n) override;
  [[nodiscard]] size_t n_bytes() const override { return n_; }
  /// Flushes and closes the file; throws error(io) on failure. Called by the
  /// destructor if needed (errors are then ignored).
  void close();

 private:
  std::FILE* f_ = nullptr;
  size_t n_ = 0;
};

/// Reads from a file (binary). Throws error(io) if the file cannot be opened
/// or fewer bytes are left than requested.
class BABE_KV_EXPORT file_reader final : public io_read_i {
 public:
  explicit file_reader(const std::filesystem::path& path);
  file_reader(const file_reader&) = delete;
  file_reader& operator=(const file_reader&) = delete;
  ~file_reader() override;
  void read_to(void* dst, size_t n) override;
  [[nodiscard]] size_t n_bytes() const override { return n_; }
  /// Size of the file when it was opened.
  [[nodiscard]] size_t file_size() const noexcept { return size_; }

 private:
  std::FILE* f_ = nullptr;
  size_t n_ = 0;
  size_t size_ = 0;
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
