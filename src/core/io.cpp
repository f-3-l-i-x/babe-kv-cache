#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>

namespace babe::kv {

io_write_i::~io_write_i() = default;
io_read_i::~io_read_i() = default;

void buffer_writer::write(const void* src, size_t n) {
  if (n == 0) {
    return;
  }
  if (src == nullptr) {
    throw error(errc::invalid_arg, "buffer_writer::write: src is null");
  }
  const auto* p = static_cast<const std::byte*>(src);
  data_.insert(data_.end(), p, p + n);
}

std::vector<std::byte> buffer_writer::take() noexcept {
  std::vector<std::byte> out = std::move(data_);
  data_.clear();
  return out;
}

void buffer_reader::read_to(void* dst, size_t n) {
  if (n > n_remaining()) {
    throw error(errc::io, "buffer_reader::read_to: " + std::to_string(n) + " bytes requested, " +
                              std::to_string(n_remaining()) + " left");
  }
  if (n == 0) {
    return;
  }
  if (dst == nullptr) {
    throw error(errc::invalid_arg, "buffer_reader::read_to: dst is null");
  }
  std::memcpy(dst, src_.data() + pos_, n);
  pos_ += n;
}

namespace {

std::string errno_text() {
  const int e = errno;
  return e != 0 ? std::string(": ") + std::strerror(e) : std::string();
}

}  // namespace

file_writer::file_writer(const std::filesystem::path& path)
    : f_(std::fopen(path.string().c_str(), "wb")) {
  if (f_ == nullptr) {
    throw error(errc::io, "file_writer: cannot open '" + path.string() + "' for writing" +
                              errno_text());
  }
}

file_writer::~file_writer() {
  if (f_ != nullptr) {
    static_cast<void>(std::fclose(f_));
  }
}

void file_writer::write(const void* src, size_t n) {
  if (n == 0) {
    return;
  }
  if (src == nullptr) {
    throw error(errc::invalid_arg, "file_writer::write: src is null");
  }
  if (f_ == nullptr) {
    throw error(errc::io, "file_writer::write: the file is closed");
  }
  if (std::fwrite(src, 1, n, f_) != n) {
    throw error(errc::io, "file_writer::write: writing " + std::to_string(n) + " bytes failed" +
                              errno_text());
  }
  n_ += n;
}

void file_writer::close() {
  if (f_ == nullptr) {
    return;
  }
  std::FILE* f = f_;
  f_ = nullptr;
  const bool flushed = std::fflush(f) == 0;
  const bool closed = std::fclose(f) == 0;
  if (!flushed || !closed) {
    throw error(errc::io, "file_writer::close: flushing the file failed" + errno_text());
  }
}

file_reader::file_reader(const std::filesystem::path& path)
    : f_(std::fopen(path.string().c_str(), "rb")) {
  if (f_ == nullptr) {
    throw error(errc::io, "file_reader: cannot open '" + path.string() + "'" + errno_text());
  }
  std::error_code ec;
  const auto sz = std::filesystem::file_size(path, ec);
  size_ = ec ? 0 : static_cast<size_t>(sz);
}

file_reader::~file_reader() {
  if (f_ != nullptr) {
    static_cast<void>(std::fclose(f_));
  }
}

void file_reader::read_to(void* dst, size_t n) {
  if (n == 0) {
    return;
  }
  if (dst == nullptr) {
    throw error(errc::invalid_arg, "file_reader::read_to: dst is null");
  }
  const size_t got = std::fread(dst, 1, n, f_);
  n_ += got;
  if (got != n) {
    throw error(errc::io, "file_reader::read_to: " + std::to_string(n) + " bytes requested, " +
                              std::to_string(got) + " read (end of file or read error)");
  }
}

void counting_writer::write(const void* /*src*/, size_t n) {
  n_ += n;
}

}  // namespace babe::kv
