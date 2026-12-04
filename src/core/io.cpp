#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>

#include <cstring>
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

void counting_writer::write(const void* /*src*/, size_t n) {
  n_ += n;
}

}  // namespace babe::kv
