// Suite "state": state_write / state_read throughput of a filled cache (2
// layers of 8 KV heads of dim 128, f16 and q8_0) into and from memory
// (buffer_writer / buffer_reader), GB/s of payload bytes.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "common.hpp"
#include "harness.hpp"

namespace babe::kv::bench {

namespace {

/// io_write_i into a buffer of fixed size allocated (and touched) once.
class fixed_writer final : public io_write_i {
 public:
  explicit fixed_writer(size_t size) : buf_(size) {}
  void write(const void* src, size_t n) override {
    if (n > buf_.size() - n_) {
      fail("fixed_writer: buffer too small");
    }
    std::memcpy(buf_.data() + n_, src, n);
    n_ += n;
  }
  [[nodiscard]] size_t n_bytes() const override { return n_; }
  void rewind() noexcept { n_ = 0; }

 private:
  std::vector<std::byte> buf_;
  size_t n_ = 0;
};

}  // namespace

void suite_state(runner& r) {
  constexpr uint32_t kv_size = 16384;
  for (const dtype type : {dtype::f16, dtype::q8_0}) {
    const std::string t = traits(type).name;
    if (!r.any_selected({"state/write_" + t, "state/write_prealloc_" + t, "state/read_" + t,
                         "state/size_" + t})) {
      continue;
    }
    kv_cache kv(data_spec(2), make_params(kv_size, type));
    batch_allocr balloc;
    prefill(kv, balloc, 0, kv_size, 1);
    const size_t size = kv.state_size();
    const std::string note = std::to_string(kv_size) + " cells used, 2 layers x 8 x 128 " + t +
                             ", " + std::to_string(size) + " bytes";
    r.measure("state/write_" + t,
              [&] {
                buffer_writer w;
                kv.state_write(w);
                do_not_optimize(w.n_bytes());
              },
              {1, "state", size, note + ", into a new buffer_writer"});
    buffer_writer w;
    kv.state_write(w);
    const std::vector<std::byte> bytes = w.take();
    // the library's part alone: a sink whose pages are already mapped
    fixed_writer fw(bytes.size());
    r.measure("state/write_prealloc_" + t,
              [&] {
                fw.rewind();
                kv.state_write(fw);
                do_not_optimize(fw.n_bytes());
              },
              {1, "state", size, note + ", into a preallocated buffer"});
    r.measure("state/read_" + t,
              [&] {
                buffer_reader rd(bytes);
                kv.state_read(rd);
              },
              {1, "state", size, note + ", from memory"});
    r.measure("state/size_" + t, [&] { do_not_optimize(kv.state_size()); },
              {1, "call", 0, note + " (state_size: a counting writer)"});
  }
}

}  // namespace babe::kv::bench
