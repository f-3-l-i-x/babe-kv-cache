// Host envelope of saved states (docs/plan.md 10.3, docs/state-format.md).
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/state.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace babe::kv {

namespace {

// ---------------------------------------------------------------------------
// CRC-32 (IEEE, reflected)

constexpr std::array<uint32_t, 256> make_crc_table() noexcept {
  std::array<uint32_t, 256> t{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) {
      c = (c & 1U) != 0 ? 0xEDB88320U ^ (c >> 1U) : c >> 1U;
    }
    t[i] = c;
  }
  return t;
}

constexpr std::array<uint32_t, 256> crc_table = make_crc_table();

// error(invalid_arg) unless is_valid_state_format_id(id)
void check_format_id(std::string_view id) {
  if (!is_valid_state_format_id(id)) {
    throw error(errc::invalid_arg,
                "state header: format id must be 1.." + std::to_string(state_max_format_id) +
                    " printable ASCII characters (length " + std::to_string(id.size()) + ")");
  }
}

// ---------------------------------------------------------------------------
// little-endian encoding

void put_u32(std::byte* p, uint32_t v) noexcept {
  for (int k = 0; k < 4; ++k) {
    p[k] = static_cast<std::byte>((v >> (8 * k)) & 0xFFU);
  }
}

void put_u64(std::byte* p, uint64_t v) noexcept {
  for (int k = 0; k < 8; ++k) {
    p[k] = static_cast<std::byte>((v >> (8 * k)) & 0xFFU);
  }
}

uint32_t get_u32(const std::byte* p) noexcept {
  uint32_t v = 0;
  for (int k = 0; k < 4; ++k) {
    v |= static_cast<uint32_t>(p[k]) << (8 * k);
  }
  return v;
}

uint64_t get_u64(const std::byte* p) noexcept {
  uint64_t v = 0;
  for (int k = 0; k < 8; ++k) {
    v |= static_cast<uint64_t>(p[k]) << (8 * k);
  }
  return v;
}

// FNV-1a 64 (same constants as model_memory_spec::fingerprint)
class fnv1a {
 public:
  void bytes(const void* p, size_t n) noexcept {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
      h_ ^= b[i];
      h_ *= 0x100000001b3ULL;
    }
  }
  void u32(uint32_t v) noexcept {
    std::array<std::byte, 4> b{};
    put_u32(b.data(), v);
    bytes(b.data(), b.size());
  }
  void u8(uint8_t v) noexcept { bytes(&v, 1); }
  [[nodiscard]] uint64_t value() const noexcept { return h_; }

 private:
  uint64_t h_ = 0xcbf29ce484222325ULL;
};

// fixed part of the header around the format id
constexpr size_t header_fixed_bytes = 6 + 4 + 4 /* id length */ + 8 + 4 + 8 + 4 + 4 + 4 + 4 + 4 +
                                      4 /* unified, v_trans, has_ext, reserved */ + 4 + 4;

std::string dtype_name(dtype t) {
  return is_valid(t) ? std::string(traits(t).name)
                     : "dtype " + std::to_string(static_cast<uint32_t>(t));
}

std::string id_text(const std::string& id) {
  return "'" + id + "'";
}

// ---------------------------------------------------------------------------
// streams

// Forwards to the sink, computes the CRC over header and payload, and writes
// the header only once the payload starts (or at finish()).
class envelope_writer final : public io_write_i {
 public:
  envelope_writer(io_write_i& sink, const state_header& h) : sink_(sink), header_(h) {}

  void write(const void* src, size_t n) override {
    if (n == 0) {
      return;
    }
    if (src == nullptr) {
      throw error(errc::invalid_arg, "state envelope: write of null data");
    }
    flush_header();
    sink_.write(src, n);
    crc_ = crc32(src, n, crc_);
    payload_ += n;
  }
  [[nodiscard]] size_t n_bytes() const override { return payload_; }

  void finish() {
    flush_header();
    std::array<std::byte, state_trailer_bytes> t{};
    put_u64(t.data(), payload_);
    put_u32(t.data() + 8, crc_);
    sink_.write(t.data(), t.size());
  }

 private:
  // collects the encoded header to hash it
  class capture final : public io_write_i {
   public:
    void write(const void* src, size_t n) override {
      const auto* p = static_cast<const std::byte*>(src);
      bytes.insert(bytes.end(), p, p + n);
    }
    [[nodiscard]] size_t n_bytes() const override { return bytes.size(); }
    std::vector<std::byte> bytes;
  };

  void flush_header() {
    if (header_written_) {
      return;
    }
    capture c;
    write_state_header(c, header_);
    sink_.write(c.bytes.data(), c.bytes.size());
    crc_ = crc32(c.bytes.data(), c.bytes.size(), crc_);
    header_written_ = true;
  }

  io_write_i& sink_;
  state_header header_;
  bool header_written_ = false;
  uint32_t crc_ = 0;
  uint64_t payload_ = 0;
};

// Reads from the source, computes the CRC, turns a short read into
// state_format ("truncated") and checks the trailer at the commit point.
class envelope_reader final : public io_read_i {
 public:
  explicit envelope_reader(io_read_i& src) : src_(src) {}

  void read_to(void* dst, size_t n) override {
    if (n == 0) {
      return;
    }
    if (verified_) {
      throw error(errc::state_format, "state envelope: the payload is read beyond its trailer (" +
                                          std::to_string(payload_) + " bytes)");
    }
    raw(dst, n, "payload");
    crc_ = crc32(dst, n, crc_);
    if (in_payload_) {
      payload_ += n;
    }
  }
  [[nodiscard]] size_t n_bytes() const override { return payload_; }

  void commit_point() override { verify(); }

  void begin_payload() noexcept { in_payload_ = true; }
  [[nodiscard]] bool verified() const noexcept { return verified_; }

  /// Reads the trailer and compares it; idempotent.
  void verify() {
    if (verified_) {
      return;
    }
    std::array<std::byte, state_trailer_bytes> t{};
    raw(t.data(), t.size(), "trailer");
    const uint64_t len = get_u64(t.data());
    const uint32_t crc = get_u32(t.data() + 8);
    if (len != payload_) {
      throw error(errc::state_format, "state envelope: the trailer says " + std::to_string(len) +
                                          " payload bytes, the implementation read " +
                                          std::to_string(payload_));
    }
    if (crc != crc_) {
      throw error(errc::state_format, "state envelope: CRC-32 mismatch (damaged state)");
    }
    verified_ = true;
  }

 private:
  void raw(void* dst, size_t n, const char* what) {
    try {
      src_.read_to(dst, n);
    } catch (const error& e) {
      if (e.code() == errc::io) {
        throw error(errc::state_format,
                    std::string("state envelope: truncated state (") + what + "): " + e.what());
      }
      throw;
    }
  }

  io_read_i& src_;
  uint32_t crc_ = 0;
  uint64_t payload_ = 0;
  bool in_payload_ = false;
  bool verified_ = false;
};

// Reads a header from `io`, through `crc` if given.
template <class Read>
state_header decode_header(const Read& read) {
  auto fail = [](const std::string& msg) {
    throw error(errc::state_format, "state header: " + msg);
  };
  std::array<std::byte, 10> start{};
  read(start.data(), start.size());
  if (std::memcmp(start.data(), state_magic.data(), state_magic.size()) != 0) {
    fail("bad magic (not a babe_kv state)");
  }
  state_header h;
  h.version = get_u32(start.data() + 6);
  if (h.version != state_envelope_version) {
    throw error(errc::state_mismatch,
                "state header: envelope version " + std::to_string(h.version) +
                    " is not supported (this is " + std::to_string(state_envelope_version) + ")");
  }
  std::array<std::byte, 4> len_b{};
  read(len_b.data(), len_b.size());
  const uint32_t len = get_u32(len_b.data());
  if (len == 0 || len > state_max_format_id) {
    fail("format id length " + std::to_string(len) + " outside [1, " +
         std::to_string(state_max_format_id) + "]");
  }
  std::string id(len, '\0');
  read(id.data(), len);
  if (!is_valid_state_format_id(id)) {
    fail("format id is not printable ASCII");
  }
  h.state_format_id = std::move(id);
  std::array<std::byte, header_fixed_bytes - 14> b{};
  read(b.data(), b.size());
  const std::byte* p = b.data();
  h.spec_fingerprint = get_u64(p);
  p += 8;
  const uint32_t kind = get_u32(p);
  p += 4;
  if (kind > static_cast<uint32_t>(memory_kind::custom)) {
    fail("unknown memory kind " + std::to_string(kind));
  }
  h.kind = static_cast<memory_kind>(kind);
  h.params_digest = get_u64(p);
  p += 8;
  const uint32_t tk = get_u32(p);
  const uint32_t tv = get_u32(p + 4);
  p += 8;
  if (!is_valid(static_cast<dtype>(tk)) || !is_valid(static_cast<dtype>(tv))) {
    fail("unknown K/V dtype " + std::to_string(tk) + "/" + std::to_string(tv));
  }
  h.type_k = static_cast<dtype>(tk);
  h.type_v = static_cast<dtype>(tv);
  h.kv_size = get_u32(p);
  h.n_seq_max = get_u32(p + 4);
  h.n_stream = get_u32(p + 8);
  p += 12;
  const auto flag = [&](std::byte v, const char* what) {
    if (static_cast<uint8_t>(v) > 1) {
      fail(std::string(what) + " is not 0 or 1");
    }
    return v == std::byte{1};
  };
  h.unified = flag(p[0], "unified");
  h.v_trans = flag(p[1], "v_trans");
  h.has_ext = flag(p[2], "has_ext");
  if (p[3] != std::byte{0}) {
    fail("reserved byte is not 0");
  }
  p += 4;
  h.flags = get_u32(p);
  h.seq = static_cast<seq_id_t>(get_u32(p + 4));
  if (h.seq < -1 || h.seq >= max_seq) {
    fail("sequence id " + std::to_string(h.seq) + " out of range");
  }
  return h;
}

}  // namespace

// ---------------------------------------------------------------------------

uint32_t crc32(const void* data, size_t n, uint32_t crc) noexcept {
  const auto* p = static_cast<const unsigned char*>(data);
  uint32_t c = ~crc;
  for (size_t i = 0; i < n; ++i) {
    c = crc_table[(c ^ p[i]) & 0xFFU] ^ (c >> 8U);
  }
  return ~c;
}

bool is_valid_state_format_id(std::string_view id) noexcept {
  if (id.empty() || id.size() > state_max_format_id) {
    return false;
  }
  return std::all_of(id.begin(), id.end(), [](char ch) { return ch >= 0x20 && ch <= 0x7E; });
}

size_t state_header::encoded_size() const noexcept {
  return header_fixed_bytes + state_format_id.size();
}

uint64_t state_params_digest(const memory_params& params) noexcept {
  fnv1a h;
  static constexpr char tag[] = "babe_kv.state_params.v1";
  h.bytes(tag, sizeof(tag) - 1);
  h.u32(static_cast<uint32_t>(params.type_k));
  h.u32(static_cast<uint32_t>(params.type_v));
  h.u8(params.v_trans ? 1 : 0);
  return h.value();
}

state_header make_state_header(const memory_i& mem, const model_memory_spec& spec,
                               const memory_params& params, seq_id_t seq, uint32_t flags) {
  const memory_info& info = mem.info();
  state_header h;
  h.state_format_id = info.state_format_id;
  h.spec_fingerprint = spec.fingerprint();
  h.kind = info.kind;
  h.params_digest = state_params_digest(params);
  h.type_k = params.type_k;
  h.type_v = params.type_v;
  h.kv_size = params.kv_size;
  h.n_seq_max = params.n_seq_max;
  h.n_stream = info.n_stream;
  h.unified = params.unified;
  h.v_trans = params.v_trans;
  h.has_ext = false;
  h.flags = flags;
  h.seq = seq;
  return h;
}

void write_state_header(io_write_i& io, const state_header& h) {
  check_format_id(h.state_format_id);
  std::vector<std::byte> b(h.encoded_size());
  std::byte* p = b.data();
  std::memcpy(p, state_magic.data(), state_magic.size());
  p += state_magic.size();
  put_u32(p, h.version);
  p += 4;
  put_u32(p, static_cast<uint32_t>(h.state_format_id.size()));
  p += 4;
  std::memcpy(p, h.state_format_id.data(), h.state_format_id.size());
  p += h.state_format_id.size();
  put_u64(p, h.spec_fingerprint);
  p += 8;
  put_u32(p, static_cast<uint32_t>(h.kind));
  p += 4;
  put_u64(p, h.params_digest);
  p += 8;
  put_u32(p, static_cast<uint32_t>(h.type_k));
  put_u32(p + 4, static_cast<uint32_t>(h.type_v));
  p += 8;
  put_u32(p, h.kv_size);
  put_u32(p + 4, h.n_seq_max);
  put_u32(p + 8, h.n_stream);
  p += 12;
  p[0] = std::byte{h.unified ? uint8_t{1} : uint8_t{0}};
  p[1] = std::byte{h.v_trans ? uint8_t{1} : uint8_t{0}};
  p[2] = std::byte{h.has_ext ? uint8_t{1} : uint8_t{0}};
  p[3] = std::byte{0};
  p += 4;
  put_u32(p, h.flags);
  put_u32(p + 4, static_cast<uint32_t>(h.seq));
  io.write(b.data(), b.size());
}

state_header read_state_header(io_read_i& io) {
  return decode_header([&](void* dst, size_t n) {
    try {
      io.read_to(dst, n);
    } catch (const error& e) {
      if (e.code() == errc::io) {
        throw error(errc::state_format, std::string("state header: truncated: ") + e.what());
      }
      throw;
    }
  });
}

void check_state_header(const state_header& saved, const state_header& own, seq_id_t seq) {
  auto mismatch = [](const std::string& msg) {
    throw error(errc::state_mismatch, "state mismatch: " + msg);
  };
  if (saved.version != own.version) {
    mismatch("envelope version " + std::to_string(saved.version) + ", expected " +
             std::to_string(own.version));
  }
  if (saved.state_format_id != own.state_format_id) {
    mismatch("the state has format " + id_text(saved.state_format_id) + ", this memory reads " +
             id_text(own.state_format_id));
  }
  if (saved.kind != own.kind) {
    mismatch("the state is of memory kind " + std::string(to_string(saved.kind)) +
             ", this memory is " + std::string(to_string(own.kind)));
  }
  if (saved.spec_fingerprint != own.spec_fingerprint) {
    mismatch("the state belongs to another model (spec fingerprint differs)");
  }
  if (saved.params_digest != own.params_digest || saved.type_k != own.type_k ||
      saved.type_v != own.type_v || saved.v_trans != own.v_trans) {
    mismatch("cache layout differs: state K/V " + dtype_name(saved.type_k) + "/" +
             dtype_name(saved.type_v) + (saved.v_trans ? " v_trans" : "") + ", memory " +
             dtype_name(own.type_k) + "/" + dtype_name(own.type_v) +
             (own.v_trans ? " v_trans" : ""));
  }
  if (saved.has_ext != own.has_ext) {
    mismatch("cell extensions (has_ext) differ");
  }
  if (saved.flags != own.flags) {
    mismatch("the state was written with flags " + std::to_string(saved.flags) +
             ", read with flags " + std::to_string(own.flags));
  }
  if ((saved.seq == -1) != (seq == -1)) {
    mismatch(saved.seq == -1
                 ? "a whole-memory state cannot be read into sequence " + std::to_string(seq)
                 : "the state of sequence " + std::to_string(saved.seq) +
                       " cannot be read as a whole memory");
  }
}

void save_state(const memory_i& mem, const model_memory_spec& spec, const memory_params& params,
                io_write_i& io, seq_id_t seq, uint32_t flags) {
  const state_header h = make_state_header(mem, spec, params, seq, flags);
  check_format_id(h.state_format_id);  // before the implementation writes anything
  envelope_writer w(io, h);
  mem.state_write(w, seq, flags);
  w.finish();
}

void load_state(memory_i& mem, const model_memory_spec& spec, const memory_params& params,
                io_read_i& io, seq_id_t seq, uint32_t flags) {
  envelope_reader r(io);
  const state_header saved = decode_header([&](void* dst, size_t n) { r.read_to(dst, n); });
  check_state_header(saved, make_state_header(mem, spec, params, seq, flags), seq);
  r.begin_payload();
  mem.state_read(r, seq, flags);
  if (r.verified()) {
    return;
  }
  // the implementation never reached a commit point: check the trailer now
  try {
    r.verify();
  } catch (const error&) {
    if (seq == -1) {
      mem.clear(true);
    } else {
      static_cast<void>(mem.seq_rm(seq, -1, -1));
    }
    throw;
  }
}

size_t saved_state_size(const memory_i& mem, const model_memory_spec& spec,
                        const memory_params& params, seq_id_t seq, uint32_t flags) {
  const state_header h = make_state_header(mem, spec, params, seq, flags);
  return h.encoded_size() + mem.state_size(seq, flags) + state_trailer_bytes;
}

state_blob_info verify_state_blob(std::span<const std::byte> blob) {
  buffer_reader r(blob);
  state_blob_info info;
  info.header = read_state_header(r);
  info.header_bytes = r.n_bytes();
  if (blob.size() < info.header_bytes + state_trailer_bytes) {
    throw error(errc::state_format, "state blob: no room for the trailer");
  }
  const size_t payload = blob.size() - info.header_bytes - state_trailer_bytes;
  const std::byte* t = blob.data() + info.header_bytes + payload;
  info.payload_bytes = get_u64(t);
  info.crc = get_u32(t + 8);
  if (info.payload_bytes != payload) {
    throw error(errc::state_format,
                "state blob: the trailer says " + std::to_string(info.payload_bytes) +
                    " payload bytes, the blob holds " + std::to_string(payload));
  }
  if (crc32(blob.data(), info.header_bytes + payload) != info.crc) {
    throw error(errc::state_format, "state blob: CRC-32 mismatch (damaged state)");
  }
  return info;
}

}  // namespace babe::kv
