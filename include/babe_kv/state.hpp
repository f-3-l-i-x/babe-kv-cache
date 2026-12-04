// Host envelope around a state payload (docs/plan.md 10.3,
// docs/state-format.md).
//
// memory_i::state_write / state_read move the implementation's payload only.
// The host wraps it: a header names the payload format and the model and
// params it belongs to, a trailer carries the payload length and a CRC-32,
// so that a state is never loaded into a memory it does not fit and a
// truncated or damaged state is detected. Writing streams (no seek, no second
// pass, nothing buffered); the header is only emitted once the implementation
// writes its first byte (or finishes), so a state_write that refuses at once
// (V5: pending_update) leaves the sink untouched.
//
// Loading is atomic: the header is checked before the payload is read
// (state_mismatch), the implementation validates its whole payload before it
// changes anything, and the trailer is checked at the implementation's commit
// point (io_read_i::commit_point). Any error leaves the memory unchanged
// (docs/semantics.md S-44).
#pragma once

#include <babe_kv/dtype.hpp>
#include <babe_kv/export.h>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/types.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace babe::kv {

/// First bytes of every saved state.
inline constexpr std::array<char, 6> state_magic{'B', 'A', 'B', 'E', 'K', 'V'};
/// Version of the envelope (header and trailer layout).
inline constexpr uint32_t state_envelope_version = 1;
/// Trailer: u64 payload length, u32 CRC-32.
inline constexpr size_t state_trailer_bytes = 12;
/// Longest state_format_id the envelope accepts.
inline constexpr size_t state_max_format_id = 255;

/// true if `id` can name a state format: 1..state_max_format_id bytes, each
/// printable ASCII (0x20..0x7E). The envelope writes and reads only such ids;
/// memory_registry::add and the plugin descriptor check apply the same rule.
[[nodiscard]] BABE_KV_EXPORT bool is_valid_state_format_id(std::string_view id) noexcept;

/// Decoded envelope header (docs/state-format.md, "Envelope").
struct state_header {
  uint32_t version = state_envelope_version;
  std::string state_format_id;  // memory_info::state_format_id of the writer
  uint64_t spec_fingerprint = 0;
  memory_kind kind = memory_kind::attention;  // memory_info::kind of the writer
  uint64_t params_digest = 0;                 // state_params_digest(params)
  dtype type_k = dtype::f16;
  dtype type_v = dtype::f16;
  uint32_t kv_size = 0;    // informational
  uint32_t n_seq_max = 0;  // informational
  uint32_t n_stream = 0;   // informational
  bool unified = false;    // informational
  bool v_trans = false;
  bool has_ext = false;  // cell extensions (M-RoPE); always false in v0.1
  uint32_t flags = state_all;
  seq_id_t seq = -1;  // the written sequence, -1 = the whole memory

  /// Bytes of the encoded header.
  [[nodiscard]] size_t encoded_size() const noexcept;
  friend bool operator==(const state_header&, const state_header&) = default;
};

/// Digest of the memory_params a payload depends on: type_k, type_v and
/// v_trans (FNV-1a, docs/state-format.md "Params digest").
[[nodiscard]] BABE_KV_EXPORT uint64_t state_params_digest(const memory_params& params) noexcept;

/// The header the host writes for (seq, flags) of `mem`, created from spec
/// and params.
[[nodiscard]] BABE_KV_EXPORT state_header make_state_header(const memory_i& mem,
                                                            const model_memory_spec& spec,
                                                            const memory_params& params,
                                                            seq_id_t seq, uint32_t flags);

/// Encodes a header (little-endian). error(invalid_arg) for a format id that
/// is not is_valid_state_format_id.
BABE_KV_EXPORT void write_state_header(io_write_i& io, const state_header& h);

/// Reads and decodes a header. error(state_format) for a wrong magic or a
/// truncated or malformed header, error(state_mismatch) for an unknown
/// envelope version.
[[nodiscard]] BABE_KV_EXPORT state_header read_state_header(io_read_i& io);

/// Checks that a state with header `saved` can be loaded as (seq, flags)
/// into a memory whose own header would be `own` (make_state_header).
/// Throws error(state_mismatch) naming the first difference: format id,
/// memory kind, fingerprint, params digest (type_k, type_v, v_trans), flags,
/// cell extensions, or a whole-memory state loaded into a sequence (or the
/// other way round). kv_size, n_seq_max, n_stream and unified are not
/// compared; the payload checks what it needs.
BABE_KV_EXPORT void check_state_header(const state_header& saved, const state_header& own,
                                       seq_id_t seq);

/// Writes header, payload (mem.state_write(seq, flags)) and trailer. Errors
/// of state_write propagate (pending_update before anything is written).
/// error(invalid_arg) before state_write runs if mem.info().state_format_id
/// is not is_valid_state_format_id.
BABE_KV_EXPORT void save_state(const memory_i& mem, const model_memory_spec& spec,
                               const memory_params& params, io_write_i& io, seq_id_t seq = -1,
                               uint32_t flags = state_all);

/// Reads a state written by save_state into `mem` as (seq, flags); seq may
/// differ from the saved sequence (both >= 0). Atomic: on any error the
/// memory is unchanged. Errors: state_mismatch for an incompatible header;
/// state_format for a wrong magic, a malformed header, truncation anywhere or
/// a wrong trailer; otherwise the implementation's error. The payload is
/// streamed and its CRC-32 is only checked at the implementation's commit
/// point, after the implementation has parsed the whole payload, so damage
/// inside the payload is reported by the first check that sees it: the
/// implementation's state_format, state_mismatch (e.g. kv: "V layout
/// differs") or no_slot (e.g. a damaged cell count), and only damage that
/// still parses as state_format from the trailer. Exception: an
/// implementation that never calls io_read_i::commit_point (a third-party
/// plugin) has its trailer checked afterwards; if that fails, the target
/// (seq, or the whole memory for -1) is cleared before error(state_format) is
/// thrown.
BABE_KV_EXPORT void load_state(memory_i& mem, const model_memory_spec& spec,
                               const memory_params& params, io_read_i& io, seq_id_t seq = -1,
                               uint32_t flags = state_all);

/// Exact number of bytes save_state writes (counting dry run).
[[nodiscard]] BABE_KV_EXPORT size_t saved_state_size(const memory_i& mem,
                                                     const model_memory_spec& spec,
                                                     const memory_params& params, seq_id_t seq = -1,
                                                     uint32_t flags = state_all);

/// A complete saved state, checked without a memory: header, trailer length
/// and CRC-32 (state_format on a mismatch or trailing bytes).
struct state_blob_info {
  state_header header;
  size_t header_bytes = 0;
  uint64_t payload_bytes = 0;
  uint32_t crc = 0;
};
[[nodiscard]] BABE_KV_EXPORT state_blob_info verify_state_blob(std::span<const std::byte> blob);

/// CRC-32 (IEEE 802.3, reflected polynomial 0xEDB88320, as zlib's crc32),
/// continued from `crc` (0 to start).
[[nodiscard]] BABE_KV_EXPORT uint32_t crc32(const void* data, size_t n, uint32_t crc = 0) noexcept;

}  // namespace babe::kv
