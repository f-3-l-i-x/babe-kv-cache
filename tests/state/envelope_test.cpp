// Host envelope of saved states (docs/plan.md 10.3, 13.4 P-STATE;
// docs/state-format.md "Envelope"): header encoding, CRC-32, the checks before
// the payload (state_mismatch), truncation and damage anywhere (state_format,
// memory unchanged), lazy header writing (V5), saved_state_size and
// verify_state_blob.
#include <gtest/gtest.h>

#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/state.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "fake_memory.hpp"
#include "state_test_util.hpp"

namespace babe::kv::test {
namespace {

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

std::vector<std::byte> save(const memory_i& m, const model_memory_spec& spec,
                            const memory_params& params, seq_id_t seq = -1,
                            uint32_t flags = state_all) {
  buffer_writer w;
  save_state(m, spec, params, w, seq, flags);
  return w.take();
}

TEST(StateEnvelope, Crc32CheckValue) {
  const char* s = "123456789";
  EXPECT_EQ(crc32(s, 9), 0xCBF43926U);
  EXPECT_EQ(crc32(s + 4, 5, crc32(s, 4)), 0xCBF43926U);  // continued
  EXPECT_EQ(crc32(nullptr, 0), 0U);
}

TEST(StateEnvelope, HeaderRoundtrip) {
  state_header h;
  h.state_format_id = "babe.kv.1";
  h.spec_fingerprint = 0x0123456789ABCDEFULL;
  h.kind = memory_kind::attention_swa;
  h.params_digest = 42;
  h.type_k = dtype::q8_0;
  h.type_v = dtype::f32;
  h.kv_size = 4096;
  h.n_seq_max = 4;
  h.n_stream = 4;
  h.unified = false;
  h.v_trans = true;
  h.flags = state_partial_only;
  h.seq = 3;
  buffer_writer w;
  write_state_header(w, h);
  EXPECT_EQ(w.n_bytes(), h.encoded_size());
  EXPECT_EQ(h.encoded_size(), 66u + 9u);
  EXPECT_EQ(std::memcmp(w.data().data(), "BABEKV", 6), 0);
  buffer_reader r(w.data());
  EXPECT_EQ(read_state_header(r), h);
  EXPECT_EQ(r.n_remaining(), 0u);
  // malformed headers
  auto patched = [&](size_t off, std::byte v) {
    std::vector<std::byte> b = w.data();
    b[off] = v;
    buffer_reader br(b);
    return code_of([&] { static_cast<void>(read_state_header(br)); });
  };
  EXPECT_EQ(patched(0, std::byte{'X'}), errc::state_format);          // magic
  EXPECT_EQ(patched(6, std::byte{2}), errc::state_mismatch);          // version 2
  EXPECT_EQ(patched(10, std::byte{0}), errc::state_format);           // id length 0
  EXPECT_EQ(patched(14, std::byte{1}), errc::state_format);           // id not printable
  EXPECT_EQ(patched(14 + 9 + 8, std::byte{9}), errc::state_format);   // memory kind
  EXPECT_EQ(patched(14 + 9 + 20, std::byte{2}), errc::state_format);  // K dtype
  EXPECT_EQ(patched(14 + 9 + 40, std::byte{2}), errc::state_format);  // unified = 2
  EXPECT_EQ(patched(14 + 9 + 43, std::byte{1}), errc::state_format);  // reserved
  for (size_t cut = 0; cut < w.n_bytes(); ++cut) {
    const std::vector<std::byte> part(w.data().begin(),
                                      w.data().begin() + static_cast<ptrdiff_t>(cut));
    buffer_reader br(part);
    EXPECT_EQ(code_of([&] { static_cast<void>(read_state_header(br)); }), errc::state_format);
  }
  h.state_format_id.assign(256, 'x');
  EXPECT_EQ(code_of([&] { write_state_header(w, h); }), errc::invalid_arg);
}

TEST(StateEnvelope, FormatIdsFollowOneRuleOnBothSides) {
  EXPECT_TRUE(is_valid_state_format_id("babe.kv.1"));
  EXPECT_TRUE(is_valid_state_format_id(" ~"));
  EXPECT_TRUE(is_valid_state_format_id(std::string(255, 'x')));
  EXPECT_FALSE(is_valid_state_format_id(""));
  EXPECT_FALSE(is_valid_state_format_id(std::string(256, 'x')));
  EXPECT_FALSE(is_valid_state_format_id("kv-\xC3\xBC/1"));  // UTF-8
  EXPECT_FALSE(is_valid_state_format_id("fmt\tv1"));
  EXPECT_FALSE(is_valid_state_format_id(std::string("a\0b", 3)));
  EXPECT_FALSE(is_valid_state_format_id("\x7F"));
  // the writer refuses what the reader would refuse
  for (const char* id : {"kv-\xC3\xBC/1", "fmt\tv1", ""}) {
    state_header h;
    h.state_format_id = id;
    buffer_writer w;
    EXPECT_EQ(code_of([&] { write_state_header(w, h); }), errc::invalid_arg) << id;
    EXPECT_EQ(w.n_bytes(), 0u);
    // and save_state refuses before the implementation runs (fake_memory's
    // state_write would throw unsupported)
    fake_memory m;
    m.set_state_format_id(id);
    EXPECT_EQ(code_of([&] { save_state(m, state_spec(), state_params(8), w); }), errc::invalid_arg)
        << id;
    EXPECT_EQ(w.n_bytes(), 0u);
  }
}

TEST(StateEnvelope, SaveAndLoad) {
  const model_memory_spec spec = state_spec();
  const memory_params params = state_params(16, 2, true, dtype::f16, dtype::f16);
  kv_cache a(spec, params);
  decode_run_data(a, 0, 0, 6);
  decode_run_data(a, 1, 0, 3);
  const std::vector<std::byte> blob = save(a, spec, params);
  EXPECT_EQ(saved_state_size(a, spec, params), blob.size());
  const state_blob_info info = verify_state_blob(blob);
  EXPECT_EQ(info.header, make_state_header(a, spec, params, -1, state_all));
  EXPECT_EQ(info.header.state_format_id, "babe.kv.1");
  EXPECT_EQ(info.header.spec_fingerprint, spec.fingerprint());
  EXPECT_EQ(info.payload_bytes, a.state_size());
  EXPECT_EQ(info.header_bytes + info.payload_bytes + state_trailer_bytes, blob.size());
  // the payload is exactly what state_write writes
  const std::vector<std::byte> payload = write_payload(a);
  EXPECT_EQ(std::memcmp(blob.data() + info.header_bytes, payload.data(), payload.size()), 0);

  kv_cache b(spec, params);
  buffer_reader r(blob);
  load_state(b, spec, params, r);
  EXPECT_EQ(r.n_remaining(), 0u);
  EXPECT_EQ(content(b), content(a));
  // a sequence into another sequence
  const std::vector<std::byte> one = save(a, spec, params, 0);
  EXPECT_EQ(saved_state_size(a, spec, params, 0), one.size());
  kv_cache c(spec, params);
  buffer_reader r1(one);
  load_state(c, spec, params, r1, 1);
  EXPECT_EQ(content(c, 1), content(a, 0, 1));
  EXPECT_EQ(c.seq_pos_max(0), -1);
  // two states back to back in one stream
  buffer_writer two;
  save_state(a, spec, params, two, 0);
  save_state(a, spec, params, two, 1);
  kv_cache d(spec, params);
  buffer_reader r2(two.data());
  load_state(d, spec, params, r2, 0);
  load_state(d, spec, params, r2, 1);
  EXPECT_EQ(r2.n_remaining(), 0u);
  EXPECT_EQ(content(d), content(a));
}

TEST(StateEnvelope, MismatchesAreFoundBeforeThePayload) {  // P-STATE
  const model_memory_spec spec = state_spec();
  const memory_params params = state_params(16, 2, true);
  kv_cache a(spec, params);
  decode_run_data(a, 0, 0, 4);
  const std::vector<std::byte> whole = save(a, spec, params);
  const std::vector<std::byte> one = save(a, spec, params, 0);
  const std::vector<std::byte> partial = save(a, spec, params, 0, state_partial_only);

  auto load_into = [&](memory_i& m, const model_memory_spec& sp, const memory_params& pa,
                       const std::vector<std::byte>& blob, seq_id_t seq, uint32_t flags) {
    const uint64_t d0 = m.state_digest();
    buffer_reader r(blob);
    const errc e = code_of([&] { load_state(m, sp, pa, r, seq, flags); });
    if (e != errc::ok) {
      EXPECT_EQ(m.state_digest(), d0);
    }
    m.check_invariants();
    return e;
  };
  // another model (fingerprint)
  model_memory_spec spec2 = spec;
  spec2.rope = rope_spec{32, 0, 500000.0F, 1.0F};
  kv_cache m2(spec2, params);
  EXPECT_EQ(load_into(m2, spec2, params, whole, -1, state_all), errc::state_mismatch);
  // another K type
  memory_params p16 = params;
  p16.type_k = dtype::f16;
  kv_cache m3(spec, p16);
  EXPECT_EQ(load_into(m3, spec, p16, whole, -1, state_all), errc::state_mismatch);
  // V layout
  memory_params pt = params;
  pt.v_trans = true;
  kv_cache m4(spec, pt);
  EXPECT_EQ(load_into(m4, spec, pt, whole, -1, state_all), errc::state_mismatch);
  // flags, and whole <-> sequence
  kv_cache m(spec, params);
  decode_run_data(m, 1, 0, 2);
  EXPECT_EQ(load_into(m, spec, params, whole, -1, state_partial_only), errc::state_mismatch);
  EXPECT_EQ(load_into(m, spec, params, partial, 0, state_all), errc::state_mismatch);
  EXPECT_EQ(load_into(m, spec, params, whole, 0, state_all), errc::state_mismatch);
  EXPECT_EQ(load_into(m, spec, params, one, -1, state_all), errc::state_mismatch);
  // different kv_size and stream layout are fine for a sequence state
  memory_params big = params;
  big.kv_size = 64;
  big.unified = false;
  kv_cache m5(spec, big);
  EXPECT_EQ(load_into(m5, spec, big, one, 1, state_all), errc::ok);
  // ... but the cells must fit
  memory_params tiny = params;
  tiny.kv_size = 3;
  kv_cache m6(spec, tiny);
  EXPECT_EQ(load_into(m6, spec, tiny, one, 0, state_all), errc::no_slot);
  // the partial state of a cache without a window is empty and loads as a no-op
  EXPECT_EQ(load_into(m, spec, params, partial, 1, state_partial_only), errc::ok);
  EXPECT_EQ(m.seq_pos_max(1), 1);
}

TEST(StateEnvelope, PayloadDamageIsReportedByTheFirstCheckThatSeesIt) {  // S-44, S-45
  // load_state's contract: the CRC is checked at the commit point, after the
  // implementation parsed the payload; damage that does not parse is the
  // implementation's error, damage that parses is state_format
  const model_memory_spec spec = state_spec(false, 1);
  const memory_params params = state_params(8, 1, true);
  kv_cache a(spec, params);
  decode_run_data(a, 0, 0, 2);
  const std::vector<std::byte> blob = save(a, spec, params, -1);
  const size_t payload = verify_state_blob(blob).header_bytes;
  const size_t v_trans_at = payload + 4 + 4 + size_t{2} * 12;  // n_stream, cell_count, 2 cells
  const auto load_flipped = [&](size_t at, uint8_t bit) {
    std::vector<std::byte> bad = blob;
    bad[at] ^= std::byte{bit};
    kv_cache b(spec, params);
    decode_run_data(b, 0, 0, 3);
    const uint64_t d0 = b.state_digest();
    buffer_reader r(bad);
    const errc e = code_of([&] { load_state(b, spec, params, r); });
    EXPECT_EQ(b.state_digest(), d0);
    return e;
  };
  EXPECT_EQ(load_flipped(v_trans_at, 1), errc::state_mismatch);        // "V layout differs"
  EXPECT_EQ(load_flipped(payload + 7, 0x80), errc::no_slot);           // cell_count 2^31 + 2
  EXPECT_EQ(load_flipped(payload + 8 + 4, 0x02), errc::state_format);  // n_seq_id 3: malformed
  EXPECT_EQ(load_flipped(v_trans_at + 28, 0x01), errc::state_format);  // a K byte: the CRC
}

TEST(StateEnvelope, TruncationAndDamageLeaveTheMemoryUnchanged) {  // P-STATE, S-44
  const model_memory_spec spec = state_spec();
  const memory_params params = state_params(16, 2, false, dtype::q8_0, dtype::f16);
  kv_cache a(spec, params);
  decode_run_data(a, 0, 0, 5);
  decode_run_data(a, 1, 0, 3);
  kv_cache b(spec, params);
  decode_run_data(b, 0, 0, 2);
  decode_run_data(b, 1, 0, 7);
  for (const seq_id_t seq : {-1, 1}) {
    const uint64_t d0 = b.state_digest();
    const std::vector<std::byte> blob = save(a, spec, params, seq);
    // every truncation
    for (size_t cut = 0; cut < blob.size(); ++cut) {
      const std::vector<std::byte> part(blob.begin(), blob.begin() + static_cast<ptrdiff_t>(cut));
      buffer_reader r(part);
      ASSERT_EQ(code_of([&] { load_state(b, spec, params, r, seq); }), errc::state_format)
          << "seq " << seq << " cut " << cut;
      ASSERT_EQ(b.state_digest(), d0);
    }
    // a bit flip anywhere (every byte, one bit each)
    for (size_t at = 0; at < blob.size(); ++at) {
      std::vector<std::byte> bad = blob;
      bad[at] ^= std::byte{static_cast<uint8_t>(1U << (at % 8))};
      buffer_reader r(bad);
      const errc e = code_of([&] { load_state(b, spec, params, r, seq); });
      ASSERT_NE(e, errc::ok) << "seq " << seq << " byte " << at;
      ASSERT_TRUE(e == errc::state_format || e == errc::state_mismatch || e == errc::no_slot)
          << to_string(e) << " at byte " << at;
      ASSERT_EQ(b.state_digest(), d0) << "byte " << at;
    }
    // trailing bytes of the stream stay unread
    std::vector<std::byte> more = blob;
    more.push_back(std::byte{0x55});
    buffer_reader r(more);
    load_state(b, spec, params, r, seq);
    EXPECT_EQ(r.n_remaining(), 1u);
    EXPECT_EQ(code_of([&] { static_cast<void>(verify_state_blob(more)); }), errc::state_format);
    b.check_invariants();
    // restore b for the next round
    kv_cache fresh(spec, params);
    decode_run_data(fresh, 0, 0, 2);
    decode_run_data(fresh, 1, 0, 7);
    const std::vector<std::byte> again = save(fresh, spec, params);
    buffer_reader ra(again);
    load_state(b, spec, params, ra);
  }
}

TEST(StateEnvelope, PendingShiftWritesNothing) {  // V5
  const model_memory_spec spec = state_spec();
  const memory_params params = state_params(16);
  kv_cache a(spec, params);
  decode_run_data(a, 0, 0, 4);
  a.seq_add(0, 0, -1, 2);
  buffer_writer w;
  EXPECT_EQ(code_of([&] { save_state(a, spec, params, w); }), errc::pending_update);
  EXPECT_EQ(w.n_bytes(), 0u);  // the header waits for the payload
  EXPECT_EQ(code_of([&] { static_cast<void>(saved_state_size(a, spec, params)); }),
            errc::pending_update);
}

TEST(StateEnvelope, ParamsDigestCoversTheLayout) {
  memory_params p;
  const uint64_t d = state_params_digest(p);
  memory_params q = p;
  q.kv_size = 1;
  q.n_seq_max = 7;
  q.unified = !p.unified;
  q.n_ubatch = 3;
  EXPECT_EQ(state_params_digest(q), d);  // not part of the payload layout
  q.type_k = dtype::q8_0;
  EXPECT_NE(state_params_digest(q), d);
  q = p;
  q.type_v = dtype::f32;
  EXPECT_NE(state_params_digest(q), d);
  q = p;
  q.v_trans = true;
  EXPECT_NE(state_params_digest(q), d);
}

TEST(StateEnvelope, FileRoundtrip) {
  const model_memory_spec spec = state_spec();
  const memory_params params = state_params(16, 1, false, dtype::f16, dtype::f16, true);
  kv_cache a(spec, params);
  decode_run_data(a, 0, 0, 9);
  const std::string path = ::testing::TempDir() + "babe_kv_envelope_test.bin";
  {
    file_writer w(path);
    save_state(a, spec, params, w);
    w.close();
  }
  kv_cache b(spec, params);
  file_reader r(path);
  EXPECT_EQ(r.file_size(), saved_state_size(a, spec, params));
  load_state(b, spec, params, r);
  EXPECT_EQ(content(b), content(a));
}

}  // namespace
}  // namespace babe::kv::test
