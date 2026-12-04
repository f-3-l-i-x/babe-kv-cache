// Unit tests of memory_registry: registration rules and the selection rule
// (docs/plan.md 11.1).
#include <gtest/gtest.h>

#include <babe_kv/error.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/registry.hpp>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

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

std::string what_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

memory_params f32_params(uint32_t kv_size = 16, uint32_t n_seq_max = 1, bool unified = false) {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = 8;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

model_memory_spec spec_with(const std::vector<layer_kind>& kinds, std::string arch = "test") {
  model_memory_spec s;
  s.arch = std::move(arch);
  for (const layer_kind k : kinds) {
    layer_spec l;
    l.kind = k;
    if (is_attention(k) || is_vendor(k)) {
      l.n_head_kv = 2;
      l.head_dim_k = 4;
      l.head_dim_v = 4;
    }
    if (k == layer_kind::recurrent) {
      l.n_embd_r = 4;
      l.n_embd_s = 4;
    }
    s.layers.push_back(l);
  }
  return s;
}

constexpr auto vendor_kind = static_cast<layer_kind>(0x10001);

// A plugin-like factory that creates kv_caches; counts supports() calls.
struct fake {
  std::shared_ptr<std::atomic<int>> supports_calls = std::make_shared<std::atomic<int>>(0);
  bool accept = true;

  memory_factory make(std::string name, uint64_t caps) const {
    memory_factory f;
    f.name = std::move(name);
    f.version = "1";
    f.caps = caps;
    f.origin = "test";
    f.state_format_id = "babe.kv.1";  // the fake creates kv caches
    auto calls = supports_calls;
    const bool ok = accept;
    f.supports = [calls, ok](const model_memory_spec&, const memory_params&, std::string* why) {
      ++*calls;
      if (!ok && why != nullptr) {
        *why = "fake says no";
      }
      return ok;
    };
    f.create = [](const model_memory_spec& s, const memory_params& p) -> std::unique_ptr<memory_i> {
      model_memory_spec plain = s;
      for (layer_spec& l : plain.layers) {
        if (is_vendor(l.kind)) {
          l.kind = layer_kind::attn_full;  // the fake stores vendor layers as attention
        }
      }
      return std::make_unique<kv_cache>(plain, p);
    };
    return f;
  }
};

constexpr uint64_t all_kv_caps =
    cap_attn_full | cap_attn_swa | cap_seq_cp | cap_shift | cap_partial_seq_rm | cap_state_io |
    cap_unified | cap_multi_stream | cap_f16 | cap_q8_0 | cap_seq_add | cap_composable;

// ---------------------------------------------------------------------------
// built-ins and names

TEST(Registry, WithBuiltinsHasKv) {
  const auto reg = memory_registry::with_builtins();
  const factory_ptr kv = reg->find("kv");
  ASSERT_NE(kv, nullptr);
  EXPECT_EQ(kv->origin, "builtin");
  EXPECT_EQ(kv->state_format_id, "babe.kv.1");
  EXPECT_EQ(kv->lib, nullptr);
  EXPECT_EQ(kv->caps, all_kv_caps);
  EXPECT_EQ(reg->find("nope"), nullptr);
  const factory_ptr iswa = reg->find("kv_iswa");
  ASSERT_NE(iswa, nullptr);
  EXPECT_EQ(iswa->origin, "builtin");
  EXPECT_EQ(iswa->state_format_id, "babe.kv_iswa.1");
  EXPECT_EQ(iswa->lib, nullptr);
  EXPECT_EQ(iswa->caps, all_kv_caps);
  const factory_ptr recr = reg->find("recurrent");
  ASSERT_NE(recr, nullptr);
  EXPECT_EQ(recr->origin, "builtin");
  EXPECT_EQ(recr->state_format_id, "babe.recurrent.1");
  EXPECT_EQ(recr->lib, nullptr);
  EXPECT_EQ(recr->caps,
            cap_recurrent | cap_seq_cp | cap_shift | cap_state_io | cap_seq_add | cap_composable);
  const factory_ptr hyb = reg->find("hybrid");
  ASSERT_NE(hyb, nullptr);
  EXPECT_EQ(hyb->origin, "builtin");
  EXPECT_EQ(hyb->state_format_id, "babe.hybrid.1");
  EXPECT_EQ(hyb->lib, nullptr);
  EXPECT_EQ(hyb->caps, (all_kv_caps & ~uint64_t{cap_partial_seq_rm}) | cap_recurrent);
  ASSERT_EQ(reg->list().size(), 4u);
  EXPECT_EQ(reg->list()[0]->name, "kv");
  EXPECT_EQ(reg->list()[1]->name, "kv_iswa");
  EXPECT_EQ(reg->list()[2]->name, "recurrent");
  EXPECT_EQ(reg->list()[3]->name, "hybrid");
}

TEST(Registry, DefaultForAndBuiltinNames) {
  EXPECT_EQ(memory_registry::default_for(memory_kind::attention), "kv");
  EXPECT_EQ(memory_registry::default_for(memory_kind::attention_swa), "kv_iswa");
  EXPECT_EQ(memory_registry::default_for(memory_kind::recurrent), "recurrent");
  EXPECT_EQ(memory_registry::default_for(memory_kind::hybrid), "hybrid");
  EXPECT_EQ(memory_registry::default_for(memory_kind::custom), "");
  for (const char* n : {"kv", "kv_iswa", "recurrent", "hybrid"}) {
    EXPECT_TRUE(memory_registry::is_builtin_name(n)) << n;
  }
  EXPECT_FALSE(memory_registry::is_builtin_name("babe.loopback.kv"));
}

TEST(Registry, AddRejectsInvalidFactories) {
  const auto reg = memory_registry::with_builtins();
  const fake fk;
  // reserved built-in name with a non-builtin origin (PL-09 "name kv")
  EXPECT_EQ(code_of([&] { reg->add(fk.make("kv", all_kv_caps)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { reg->add(fk.make("hybrid", all_kv_caps)); }), errc::invalid_arg);
  // vendor prefix required (PL-09 "name without prefix")
  EXPECT_EQ(code_of([&] { reg->add(fk.make("paged", all_kv_caps)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { reg->add(fk.make(".paged", all_kv_caps)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { reg->add(fk.make("acme.", all_kv_caps)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { reg->add(fk.make("", all_kv_caps)); }), errc::invalid_arg);
  // state_format_id: 1..255 printable ASCII, as the envelope requires
  for (const std::string& id : {std::string(), std::string("kv-\xC3\xBC/1"), std::string("fmt\tv1"),
                                std::string(256, 'x')}) {
    memory_factory bad_id = fk.make("acme.id", all_kv_caps);
    bad_id.state_format_id = id;
    EXPECT_NE(what_of([&] { reg->add(bad_id); }).find("state_format_id"), std::string::npos) << id;
  }
  memory_factory max_id = fk.make("acme.maxid", all_kv_caps);
  max_id.state_format_id = std::string(255, '~');
  memory_registry::with_builtins()->add(max_id);  // the longest id is accepted
  // missing create
  memory_factory no_create = fk.make("acme.x", all_kv_caps);
  no_create.create = nullptr;
  EXPECT_EQ(code_of([&] { reg->add(no_create); }), errc::invalid_arg);
  // duplicate (PL-09)
  reg->add(fk.make("acme.paged", all_kv_caps));
  EXPECT_NE(what_of([&] { reg->add(fk.make("acme.paged", all_kv_caps)); }).find("already"),
            std::string::npos);
  // layer-kind binding below vendor_begin
  memory_factory low = fk.make("acme.low", all_kv_caps);
  low.layer_kind_bindings = {static_cast<uint32_t>(layer_kind::recurrent)};
  EXPECT_EQ(code_of([&] { reg->add(low); }), errc::invalid_arg);
  // binding conflicts (PL-09)
  memory_factory a = fk.make("acme.a", all_kv_caps);
  a.arch_bindings = {"llama"};
  a.layer_kind_bindings = {0x10001};
  reg->add(a);
  memory_factory b = fk.make("acme.b", all_kv_caps);
  b.arch_bindings = {"llama"};
  EXPECT_NE(what_of([&] { reg->add(b); }).find("conflicts"), std::string::npos);
  memory_factory c = fk.make("acme.c", all_kv_caps);
  c.layer_kind_bindings = {0x10001};
  EXPECT_NE(what_of([&] { reg->add(c); }).find("conflicts"), std::string::npos);
  // nothing of the rejected ones was registered (4 built-ins + 2 added)
  EXPECT_EQ(reg->list().size(), 6u);
}

TEST(Registry, CapsToString) {
  EXPECT_EQ(caps_to_string(0), "none");
  EXPECT_EQ(caps_to_string(cap_attn_full | cap_q8_0), "attn_full|q8_0");
  EXPECT_EQ(caps_to_string(cap_seq_cp | (uint64_t{1} << 40)), "seq_cp|0x10000000000");
}

// ---------------------------------------------------------------------------
// required caps (rule 1)

TEST(RegistryRequiredCaps, PerMemoryClassStreamsAndTypes) {
  memory_params p = f32_params(16, 1, false);
  const model_memory_spec dense = spec_with({layer_kind::attn_full, layer_kind::attn_full});
  EXPECT_EQ(memory_registry::required_caps(dense, p), cap_attn_full);
  // one stream without unified: either layout works
  p.unified = true;
  EXPECT_EQ(memory_registry::required_caps(dense, p), cap_attn_full | cap_unified);
  p.unified = false;
  p.n_seq_max = 2;
  EXPECT_EQ(memory_registry::required_caps(dense, p), cap_attn_full | cap_multi_stream);
  p.type_k = dtype::f16;
  p.type_v = dtype::q8_0;
  EXPECT_EQ(memory_registry::required_caps(model_memory_spec::transformer(1, 1, 32), p),
            cap_attn_full | cap_multi_stream | cap_f16 | cap_q8_0);

  const memory_params f = f32_params();
  model_memory_spec swa_only = spec_with({layer_kind::attn_swa});
  swa_only.swa = swa_type::standard;
  swa_only.n_swa = 4;
  EXPECT_EQ(memory_registry::required_caps(swa_only, f), cap_attn_full | cap_attn_swa);
  EXPECT_EQ(
      memory_registry::required_caps(spec_with({layer_kind::attn_full, layer_kind::attn_swa}), f),
      cap_attn_full | cap_attn_swa);
  // recurrent: no stream or dtype requirement
  memory_params rp = f32_params(16, 3, false);
  rp.type_k = dtype::f16;
  EXPECT_EQ(memory_registry::required_caps(spec_with({layer_kind::recurrent}), rp), cap_recurrent);
  EXPECT_EQ(
      memory_registry::required_caps(spec_with({layer_kind::attn_full, layer_kind::recurrent}), f),
      cap_attn_full | cap_recurrent);
  EXPECT_EQ(memory_registry::required_caps(spec_with({vendor_kind}), f), 0u);
}

// ---------------------------------------------------------------------------
// selection rules

TEST(RegistrySelect, BuiltinDefaultForATransformer) {
  const auto reg = memory_registry::with_builtins();
  const model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  const selection sel = reg->select(spec, f32_params());
  ASSERT_NE(sel.chosen, nullptr);
  EXPECT_EQ(sel.chosen->name, "kv");
  EXPECT_EQ(sel.rule, "builtin default");
  EXPECT_TRUE(sel.rejected.empty());
  EXPECT_EQ(sel.code, errc::ok);
  EXPECT_EQ(sel.describe(), "kv (builtin default)");
  const auto mem = reg->create(spec, f32_params());
  EXPECT_EQ(mem->info().name, "kv");
  EXPECT_EQ(mem->info().origin, "builtin");
  EXPECT_NE(dynamic_cast<kv_cache*>(mem.get()), nullptr);
}

TEST(RegistrySelect, PureSwaModelUsesKv) {
  const auto reg = memory_registry::with_builtins();
  model_memory_spec spec = spec_with({layer_kind::attn_swa, layer_kind::attn_swa});
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  const auto mem = reg->create(spec, f32_params());
  EXPECT_EQ(mem->info().name, "kv");
  EXPECT_EQ(mem->info().swa, swa_type::standard);
}

TEST(RegistrySelect, MissingBuiltinsAreUnsupported) {
  const auto reg = memory_registry::with_builtins();
  // hybrid models whose attention layers mix attn_full and attn_swa
  // (llama_memory_hybrid_iswa) follow in v0.2 (plan section 7)
  model_memory_spec spec =
      spec_with({layer_kind::attn_full, layer_kind::attn_swa, layer_kind::recurrent});
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  const selection sel = reg->select(spec, f32_params());
  EXPECT_EQ(sel.chosen, nullptr);
  EXPECT_EQ(sel.code, errc::unsupported);
  EXPECT_EQ(sel.rule, "builtin default");
  ASSERT_EQ(sel.rejected.size(), 1u);
  EXPECT_EQ(sel.rejected[0].first, memory_registry::default_for(spec.classify()));
  EXPECT_NE(sel.rejected[0].second.find("attn_full and attn_swa"), std::string::npos)
      << sel.rejected[0].second;
  EXPECT_EQ(code_of([&] { static_cast<void>(reg->create(spec, f32_params())); }),
            errc::unsupported);
  // the class constructor refuses it as well
  EXPECT_EQ(code_of([&] { memory_hybrid m(spec, f32_params()); }), errc::unsupported);
}

TEST(RegistrySelect, HybridModelSelectsHybrid) {
  const auto reg = memory_registry::with_builtins();
  const model_memory_spec spec =
      spec_with({layer_kind::recurrent, layer_kind::attn_full, layer_kind::recurrent});
  ASSERT_EQ(spec.classify(), memory_kind::hybrid);
  const selection sel = reg->select(spec, f32_params());
  ASSERT_NE(sel.chosen, nullptr);
  EXPECT_EQ(sel.chosen->name, "hybrid");
  EXPECT_EQ(sel.rule, "builtin default");
  const auto mem = reg->create(spec, f32_params());
  EXPECT_EQ(mem->info().name, "hybrid");
  EXPECT_EQ(mem->info().kind, memory_kind::hybrid);
  EXPECT_EQ(mem->info().state_format_id, "babe.hybrid.1");
  EXPECT_EQ(mem->info().swa, swa_type::none);
  const auto* hyb = dynamic_cast<memory_hybrid*>(mem.get());
  ASSERT_NE(hyb, nullptr);
  EXPECT_EQ(hyb->get_mem_attn()->layer_ids(), (std::vector<int32_t>{1}));
  EXPECT_EQ(hyb->get_mem_recr()->layer_ids(), (std::vector<int32_t>{0, 2}));
  // hybrid holds no attention or recurrent model, and the impl override
  // stays within the memory class
  std::string why;
  EXPECT_FALSE(sel.chosen->supports(model_memory_spec::transformer(1, 2, 4), f32_params(), &why));
  EXPECT_NE(why.find("memory class hybrid"), std::string::npos);
  EXPECT_FALSE(sel.chosen->supports(spec_with({layer_kind::recurrent}), f32_params(), &why));
  memory_params p = f32_params();
  p.impl = "recurrent";
  EXPECT_THROW(static_cast<void>(reg->create(spec, p)), error);
  // a pure-SWA attention part: one kv_cache with the window, the hybrid
  // needs CAP_ATTN_SWA as well (plan 11.1)
  model_memory_spec swa = spec_with({layer_kind::attn_swa, layer_kind::recurrent});
  swa.swa = swa_type::standard;
  swa.n_swa = 4;
  EXPECT_EQ(memory_registry::required_caps(swa, f32_params()) & (cap_attn_swa | cap_recurrent),
            cap_attn_swa | cap_recurrent);
  const auto mem_swa = reg->create(swa, f32_params());
  EXPECT_EQ(mem_swa->info().name, "hybrid");
  EXPECT_EQ(mem_swa->info().swa, swa_type::standard);
  EXPECT_EQ(mem_swa->info().n_swa, 4u);
  EXPECT_EQ(dynamic_cast<memory_hybrid*>(mem_swa.get())->get_mem_attn()->n_swa(), 4u);
}

TEST(RegistrySelect, RecurrentModelSelectsRecurrent) {
  const auto reg = memory_registry::with_builtins();
  const model_memory_spec spec = spec_with({layer_kind::recurrent, layer_kind::recurrent});
  const selection sel = reg->select(spec, f32_params());
  ASSERT_NE(sel.chosen, nullptr);
  EXPECT_EQ(sel.chosen->name, "recurrent");
  EXPECT_EQ(sel.rule, "builtin default");
  const auto mem = reg->create(spec, f32_params());
  EXPECT_EQ(mem->info().name, "recurrent");
  EXPECT_EQ(mem->info().kind, memory_kind::recurrent);
  EXPECT_NE(dynamic_cast<memory_recurrent*>(mem.get()), nullptr);
  // recurrent does not hold attention models (and the other way round)
  std::string why;
  EXPECT_FALSE(sel.chosen->supports(model_memory_spec::transformer(1, 2, 4), f32_params(), &why));
  EXPECT_NE(why.find("memory class recurrent"), std::string::npos);
  memory_params p = f32_params();
  p.impl = "kv";
  EXPECT_THROW(static_cast<void>(reg->create(spec, p)), error);
}

TEST(RegistrySelect, MixedFullAndSlidingWindowSelectsKvIswa) {
  const auto reg = memory_registry::with_builtins();
  model_memory_spec spec = spec_with({layer_kind::attn_full, layer_kind::attn_swa});
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  const selection sel = reg->select(spec, f32_params());
  ASSERT_NE(sel.chosen, nullptr);
  EXPECT_EQ(sel.chosen->name, "kv_iswa");
  EXPECT_EQ(sel.rule, "builtin default");
  const auto mem = reg->create(spec, f32_params());
  EXPECT_EQ(mem->info().name, "kv_iswa");
  EXPECT_EQ(mem->info().kind, memory_kind::attention_swa);
  EXPECT_EQ(mem->info().swa, swa_type::standard);
  EXPECT_EQ(mem->info().n_swa, 4u);
  EXPECT_EQ(mem->info().state_format_id, "babe.kv_iswa.1");
  // the impl override stays within the memory class: kv refuses the model
  memory_params p = f32_params();
  p.impl = "kv";
  const selection forced = reg->select(spec, p);
  EXPECT_EQ(forced.chosen, nullptr);
  EXPECT_EQ(forced.code, errc::unsupported);
  // and kv_iswa refuses a model without sliding-window layers
  p.impl = "kv_iswa";
  EXPECT_EQ(reg->select(model_memory_spec::transformer(2, 2, 4), p).chosen, nullptr);
}

TEST(RegistrySelect, CustomWithoutBindingIsUnsupported) {
  const auto reg = memory_registry::with_builtins();
  const model_memory_spec spec = spec_with({layer_kind::attn_full, vendor_kind});
  const selection sel = reg->select(spec, f32_params());
  EXPECT_EQ(sel.chosen, nullptr);
  EXPECT_EQ(sel.rule, "none");
  EXPECT_EQ(sel.code, errc::unsupported);
  const std::string msg = what_of([&] { static_cast<void>(reg->create(spec, f32_params())); });
  EXPECT_NE(msg.find("no memory implementation for layer kind 65537"), std::string::npos) << msg;
}

TEST(RegistrySelect, ImplOverride) {
  const auto reg = memory_registry::with_builtins();
  const fake fk;
  reg->add(fk.make("acme.kv", all_kv_caps));
  memory_params p = f32_params();
  p.impl = "acme.kv";
  const model_memory_spec spec = model_memory_spec::transformer(1, 2, 4);
  const selection sel = reg->select(spec, p);
  ASSERT_NE(sel.chosen, nullptr);
  EXPECT_EQ(sel.chosen->name, "acme.kv");
  EXPECT_EQ(sel.rule, "impl override");
  EXPECT_EQ(*fk.supports_calls, 1);
  // the override also selects a built-in explicitly
  p.impl = "kv";
  EXPECT_EQ(reg->select(spec, p).chosen->name, "kv");
  // unknown name
  p.impl = "acme.none";
  const selection bad = reg->select(spec, p);
  EXPECT_EQ(bad.chosen, nullptr);
  EXPECT_EQ(bad.code, errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(reg->create(spec, p)); }), errc::invalid_arg);
}

TEST(RegistrySelect, CapsAreCheckedBeforeSupports) {
  const auto reg = memory_registry::with_builtins();
  const fake fk;
  // a "recurrent" memory under a transformer: rejected by caps, supports()
  // is never asked although it would agree
  reg->add(fk.make("acme.rec", cap_recurrent | cap_unified | cap_multi_stream));
  memory_params p = f32_params();
  p.impl = "acme.rec";
  const selection sel = reg->select(model_memory_spec::transformer(1, 2, 4), p);
  EXPECT_EQ(sel.chosen, nullptr);
  EXPECT_EQ(sel.code, errc::unsupported);
  ASSERT_EQ(sel.rejected.size(), 1u);
  EXPECT_NE(sel.rejected[0].second.find("missing capabilities attn_full"), std::string::npos)
      << sel.rejected[0].second;
  EXPECT_EQ(*fk.supports_calls, 0);
}

TEST(RegistrySelect, StreamAndDtypeCaps) {
  const auto reg = memory_registry::with_builtins();
  const fake fk;
  reg->add(fk.make("acme.unified_f32", cap_attn_full | cap_unified));
  const model_memory_spec spec = model_memory_spec::transformer(1, 2, 32);
  memory_params p = f32_params(16, 1, false);
  p.impl = "acme.unified_f32";
  EXPECT_NE(reg->select(spec, p).chosen, nullptr);  // one stream: layout does not matter
  p.n_seq_max = 2;
  EXPECT_EQ(reg->select(spec, p).chosen, nullptr);  // needs multi_stream
  p.unified = true;
  EXPECT_NE(reg->select(spec, p).chosen, nullptr);
  p.type_v = dtype::f16;
  EXPECT_EQ(reg->select(spec, p).chosen, nullptr);  // needs f16
  p.type_v = dtype::q8_0;
  const selection sel = reg->select(spec, p);
  ASSERT_EQ(sel.rejected.size(), 1u);
  EXPECT_NE(sel.rejected[0].second.find("q8_0"), std::string::npos);
}

TEST(RegistrySelect, ArchBindingBeatsTheBuiltinAndHasNoFallback) {
  const auto reg = memory_registry::with_builtins();
  fake fk;
  memory_factory f = fk.make("acme.llama", all_kv_caps);
  f.arch_bindings = {"llama"};
  reg->add(f);
  model_memory_spec spec = model_memory_spec::transformer(1, 2, 4);
  spec.arch = "llama";
  const selection sel = reg->select(spec, f32_params());
  ASSERT_NE(sel.chosen, nullptr);
  EXPECT_EQ(sel.chosen->name, "acme.llama");
  EXPECT_EQ(sel.rule, "arch binding");
  spec.arch = "other";
  EXPECT_EQ(reg->select(spec, f32_params()).chosen->name, "kv");

  // a bound plugin that refuses: error with its reason, no fallback to kv
  const auto reg2 = memory_registry::with_builtins();
  fake no;
  no.accept = false;
  memory_factory g = no.make("acme.picky", all_kv_caps);
  g.arch_bindings = {"llama"};
  reg2->add(g);
  spec.arch = "llama";
  const selection rej = reg2->select(spec, f32_params());
  EXPECT_EQ(rej.chosen, nullptr);
  EXPECT_EQ(rej.rule, "arch binding");
  EXPECT_EQ(rej.code, errc::unsupported);
  const std::string msg = what_of([&] { static_cast<void>(reg2->create(spec, f32_params())); });
  EXPECT_NE(msg.find("fake says no"), std::string::npos) << msg;
  EXPECT_NE(msg.find("acme.picky"), std::string::npos) << msg;
}

TEST(RegistrySelect, LayerKindBindingForCustomModels) {
  const auto reg = memory_registry::with_builtins();
  const fake fk;
  memory_factory f = fk.make("acme.vendor", cap_attn_full | cap_unified | cap_multi_stream);
  f.layer_kind_bindings = {0x10001};
  reg->add(f);
  const model_memory_spec spec = spec_with({layer_kind::attn_full, vendor_kind});
  const selection sel = reg->select(spec, f32_params());
  ASSERT_NE(sel.chosen, nullptr);
  EXPECT_EQ(sel.chosen->name, "acme.vendor");
  EXPECT_EQ(sel.rule, "layer-kind binding");
  const auto mem = reg->create(spec, f32_params());
  EXPECT_EQ(mem->info().name, "kv");  // the fake creates a kv_cache

  // the architecture binding wins over the layer-kind binding
  memory_factory g = fk.make("acme.arch", all_kv_caps);
  g.arch_bindings = {"vendor-arch"};
  reg->add(g);
  model_memory_spec spec2 = spec;
  spec2.arch = "vendor-arch";
  EXPECT_EQ(reg->select(spec2, f32_params()).chosen->name, "acme.arch");
}

TEST(RegistrySelect, InvalidParamsThrow) {
  const auto reg = memory_registry::with_builtins();
  memory_params p = f32_params();
  p.n_seq_max = 0;
  EXPECT_EQ(
      code_of([&] { static_cast<void>(reg->select(model_memory_spec::transformer(1, 2, 4), p)); }),
      errc::invalid_arg);
}

TEST(RegistrySelect, SelectionIsLogged) {
  std::vector<std::string> lines;
  set_log_callback([&](log_level, std::string_view m) { lines.emplace_back(m); });
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->create(model_memory_spec::transformer(1, 2, 4), f32_params()));
  set_log_callback({});
  ASSERT_FALSE(lines.empty());
  EXPECT_NE(lines.back().find("selected kv (builtin default)"), std::string::npos);
}

TEST(RegistryEnv, UnsetOrRelativePaths) {
  const auto reg = memory_registry::with_builtins();
  ::unsetenv("BABE_KV_TEST_PLUGIN_PATH");
  EXPECT_EQ(reg->load_plugins_from_env("BABE_KV_TEST_PLUGIN_PATH"), 0u);
  ::setenv("BABE_KV_TEST_PLUGIN_PATH", "", 1);
  EXPECT_EQ(reg->load_plugins_from_env("BABE_KV_TEST_PLUGIN_PATH"), 0u);
  ::setenv("BABE_KV_TEST_PLUGIN_PATH", "::relative/plugin.so", 1);
  EXPECT_EQ(
      code_of([&] { static_cast<void>(reg->load_plugins_from_env("BABE_KV_TEST_PLUGIN_PATH")); }),
      errc::invalid_arg);
  ::unsetenv("BABE_KV_TEST_PLUGIN_PATH");
  EXPECT_EQ(code_of([&] { static_cast<void>(reg->load_plugins_from_env(nullptr)); }),
            errc::invalid_arg);
}

TEST(RegistryThreads, ConcurrentAddFindSelect) {
  const auto reg = memory_registry::with_builtins();
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&reg, t] {
      const fake fk;
      for (int i = 0; i < 20; ++i) {
        reg->add(fk.make("acme.t" + std::to_string(t) + "_" + std::to_string(i), all_kv_caps));
        EXPECT_NE(reg->find("kv"), nullptr);
        EXPECT_NE(reg->select(model_memory_spec::transformer(1, 2, 4), f32_params()).chosen,
                  nullptr);
      }
    });
  }
  for (std::thread& th : threads) {
    th.join();
  }
  EXPECT_EQ(reg->list().size(), 84u);  // 4 built-ins + 80 added
}

}  // namespace
}  // namespace babe::kv::test
