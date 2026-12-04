// Memory registry and selection (docs/plan.md 11.1, include/babe_kv/registry.hpp).
#include <babe_kv/error.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv/state.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace babe::kv {

namespace {

constexpr std::array<std::string_view, 4> k_builtin_names = {"kv", "kv_iswa", "recurrent",
                                                             "hybrid"};

// "acme.paged_kv": a non-empty vendor prefix, a dot and a non-empty rest.
bool has_vendor_prefix(std::string_view name) noexcept {
  const size_t dot = name.find('.');
  return dot != std::string_view::npos && dot > 0 && dot + 1 < name.size();
}

// Checks f against the registered factories (lock held); throws
// error(invalid_arg).
void check_new(const memory_factory& f, const std::vector<factory_ptr>& existing) {
  const auto fail = [&](const std::string& why) {
    throw error(errc::invalid_arg, "memory_registry::add('" + f.name + "'): " + why);
  };
  if (f.name.empty()) {
    fail("empty name");
  }
  if (!f.create) {
    fail("create is not set");
  }
  if (!is_valid_state_format_id(f.state_format_id)) {
    fail("state_format_id must be 1.." + std::to_string(state_max_format_id) +
         " printable ASCII characters");
  }
  if (memory_registry::is_builtin_name(f.name)) {
    if (f.origin != "builtin") {
      fail("the name is reserved for the built-in implementation");
    }
  } else if (!has_vendor_prefix(f.name)) {
    fail("a plugin name needs a vendor prefix (\"<vendor>.<name>\")");
  }
  for (const uint32_t k : f.layer_kind_bindings) {
    if (!is_vendor(static_cast<layer_kind>(k))) {
      fail("layer-kind binding " + std::to_string(k) + " is not a vendor kind");
    }
  }
  for (const factory_ptr& e : existing) {
    if (e->name == f.name) {
      fail("an implementation with this name is already registered (origin " + e->origin + ")");
    }
    for (const std::string& a : f.arch_bindings) {
      if (std::find(e->arch_bindings.begin(), e->arch_bindings.end(), a) !=
          e->arch_bindings.end()) {
        fail("architecture binding '" + a + "' conflicts with '" + e->name + "'");
      }
    }
    for (const uint32_t k : f.layer_kind_bindings) {
      if (std::find(e->layer_kind_bindings.begin(), e->layer_kind_bindings.end(), k) !=
          e->layer_kind_bindings.end()) {
        fail("layer-kind binding " + std::to_string(k) + " conflicts with '" + e->name + "'");
      }
    }
  }
}

bool spec_has_swa(const model_memory_spec& spec) noexcept {
  if (spec.swa != swa_type::none) {
    return true;
  }
  return std::any_of(spec.layers.begin(), spec.layers.end(),
                     [](const layer_spec& l) { return l.kind == layer_kind::attn_swa; });
}

}  // namespace

std::string selection::describe() const {
  if (chosen != nullptr) {
    return chosen->name + " (" + rule + ")";
  }
  std::string s = "no usable implementation (" + rule + ")";
  for (const auto& [name, why] : rejected) {
    s += "; " + name + ": " + why;
  }
  return s;
}

memory_registry::memory_registry() = default;
memory_registry::~memory_registry() = default;

std::unique_ptr<memory_registry> memory_registry::with_builtins() {
  auto reg = std::make_unique<memory_registry>();
  register_builtins(*reg);
  return reg;
}

void memory_registry::add(memory_factory f) {
  const std::lock_guard<std::mutex> lock(mu_);
  check_new(f, factories_);
  factories_.push_back(std::make_shared<const memory_factory>(std::move(f)));
}

std::vector<std::string> memory_registry::load_plugin(const std::filesystem::path& path) {
  const std::shared_ptr<plugin_library> lib = plugin_library::open(path);
  std::vector<memory_factory> fs = lib->factories();
  std::vector<std::string> names;
  const std::lock_guard<std::mutex> lock(mu_);
  std::vector<factory_ptr> all = factories_;
  std::vector<factory_ptr> added;
  for (memory_factory& f : fs) {
    try {
      check_new(f, all);
    } catch (const error& e) {
      const std::string msg = "plugin '" + lib->path().string() + "' not registered: " + e.what();
      log(log_level::warn, msg);
      throw error(e.code(), msg);
    }
    names.push_back(f.name);
    auto p = std::make_shared<const memory_factory>(std::move(f));
    all.push_back(p);
    added.push_back(std::move(p));
  }
  factories_.insert(factories_.end(), added.begin(), added.end());
  return names;
}

size_t memory_registry::load_plugins_from_env(const char* var) {
  if (var == nullptr || *var == '\0') {
    throw error(errc::invalid_arg, "load_plugins_from_env: no variable name");
  }
  const char* value = ::secure_getenv(var);
  if (value == nullptr || *value == '\0') {
    return 0;
  }
  log(log_level::info, std::string("plugin: loading plugins from $") + var);
  size_t count = 0;
  const std::string_view list(value);
  size_t start = 0;
  while (start <= list.size()) {
    const size_t end = std::min(list.find(':', start), list.size());
    const std::string entry(list.substr(start, end - start));
    start = end + 1;
    if (entry.empty()) {
      continue;
    }
    if (!std::filesystem::path(entry).is_absolute()) {
      const std::string msg = std::string("$") + var + ": '" + entry +
                              "' is not an absolute path (the working directory is never searched)";
      log(log_level::warn, "plugin: " + msg);
      throw error(errc::invalid_arg, msg);
    }
    count += load_plugin(entry).size();
  }
  return count;
}

factory_ptr memory_registry::find(std::string_view name) const {
  const std::lock_guard<std::mutex> lock(mu_);
  for (const factory_ptr& f : factories_) {
    if (f->name == name) {
      return f;
    }
  }
  return nullptr;
}

std::vector<factory_ptr> memory_registry::list() const {
  const std::lock_guard<std::mutex> lock(mu_);
  return factories_;
}

std::string_view memory_registry::default_for(memory_kind kind) noexcept {
  switch (kind) {
    case memory_kind::attention:
      return "kv";
    case memory_kind::attention_swa:
      return "kv_iswa";
    case memory_kind::recurrent:
      return "recurrent";
    case memory_kind::hybrid:
      return "hybrid";
    case memory_kind::custom:
      return "";
  }
  return "";
}

bool memory_registry::is_builtin_name(std::string_view name) noexcept {
  return std::find(k_builtin_names.begin(), k_builtin_names.end(), name) != k_builtin_names.end();
}

uint64_t memory_registry::required_caps(const model_memory_spec& spec,
                                        const memory_params& params) {
  const memory_kind kind = spec.classify();
  uint64_t caps = 0;
  bool attention = false;
  switch (kind) {
    case memory_kind::attention:
      caps = cap_attn_full | (spec_has_swa(spec) ? uint64_t{cap_attn_swa} : uint64_t{0});
      attention = true;
      break;
    case memory_kind::attention_swa:
      caps = cap_attn_full | cap_attn_swa;
      attention = true;
      break;
    case memory_kind::recurrent:
      caps = cap_recurrent;
      break;
    case memory_kind::hybrid:
      caps = cap_attn_full | cap_recurrent |
             (spec_has_swa(spec) ? uint64_t{cap_attn_swa} : uint64_t{0});
      attention = true;
      break;
    case memory_kind::custom:
      return 0;  // up to the bound plugin
  }
  if (attention) {
    if (params.unified) {
      caps |= cap_unified;
    } else if (params.n_stream() > 1) {
      caps |= cap_multi_stream;
    }
    for (const dtype t : {params.type_k, params.type_v}) {
      if (t == dtype::f16) {
        caps |= cap_f16;
      } else if (t == dtype::q8_0) {
        caps |= cap_q8_0;
      }
    }
  }
  return caps;
}

selection memory_registry::select(const model_memory_spec& spec,
                                  const memory_params& params) const {
  params.validate(spec);
  const memory_kind kind = spec.classify();
  const std::vector<factory_ptr> fs = list();
  selection sel;

  factory_ptr cand;
  if (!params.impl.empty()) {
    sel.rule = "impl override";
    for (const factory_ptr& f : fs) {
      if (f->name == params.impl) {
        cand = f;
      }
    }
    if (cand == nullptr) {
      sel.rejected.emplace_back(params.impl, "no implementation with this name is registered");
      sel.code = errc::invalid_arg;
      return sel;
    }
  }
  if (cand == nullptr && !spec.arch.empty()) {
    for (const factory_ptr& f : fs) {
      if (std::find(f->arch_bindings.begin(), f->arch_bindings.end(), spec.arch) !=
          f->arch_bindings.end()) {
        cand = f;
        sel.rule = "arch binding";
      }
    }
  }
  if (cand == nullptr) {
    for (const layer_spec& l : spec.layers) {
      if (!is_vendor(l.kind)) {
        continue;
      }
      const auto k = static_cast<uint32_t>(l.kind);
      for (const factory_ptr& f : fs) {
        if (std::find(f->layer_kind_bindings.begin(), f->layer_kind_bindings.end(), k) !=
            f->layer_kind_bindings.end()) {
          cand = f;
          sel.rule = "layer-kind binding";
          break;
        }
      }
      if (cand != nullptr) {
        break;
      }
    }
  }
  if (cand == nullptr) {
    sel.rule = "builtin default";
    const std::string_view def = default_for(kind);
    if (def.empty()) {
      sel.rule = "none";
      std::string kinds;
      for (const layer_spec& l : spec.layers) {
        if (is_vendor(l.kind)) {
          kinds += (kinds.empty() ? "" : ", ") + std::to_string(static_cast<uint32_t>(l.kind));
        }
      }
      sel.rejected.emplace_back("(custom)", "no memory implementation for layer kind " + kinds +
                                                " (needs a plugin binding)");
      sel.code = errc::unsupported;
      return sel;
    }
    for (const factory_ptr& f : fs) {
      if (f->name == def) {
        cand = f;
      }
    }
    if (cand == nullptr) {
      sel.rejected.emplace_back(std::string(def), "the built-in implementation for memory class " +
                                                      std::string(to_string(kind)) +
                                                      " is not registered");
      sel.code = errc::unsupported;
      return sel;
    }
  }

  // caps before supports() (rule 3); unknown bits are ignored
  const uint64_t need = required_caps(spec, params);
  const uint64_t missing = need & ~cand->caps;
  if (missing != 0) {
    sel.rejected.emplace_back(cand->name, "missing capabilities " + caps_to_string(missing) +
                                              " for a " + std::string(to_string(kind)) +
                                              " model with these params");
    sel.code = errc::unsupported;
    return sel;
  }
  if (cand->supports) {
    std::string why;
    if (!cand->supports(spec, params, &why)) {
      sel.rejected.emplace_back(cand->name,
                                "supports() refused: " + (why.empty() ? std::string("-") : why));
      sel.code = errc::unsupported;
      return sel;
    }
  }
  sel.chosen = cand;
  sel.code = errc::ok;
  return sel;
}

std::unique_ptr<memory_i> memory_registry::create(const model_memory_spec& spec,
                                                  const memory_params& params) const {
  const selection sel = select(spec, params);
  if (sel.chosen == nullptr) {
    const std::string msg = "memory_registry: " + sel.describe();
    log(log_level::debug, msg);
    throw error(sel.code, msg);
  }
  log(log_level::debug,
      "memory_registry: selected " + sel.describe() + " for arch '" + spec.arch + "'");
  return sel.chosen->create(spec, params);
}

std::string caps_to_string(uint64_t caps) {
  static constexpr std::array<std::pair<uint64_t, std::string_view>, 13> names = {{
      {cap_attn_full, "attn_full"},
      {cap_attn_swa, "attn_swa"},
      {cap_recurrent, "recurrent"},
      {cap_seq_cp, "seq_cp"},
      {cap_shift, "shift"},
      {cap_partial_seq_rm, "partial_seq_rm"},
      {cap_state_io, "state_io"},
      {cap_unified, "unified"},
      {cap_multi_stream, "multi_stream"},
      {cap_f16, "f16"},
      {cap_q8_0, "q8_0"},
      {cap_seq_add, "seq_add"},
      {cap_composable, "composable"},
  }};
  std::string s;
  uint64_t rest = caps;
  for (const auto& [bit, name] : names) {
    if ((caps & bit) != 0) {
      s += (s.empty() ? "" : "|") + std::string(name);
      rest &= ~bit;
    }
  }
  if (rest != 0) {
    std::ostringstream os;
    os << "0x" << std::hex << rest;
    s += (s.empty() ? "" : "|") + os.str();
  }
  return s.empty() ? "none" : s;
}

}  // namespace babe::kv
