// Command-line helpers shared by babe-kv-inspect and babe-kv-conformance:
// argument access, a model spec / params builder and output of factory
// metadata. Header-only, tools only.
#pragma once

#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/registry.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace babe::kv::tools {

/// Sequential access to argv; usage errors throw error(invalid_arg).
class args {
 public:
  args(int argc, char** argv) : v_(argv + 1, argv + argc) {}
  [[nodiscard]] bool done() const { return i_ >= v_.size(); }
  std::string next() { return v_[i_++]; }
  std::string value(std::string_view opt) {
    if (done()) {
      throw error(errc::invalid_arg, "option " + std::string(opt) + " needs a value");
    }
    return next();
  }
  uint32_t number(std::string_view opt) {
    const std::string s = value(opt);
    char* end = nullptr;
    const unsigned long n = std::strtoul(s.c_str(), &end, 0);
    if (s.empty() || end == nullptr || *end != '\0' || n > UINT32_MAX) {
      throw error(errc::invalid_arg, "option " + std::string(opt) + ": not a number: " + s);
    }
    return static_cast<uint32_t>(n);
  }

 private:
  std::vector<std::string> v_;
  size_t i_ = 0;
};

/// true if s names a plugin library rather than a built-in implementation.
inline bool is_path(std::string_view s) {
  return s.find('/') != std::string_view::npos || s.ends_with(".so");
}

inline std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep)) {
    if (!item.empty()) {
      out.push_back(item);
    }
  }
  return out;
}

inline dtype parse_dtype(const std::string& s) {
  if (s == "f32") {
    return dtype::f32;
  }
  if (s == "f16") {
    return dtype::f16;
  }
  if (s == "q8_0") {
    return dtype::q8_0;
  }
  throw error(errc::invalid_arg, "unknown dtype '" + s + "' (f32, f16, q8_0)");
}

inline layer_kind parse_kind(const std::string& s) {
  if (s == "none") {
    return layer_kind::none;
  }
  if (s == "attn_full" || s == "full") {
    return layer_kind::attn_full;
  }
  if (s == "attn_swa" || s == "swa") {
    return layer_kind::attn_swa;
  }
  if (s == "recurrent" || s == "rec") {
    return layer_kind::recurrent;
  }
  if (s.starts_with("vendor:")) {
    const unsigned long n = std::strtoul(s.c_str() + 7, nullptr, 0);
    return static_cast<layer_kind>(static_cast<uint32_t>(layer_kind::vendor_begin) +
                                   static_cast<uint32_t>(n));
  }
  throw error(errc::invalid_arg,
              "unknown layer kind '" + s + "' (none, attn_full, attn_swa, recurrent, vendor:<n>)");
}

/// Builds a model spec and params from options (see usage_spec()).
class spec_builder {
 public:
  /// Consumes `opt` (and its value) if it is a spec / params option.
  bool parse(const std::string& opt, args& a) {
    if (opt == "--model") {
      preset_ = a.value(opt);
    } else if (opt == "--layers") {
      layers_ = a.value(opt);
    } else if (opt == "--arch") {
      arch_ = a.value(opt);
    } else if (opt == "--heads") {
      heads_ = a.number(opt);
    } else if (opt == "--head-dim") {
      head_dim_ = a.number(opt);
    } else if (opt == "--n-embd-r") {
      n_embd_r_ = a.number(opt);
    } else if (opt == "--n-embd-s") {
      n_embd_s_ = a.number(opt);
    } else if (opt == "--swa") {
      const auto parts = split(a.value(opt), ':');
      if (parts.size() != 2) {
        throw error(errc::invalid_arg, "--swa needs TYPE:N (standard, chunked, symmetric)");
      }
      if (parts[0] == "standard") {
        swa_ = swa_type::standard;
      } else if (parts[0] == "chunked") {
        swa_ = swa_type::chunked;
      } else if (parts[0] == "symmetric") {
        swa_ = swa_type::symmetric;
      } else {
        throw error(errc::invalid_arg, "unknown swa type '" + parts[0] + "'");
      }
      n_swa_ = static_cast<uint32_t>(std::strtoul(parts[1].c_str(), nullptr, 0));
    } else if (opt == "--kv-size") {
      params_.kv_size = a.number(opt);
    } else if (opt == "--n-seq-max") {
      params_.n_seq_max = a.number(opt);
    } else if (opt == "--n-ubatch") {
      params_.n_ubatch = a.number(opt);
    } else if (opt == "--unified") {
      params_.unified = true;
    } else if (opt == "--swa-full") {
      params_.swa_full = true;
    } else if (opt == "--type-k") {
      params_.type_k = parse_dtype(a.value(opt));
    } else if (opt == "--type-v") {
      params_.type_v = parse_dtype(a.value(opt));
    } else if (opt == "--impl") {
      params_.impl = a.value(opt);
    } else {
      return false;
    }
    given_ = true;
    return true;
  }

  /// true if any spec / params option was given.
  [[nodiscard]] bool given() const { return given_; }

  [[nodiscard]] model_memory_spec spec() const {
    model_memory_spec s;
    std::string layers = layers_;
    std::string arch = arch_;
    if (!preset_.empty()) {
      if (preset_ == "transformer" || preset_ == "board") {
        layers = layers.empty() ? "32*attn_full" : layers;
      } else if (preset_ == "iswa") {
        layers = layers.empty() ? "4*attn_full,4*attn_swa" : layers;
      } else if (preset_ == "swa") {
        layers = layers.empty() ? "4*attn_swa" : layers;
      } else if (preset_ == "recurrent") {
        layers = layers.empty() ? "4*recurrent" : layers;
      } else if (preset_ == "hybrid") {
        layers = layers.empty() ? "2*attn_full,2*recurrent" : layers;
      } else if (preset_ == "custom") {
        layers = layers.empty() ? "4*vendor:1" : layers;
      } else {
        throw error(errc::invalid_arg, "unknown --model preset '" + preset_ + "'");
      }
      arch = arch.empty() ? preset_ : arch;
    }
    if (layers.empty()) {
      layers = "2*attn_full";
    }
    s.arch = arch.empty() ? "cli" : arch;
    for (const std::string& part : split(layers, ',')) {
      uint32_t count = 1;
      std::string kind = part;
      const size_t star = part.find('*');
      if (star != std::string::npos) {
        count = static_cast<uint32_t>(std::strtoul(part.substr(0, star).c_str(), nullptr, 10));
        kind = part.substr(star + 1);
      }
      for (uint32_t i = 0; i < count; ++i) {
        layer_spec l;
        l.kind = parse_kind(kind);
        if (is_attention(l.kind) || is_vendor(l.kind)) {
          l.n_head_kv = heads_;
          l.head_dim_k = head_dim_;
          l.head_dim_v = head_dim_;
        }
        if (l.kind == layer_kind::recurrent) {
          l.n_embd_r = n_embd_r_;
          l.n_embd_s = n_embd_s_;
        }
        s.layers.push_back(l);
      }
    }
    const bool any_swa = std::any_of(s.layers.begin(), s.layers.end(), [](const layer_spec& l) {
      return l.kind == layer_kind::attn_swa;
    });
    s.swa = swa_ != swa_type::none ? swa_ : (any_swa ? swa_type::standard : swa_type::none);
    s.n_swa = n_swa_ != 0 ? n_swa_ : (any_swa ? 4096U : 0U);
    s.rope = rope_spec{static_cast<int32_t>(head_dim_), 0, 10000.0F, 1.0F};
    return s;
  }

  [[nodiscard]] const memory_params& params() const { return params_; }

 private:
  std::string preset_;
  std::string layers_;
  std::string arch_;
  uint32_t heads_ = 8;
  uint32_t head_dim_ = 128;
  uint32_t n_embd_r_ = 16;
  uint32_t n_embd_s_ = 64;
  swa_type swa_ = swa_type::none;
  uint32_t n_swa_ = 0;
  memory_params params_;
  bool given_ = false;
};

inline const char* usage_spec() {
  return "model spec and params:\n"
         "  --model NAME      preset: transformer|board (32 attn_full), swa (4 attn_swa),\n"
         "                    iswa (4 attn_full + 4 attn_swa), recurrent (4), hybrid (2+2),\n"
         "                    custom (4 vendor:1)\n"
         "  --layers LIST     e.g. '30*attn_full,2*attn_swa' (none, attn_full, attn_swa,\n"
         "                    recurrent, vendor:<n>)\n"
         "  --arch NAME       architecture name (plugin bindings)\n"
         "  --heads N --head-dim N        attention shape (default 8 x 128)\n"
         "  --n-embd-r N --n-embd-s N     recurrent state sizes (default 16, 64)\n"
         "  --swa TYPE:N      standard|chunked|symmetric window\n"
         "  --kv-size N --n-seq-max N --n-ubatch N --unified --swa-full\n"
         "  --type-k T --type-v T         f32, f16, q8_0 (default f16)\n"
         "  --impl NAME       explicit implementation (level-2 override)\n";
}

inline void print_factory(std::ostream& os, const memory_factory& f) {
  os << "  " << f.name << " " << f.version << "\n"
     << "    origin          " << f.origin << "\n"
     << "    description     " << f.description << "\n"
     << "    state format    " << f.state_format_id << "\n"
     << "    capabilities    " << caps_to_string(f.caps) << "\n";
  if (!f.arch_bindings.empty()) {
    os << "    arch bindings  ";
    for (const std::string& a : f.arch_bindings) {
      os << " " << a;
    }
    os << "\n";
  }
  if (!f.layer_kind_bindings.empty()) {
    os << "    layer kinds    ";
    for (const uint32_t k : f.layer_kind_bindings) {
      os << " vendor:" << (k - static_cast<uint32_t>(layer_kind::vendor_begin));
    }
    os << "\n";
  }
}

}  // namespace babe::kv::tools
