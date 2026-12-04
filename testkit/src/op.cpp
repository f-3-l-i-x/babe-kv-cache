#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv_testkit/op.hpp>

#include <sstream>
#include <string>
#include <utility>

namespace babe::kv::testkit {

namespace {

const char* swa_cpp(swa_type t) {
  switch (t) {
    case swa_type::none:
      return "babe::kv::swa_type::none";
    case swa_type::standard:
      return "babe::kv::swa_type::standard";
    case swa_type::chunked:
      return "babe::kv::swa_type::chunked";
    case swa_type::symmetric:
      return "babe::kv::swa_type::symmetric";
  }
  return "babe::kv::swa_type::none";
}

const char* dtype_cpp(dtype t) {
  switch (t) {
    case dtype::f32:
      return "babe::kv::dtype::f32";
    case dtype::f16:
      return "babe::kv::dtype::f16";
    case dtype::q8_0:
      return "babe::kv::dtype::q8_0";
  }
  return "babe::kv::dtype::f32";
}

const char* b(bool v) {
  return v ? "true" : "false";
}

std::string seqs_str(const std::vector<seq_id_t>& seqs) {
  std::string s = "{";
  for (size_t i = 0; i < seqs.size(); ++i) {
    s += (i != 0 ? ", " : "") + std::to_string(seqs[i]);
  }
  return s + "}";
}

}  // namespace

// ---------------------------------------------------------------------------
// kv_case_config

model_memory_spec kv_case_config::spec() const {
  if (recurrent) {
    model_memory_spec s;
    s.arch = "testkit-recurrent";
    for (uint32_t il = 0; il < n_layer; ++il) {
      layer_spec l;
      l.kind = layer_kind::recurrent;
      l.n_embd_r = 3 + il;
      l.n_embd_s = 5 + il;
      s.layers.push_back(l);
    }
    return s;
  }
  model_memory_spec s = model_memory_spec::transformer(n_layer, 2, head_dim);
  s.arch = "testkit";
  if (hybrid) {
    s.arch = "testkit-hybrid";
    for (uint32_t il = 1; il < n_layer; il += 2) {
      layer_spec l;
      l.kind = layer_kind::recurrent;
      l.n_embd_r = 3 + il;
      l.n_embd_s = 5 + il;
      s.layers[il] = l;
    }
  }
  if (swa != swa_type::none) {
    for (size_t il = 0; il < s.layers.size(); ++il) {
      if (s.layers[il].kind == layer_kind::recurrent) {
        continue;
      }
      if (!iswa || il % 2 == 1) {
        s.layers[il].kind = layer_kind::attn_swa;
      }
    }
    s.swa = swa;
    s.n_swa = n_swa;
  }
  if (rope) {
    s.rope = rope_spec{static_cast<int32_t>(head_dim), 0, 10000.0f, 1.0f};
  }
  return s;
}

memory_params kv_case_config::params() const {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = n_ubatch;
  p.type_k = type_k;
  p.type_v = type_v;
  p.v_trans = v_trans;
  p.require_contiguous = require_contiguous;
  p.n_kv_pad = n_kv_pad;
  p.swa_full = swa_full;
  p.rs_size = rs_size;
  return p;
}

kv_case_config kv_case_config::iswa_child(bool swa_child) const {
  kv_case_config c = *this;
  c.iswa = false;
  c.swa_full = false;
  if (swa_child) {
    c.kv_size = kv_cache_iswa::swa_size(spec(), params());
  } else {
    c.swa = swa_type::none;
    c.n_swa = 0;
  }
  return c;
}

std::string kv_case_config::describe() const {
  std::ostringstream os;
  os << "kv_size=" << kv_size << " n_seq_max=" << n_seq_max << " unified=" << b(unified)
     << " n_ubatch=" << n_ubatch << " swa=" << to_string(swa) << " n_swa=" << n_swa
     << " require_contiguous=" << b(require_contiguous) << " rope=" << b(rope)
     << " n_layer=" << n_layer << " n_kv_pad=" << n_kv_pad << " type_k=" << traits(type_k).name
     << " type_v=" << traits(type_v).name << " v_trans=" << b(v_trans) << " head_dim=" << head_dim;
  if (iswa) {
    os << " iswa=true swa_full=" << b(swa_full);
  }
  if (recurrent) {
    os << " recurrent=true rs_size=" << rs_size;
  }
  if (hybrid) {
    os << " hybrid=true rs_size=" << rs_size;
  }
  return os.str();
}

std::string kv_case_config::to_cpp(const std::string& var) const {
  std::ostringstream os;
  os << "  babe::kv::testkit::kv_case_config " << var << ";\n";
  os << "  " << var << ".kv_size = " << kv_size << ";\n";
  os << "  " << var << ".n_seq_max = " << n_seq_max << ";\n";
  os << "  " << var << ".unified = " << b(unified) << ";\n";
  os << "  " << var << ".n_ubatch = " << n_ubatch << ";\n";
  os << "  " << var << ".swa = " << swa_cpp(swa) << ";\n";
  os << "  " << var << ".n_swa = " << n_swa << ";\n";
  os << "  " << var << ".require_contiguous = " << b(require_contiguous) << ";\n";
  os << "  " << var << ".rope = " << b(rope) << ";\n";
  os << "  " << var << ".n_layer = " << n_layer << ";\n";
  os << "  " << var << ".n_kv_pad = " << n_kv_pad << ";\n";
  os << "  " << var << ".type_k = " << dtype_cpp(type_k) << ";\n";
  os << "  " << var << ".type_v = " << dtype_cpp(type_v) << ";\n";
  os << "  " << var << ".v_trans = " << b(v_trans) << ";\n";
  os << "  " << var << ".head_dim = " << head_dim << ";\n";
  if (iswa) {
    os << "  " << var << ".iswa = true;\n";
    os << "  " << var << ".swa_full = " << b(swa_full) << ";\n";
  }
  if (recurrent) {
    os << "  " << var << ".recurrent = true;\n";
    os << "  " << var << ".rs_size = " << rs_size << ";\n";
  }
  if (hybrid) {
    os << "  " << var << ".hybrid = true;\n";
    os << "  " << var << ".rs_size = " << rs_size << ";\n";
  }
  return os.str();
}

// ---------------------------------------------------------------------------
// op

const char* to_string(op::kind k) noexcept {
  switch (k) {
    case op::kind::decode:
      return "decode";
    case op::kind::seq_rm:
      return "seq_rm";
    case op::kind::seq_cp:
      return "seq_cp";
    case op::kind::seq_keep:
      return "seq_keep";
    case op::kind::seq_add:
      return "seq_add";
    case op::kind::seq_div:
      return "seq_div";
    case op::kind::update:
      return "update";
    case op::kind::clear:
      return "clear";
    case op::kind::state_rt:
      return "state_rt";
    case op::kind::checkpoint:
      return "checkpoint";
  }
  return "unknown";
}

op op::decode(std::vector<token> toks) {
  op o;
  o.k = kind::decode;
  o.tokens = std::move(toks);
  return o;
}

op op::rm(seq_id_t s, pos_t a, pos_t z) {
  op o;
  o.k = kind::seq_rm;
  o.seq = s;
  o.p0 = a;
  o.p1 = z;
  return o;
}

op op::cp(seq_id_t src, seq_id_t d, pos_t a, pos_t z) {
  op o;
  o.k = kind::seq_cp;
  o.seq = src;
  o.dst = d;
  o.p0 = a;
  o.p1 = z;
  return o;
}

op op::keep(seq_id_t s) {
  op o;
  o.k = kind::seq_keep;
  o.seq = s;
  return o;
}

op op::add(seq_id_t s, pos_t a, pos_t z, pos_t shift) {
  op o;
  o.k = kind::seq_add;
  o.seq = s;
  o.p0 = a;
  o.p1 = z;
  o.arg = shift;
  return o;
}

op op::div(seq_id_t s, pos_t a, pos_t z, int32_t d) {
  op o;
  o.k = kind::seq_div;
  o.seq = s;
  o.p0 = a;
  o.p1 = z;
  o.arg = d;
  return o;
}

op op::update_op(bool fn, bool ap) {
  op o;
  o.k = kind::update;
  o.with_fn = fn;
  o.apply = ap;
  return o;
}

op op::clear_op(bool d) {
  op o;
  o.k = kind::clear;
  o.data = d;
  return o;
}

op op::state_rt_op(seq_id_t s, seq_id_t d, bool part, int32_t corrupt) {
  op o;
  o.k = kind::state_rt;
  o.seq = s;
  o.dst = d;
  o.partial = part;
  o.arg = corrupt;
  return o;
}

op op::ckpt_save(seq_id_t s, int32_t slot, bool part) {
  op o;
  o.k = kind::checkpoint;
  o.seq = s;
  o.arg = slot;
  o.partial = part;
  return o;
}

op op::ckpt_load(int32_t slot, seq_id_t d) {
  op o;
  o.k = kind::checkpoint;
  o.restore = true;
  o.arg = slot;
  o.dst = d;
  return o;
}

op op::with_auto_pos() const {
  op o = *this;
  o.auto_pos = true;
  return o;
}

op op::with_n_ubatch(uint32_t n) const {
  op o = *this;
  o.n_ubatch = n;
  return o;
}

op op::with_embd_all() const {
  op o = *this;
  o.embd_all = true;
  return o;
}

op op::with_n_apply(int32_t n) const {
  op o = *this;
  o.n_apply = n;
  return o;
}

std::string op::describe() const {
  std::ostringstream os;
  switch (k) {
    case kind::decode: {
      os << "decode[" << tokens.size() << " tok:";
      for (const token& t : tokens) {
        os << ' ' << t.pos << seqs_str(t.seqs) << (t.output ? "*" : "");
      }
      os << ']';
      if (auto_pos) {
        os << " auto_pos";
      }
      if (n_ubatch != 0) {
        os << " n_ubatch=" << n_ubatch;
      }
      if (embd_all) {
        os << " embd_all";
      }
      if (n_apply >= 0) {
        os << " n_apply=" << n_apply;
      }
      break;
    }
    case kind::seq_rm:
      os << "seq_rm(" << seq << ", " << p0 << ", " << p1 << ")";
      break;
    case kind::seq_cp:
      os << "seq_cp(" << seq << ", " << dst << ", " << p0 << ", " << p1 << ")";
      break;
    case kind::seq_keep:
      os << "seq_keep(" << seq << ")";
      break;
    case kind::seq_add:
      os << "seq_add(" << seq << ", " << p0 << ", " << p1 << ", " << arg << ")";
      break;
    case kind::seq_div:
      os << "seq_div(" << seq << ", " << p0 << ", " << p1 << ", " << arg << ")";
      break;
    case kind::update:
      os << "update(fn=" << b(with_fn) << ", apply=" << b(apply) << ")";
      break;
    case kind::clear:
      os << "clear(" << b(data) << ")";
      break;
    case kind::state_rt:
      os << "state_rt(" << seq << " -> " << dst << (partial ? ", partial" : "")
         << (arg == 1   ? ", truncated"
             : arg == 2 ? ", damaged"
                        : "")
         << ")";
      break;
    case kind::checkpoint:
      if (restore) {
        os << "checkpoint_load(slot " << arg << " -> " << dst << ")";
      } else {
        os << "checkpoint_save(" << seq << " -> slot " << arg << (partial ? ", partial" : "")
           << ")";
      }
      break;
  }
  return os.str();
}

std::string op::to_cpp() const {
  std::ostringstream os;
  const char* ns = "tk::op::";
  switch (k) {
    case kind::decode: {
      os << ns << "decode({";
      for (size_t i = 0; i < tokens.size(); ++i) {
        const token& t = tokens[i];
        os << (i != 0 ? ", " : "") << '{' << t.pos << ", " << seqs_str(t.seqs);
        if (t.output) {
          os << ", true";
        }
        os << '}';
      }
      os << "})";
      if (auto_pos) {
        os << ".with_auto_pos()";
      }
      if (n_ubatch != 0) {
        os << ".with_n_ubatch(" << n_ubatch << ")";
      }
      if (embd_all) {
        os << ".with_embd_all()";
      }
      if (n_apply >= 0) {
        os << ".with_n_apply(" << n_apply << ")";
      }
      break;
    }
    case kind::seq_rm:
      os << ns << "rm(" << seq << ", " << p0 << ", " << p1 << ")";
      break;
    case kind::seq_cp:
      os << ns << "cp(" << seq << ", " << dst << ", " << p0 << ", " << p1 << ")";
      break;
    case kind::seq_keep:
      os << ns << "keep(" << seq << ")";
      break;
    case kind::seq_add:
      os << ns << "add(" << seq << ", " << p0 << ", " << p1 << ", " << arg << ")";
      break;
    case kind::seq_div:
      os << ns << "div(" << seq << ", " << p0 << ", " << p1 << ", " << arg << ")";
      break;
    case kind::update:
      os << ns << "update_op(" << b(with_fn) << ", " << b(apply) << ")";
      break;
    case kind::clear:
      os << ns << "clear_op(" << b(data) << ")";
      break;
    case kind::state_rt:
      os << ns << "state_rt_op(" << seq << ", " << dst << ", " << b(partial) << ", " << arg << ")";
      break;
    case kind::checkpoint:
      if (restore) {
        os << ns << "ckpt_load(" << arg << ", " << dst << ")";
      } else {
        os << ns << "ckpt_save(" << seq << ", " << arg << ", " << b(partial) << ")";
      }
      break;
  }
  return os.str();
}

}  // namespace babe::kv::testkit
