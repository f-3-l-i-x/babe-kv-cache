#include <babe_kv_testkit/env.hpp>
#include <babe_kv_testkit/property.hpp>

#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::testkit {

void make_case(const property_spec& spec, uint64_t case_seed, kv_case_config& cfg,
               std::vector<op>& ops) {
  rng r(hash_name(spec.name) ^ mix64(case_seed));
  cfg = spec.make_config ? spec.make_config(r) : random_config(r, spec.space);
  ops = generate_ops(cfg, r.next(), spec.gen);
}

property_report run_kv_property(const property_spec& spec) {
  property_report rep;
  const uint32_t n = spec.n_cases != 0 ? spec.n_cases : env_iters();
  const uint64_t base = spec.seed != 0 ? spec.seed : env_seed();
  for (uint32_t i = 0; i < n; ++i) {
    const uint64_t case_seed = base + i;
    kv_case_config cfg;
    std::vector<op> ops;
    make_case(spec, case_seed, cfg, ops);
    run_result r = run_kv_case(cfg, ops, spec.run);
    ++rep.cases;
    if (r.ok) {
      rep.stats.add(r.stats);
      continue;
    }
    rep.ok = false;
    rep.case_index = i;
    rep.case_seed = case_seed;
    rep.cfg = cfg;
    rep.ops = ops;
    rep.failure = r;
    if (spec.shrink) {
      rep.shrunk = shrink_kv_case(cfg, ops, r, spec.run);
    } else {
      rep.shrunk.ops = ops;
      rep.shrunk.result = r;
    }
    std::ostringstream comment;
    comment << "property " << spec.name << ", case seed " << hex(case_seed) << " ("
            << cfg.describe() << ")\n"
            << "check [" << rep.shrunk.result.check << "] at op " << rep.shrunk.result.op_index;
    rep.reproducer = kv_reproducer(cfg, rep.shrunk.ops, spec.name + "_" + hex(case_seed).substr(2),
                                   comment.str());
    break;
  }
  return rep;
}

std::string property_report::describe() const {
  if (ok) {
    return "ok after " + std::to_string(cases) + " cases: " + stats.describe();
  }
  std::ostringstream os;
  os << "property failed in case " << case_index << " (case seed " << hex(case_seed)
     << "; rerun with BABE_KV_SEED=" << hex(case_seed) << " BABE_KV_PROP_ITERS=1)\n"
     << "config: " << cfg.describe() << "\n"
     << "original: " << ops.size() << " ops, failing op " << failure.op_index << " ["
     << failure.check << "]\n"
     << "minimised: " << shrunk.ops.size() << " ops (" << shrunk.tests << " runs), failing op "
     << shrunk.result.op_index << " [" << shrunk.result.check << "]\n";
  for (size_t i = 0; i < shrunk.ops.size(); ++i) {
    os << "  #" << i << " " << shrunk.ops[i].describe() << '\n';
  }
  os << "message: " << shrunk.result.message << "\n"
     << "reproducer:\n"
     << reproducer;
  return os.str();
}

}  // namespace babe::kv::testkit
