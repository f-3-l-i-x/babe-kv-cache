// Rollback after a failed decode, babe_kv_policies (docs/plan.md 5 "Rollback",
// 10.2; docs/policies.md "Rollback after a compute error"). llama_context::
// decode (src/llama-context.cpp:2392-2421 at 32da68d, verified in
// docs/llama-verification.md part 3, item 8) removes, for every sequence of
// the ubatch that failed, its positions from the smallest one in that ubatch
// on: seq_rm(s, pos_min[s], -1). Ubatches applied before stay in the memory.
#pragma once

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/types.hpp>

#include <vector>

namespace babe::kv::policies {

/// llama.cpp's rollback for the ubatch that failed: per sequence s of the
/// ubatch, seq_rm(s, smallest position of s in the ubatch, -1). Unlike
/// llama.cpp, which takes only the first sequence id of every token, every
/// sequence id of a token is rolled back (docs/semantics.md S-48). Returns
/// the sequences whose seq_rm was refused (recurrent / hybrid memories
/// cannot roll back partially: the engine must seq_rm(s, -1, -1) or restore
/// a checkpoint); their state is unchanged.
std::vector<seq_id_t> rollback_ubatch(memory_i& mem, const ubatch& ub);

/// Plan 10.2: rolls back the whole batch of balloc, seq_rm(s,
/// balloc.seq_pos_min(s), -1) for every sequence of the batch, also the
/// ubatches that were computed successfully (more conservative than
/// llama.cpp). Returns the sequences whose seq_rm was refused.
std::vector<seq_id_t> rollback_batch(memory_i& mem, const batch_allocr& balloc);

}  // namespace babe::kv::policies
