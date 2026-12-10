#include "batch_draft_trim.h"
#include <cstdio>
#include <initializer_list>
#include <limits>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

struct Fixture {
    BatchedStepDescriptor batch{};
    DSparkDraftTree trees[DSPARK_MULTI_KV_SLOTS]{};
    int32_t idx[SCHED_MAX_SEQS]{};
    uint32_t mask[SCHED_MAX_SEQS]{};

    Fixture(std::initializer_list<uint32_t> lengths) {
        batch.tree_log_decode = 1;
        for (auto len : lengths) {
            uint32_t sid = batch.num_seqs++;
            auto& slice = batch.seqs[sid];
            slice.seq_id = sid;
            slice.row_start = batch.num_rows;
            slice.draft_budget = slice.row_count = len;
            idx[sid] = len > 1 ? int32_t(sid) : -1;
            trees[sid].num_nodes = len;
            mask[sid] = (1u << len) - 2;
            for (uint32_t j = 0; j < len; ++j) {
                auto& row = batch.rows[batch.num_rows++];
                row.token_id = 100 * sid + j;
                row.parent_row = j ? int32_t(slice.row_start) : -1;
                trees[sid].path_prob[j] = 0.05f;
            }
        }
    }

    bool trim(bool graph = true) { return kimi::trim_admitted_drafts(batch, trees, idx, mask, graph); }
};

int main() {
    Fixture single{8}, two{7,5}, above{8,5};
    CHECK(!single.trim() && !two.trim());
    CHECK(above.trim() && above.batch.num_rows == 12);
    Fixture tie{3,3,3,3};
    CHECK(tie.trim() && tie.batch.num_rows == 10);
    CHECK(tie.trees[0].num_nodes == 2 && tie.trees[1].num_nodes == 2 &&
          tie.trees[2].num_nodes == 3 && tie.trees[3].num_nodes == 3);

    Fixture ranked{3,3,3};  // One removal, two eligible tails. The weaker tail has the larger ID.
    ranked.trees[0].path_prob[2] = 0.15f;
    ranked.trees[1].path_prob[2] = 0.20f;
    CHECK(ranked.trim() && ranked.batch.num_rows == 8);
    CHECK(ranked.trees[0].num_nodes == 3 && ranked.trees[1].num_nodes == 3 && ranked.trees[2].num_nodes == 2);

    Fixture eager{4,4,3,3};
    for (auto& tree : eager.trees) for (auto& p : tree.path_prob) p = 0.20f;
    eager.trees[0].path_prob[3] = 0.05f;
    eager.trees[1].path_prob[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!eager.trim() && eager.batch.num_rows == 14 && eager.trees[0].num_nodes == 4);
    CHECK(eager.trim(false) && eager.batch.num_rows == 13 && eager.trees[0].num_nodes == 3);
    CHECK(eager.mask[0] == 6 && eager.mask[1] == 14);
    CHECK(eager.batch.rows[4].token_id == 101 && eager.batch.rows[4].parent_row == 3);

    Fixture with_root{3,3,3,1};
    CHECK(with_root.trim() && with_root.batch.num_rows == 8);
    CHECK(with_root.batch.rows[7].token_id == 300 && with_root.batch.rows[7].parent_row == -1);

    // Eight admitted triples after a ninth, root-only sequence was deferred.
    Fixture wide{3,3,3,3,3,3,3,3};
    wide.batch.concurrency_C = 9;
    for (auto& tree : wide.trees) tree.path_prob[2] = 0.10f;
    CHECK(!wide.trim(false));
    for (auto& tree : wide.trees) tree.path_prob[2] = 0.05f;
    CHECK(wide.trim(false) && wide.batch.num_rows == 17 && wide.trees[7].num_nodes == 3);
    return 0;
}
