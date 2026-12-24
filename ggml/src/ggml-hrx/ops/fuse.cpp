#include "ggml-hrx-ops.h"

#include <unordered_set>
#include <array>
#include <climits>
#include <cstdlib>
#include <initializer_list>

struct ggml_hrx_fusion {
    std::initializer_list<ggml_op> starts;
    const char *                   name;
    ggml_hrx_fuse_fn               fn;
};

// Tried in order. Put a fusion that covers a longer chain before one that covers a part of it.
static const ggml_hrx_fusion ggml_hrx_fusions[] = {
    { { GGML_OP_CONCAT, GGML_OP_RMS_NORM }, "rms_norm_mix", ggml_hrx_fuse_rms_norm_mix },
    { { GGML_OP_DSV4_HC_POST }, "dsv4_hc_deferred", ggml_hrx_fuse_dsv4_hc_deferred },
    { { GGML_OP_DSV4_HC_POST }, "dsv4_hc_expert8", ggml_hrx_fuse_dsv4_hc_expert8 },
    { { GGML_OP_DSV4_HC_POST }, "dsv4_hc_bf16", ggml_hrx_fuse_dsv4_hc_bf16 },
    { { GGML_OP_DSV4_HC_POST }, "dsv4_hc_post_norm", ggml_hrx_fuse_dsv4_hc_post_norm },
    { { GGML_OP_DSV4_HC_POST }, "dsv4_hc_post_gate", ggml_hrx_fuse_dsv4_hc_post_gate },
    { { GGML_OP_MUL_MAT }, "mtp_input", ggml_hrx_fuse_mtp_input },
    { { GGML_OP_MUL_MAT }, "dsv4_hc_q4_down_silu", ggml_hrx_fuse_dsv4_hc_q4_down_silu },
    { { GGML_OP_MUL_MAT }, "dsv4_hc_mix", ggml_hrx_fuse_dsv4_hc_mix },
    { { GGML_OP_MUL_MAT }, "dsv4_hc_q8_up", ggml_hrx_fuse_dsv4_hc_q8_up },
    { { GGML_OP_CONCAT }, "ple_conv_dilated", ggml_hrx_fuse_ple_conv_dilated },
    { { GGML_OP_CONCAT }, "ssm_conv_tail", ggml_hrx_fuse_ssm_conv_tail },
    { { GGML_OP_SSM_CONV, GGML_OP_MUL, GGML_OP_CONT }, "ssm_conv_concat", ggml_hrx_fuse_ssm_conv_concat },
    { { GGML_OP_SSM_CONV }, "gdn_conv", ggml_hrx_fuse_gdn_conv },
    { { GGML_OP_MUL_MAT }, "gdn_conv_panel", ggml_hrx_fuse_gdn_conv_panel },
    { { GGML_OP_GATED_DELTA_NET }, "gdn_cache", ggml_hrx_fuse_gated_delta_net_cache },
    { { GGML_OP_SUB }, "fa_bias_mm", ggml_hrx_fuse_flash_attn_bias_mm },
    { { GGML_OP_SUB }, "fa_bias_sub", ggml_hrx_fuse_flash_attn_bias_sub },
    { { GGML_OP_MUL_MAT }, "gated_update", ggml_hrx_fuse_gated_update },
    { { GGML_OP_UNARY }, "attn_gate_fa_reduce", ggml_hrx_fuse_attn_gate_fa_reduce },
    { { GGML_OP_UNARY }, "attn_gate_sigmoid_mul", ggml_hrx_fuse_attn_gate_sigmoid_mul },
    { { GGML_OP_MUL_MAT }, "mul_mat_hc_q8_pair", ggml_hrx_fuse_mul_mat_hc_q8_pair },
    { { GGML_OP_MUL_MAT }, "qsa_proj", ggml_hrx_fuse_qsa_proj },
    { { GGML_OP_RMS_NORM }, "qsa_norm_rotate", ggml_hrx_fuse_qsa_norm_rotate },
    { { GGML_OP_MUL_MAT }, "qsa_v_append", ggml_hrx_fuse_qsa_v_append },
    { { GGML_OP_CONT }, "qsa_expand_scores", ggml_hrx_fuse_qsa_expand_scores },
    { { GGML_OP_MUL_MAT }, "qsa_index_score", ggml_hrx_fuse_qsa_index_score },
    { { GGML_OP_MUL_MAT }, "shexp_glu", ggml_hrx_fuse_shexp_glu },
    { { GGML_OP_MUL_MAT }, "mul_mat_q8_pair32", ggml_hrx_fuse_mul_mat_q8_pair32 },
    { { GGML_OP_MUL_MAT }, "mul_mat_vec_group", ggml_hrx_fuse_mul_mat_vec_group },
    { { GGML_OP_MUL_MAT_ID }, "moe_glu", ggml_hrx_fuse_moe_glu },
    { { GGML_OP_MUL_MAT }, "router_gate", ggml_hrx_fuse_router_gate },
    { { GGML_OP_SOFT_MAX }, "moe_router", ggml_hrx_fuse_moe_router },
};

static constexpr int     GGML_HRX_N_FUSIONS     = (int) (sizeof(ggml_hrx_fusions) / sizeof(ggml_hrx_fusions[0]));
static constexpr uint8_t GGML_HRX_FUSE_RANGE    = 1; // the node is in the node range of a fusion
static constexpr uint8_t GGML_HRX_FUSE_ABSORBED = 2; // a later fusion computes what the node is used for. The node does not run.

struct ggml_hrx_fusion_plan {
    const ggml_cgraph * graph = nullptr; // the graph that runs, last_ref belongs to it
    std::vector<int>    last_ref;        // last node that reads a tensor or a view of it, by the hash position of the tensor
    std::vector<uint8_t> gdn_packed;
    std::vector<uint8_t> hc_streams;
    std::unordered_map<const ggml_tensor *, ggml_hrx_fa_gate> fa_gate;
    std::unordered_set<const ggml_tensor *> v_keep;
    std::unordered_set<const ggml_tensor *> proj_wanted; // attention inputs that the projections read as F16 rows
    std::unordered_set<const ggml_tensor *> f16_only;    // HC outputs that no node reads as F32
    std::vector<uint8_t> hc_join; // GGML_HRX_HC_* flags of the HC steps that run as ggml_hc_combine_pair
    std::unordered_set<const ggml_tensor *> hc_tiles; // products that write F16 tiles for such a step
    std::vector<uint8_t> moe_sum; // the routed experts leave the sum over the routes to the HC combine that runs next
    std::vector<int16_t> fusion; // fusion that starts at node i, or -1
    std::vector<int>     last;   // last node of that fusion
    std::vector<uint8_t> absorbs; // that fusion absorbs earlier nodes
    std::vector<uint8_t> state;
    std::vector<int>     next;   // first node from i on that is in a fusion or absorbed, or n_nodes
};

// Position of t in the hash set of the graph, or GGML_HASHSET_FULL.
static size_t ggml_hrx_hash_pos(const ggml_cgraph * g, const ggml_tensor * t) {
    if (g->visited_hash_set.size == 0) {
        return GGML_HASHSET_FULL;
    }
    const size_t pos = ggml_hash_find(&g->visited_hash_set, t);
    return pos != GGML_HASHSET_FULL && ggml_bitset_get(g->visited_hash_set.used, pos) ? pos : GGML_HASHSET_FULL;
}

static void ggml_hrx_last_ref_plan(ggml_hrx_fusion_plan & p, const ggml_cgraph * g) {
    p.graph = g;
    p.last_ref.assign(g->visited_hash_set.size, -1);
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * node = g->nodes[i];
        for (int s = -1; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * t = s < 0 ? node->view_src : node->src[s];
            if (t != nullptr) {
                const size_t pos = ggml_hrx_hash_pos(g, t->view_src != nullptr ? t->view_src : t);
                if (pos != GGML_HASHSET_FULL) {
                    p.last_ref[pos] = i;
                }
            }
        }
    }
}

int ggml_hrx_last_ref(const ggml_backend_hrx_context * ctx, const ggml_cgraph * g, const ggml_tensor * t) {
    if (ctx->fuse == nullptr || ctx->fuse->graph != g || ctx->fuse->last_ref.size() != g->visited_hash_set.size) {
        return g->n_nodes - 1;
    }
    const size_t pos = ggml_hrx_hash_pos(g, t->view_src != nullptr ? t->view_src : t);
    return pos != GGML_HASHSET_FULL ? ctx->fuse->last_ref[pos] : g->n_nodes - 1;
}

void ggml_hrx_fuse_plan_end(ggml_backend_hrx_context * ctx) {
    if (ctx->fuse != nullptr) {
        ctx->fuse->graph = nullptr;
    }
}

// Finds the HC outputs that have an F16 copy and no reader of the F32 rows. gfx1151, Qwen4 at 32K: the F32 rows took 58 ms of the prompt.
static void ggml_hrx_f16_only_plan(ggml_backend_hrx_context * ctx, const ggml_cgraph * g) {
    ggml_hrx_fusion_plan & p = *ctx->fuse;
    struct mix {
        int first;
        int last;
        const ggml_tensor * copy; // nullptr: the rows in ctx->proj_stage
        std::unordered_map<const ggml_tensor *, int> uses; // of the output and of each view of it
    };
    std::unordered_map<const ggml_tensor *, mix> mixes;
    std::vector<int> owner(g->n_nodes, -1);
    for (int i = 0; i < g->n_nodes; ++i) {
        if (p.fusion[i] < 0) {
            continue;
        }
        std::fill(owner.begin() + i, owner.begin() + p.last[i] + 1, i);
        if (ggml_hrx_fusions[p.fusion[i]].fn == ggml_hrx_fuse_dsv4_hc_deferred) {
            const ggml_tensor * last = g->nodes[p.last[i]];
            const ggml_tensor * copy = last->op == GGML_OP_CPY ? last : nullptr;
            const ggml_tensor * out  = copy ? copy->src[0] : last;
            if (out->view_src == nullptr && (copy || ggml_hrx_proj_wanted(ctx, out))) {
                mixes[out] = { i, p.last[i], copy, { { out, 0 } } };
            }
        }
        i = p.last[i];
    }
    if (mixes.empty()) {
        return;
    }
    for (int k = 0; k < g->n_nodes; ++k) {
        const ggml_tensor * t = g->nodes[k];
        const bool empty = ggml_op_is_empty(t->op);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * x = t->src[s];
            const auto it = x ? mixes.find(x->view_src ? x->view_src : x) : mixes.end();
            if (it == mixes.end()) {
                continue;
            }
            mix & m = it->second;
            m.uses[x] += 1;
            if (empty || (k >= m.first && k <= m.last)) {
                continue;
            }
            const int  i  = owner[k];
            const auto fn = i >= 0 ? ggml_hrx_fusions[p.fusion[i]].fn : nullptr;
            bool ok = s == 1 && p.state[k] != GGML_HRX_FUSE_ABSORBED;
            if (m.copy) {
                ok = ok && ((fn == ggml_hrx_fuse_router_gate && ggml_hrx_router_copy(g, i) == m.copy) ||
                            (fn == ggml_hrx_fuse_mul_mat_q8_pair32 && ggml_hrx_q8_pair32_copy(g, i) == m.copy) ||
                            (fn == ggml_hrx_fuse_moe_glu && ggml_hrx_moe_glu_copy(ctx, g, i) == m.copy));
            } else {
                ok = ok && ggml_hrx_qsa_proj_whole(x) == it->first &&
                     (fn == ggml_hrx_fuse_qsa_proj || ((!fn || fn == ggml_hrx_fuse_qsa_v_append) && ggml_hrx_reads_proj_rows(ctx, t, fn != nullptr)));
            }
            if (!ok) {
                mixes.erase(it);
            }
        }
    }
    for (const auto & it : mixes) {
        // A use count that does not match is a reader outside of this graph.
        bool ok = true;
        for (const auto & use : it.second.uses) {
            ok = ok && ggml_hrx_only_used_by(g, use.first, use.second);
        }
        if (ok) {
            p.f16_only.insert(it.first);
        }
    }
}

// Picks the HC steps that run the combine and the down product as one kernel, and the products that write F16 tiles for them.
// gfx1151, Qwen4-35B-A3B, 16384 tokens, server trace, 2026-12-24: an attention or GDN step takes 4.1 ms instead of 6.5 ms, a MoE step 7.2 ms
// instead of 8.9 ms.
static void ggml_hrx_hc_join_plan(ggml_backend_hrx_context * ctx, const ggml_cgraph * g) {
    ggml_hrx_fusion_plan & p = *ctx->fuse;
    const int n = g->n_nodes;
    p.hc_join.assign(n, 0);
    std::vector<int> steps;
    int prev = -1;
    for (int i = 0; i < n; ++i) {
        if (p.fusion[i] < 0 || ggml_hrx_fusions[p.fusion[i]].fn != ggml_hrx_fuse_dsv4_hc_deferred) {
            continue;
        }
        const int before = prev;
        prev = i;
        const int64_t nt = g->nodes[i]->ne[2];
        bool shared = false;
        const ggml_tensor * mm = nt > 14 * 64 ? ggml_hrx_hc_join_input(ctx, g, i, shared) : nullptr;
        if (!mm) {
            continue;
        }
        // The tiles have one buffer: the product has to run between the step before and this one.
        const int k = ggml_hrx_node_index(g, mm, i - 1, 128);
        bool tiles = k > before && (mm->flags & GGML_TENSOR_FLAG_COMPUTE);
        if (tiles && p.state[k] == 0) {
            tiles = ggml_hrx_hc_tiles_kernel(ctx, mm) != nullptr;
        } else if (tiles) {
            int f = k;
            while (f > before && p.fusion[f] < 0) {
                --f;
            }
            tiles = f > before && p.last[f] == k && ggml_hrx_fusions[p.fusion[f]].fn == ggml_hrx_fuse_attn_gate_sigmoid_mul &&
                    ggml_hrx_qsa_proj_out_kernel(ctx, true) != nullptr;
        }
        if (!tiles && !shared) {
            continue;
        }
        p.hc_join[i] = GGML_HRX_HC_JOIN | (tiles && shared ? GGML_HRX_HC_SHARED_TILED : 0);
        if (tiles) {
            p.hc_tiles.insert(mm);
        }
        if (before >= 0 && p.hc_join[before]) {
            p.hc_join[before] |= GGML_HRX_HC_Y_TILED;
            p.hc_join[i]      |= GGML_HRX_HC_RES_TILED;
        }
        steps.push_back(i);
    }
    // Compile all kernels before the first one writes tiles.
    std::vector<int> absorbed;
    for (int i : steps) {
        absorbed.clear();
        if (ggml_hrx_fuse_dsv4_hc_deferred(ctx, g, i, &absorbed) != p.last[i]) {
            p.hc_join.clear();
            p.hc_tiles.clear();
            return;
        }
    }
}

void ggml_hrx_fuse_plan(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph) {
    if (ctx->fuse == nullptr) {
        ctx->fuse = new ggml_hrx_fusion_plan;
    }
    ggml_hrx_fusion_plan & p = *ctx->fuse;
    const int n = cgraph->n_nodes;
    ggml_hrx_last_ref_plan(p, cgraph);
    p.gdn_packed.clear();
    p.hc_streams.clear();
    p.moe_sum.clear();
    p.hc_join.clear();
    p.hc_tiles.clear();
    p.fa_gate.clear();
    p.v_keep.clear();
    p.proj_wanted.clear();
    p.f16_only.clear();
    p.fusion.assign(n, -1);
    p.last.assign(n, -1);
    p.absorbs.assign(n, 0);
    p.state.assign(n, 0);
    p.next.assign(n + 1, n);
    // Keep the table order for each op. On gfx1151 this cut median planning time for a 5154-node Qwen4 graph from 2.28 to 1.35 ms.
    static const auto by_op = [] {
        std::array<std::vector<int16_t>, GGML_OP_COUNT> index;
        for (int16_t f = 0; f < GGML_HRX_N_FUSIONS; ++f) {
            for (ggml_op op : ggml_hrx_fusions[f].starts) {
                index[op].push_back(f);
            }
        }
        return index;
    }();

    std::vector<int> absorbed;
    for (int i = 0; i < n; ++i) {
        for (int16_t f : by_op[cgraph->nodes[i]->op]) {
            absorbed.clear();
            const int last = ggml_hrx_fusions[f].fn(ctx, cgraph, i, &absorbed);
            if (last < i) {
                continue;
            }
            // A node belongs to one fusion at most.
            bool free = true;
            for (int k : absorbed) {
                free = free && k < i && p.state[k] == 0;
            }
            if (!free) {
                continue;
            }
            for (int k : absorbed) {
                p.state[k] = GGML_HRX_FUSE_ABSORBED;
            }
            for (int k = i; k <= last; ++k) {
                p.state[k] = GGML_HRX_FUSE_RANGE;
            }
            p.fusion[i]  = f;
            p.last[i]    = last;
            p.absorbs[i] = !absorbed.empty();
            i           = last;
            break;
        }
    }
    {
        p.hc_streams.assign(n, 0);
        int prev = -1;
        for (int i = 0; i < n; ++i) {
            if (p.fusion[i] < 0 || ggml_hrx_fusions[p.fusion[i]].fn != ggml_hrx_fuse_dsv4_hc_deferred) {
                continue;
            }
            // Only two consumers can read the packed stream: the fused norm and the next fused POST.
            const auto * post = cgraph->nodes[i];
            const auto * res = post->src[1];
            if (prev >= 0 && cgraph->nodes[prev] == res && ggml_hrx_only_used_by(cgraph, res, 2) &&
                !(res->flags & GGML_TENSOR_FLAG_INPUT) && !res->view_src && !ggml_hrx_overlap(res, post) && !ggml_hrx_overlap(res, res->src[1]) &&
                (res->flags & post->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                p.hc_streams[prev] |= GGML_HRX_HC_WRITE_BF16;
                p.hc_streams[i] |= GGML_HRX_HC_READ_BF16;
            }
            prev = i;
        }
        // Compile all readers before any producer writes packed data.
        for (int i = 0; i < n; ++i) {
            if (p.hc_streams[i]) {
                absorbed.clear();
                if (ggml_hrx_fuse_dsv4_hc_deferred(ctx, cgraph, i, &absorbed) != p.last[i]) {
                    p.hc_streams.clear();
                    break;
                }
            }
        }
    }
    {
        p.moe_sum.assign(n, 0);
        for (int i = 0; i < n; ++i) {
            if (p.fusion[i] < 0 || ggml_hrx_fusions[p.fusion[i]].fn != ggml_hrx_fuse_moe_glu) {
                continue;
            }
            const ggml_tensor * out = ggml_hrx_moe_glu_sum(ctx, cgraph, i);
            // The scratch keeps the rows only if no other op runs in between.
            int j = p.last[i] + 1;
            while (j < n && p.fusion[j] < 0 && (p.state[j] == GGML_HRX_FUSE_ABSORBED || ggml_op_is_empty(cgraph->nodes[j]->op) ||
                                                (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) {
                ++j;
            }
            if (!out || j >= n || p.fusion[j] < 0 || ggml_hrx_fusions[p.fusion[j]].fn != ggml_hrx_fuse_dsv4_hc_deferred ||
                ggml_hrx_hc_shared_moe(cgraph, j) != out || !ggml_hrx_only_used_by(cgraph, out, 1)) {
                continue;
            }
            p.moe_sum[i] = p.moe_sum[j] = 1;
            absorbed.clear();
            if (ggml_hrx_fuse_dsv4_hc_deferred(ctx, cgraph, j, &absorbed) != p.last[j]) {
                p.moe_sum[i] = p.moe_sum[j] = 0;
            }
        }
    }
    if (ggml_hrx_qsa_proj_on(ctx)) {
        for (int i = 0; i < n; ++i) {
            if (p.fusion[i] >= 0 && ggml_hrx_fusions[p.fusion[i]].fn == ggml_hrx_fuse_attn_gate_sigmoid_mul) {
                ggml_hrx_attn_gate_mark(ctx, cgraph, i, p.fa_gate);
            }
            if (p.fusion[i] >= 0 && ggml_hrx_fusions[p.fusion[i]].fn == ggml_hrx_fuse_qsa_proj) {
                p.proj_wanted.insert(ggml_hrx_qsa_proj_whole(cgraph->nodes[i]->src[1]));
            }
        }
    }
    if (ggml_hrx_qsa_proj_on(ctx)) {
        const ggml_tensor * v = nullptr; // V view of the last attention node while its packed rows are valid
        const ggml_tensor * k = nullptr; // and its K view
        std::vector<const ggml_tensor *> appends;
        for (int i = 0; i < n; ++i) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (node->op == GGML_OP_FLASH_ATTN_EXT && ggml_n_dims(node->src[2]) == 3) {
                const ggml_tensor * next = node->src[2];
                const auto same = [](const ggml_tensor * a, const ggml_tensor * b) { return a->data == b->data && ggml_are_same_shape(a, b) && ggml_are_same_stride(a, b); };
                if (v && same(next, v) && same(node->src[1], k)) {
                    p.v_keep.insert(node);
                    p.v_keep.insert(appends.begin(), appends.end());
                }
                appends.clear();
                v = next;
                k = node->src[1];
            } else if (v && p.fusion[i] >= 0 && ggml_hrx_fusions[p.fusion[i]].fn == ggml_hrx_fuse_qsa_v_append && cgraph->nodes[p.last[i]]->data == v->data) {
                appends.push_back(node);
                i = p.last[i];
            } else if (v && !ggml_op_is_empty(node->op) && (ggml_hrx_overlap(node, v) || ggml_hrx_overlap(node, k))) {
                v = nullptr;
            }
        }
    }
    {
        p.gdn_packed.assign(n, 0);
        int panel = -1;
        for (int i = 0; i < n; ++i) {
            if (p.fusion[i] < 0) {
                continue;
            }
            const auto fn = ggml_hrx_fusions[p.fusion[i]].fn;
            if (fn == ggml_hrx_fuse_gdn_conv_panel) {
                panel = i;
            } else if (fn == ggml_hrx_fuse_gated_delta_net_cache && panel >= 0 &&
                       ggml_hrx_gdn_can_pack(ctx, cgraph, i, cgraph->nodes[p.last[panel]])) {
                p.gdn_packed[panel] = 1;
                absorbed.clear();
                if (ggml_hrx_fuse_gdn_conv_panel(ctx, cgraph, panel, &absorbed) == p.last[panel]) {
                    p.gdn_packed[i] = 1;
                } else {
                    p.gdn_packed[panel] = 0;
                }
                panel = -1;
            }
        }
    }
    ggml_hrx_f16_only_plan(ctx, cgraph);
    ggml_hrx_hc_join_plan(ctx, cgraph);
    for (int i = n - 1; i >= 0; --i) {
        p.next[i] = p.state[i] != 0 ? i : p.next[i + 1];
    }
}

ggml_hrx_fa_gate * ggml_hrx_fa_gate_find(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    if (ctx->fuse == nullptr) {
        return nullptr;
    }
    auto it = ctx->fuse->fa_gate.find(node);
    return it == ctx->fuse->fa_gate.end() ? nullptr : &it->second;
}

bool ggml_hrx_v_keep(const ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    return ctx->fuse && ctx->fuse->v_keep.count(node);
}

bool ggml_hrx_proj_wanted(const ggml_backend_hrx_context * ctx, const ggml_tensor * input) {
    return ctx->fuse && ctx->fuse->proj_wanted.count(input);
}

bool ggml_hrx_f16_only(const ggml_backend_hrx_context * ctx, const ggml_tensor * input) {
    return ctx->fuse && !ctx->fuse->f16_only.empty() && ctx->fuse->f16_only.count(input->view_src ? input->view_src : input);
}

bool ggml_hrx_gdn_packed(const ggml_backend_hrx_context * ctx, int i) {
    return ctx->fuse && i >= 0 && i < (int) ctx->fuse->gdn_packed.size() && ctx->fuse->gdn_packed[i];
}

bool ggml_hrx_moe_deferred(const ggml_backend_hrx_context * ctx, int i) {
    return ctx->fuse && i >= 0 && i < (int) ctx->fuse->moe_sum.size() && ctx->fuse->moe_sum[i];
}

int ggml_hrx_hc_join(const ggml_backend_hrx_context * ctx, int i) {
    return ctx->fuse && i >= 0 && i < (int) ctx->fuse->hc_join.size() ? ctx->fuse->hc_join[i] : 0;
}

bool ggml_hrx_hc_tiles_wanted(const ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    return ctx->fuse && !ctx->fuse->hc_tiles.empty() && ctx->fuse->hc_tiles.count(node->view_src ? node->view_src : node);
}

int ggml_hrx_hc_streams(const ggml_backend_hrx_context * ctx, int i) {
    return ctx->fuse && i >= 0 && i < (int) ctx->fuse->hc_streams.size() ? ctx->fuse->hc_streams[i] : 0;
}

bool ggml_hrx_fuse_absorbed(const ggml_backend_hrx_context * ctx, int i) {
    return ctx->fuse != nullptr && i < (int) ctx->fuse->state.size() && ctx->fuse->state[i] == GGML_HRX_FUSE_ABSORBED;
}

bool ggml_hrx_fuse_node_free(const ggml_backend_hrx_context * ctx, int i) {
    return ctx->fuse == nullptr || (i >= 0 && i < (int) ctx->fuse->state.size() && ctx->fuse->state[i] == 0);
}

int ggml_hrx_fuse_next(const ggml_backend_hrx_context * ctx, int i) {
    if (ctx->fuse == nullptr || i >= (int) ctx->fuse->state.size()) {
        return INT_MAX;
    }
    return ctx->fuse->next[i];
}

int ggml_hrx_fuse(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, const char ** name) {
    if (ctx->fuse == nullptr || i >= (int) ctx->fuse->fusion.size() || ctx->fuse->fusion[i] < 0) {
        return -1;
    }
    const ggml_hrx_fusion & f = ggml_hrx_fusions[ctx->fuse->fusion[i]];
    const int last = f.fn(ctx, cgraph, i, nullptr);
    // A fusion can still decline (for example its kernel does not compile). Then the nodes run one by one.
    if (last < 0 && !ctx->fuse->absorbs[i] && !ggml_hrx_hc_streams(ctx, i) && !ggml_hrx_gdn_packed(ctx, i) && !ggml_hrx_moe_deferred(ctx, i)) {
        return -1;
    }
    if (last != ctx->fuse->last[i]) {
        GGML_ABORT("%s: fusion %s at node %d does not match its plan", __func__, f.name, i);
    }
    *name = f.name;
    return last;
}

void ggml_hrx_fuse_free(ggml_hrx_fusion_plan * plan) {
    delete plan;
}

int32_t ggml_hrx_use_count(const ggml_cgraph * g, const ggml_tensor * t) {
    if (g->use_counts == nullptr || g->visited_hash_set.size == 0) {
        return -1;
    }
    const size_t pos = ggml_hash_find(&g->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(g->visited_hash_set.used, pos)) {
        return -1;
    }
    return g->use_counts[pos];
}

bool ggml_hrx_only_used_by(const ggml_cgraph * g, const ggml_tensor * t, int n_uses) {
    return (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_hrx_use_count(g, t) == n_uses;
}

int ggml_hrx_next_node(const ggml_cgraph * g, int i) {
    for (int k = i + 1; k < g->n_nodes; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (!ggml_is_empty(t) && !ggml_op_is_empty(t->op) && (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
            return k;
        }
    }
    return -1;
}

int ggml_hrx_node_index(const ggml_cgraph * g, const ggml_tensor * t, int last, int max_dist) {
    for (int k = last; k >= 0 && k > last - max_dist; --k) {
        if (g->nodes[k] == t) {
            return k;
        }
    }
    return -1;
}

bool ggml_hrx_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const ggml_backend_buffer_t ba = a->view_src != nullptr ? a->view_src->buffer : a->buffer;
    const ggml_backend_buffer_t bb = b->view_src != nullptr ? b->view_src->buffer : b->buffer;
    if (ba != bb) {
        return false;
    }
    const uint8_t * a0 = (const uint8_t *) a->data;
    const uint8_t * b0 = (const uint8_t *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}
