#include "ggml-hrx-ops.h"

#include <climits>
#include <cstdlib>
#include <cstring>

// Shared-expert prefill: MUL_MAT(gate), MUL_MAT(up) (either order) and SWIGLU(gate, up), two Q8_0 weights of one shape and an
// F32 or F16 input, as one ggml_mul_mat_wmma_q8_glu_r256 dispatch. The sums are those of ggml_mul_mat_wmma_q8_0, which runs these MUL_MATs
// alone, and the SWIGLU ops those of ggml_swiglu_f32_rows: the same bits. The gate and up outputs are not written.
// gfx1151, Qwen4-35B-A3B [2048,512] weights x 4096 columns (model dispatch profile, 2026-12-12): 1.27 ms against 1.69 ms for
// the two ggml_mul_mat_wmma_q8_0 and the SWIGLU.
static bool ggml_hrx_shexp_glu_mat(const ggml_hrx_device_context * dev, const ggml_cgraph * g, const ggml_tensor * t) {
    if (t->op != GGML_OP_MUL_MAT || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_hrx_only_used_by(g, t, 1)) {
        return false;
    }
    const ggml_tensor * w = t->src[0];
    const ggml_tensor * x = t->src[1];
    const ggml_prec     p = ggml_prec_get_src(t, 1);
    const auto & mv = dev->tune->mul_mat_vec[GGML_TYPE_Q8_0];
    const bool decode = x->type == GGML_TYPE_F32 && x->ne[1] >= 1 && x->ne[1] <= 4 && x->ne[1] <= mv.max_cols &&
                        w->ne[0] == 2048 && w->ne[0] <= mv.xs_max_k && w->ne[1] == 512;
    return w->type == GGML_TYPE_Q8_0 && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && ggml_is_contiguous(w) && ggml_is_contiguous(x) &&
           w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 && w->ne[0] % 64 == 0 && w->ne[1] % 256 == 0 &&
           (decode || (x->ne[1] >= 512 && x->ne[1] <= 65535 * 128)) && w->nb[1] % 2 == 0 && ggml_prec_get_acc(t) != GGML_PREC_F32 &&
           (p == GGML_PREC_UNDEFINED || p >= GGML_PREC_F16) && ggml_get_op_params_i32(t, 1) != GGML_HINT_EXACT_BATCH &&
           ggml_hrx_supports_mul_mat(dev, t) && ggml_hrx_tensor_on_device(w) && ggml_hrx_tensor_on_device(x);
}

int ggml_hrx_fuse_shexp_glu(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed) {
    // GGML_HRX_SHEXP_GLU=1
    static const bool on = [] { const char * e = std::getenv("GGML_HRX_SHEXP_GLU"); return e && std::strcmp(e, "1") == 0; }();
    const ggml_hrx_device_context * dev = ctx->device;
    if (!on || ctx->npu != nullptr || g->nodes[i]->op != GGML_OP_MUL_MAT || std::strcmp(dev->arch->name, "gfx1151") != 0 ||
        dev->arch->matrix_op != GGML_HRX_MATRIX_OP_WMMA_GFX11 || !dev->arch->wave32) {
        return -1;
    }
    const int j = ggml_hrx_next_node(g, i);
    const int k = j >= 0 ? ggml_hrx_next_node(g, j) : -1;
    if (k < 0) {
        return -1;
    }
    const ggml_tensor * a   = g->nodes[i];
    const ggml_tensor * b   = g->nodes[j];
    const ggml_tensor * act = g->nodes[k];
    if (act->op != GGML_OP_GLU || ggml_get_glu_op(act) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(act, 1) != 0 ||
        act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) || !ggml_hrx_tensor_on_device(act)) {
        return -1;
    }
    const ggml_tensor * gate = act->src[0];
    const ggml_tensor * up   = act->src[1];
    if (!((gate == a && up == b) || (gate == b && up == a)) || !ggml_hrx_shexp_glu_mat(dev, g, gate) || !ggml_hrx_shexp_glu_mat(dev, g, up)) {
        return -1;
    }
    const ggml_tensor * wg = gate->src[0];
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * x  = gate->src[1];
    if (up->src[1] != x || !ggml_are_same_shape(wg, wu) || wg->nb[1] != wu->nb[1] || !ggml_are_same_shape(act, gate)) {
        return -1;
    }
    const int next = ggml_hrx_next_node(g, k);
    const ggml_tensor * cast = next >= 0 ? g->nodes[next] : nullptr;
    const bool stage = cast && cast->op == GGML_OP_CPY && cast->src[0] == act && cast->view_src == cast->src[1] &&
        cast->type == GGML_TYPE_F16 && ggml_is_contiguous(cast) && ggml_are_same_shape(cast, act) &&
        ggml_hrx_only_used_by(g, act, 1) && ggml_hrx_tensor_on_device(cast) && act->ne[0] == 512 && act->ne[1] % 128 == 0 &&
        ggml_hrx_offset(cast) % 16 == 0 && ggml_nbytes(cast) <= INT_MAX &&
        !ggml_hrx_overlap(cast, x) && !ggml_hrx_overlap(cast, wg) && !ggml_hrx_overlap(cast, wu);
    const auto & mv = dev->tune->mul_mat_vec[GGML_TYPE_F32];
    const bool scalar = x->ne[1] <= 4 && x->ne[1] <= mv.max_cols && x->ne[0] <= mv.xs_max_k &&
        cast && cast->op == GGML_OP_MUL_MAT && cast->src[1] == x && cast->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_vector(cast->src[0]) && cast->src[0]->ne[0] == 2048 && ggml_is_contiguous(cast->src[0]) &&
        cast->type == GGML_TYPE_F32 && ggml_is_contiguous(cast) && ggml_hrx_tensor_on_device(cast) &&
        ggml_hrx_tensor_on_device(cast->src[0]) && ggml_hrx_supports_mul_mat(dev, cast) &&
        !ggml_hrx_overlap(act, cast->src[0]) && !ggml_hrx_overlap(act, cast) && !ggml_hrx_overlap(cast, x) &&
        !ggml_hrx_overlap(cast, wg) && !ggml_hrx_overlap(cast, wu) && !ggml_hrx_overlap(cast, cast->src[0]);
    // The router shares x. All three destinations must stay separate until both projections finish.
    const int ni = scalar ? ggml_hrx_next_node(g, next) : -1;
    const ggml_tensor * router = ni >= 0 ? g->nodes[ni] : nullptr;
    const ggml_tensor * wr = router && router->op == GGML_OP_MUL_MAT ? router->src[0] : nullptr;
    const bool join = [] { const char * e = std::getenv("GGML_HRX_SHEXP_ROUTER4"); return e && std::strcmp(e, "1") == 0; }();
    const bool paired = join && x->ne[1] == 4 && wr && router->src[1] == x && wr->type == GGML_TYPE_BF16 &&
        ggml_is_matrix(wr) && wr->ne[0] == 2048 && wr->ne[1] == 256 && router->type == GGML_TYPE_F32 &&
        x->ne[1] <= dev->tune->mul_mat_vec[GGML_TYPE_BF16].max_cols && ggml_hrx_mul_mat_vec_f_lanes(2048) == 128 &&
        ggml_is_contiguous(wr) && ggml_is_contiguous(router) && ggml_hrx_tensor_on_device(wr) &&
        ggml_hrx_tensor_on_device(router) && ggml_hrx_supports_mul_mat(dev, router) &&
        !ggml_hrx_overlap(wr, act) && !ggml_hrx_overlap(wr, cast) && !ggml_hrx_overlap(wr, router) &&
        !ggml_hrx_overlap(router, x) && !ggml_hrx_overlap(router, wg) && !ggml_hrx_overlap(router, wu) &&
        !ggml_hrx_overlap(router, act) && !ggml_hrx_overlap(router, cast) && !ggml_hrx_overlap(router, cast->src[0]);
    const int last = paired ? ni : (stage || scalar ? next : k);
    const ggml_tensor * dst = stage ? cast : act;
    if (!stage && (ggml_hrx_overlap(act, x) || ggml_hrx_overlap(act, wg) || ggml_hrx_overlap(act, wu))) {
        return -1;
    }
    ggml_hrx_kernel_desc desc;
    const bool decode = x->ne[1] <= 4;
    if (decode) {
        desc.file   = "matmul/shexp_decode.loom";
        desc.symbol = paired ? "ggml_shexp_router" : "ggml_shexp_decode";
        desc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/q4_0.loom", "motifs/q8_0.loom", "motifs/q4_k.loom",
                        "motifs/q6_k.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom", "elementwise/swiglu_f32.loom" };
        desc.config = { { "ggml.mul_mat.vec_cols", std::to_string(x->ne[1]) }, { "ggml.shexp.scalar", scalar ? "1" : "0" } };
    } else {
        desc.file   = "matmul/q8_glu_r256.loom";
        desc.symbol = "ggml_mul_mat_wmma_q8_glu_r256";
        desc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/q8_0.loom", "motifs/wmma.loom", "matmul/lib/mm_core.loom",
                        "matmul/lib/mm_wmma.loom", "matmul/mul_mat_wmma_q8_0.loom" };
        desc.config = { { "ggml.mul_mat.r256_x16", x->type == GGML_TYPE_F16 ? "1" : "0" }, { "ggml.shexp.out16", stage ? "1" : "0" } };
    }
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
    if (kernel == nullptr) {
        return -1;
    }
    if (absorbed != nullptr) {
        return last;
    }
    const int64_t K = wg->ne[0];
    const int64_t rows = wg->ne[1];
    const int64_t cols = x->ne[1];
    const size_t sx = ggml_element_size(x);
    const size_t sd = ggml_element_size(dst);
    std::vector<const ggml_tensor *> writes = { dst };
    if (scalar) {
        writes.push_back(cast);
    }
    if (paired) {
        writes.push_back(router);
    }
    ctx->cur_node = dst;
    ctx->dispatch_writes = &writes;
    const bool ok = paired ? ggml_hrx_dispatch(ctx, kernel, { rows }, {}, { wg, wu, x, dst, cast->src[0], cast, wr, router }) :
        decode ? ggml_hrx_dispatch(ctx, kernel, { rows }, {}, { wg, wu, x, dst, scalar ? cast->src[0] : x, scalar ? cast : dst }) :
        ggml_hrx_dispatch(ctx, kernel, { rows, cols, 1 },
        {
            K, rows, cols, 1, 1, 1,
            (int64_t) (wg->nb[1] / 2), (int64_t) (wg->nb[2] / 2), (int64_t) (wg->nb[3] / 2), (int64_t) (ggml_nbytes(wg) / 2),
            1, (int64_t) (x->nb[1] / sx), (int64_t) (x->nb[2] / sx), (int64_t) (x->nb[3] / sx), (int64_t) (ggml_nbytes(x) / sx),
            (int64_t) (dst->nb[1] / sd), (int64_t) (dst->nb[2] / sd), (int64_t) (dst->nb[3] / sd), (int64_t) (ggml_nbytes(dst) / sd),
        },
        { wg, wu, x, dst });
    ctx->dispatch_writes = nullptr;
    if (!ok) {
        GGML_ABORT("%s: failed to run nodes %d..%d (%s)", __func__, i, last, dst->name);
    }
    return last;
}
