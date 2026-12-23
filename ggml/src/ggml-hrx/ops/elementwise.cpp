#include "ggml-hrx-ops.h"

#include <climits>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

// llama.cpp runs SCALE in place on recurrent state in device buffers. The CPU cannot run it there.
bool ggml_hrx_supports_scale(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    if (src != nullptr && src->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_are_same_shape(src, op) &&
        ggml_is_contiguous(src) && ggml_is_contiguous(op) && ggml_nelements(op) < INT_MAX) {
        return true;
    }
    // Strided views use the unary kernel.
    return ggml_hrx_supports_unary(dev, op);
}

bool ggml_hrx_op_scale(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    if (!ggml_is_contiguous(node->src[0]) || !ggml_is_contiguous(node)) {
        return ggml_hrx_op_unary(ctx, node);
    }
    const int64_t n = ggml_nelements(node);
    if (n == 0) {
        return true;
    }
    float    p[2] = { ggml_get_op_params_f32(node, 0), ggml_get_op_params_f32(node, 1) };
    uint32_t bits[2];
    std::memcpy(bits, p, sizeof(bits));

    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/scale_f32.loom";
    desc.symbol = "ggml_scale_f32";
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
    return ggml_hrx_dispatch(ctx, kernel, { n }, { n, (int64_t) bits[0], (int64_t) bits[1] }, { node->src[0], node });
}

// The last workgroup can go 4092 elements past n (1024 lanes). All offsets must stay below 2^31 - 8.
static bool ggml_hrx_row_stride(const ggml_tensor * t, int64_t * rs) {
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(t, s) || s[0] != 1 || ggml_nbytes(t) / 4 > (size_t) INT_MAX - 4096) {
        return false;
    }
    *rs = 0;
    int64_t next = -1;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] == 1) {
            continue;
        }
        if (next >= 0 && s[i] != next) {
            return false;
        }
        if (next < 0) {
            *rs = s[i];
        }
        next = s[i] * t->ne[i];
    }
    return *rs < INT_MAX;
}

bool ggml_hrx_supports_glu(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU || a == nullptr) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || (b != nullptr && b->type != GGML_TYPE_F32)) {
        return false;
    }
    // The kernel does 4 elements for each work item.
    if (!ggml_is_contiguous(op) || op->ne[0] % 4 != 0) {
        return false;
    }
    if (b != nullptr) {
        if (!ggml_are_same_shape(a, op) || !ggml_are_same_shape(b, op)) {
            return false;
        }
    } else if ((a->ne[0] != 2 * op->ne[0] && a->ne[0] != 2 * op->ne[0] + 1) || a->ne[1] != op->ne[1] ||
               a->ne[2] != op->ne[2] || a->ne[3] != op->ne[3]) {
        // With an odd row length, the last element is not used. The CPU backend does the same.
        return false;
    }
    int64_t rs;
    return ggml_hrx_row_stride(a, &rs) && (b == nullptr || ggml_hrx_row_stride(b, &rs));
}

bool ggml_hrx_op_glu(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];

    int64_t a_off = 0;
    int64_t b_off = 0;
    // The split form ignores swap. src0 is always the activated input. The CPU backend does the same.
    if (b == nullptr) {
        b = a;
        if (ggml_get_op_params_i32(node, 1) != 0) {
            a_off = node->ne[0];
        } else {
            b_off = node->ne[0];
        }
    }

    const int64_t n = ggml_nelements(node);
    if (n == 0) {
        return true;
    }

    int64_t a_rs;
    int64_t b_rs;
    ggml_hrx_row_stride(a, &a_rs);
    ggml_hrx_row_stride(b, &b_rs);

    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/swiglu_f32.loom";
    desc.symbol = "ggml_swiglu_f32_rows";
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n, node->ne[0],
            a_off, a_rs, (int64_t) (ggml_nbytes(a) / 4),
            b_off, b_rs, (int64_t) (ggml_nbytes(b) / 4),
        },
        { a, b, node });
}

// SIGMOID of the strided QKV gate view followed by MUL with the attention output. The CONT of the view and the MUL run in
// one dispatch; the kernel reads the [head_dim, n_head] view with its two strides.
static constexpr int GGML_HRX_ATTN_GATE_MAX_DIST = 256;

struct ggml_hrx_attn_gate_match {
    const ggml_tensor * gate    = nullptr;
    const ggml_tensor * x       = nullptr;
    const ggml_tensor * y       = nullptr;
    int64_t             e       = 0;
    int64_t             gate_s1 = 0;
    int64_t             x_s1    = 0;
    int64_t             y_s1    = 0;
    int64_t             gate_s2 = 0; // token stride of the gate view
    int64_t             n       = 1; // tokens
    int                 last    = -1;
};

static bool ggml_hrx_attn_gate_rows(const ggml_tensor * t, int64_t e, int64_t n = 1) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->ne[0] == e && t->ne[1] == n && t->ne[2] == 1 && t->ne[3] == 1 &&
           t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0 && t->nb[1] / sizeof(float) < (size_t) INT_MAX;
}

static bool ggml_hrx_attn_gate_clobbered(const ggml_cgraph * g, int first, int last, const ggml_tensor * t,
                                        const std::vector<int> & absorbed) {
    for (int k = first + 1; k < last; ++k) {
        const ggml_tensor * n = g->nodes[k];
        if (ggml_is_empty(n) || ggml_op_is_empty(n->op) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        bool own = false;
        for (int a : absorbed) {
            own = own || a == k;
        }
        if (!own && ggml_hrx_overlap(n, t)) {
            return true;
        }
    }
    return false;
}

// rows: also n > 1 tokens (prefill), each token a row of the gate view and of x and y
static bool ggml_hrx_attn_gate_match_at(const ggml_cgraph * g, int i, std::vector<int> & own, ggml_hrx_attn_gate_match & mt, bool rows = false) {
    const ggml_tensor * sig = g->nodes[i];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || !ggml_hrx_only_used_by(g, sig, 1)) {
        return false;
    }
    const int64_t e = sig->ne[0];
    const int64_t n = rows ? sig->ne[1] : 1;
    if (e < 4 || e % 4 != 0 || e > INT_MAX - 3 || n < 1 || n > 65535 || !ggml_hrx_attn_gate_rows(sig, e, n)) {
        return false;
    }
    const int k = ggml_hrx_next_node(g, i);
    if (k < 0) {
        return false;
    }
    const ggml_tensor * mul = g->nodes[k];
    if (mul->op != GGML_OP_MUL || mul->src[1] != sig || !ggml_hrx_attn_gate_rows(mul, e, n)) {
        return false;
    }
    const ggml_tensor * x = mul->src[0];
    if (x == sig || ggml_hrx_overlap(x, sig) || !ggml_hrx_attn_gate_rows(x, e, n)) {
        return false;
    }
    const ggml_tensor * cont = sig->src[0];
    if (cont == nullptr || cont->op != GGML_OP_CONT || !ggml_is_contiguous(cont) || !ggml_hrx_attn_gate_rows(cont, e, n) ||
        !ggml_hrx_only_used_by(g, cont, 1)) {
        return false;
    }
    const ggml_tensor * v = cont->src[0];
    if (v == nullptr || v->view_src == nullptr || v->view_src->data == nullptr || v->type != GGML_TYPE_F32 ||
        v->ne[0] < 1 || v->ne[1] < 1 || v->ne[2] != n || v->ne[3] != 1 || v->ne[0]*v->ne[1] != e ||
        v->nb[0] != sizeof(float) || v->nb[1] != (size_t) (8*v->ne[0]) || v->nb[2] != (size_t) (8*e)) {
        return false;
    }
    const int64_t       d = v->ne[0];
    const ggml_tensor * q = v->view_src;
    if (q->type != GGML_TYPE_F32 || q->ne[0] != 2*e || q->ne[1] != n || q->ne[2] != 1 || q->ne[3] != 1 ||
        q->nb[0] != sizeof(float) || q->nb[1] != (size_t) (8*e) ||
        (uintptr_t) v->data - (uintptr_t) q->data != (uintptr_t) (4*d)) {
        return false;
    }
    const int ci = ggml_hrx_node_index(g, cont, i - 1, GGML_HRX_ATTN_GATE_MAX_DIST);
    if (ci < 0 || ggml_hrx_attn_gate_clobbered(g, ci, i, v, own)) {
        return false;
    }
    // a lane reads x and then writes y at the same element, so y can be placed exactly over x
    const bool y_on_x = rows && mul->data == x->data && mul->nb[1] == x->nb[1];
    if (ggml_hrx_overlap(cont, v) || ggml_hrx_overlap(sig, v) || ggml_hrx_overlap(mul, v) || (ggml_hrx_overlap(mul, x) && !y_on_x)) {
        return false;
    }
    const int64_t gate_s1 = (int64_t) (v->nb[1] / sizeof(float));
    const int64_t x_s1    = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t y_s1    = (int64_t) (mul->nb[1] / sizeof(float));
    if (gate_s1 % 2 != 0 || gate_s1 / 2 != d || gate_s1 > INT_MAX - e || x_s1 > INT_MAX - e || y_s1 > INT_MAX - e ||
        (rows && (d % 4 != 0 || x_s1 % 4 != 0 || y_s1 % 4 != 0 || (v->nb[2] / sizeof(float)) % 4 != 0 || ggml_nbytes(q) / sizeof(float) > INT_MAX))) {
        return false;
    }
    own.push_back(ci);
    mt.gate    = v;
    mt.x       = x;
    mt.y       = mul;
    mt.e       = e;
    mt.gate_s1 = gate_s1;
    mt.x_s1    = x_s1;
    mt.y_s1    = y_s1;
    mt.gate_s2 = (int64_t) (v->nb[2] / sizeof(float));
    mt.n       = n;
    mt.last    = k;
    return true;
}

static ggml_hrx_kernel * ggml_hrx_attn_proj(ggml_backend_hrx_context * ctx, const ggml_cgraph * g,
                                            const ggml_hrx_attn_gate_match & mt, int & next) {
    static const char * mode = std::getenv("GGML_HRX_ATTN_PP_BF16");
    // gfx1151 gate + Q8 output projection: K64 cut time at 2048 and 4096 tokens but lost at 1024.
    // Keep the 4096-token BF16 projection when the prompt combines whole 4096-token chunks.
    static const bool wide = mode && std::strcmp(mode, "wide") == 0;
    const bool whole = wide && mt.n > 4096 && mt.n <= 16384 && (mt.n % 4096 == 0 || mt.n % 4096 >= 256);
    if (!mode || (!wide && std::strcmp(mode, "1")) || (mt.n != 2048 && mt.n != 4096 && !whole) || mt.e != 4096 ||
        ctx->npu || std::strcmp(ctx->device->arch->name, "gfx1151") || !ggml_hrx_only_used_by(g, mt.y, 1) ||
        (mt.y->flags & GGML_TENSOR_FLAG_INPUT) || mt.y->view_src ||
        !ggml_is_contiguous(mt.y)) {
        return nullptr;
    }
    next = ggml_hrx_next_node(g, mt.last);
    const auto * mm = next < 0 ? nullptr : g->nodes[next];
    if (!mm || mm->op != GGML_OP_MUL_MAT || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) || mm->src[1] != mt.y ||
        mm->src[0]->type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(mm->src[0]) || !ggml_is_contiguous(mm) ||
        mm->src[0]->ne[0] != 4096 || !ggml_is_matrix(mm->src[0]) || !ggml_hrx_attn_gate_rows(mm, 2048, mt.n) ||
        ggml_get_op_params_i32(mm, 1) == GGML_HINT_EXACT_BATCH || !ggml_hrx_tensor_on_device(mm->src[0]) ||
        !ggml_hrx_tensor_on_device(mm) || ggml_hrx_overlap(mm, mm->src[0]) || ggml_hrx_offset(mm->src[0]) % 16 ||
        ggml_hrx_offset(mm) % 16) {
        return nullptr;
    }
    if (ggml_hrx_qsa_proj_on(ctx, 8)) {
        return ggml_hrx_qsa_proj_out_kernel(ctx);
    }
    ggml_hrx_kernel_desc desc;
    desc.file = "matmul/mul_mat_q8_staged.loom";
    desc.symbol = "ggml_mul_mat_q8_bf16_k64";
    desc.libs = { "motifs/common.loom", "motifs/float.loom", "motifs/q8_0.loom", "matmul/lib/mm_core.loom",
                  "matmul/lib/mm_wmma.loom", "motifs/wmma.loom",
                  "matmul/lib/q8_bf16_k64.loom" };
    return ggml_hrx_get_kernel(ctx->device, desc);
}

// A 16k Qwen4 prefill on gfx1151 spends 47 ms joining the 4096-row attention outputs.
// Feed each strip to the gate until attention can write one output with the same cache visibility.
static bool ggml_hrx_attn_gate_strips(const ggml_cgraph * g, const ggml_tensor * x, int & pos, int cont,
                                      std::vector<const ggml_tensor *> & parts, std::vector<int> & joins) {
    if (!ggml_hrx_attn_gate_rows(x, 4096, x->ne[1]) || !ggml_is_contiguous(x) || !ggml_hrx_tensor_on_device(x) ||
        ggml_hrx_offset(x) % 16) {
        return false;
    }
    if (x->ne[1] <= 4096) {
        // the walk starts at the last strip, the only one that can be short
        if (x->ne[1] < 4096 && !parts.empty()) {
            return false;
        }
        parts.push_back(x);
        return true;
    }
    // Only skip a consecutive tree of single-use joins. No other write may recycle a strip before the gate.
    while (pos >= 0) {
        const auto * node = g->nodes[pos];
        if (pos != cont && !ggml_is_empty(node) && !ggml_op_is_empty(node->op) && (node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            break;
        }
        --pos;
    }
    if (pos < 0 || g->nodes[pos] != x || x->op != GGML_OP_CONCAT || ggml_get_op_params_i32(x, 0) != 1 ||
        x->view_src || !ggml_hrx_only_used_by(g, x, 1)) {
        return false;
    }
    joins.push_back(pos--);
    return ggml_hrx_attn_gate_strips(g, x->src[1], pos, cont, parts, joins) &&
           ggml_hrx_attn_gate_strips(g, x->src[0], pos, cont, parts, joins);
}

// Rows of 8192 bytes share cache sets. gfx1151: the output projection reads them faster with a gap of 128 bytes.
static int64_t ggml_hrx_attn_stage_pitch(const ggml_backend_hrx_context * ctx, int64_t e) {
    return ggml_hrx_qsa_proj_on(ctx, 8) ? e + 64 : e;
}

const ggml_tensor * ggml_hrx_attn_out_stage(ggml_backend_hrx_context * ctx, int64_t tokens) {
    return ctx->out_stage.get(ctx, tokens * ggml_hrx_attn_stage_pitch(ctx, 4096) * sizeof(ggml_bf16_t));
}

static const ggml_tensor * ggml_hrx_attn_gate_strip_node(const ggml_tensor * part) {
    return part->view_src ? part->view_src : part;
}

static bool ggml_hrx_attn_gate_run(ggml_backend_hrx_context * ctx, const ggml_hrx_attn_gate_match & mt,
                                     const ggml_tensor * stage, const ggml_tensor * mm, ggml_hrx_kernel * proj,
                                     const std::vector<const ggml_tensor *> & parts) {
    ggml_hrx_kernel_desc desc;
    desc.file   = "fused/attn_gate_f32.loom";
    desc.symbol = mt.n > 1 ? "ggml_attn_gate_rows_f32" : "ggml_attn_gate_f32";
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    if (mt.n > 1) {
        desc.config.push_back({ "ggml.gate.bf16", stage ? "1" : "0" });
    }
    const bool tiles256 = proj && ggml_hrx_qsa_proj_on(ctx, 8);
    const int64_t pitch = proj ? ggml_hrx_attn_stage_pitch(ctx, mt.e) : mt.y_s1;
    const std::vector<const ggml_tensor *> writes = { mm ? mm : mt.y };
    ctx->dispatch_writes = &writes;
    bool ok = true;
    if (!parts.empty()) {
        auto * kernel = ggml_hrx_get_kernel(ctx->device, desc);
        ggml_tensor gate = *mt.gate;
        ggml_tensor out = *stage;
        const std::vector<const ggml_tensor *> stage_writes = { &out };
        ctx->dispatch_writes = &stage_writes;
        size_t strip = 0;
        for (auto it = parts.rbegin(); it != parts.rend() && ok; ++it, ++strip) {
            const auto * own = ggml_hrx_fa_gate_find(ctx, ggml_hrx_attn_gate_strip_node(*it));
            if (own && own->done) {
                continue;
            }
            const int64_t rows = (*it)->ne[1];
            gate.ne[2] = rows;
            gate.data = (char *) mt.gate->data + strip * 4096 * gate.nb[2];
            out.data = (char *) stage->data + strip * 4096 * pitch * sizeof(ggml_bf16_t);
            out.ne[0] = out.nb[1] = out.nb[2] = out.nb[3] = rows * pitch * sizeof(ggml_bf16_t);
            ok = ggml_hrx_dispatch(ctx, kernel, { mt.e / 4, rows },
                { mt.e, mt.gate_s1, mt.gate_s2, mt.e, pitch, (int64_t) (ggml_nbytes(&gate) / 4), rows * mt.e, rows * pitch },
                { &gate, *it, &out });
        }
        ctx->dispatch_writes = &writes;
    } else {
        ok = mt.n > 1 ?
            ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { mt.e / 4, mt.n },
                { mt.e, mt.gate_s1, mt.gate_s2, mt.x_s1, pitch, (int64_t) (ggml_nbytes(mt.gate) / 4), (int64_t) (ggml_nbytes(mt.x) / 4),
                  proj ? mt.n * pitch : (int64_t) (ggml_nbytes(mt.y) / 4) }, { mt.gate, mt.x, stage ? stage : mt.y }) :
            ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { mt.e / 4 },
                { mt.e, mt.gate_s1, mt.x_s1, mt.y_s1 }, { mt.gate, mt.x, mt.y });
    }
    const bool ready = ok && (!proj || (tiles256 ?
        ggml_hrx_dispatch(ctx, proj, { 2048 / 256, mt.n }, { mt.e, 2048, mt.n, pitch, ggml_nelements(mm) }, { mm->src[0], stage, mm }) :
        ggml_hrx_dispatch(ctx, proj, { 2048, mt.n }, { mt.e, 2048, mt.n, ggml_nelements(mm) }, { mm->src[0], stage, mm })));
    ctx->dispatch_writes = nullptr;
    return ready;
}

// The FA split reduce can apply the gate in its epilogue. This needs the FA output to be a plain F32 row tensor that only the
// MUL reads, and the same gate view as the standalone fusion. The FA node is absorbed, so the SIGMOID starts the fusion.
int ggml_hrx_fuse_attn_gate_fa_reduce(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i,
                                      std::vector<int> * absorbed) {
    std::vector<int>     own;
    ggml_hrx_attn_gate_match mt;
    const char * mode = std::getenv("GGML_HRX_QSA_REDUCE");
    const bool rows = mode && std::strcmp(mode, "1") == 0 && std::strcmp(ctx->device->arch->name, "gfx1151") == 0;
    if (!ggml_hrx_attn_gate_match_at(cgraph, i, own, mt, rows) || mt.n > 4 ||
        (mt.n > 1 && (mt.gate_s2 != 2 * mt.e || ggml_hrx_overlap(mt.x, mt.y)))) {
        return -1;
    }
    const ggml_tensor * fa = mt.x;
    while (fa->view_src != nullptr) {
        fa = fa->view_src;
    }
    const int fi = ggml_hrx_node_index(cgraph, fa, own[0] - 1, GGML_HRX_ATTN_GATE_MAX_DIST);
    if (fi < 0) {
        return -1;
    }
    const ggml_tensor * fa_node = cgraph->nodes[fi];
    if (fa_node->op != GGML_OP_FLASH_ATTN_EXT || fa_node != fa || fa_node->src[2] == nullptr) {
        return -1;
    }
    const int64_t d_v = fa_node->ne[0];
    if (d_v != 256 || mt.gate_s1 != 2 * d_v || mt.gate->ne[0] != d_v || mt.e != 16 * d_v ||
        fa_node->src[2]->ne[0] != d_v || mt.x_s1 != mt.e || mt.y_s1 != mt.e ||
        !ggml_is_contiguous(mt.x) || !ggml_is_contiguous(mt.y) || ggml_hrx_overlap(fa, mt.gate)) {
        return -1;
    }
    int reads = 0;
    for (int k = fi + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (ggml_is_empty(n) || ggml_op_is_empty(n->op) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            reads += src != nullptr && (src == fa || src->view_src == fa);
        }
    }
    if (reads != 1) {
        return -1;
    }
    std::vector<int> own_all = own;
    own_all.push_back(fi);
    if (ggml_hrx_attn_gate_clobbered(cgraph, fi, i, fa, own_all) ||
        !ggml_hrx_flash_attn_ext_gate_ok(ctx->device, fa_node)) {
        return -1;
    }
    if (absorbed != nullptr) {
        if (!ggml_hrx_fuse_node_free(ctx, fi)) {
            return -1;
        }
        absorbed->push_back(fi);
        absorbed->insert(absorbed->end(), own.begin(), own.end());
        return mt.last;
    }
    if (!ggml_hrx_flash_attn_ext_run_gated(ctx, fa_node, mt.gate, mt.y)) {
        GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, cgraph->nodes[i]->name);
    }
    return mt.last;
}

// Marks the attention strips of the gate fusion at node i whose only reader is this fusion.
void ggml_hrx_attn_gate_mark(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::unordered_map<const ggml_tensor *, ggml_hrx_fa_gate> & strips) {
    std::vector<int> own;
    ggml_hrx_attn_gate_match mt;
    int next = -1;
    if (!ggml_hrx_attn_gate_match_at(g, i, own, mt, true) || mt.n <= 4096 || mt.x->op != GGML_OP_CONCAT || mt.e != 4096 ||
        mt.gate->ne[0] != 256 || !ggml_hrx_attn_proj(ctx, g, mt, next)) {
        return;
    }
    std::vector<const ggml_tensor *> parts;
    std::vector<int> joins;
    int pos = i - 1;
    if (!ggml_hrx_attn_gate_strips(g, mt.x, pos, own.front(), parts, joins)) {
        return;
    }
    int64_t first = 0;
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        const ggml_tensor * part = *it;
        const ggml_tensor * fa = ggml_hrx_attn_gate_strip_node(part);
        if (fa->op == GGML_OP_FLASH_ATTN_EXT && fa->type == GGML_TYPE_F32 && part->view_offs == 0 && fa->ne[0] == 256 && fa->ne[1] == 16 &&
            fa->ne[2] == part->ne[1] && fa->ne[3] == 1 && ggml_is_contiguous(fa) && ggml_hrx_only_used_by(g, fa, 1) &&
            (part == fa || ggml_hrx_only_used_by(g, part, 1))) {
            ggml_hrx_fa_gate s;
            s.gate       = *mt.gate;
            s.gate.ne[2] = part->ne[1];
            s.gate.data  = (char *) mt.gate->data + first * mt.gate->nb[2];
            s.first      = first;
            s.total      = mt.n;
            strips[fa]   = s;
        }
        first += part->ne[1];
    }
}

int ggml_hrx_fuse_attn_gate_sigmoid_mul(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i,
                                        std::vector<int> * absorbed) {
    // GGML_HRX_ATTN_GATE_ROWS=1: also the prefill gate of many tokens, which drops the CONT of the gate view
    // gfx1151, Qwen4-35B-A3B 4096 x [256,16] gate (model dispatch profile, 2026-12-12): 1.23 ms against 2.0 ms for CONT + SIGMOID/MUL
    static const bool rows = [] { const char * e = std::getenv("GGML_HRX_ATTN_GATE_ROWS"); return e && std::strcmp(e, "1") == 0; }();
    std::vector<int>     own;
    ggml_hrx_attn_gate_match mt;
    if (!ggml_hrx_attn_gate_match_at(cgraph, i, own, mt, rows)) {
        return -1;
    }
    int next = -1;
    auto * proj = ggml_hrx_attn_proj(ctx, cgraph, mt, next);
    const auto * stage = proj ? ggml_hrx_scratch(ctx, ggml_hrx_attn_stage_pitch(ctx, mt.e) * mt.n * sizeof(ggml_bf16_t)) : nullptr;
    if (!stage) {
        proj = nullptr;
    }
    std::vector<const ggml_tensor *> parts;
    if (proj && mt.n > 4096 && mt.x->op == GGML_OP_CONCAT) {
        std::vector<int> joins;
        int pos = i - 1;
        if (ggml_hrx_attn_gate_strips(cgraph, mt.x, pos, own.front(), parts, joins)) {
            own.insert(own.end(), joins.begin(), joins.end());
        } else {
            parts.clear();
        }
    }
    const int last = proj ? next : mt.last;
    if (absorbed != nullptr) {
        absorbed->insert(absorbed->end(), own.begin(), own.end());
        return last;
    }
    for (const auto * part : parts) {
        const auto * strip = ggml_hrx_fa_gate_find(ctx, ggml_hrx_attn_gate_strip_node(part));
        if (strip && strip->done) {
            stage = ggml_hrx_attn_out_stage(ctx, mt.n);
        }
    }
    if (!ggml_hrx_attn_gate_run(ctx, mt, stage, proj ? cgraph->nodes[next] : nullptr, proj, parts)) {
        GGML_ABORT("%s: failed to run node %d (%s)", __func__, i, cgraph->nodes[i]->name);
    }
    return last;
}
