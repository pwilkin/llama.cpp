#pragma once

#include "ggml-hrx-common.h"

#include <array>
#include <unordered_map>

// supports_X must return true only for nodes that op_X can run. op_X returns false on failure.
// ops/binary.cpp is the reference for this pattern.

bool ggml_hrx_supports_binary(const ggml_hrx_device_context * dev, const ggml_tensor * op); // ADD SUB MUL DIV
bool ggml_hrx_op_binary(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_unary(const ggml_hrx_device_context * dev, const ggml_tensor * op); // UNARY SQR SQRT LOG CLAMP FILL REPEAT, strided SCALE
bool ggml_hrx_op_unary(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_arange(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_arange(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// Drops the size-1 dims of ne and merges each dim pair that is contiguous in all n_t tensors. Tensor t has the shape
// tne[t] (in each dim ne or 1, or a divisor of ne for a repeat) and the element strides ts[t] (0 for a size-1 dim).
// Unused dims get ne 1 and stride 0. Returns the number of dims that are left, at least 1.
int ggml_hrx_collapse_dims(int64_t ne[GGML_MAX_DIMS], int n_t, int64_t (*tne)[GGML_MAX_DIMS], int64_t (*ts)[GGML_MAX_DIMS]);

bool ggml_hrx_supports_scale(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_scale(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_glu(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_glu(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// SIGMOID of the strided QKV gate view and the following MUL with the attention output, as one dispatch.
int  ggml_hrx_fuse_attn_gate_sigmoid_mul(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// The same gate with the preceding FLASH_ATTN_EXT split reduce: the reduce epilogue writes the MUL output.
int  ggml_hrx_fuse_attn_gate_fa_reduce(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

bool ggml_hrx_supports_cpy(const ggml_hrx_device_context * dev, const ggml_tensor * op); // CPY DUP CONT
bool ggml_hrx_op_cpy(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_concat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_concat(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// A CONCAT that the tiled kernel runs: along dim 0, b is a long transposed matrix. Auto-fusion leaves it alone.
bool ggml_hrx_concat_is_transposed(const ggml_tensor * op);
bool ggml_hrx_supports_pad(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_pad(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_get_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_get_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_set_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_set_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_rms_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op); // RMS_NORM L2_NORM
bool ggml_hrx_op_rms_norm(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// CONCAT rows + RMS_NORM + SOFT_MAX(MUL_MAT) weights + MUL_MAT: a softmax-weighted mix of RMS-normalized rows
int  ggml_hrx_fuse_rms_norm_mix(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

bool ggml_hrx_supports_rope(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_rope(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_soft_max(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_soft_max(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_sum_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_sum_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_argsort(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_argsort(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_qsa_visibility(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_qsa_visibility(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
ggml_tensor * ggml_hrx_decode_visibility(ggml_context * ctx, ggml_tensor * start, int64_t cells, int64_t queries, ggml_type type);
ggml_tensor * ggml_hrx_qsa_visibility(ggml_context * ctx, int32_t begin, int64_t cells, int64_t queries, bool bias);
bool ggml_hrx_supports_qsa_rank_bitmap(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_qsa_rank_bitmap(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
ggml_tensor * ggml_hrx_qsa_rank_mask(ggml_context * ctx, ggml_tensor * score, ggml_tensor * map, ggml_tensor * mask);
ggml_tensor * ggml_hrx_qsa_rank_bitmap(ggml_context * ctx, ggml_tensor * score, ggml_tensor * map, ggml_tensor * mask, bool visible);

bool ggml_hrx_supports_top_k(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_top_k(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_argmax(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_argmax(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_cumsum(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_cumsum(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_sum(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_sum(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// ops/dsv4-hc.cpp: DSV4_HC_PRE, DSV4_HC_POST and DSV4_HC_COMB with 4 streams.
bool ggml_hrx_supports_dsv4_hc(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_dsv4_hc(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// SCALE + SIGMOID + SCALE of the post weights, absorbed into DSV4_HC_POST.
int  ggml_hrx_fuse_dsv4_hc_post_gate(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// DSV4_HC_POST + RMS_NORM + MUL with gamma as one dispatch (the weight chain too if there is one).
int  ggml_hrx_fuse_dsv4_hc_expert8(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_dsv4_hc_deferred(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_dsv4_hc_post_norm(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// BF16 activations for a Qwen4 POST to PRE decode chain.
int  ggml_hrx_fuse_dsv4_hc_bf16(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed);
// Quantized HC down matvec with SCALE and SILU in the split reduce. Up and PRE stay normal nodes.
int  ggml_hrx_fuse_dsv4_hc_q4_down_silu(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// The decode hc mix (at most 8 tokens): MUL_MAT inject + MUL_MAT down + SCALE + SILU + MUL_MAT up + DSV4_HC_PRE as two dispatches.
int  ggml_hrx_fuse_dsv4_hc_mix(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_dsv4_hc_q8_up(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
bool ggml_hrx_hc_q8_up_mat_ok(const ggml_hrx_device_context * dev, const ggml_tensor * node);
// Lanes of ggml_mul_mat_vec_f for each row, from K (the sums of a row depend on it).
int64_t ggml_hrx_mul_mat_vec_f_lanes(int64_t k);

bool ggml_hrx_supports_ssm_conv(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_ssm_conv(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_gated_delta_net(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_gated_delta_net(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// GATED_DELTA_NET and the CPY of its state slots into the recurrent cache: the kernel writes the cache.
int  ggml_hrx_fuse_gated_delta_net_cache(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// Qwen4 decode PLE dilated conv: CONCAT, transposed tap copies, F32 twin weights, ADD/SILU and the two residual ADDs.
int  ggml_hrx_fuse_ple_conv_dilated(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// SSM_CONV of CONCAT(past, transposed cur), optionally with SCALE(ADD(cur, .)): the CONCAT writes only the columns of
// x that are read later, the SSM_CONV reads cur instead of x.
int  ggml_hrx_fuse_ssm_conv_tail(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_ssm_conv_concat(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// SSM_CONV and SILU of a gated delta net layer with up to 16 tokens, with the CONCAT of the past, the store of the conv state and
// the GET_ROWS of the past: one kernel.
int  ggml_hrx_fuse_gdn_conv(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_gdn_conv_panel(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
bool ggml_hrx_gdn_panel_mul_mat_ok(const ggml_hrx_device_context * dev, const ggml_tensor * node);
ggml_hrx_kernel * ggml_hrx_gdn_panel_mul_mat_kernel(ggml_backend_hrx_context * ctx, ggml_type type, int64_t n, bool x16, bool scan, bool packed);
bool ggml_hrx_gdn_panel_mul_mat(ggml_backend_hrx_context * ctx, ggml_hrx_kernel * kernel, const ggml_tensor * node,
                              const ggml_tensor * taps, const ggml_tensor * edges, const ggml_tensor * dst);

bool ggml_hrx_supports_mul_mat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_mul_mat(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// K split of a quantized matvec with few columns. False when the node does not take ggml_mul_mat_vec_xs.
bool ggml_hrx_mul_mat_vec_split_plan(const ggml_hrx_device_context * dev, const ggml_tensor * node,
                                     int64_t * chunk, int64_t * n_split);
// Same split dispatches, with F32 scale and SILU in the reduce writing dst.
bool ggml_hrx_mul_mat_vec_split_silu(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const ggml_tensor * dst,
                                     int64_t chunk, int64_t n_split, const int64_t ds[GGML_MAX_DIMS], int64_t scale_bits);
int  ggml_hrx_fuse_mtp_input(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_mul_mat_hc_q8_pair(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// RMS norm of heads of 256, its weight, the rotation of 64 values and, for K, the cache store.
struct ggml_hrx_qsa_norm_rotate {
    const ggml_tensor * src;
    const ggml_tensor * weight;
    const ggml_tensor * pos;
    const ggml_tensor * ids;
    const ggml_tensor * dst;
    const ggml_tensor * rope;
    int64_t heads, tokens, s1, s2; // strides of src in values
    int cache; // 0: dst is the rotated tensor, 1: the K cache, 2: both
    int last;
    std::array<int64_t, 11> params; // eps, the rope floats as bits, the position sections
};
bool ggml_hrx_qsa_norm_rotate_match(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, ggml_hrx_qsa_norm_rotate & mt);
bool ggml_hrx_qsa_proj_on(const ggml_backend_hrx_context * ctx);
ggml_hrx_kernel * ggml_hrx_qsa_proj_out_kernel(ggml_backend_hrx_context * ctx, bool tiled = false);
// A strip of the sparse attention that applies the output gate itself: its rows go to rows first.. of the shared stage.
struct ggml_hrx_fa_gate {
    ggml_tensor gate  = {};
    int64_t     first = 0;
    int64_t     total = 0;
    bool        done  = false;
};
ggml_hrx_fa_gate * ggml_hrx_fa_gate_find(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
void ggml_hrx_attn_gate_mark(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::unordered_map<const ggml_tensor *, ggml_hrx_fa_gate> & strips);
const ggml_tensor * ggml_hrx_attn_out_stage(ggml_backend_hrx_context * ctx, int64_t tokens);

// The packed V of a layer stays valid between its attention strips: an attention node reuses it, a V append writes its rows into it.
bool ggml_hrx_v_keep(const ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// F16 rows of the attention input in ctx->proj_stage. The HC step that makes the input writes them when ggml_hrx_proj_wanted.
static const int64_t GGML_HRX_QSA_PROJ_PITCH = 2048 + 32;
const ggml_tensor * ggml_hrx_qsa_proj_whole(const ggml_tensor * x);
bool ggml_hrx_proj_wanted(const ggml_backend_hrx_context * ctx, const ggml_tensor * input);
// The HC step does not write the F32 rows of input, because each reader takes the F16 copy.
bool ggml_hrx_f16_only(const ggml_backend_hrx_context * ctx, const ggml_tensor * input);
// The F16 copy that the fusion at node i reads and not its F32 input, or nullptr.
const ggml_tensor * ggml_hrx_router_copy(const ggml_cgraph * g, int i);
const ggml_tensor * ggml_hrx_q8_pair32_copy(const ggml_cgraph * g, int i);
const ggml_tensor * ggml_hrx_moe_glu_copy(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i);
// The product mm, or the V append that starts with it, reads the rows in ctx->proj_stage.
bool ggml_hrx_reads_proj_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * mm, bool append);
int  ggml_hrx_fuse_qsa_proj(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_qsa_norm_rotate(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_qsa_v_append(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
void ggml_hrx_qsa_expand_alloc_deps(const ggml_hrx_device_context * dev, ggml_cgraph * g, ggml_backend_graph_optimize_params * params);
int  ggml_hrx_fuse_qsa_expand_scores(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_qsa_index_score(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_mul_mat_q8_pair32(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_shexp_glu(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_mul_mat_vec_group(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// graph_optimize: moves the MUL_MATs that ggml_hrx_fuse_mul_mat_vec_group can run together next to each other.
void ggml_hrx_mul_mat_group_order(const ggml_hrx_device_context * dev, ggml_cgraph * cgraph);
void ggml_hrx_flash_attn_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
bool ggml_hrx_supports_mul_mat_id(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_mul_mat_id(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// ops/moe-router.cpp: SOFT_MAX, descending ARGSORT with its top-k view, GET_ROWS, SUM_ROWS, CLAMP and DIV of the MoE router as one dispatch.
void ggml_hrx_moe_router_alloc_deps(ggml_cgraph * g, ggml_backend_graph_optimize_params * params);
int  ggml_hrx_fuse_moe_router(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// ops/mul-mat-id.cpp: merged gate/up MUL_MAT_ID, expert scale, SITU activation and down MUL_MAT_ID.
void ggml_hrx_moe_swiglu_alloc_deps(ggml_backend_hrx_context * ctx, ggml_cgraph * g, ggml_backend_graph_optimize_params * params);
int  ggml_hrx_fuse_moe_glu(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

// ops/npu.cpp: a part of large Q8_0 MUL_MATs runs as an int8 GEMM on an XDNA NPU in the same device group.
// The NPU result reaches the node output before the first dispatch that uses it.
struct ggml_hrx_npu * ggml_hrx_npu_create(ggml_hrx_device_context * dev, hrx_device_t npu_device);
void ggml_hrx_npu_free(struct ggml_hrx_npu * npu);
// Drops the NPU weights derived from tensors in this buffer. Call it before the buffer is freed.
void ggml_hrx_npu_forget(struct ggml_hrx_npu * npu, hrx_buffer_t buffer);
// graph_optimize: moves the MUL_MATs that can overlap with later nodes on the NPU next to their inputs.
void ggml_hrx_npu_graph_order(const ggml_hrx_device_context * dev, ggml_cgraph * cgraph);
// Plans the NPU work of cgraph. Returns true if a node uses the NPU.
bool ggml_hrx_npu_plan(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph);
// Runs node i if the plan gives it to the NPU. Returns false if the node is not planned for the NPU.
bool ggml_hrx_npu_run(ggml_backend_hrx_context * ctx, int i, bool * ok);
// Before a dispatch with these bindings: completes the NPU results that they overlap.
bool ggml_hrx_npu_gate(ggml_backend_hrx_context * ctx, const ggml_cgraph * graph, int i, bool * ok);
bool ggml_hrx_npu_sync(ggml_backend_hrx_context * ctx, const std::vector<hrx_buffer_ref_t> & refs);
// Completes all NPU results in flight.
bool ggml_hrx_npu_finish(ggml_backend_hrx_context * ctx);
void ggml_hrx_npu_state_free(struct ggml_hrx_npu_state * st);
// While a graph is recorded: the NPU work goes into a list of HRX graphs and NPU actions. Launch it before the last graph.
void                         ggml_hrx_npu_record_begin(ggml_backend_hrx_context * ctx);
struct ggml_hrx_npu_replay * ggml_hrx_npu_record_end(ggml_backend_hrx_context * ctx);
bool                         ggml_hrx_npu_replay_launch(ggml_backend_hrx_context * ctx, struct ggml_hrx_npu_replay * r);
void                         ggml_hrx_npu_replay_free(struct ggml_hrx_npu_replay * r);

bool ggml_hrx_supports_flash_attn_ext(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_flash_attn_ext(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// True when the WMMA split path with more than one split will run for this node.
bool ggml_hrx_flash_attn_ext_gate_ok(const ggml_hrx_device_context * dev, const ggml_tensor * node);
// Runs the node with its reduce epilogue applying the gate and writing out instead of node.
bool ggml_hrx_flash_attn_ext_run_gated(ggml_backend_hrx_context * ctx, const ggml_tensor * node,
                                       const ggml_tensor * gate, const ggml_tensor * out);
int  ggml_hrx_fuse_flash_attn_bias_sub(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
int  ggml_hrx_fuse_flash_attn_bias_mm(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);
// ops/gated-update.cpp: x - tanh(Wf z) * x + tanh(Wg z) * m with z = Wd [rms_norm(x); rms_norm(m)].
int  ggml_hrx_fuse_gated_update(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

// Fusions. Each tries the nodes that start at index i. On a match it returns the index of the last node of the range.
// With absorbed != nullptr it only matches and adds the earlier nodes that it computes itself (they have no other
// readers and do not run). Else it runs the range and sets ctx->dispatch_writes to all tensors that it writes.
// A fusion without absorbed nodes can return -1 in the run (its nodes then run one by one). A failed dispatch after a
// match is fatal (GGML_ABORT). ops/fuse.cpp holds the list.
typedef int (*ggml_hrx_fuse_fn)(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, std::vector<int> * absorbed);

// Matches the fusions of cgraph. Call it before ggml_hrx_autofuse_plan.
void ggml_hrx_fuse_plan(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph);
// The nodes of the planned graph can change after this.
void ggml_hrx_fuse_plan_end(ggml_backend_hrx_context * ctx);
// A node index after which nothing reads t or a view of t. It is the end of the graph if the graph is not the planned one.
int ggml_hrx_last_ref(const ggml_backend_hrx_context * ctx, const ggml_cgraph * g, const ggml_tensor * t);
// If a fusion starts at node i, runs it and returns its last node. name is the label for the op profiler.
int  ggml_hrx_fuse(ggml_backend_hrx_context * ctx, const ggml_cgraph * cgraph, int i, const char ** name);
constexpr int GGML_HRX_HC_READ_BF16  = 1;
constexpr int GGML_HRX_HC_WRITE_BF16 = 2;
int ggml_hrx_hc_streams(const ggml_backend_hrx_context * ctx, int i);
// The HC step at node i runs its combine and its down product as one kernel (ggml_hc_combine_pair). The other flags are the layouts.
constexpr int GGML_HRX_HC_JOIN         = 1;
constexpr int GGML_HRX_HC_RES_TILED    = 2;
constexpr int GGML_HRX_HC_Y_TILED      = 4;
constexpr int GGML_HRX_HC_SHARED_TILED = 8;
int ggml_hrx_hc_join(const ggml_backend_hrx_context * ctx, int i);
// The product of which that kernel reads the output (for a MoE layer the output of the shared expert), or nullptr if the step cannot join.
const ggml_tensor * ggml_hrx_hc_join_input(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, bool & shared);
// The product node writes its output as F16 tiles to ggml_hrx_hc_tiles and not as F32 rows.
bool ggml_hrx_hc_tiles_wanted(const ggml_backend_hrx_context * ctx, const ggml_tensor * node);
const ggml_tensor * ggml_hrx_hc_tiles(ggml_backend_hrx_context * ctx, int64_t tokens);
ggml_hrx_kernel * ggml_hrx_hc_tiles_kernel(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
ggml_tensor * ggml_hrx_f16_copy(const ggml_cgraph * g, int i, const ggml_tensor * input, bool allocated);
int  ggml_hrx_fuse_router_gate(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, std::vector<int> * absorbed);
bool ggml_hrx_moe_deferred(const ggml_backend_hrx_context * ctx, int i);
const ggml_tensor * ggml_hrx_moe_glu_sum(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i);
const ggml_tensor * ggml_hrx_hc_shared_moe(const ggml_cgraph * g, int i);
bool ggml_hrx_gdn_packed(const ggml_backend_hrx_context * ctx, int i);
bool ggml_hrx_gdn_can_pack(ggml_backend_hrx_context * ctx, const ggml_cgraph * g, int i, const ggml_tensor * panel);
// True if a later fusion computes node i. Then node i does not run.
bool ggml_hrx_fuse_absorbed(const ggml_backend_hrx_context * ctx, int i);
// True while the plan is built if no fusion has claimed node i yet.
bool ggml_hrx_fuse_node_free(const ggml_backend_hrx_context * ctx, int i);
// The first node from i on that a fusion runs or absorbs.
int  ggml_hrx_fuse_next(const ggml_backend_hrx_context * ctx, int i);
void ggml_hrx_fuse_free(struct ggml_hrx_fusion_plan * plan);

// Helpers for the fusions. A use count of -1 means unknown.
int32_t ggml_hrx_use_count(const ggml_cgraph * g, const ggml_tensor * t);
bool    ggml_hrx_only_used_by(const ggml_cgraph * g, const ggml_tensor * t, int n_uses); // n_uses reads and no output flag
int     ggml_hrx_next_node(const ggml_cgraph * g, int i);                                // next node that runs, or -1
int     ggml_hrx_node_index(const ggml_cgraph * g, const ggml_tensor * t, int last, int max_dist); // index of t in (last - max_dist, last], or -1
bool    ggml_hrx_overlap(const ggml_tensor * a, const ggml_tensor * b);
