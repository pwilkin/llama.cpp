#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

// The HRX bitmap uses one bit per key. A CPU flash attention op would read the words as key IDs.
int main() {
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name("HRX0");
    if (!dev) {
        return 77;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(backend);
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    constexpr int dim = 256, heads = 16, queries = 129, keys = 4096;
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, heads, queries);
    auto * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, dim, 2, keys);
    auto * v = ggml_dup_tensor(ctx.get(), k);
    auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, keys, queries);
    auto * bits = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, keys / 32, queries);
    auto transpose = [&](ggml_tensor * t) { return ggml_permute(ctx.get(), t, 0, 2, 1, 3); };
    auto * out = ggml_flash_attn_ext(ctx.get(), transpose(q), transpose(k), transpose(v), mask, 1.0f / 16, 0, 0);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    out->src[6] = bits;
    out->op_params[GGML_FLASH_ATTN_EXT_HRX_QSA_PARAM] = GGML_FLASH_ATTN_EXT_HRX_QSA_BITMAP_MARKER;
    if (!ggml_backend_dev_supports_op(dev, out)) {
        return 77;
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    GGML_ASSERT(buf);
    ggml_backend_buffer_clear(buf.get(), 0);

    // With zero scores, attention returns the mean of the selected values. The last quad has only one query.
    std::vector<uint32_t> bitmap(ggml_nelements(bits));
    std::vector<ggml_fp16_t> values(ggml_nelements(v));
    std::vector<float> expected(queries);
    for (int j = 0; j < keys; ++j) {
        const int value = j % 97 - 48;
        for (int d = 0; d < 2 * dim; ++d) {
            values[j * 2 * dim + d] = ggml_fp32_to_fp16(float(value));
        }
        for (int t = 0; t < queries; ++t) {
            // Three chunks, one late key, half a chunk and an empty row.
            if ((t % 4 == 0 && j < 48) || (t % 4 == 1 && j == keys - 5) || (t % 4 == 2 && j < 16 && j % 2)) {
                bitmap[(t * keys + j) / 32] |= 1u << (j % 32);
                expected[t] += value;
            }
        }
    }
    ggml_backend_tensor_set(bits, bitmap.data(), 0, ggml_nbytes(bits));
    ggml_backend_tensor_set(v, values.data(), 0, ggml_nbytes(v));
    GGML_ASSERT(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    for (int t = 0; t < queries; ++t) {
        const float mean = expected[t] / (t % 4 == 0 ? 48 : t % 4 == 2 ? 8 : 1);
        for (int i = 0; i < heads * dim; ++i) {
            const float actual = result[t * heads * dim + i];
            if (!std::isfinite(actual) || std::abs(actual - mean) > 1e-5f) {
                std::fprintf(stderr, "query %d element %d expected %g got %g\n", t, i, mean, actual);
                return 1;
            }
        }
    }
    return 0;
}
