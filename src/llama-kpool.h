#pragma once

#include "llama-kv-cache.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

//
// llama_kpool
//

// The pools of a pooled indexer: groups of kpool cells of a sequence, scored as one key.
// The indexer cache holds the per-token rows and, in the row of the last member of each pool, its pooled key.
// The owner of the indexer cache reports every sequence edit, so that only the touched pools are built again.

class llama_kpool {
public:
    // by_order: pools are kpool consecutive cells in sequence order instead of kpool consecutive positions
    llama_kpool(const llama_kv_cache & kv, uint32_t kpool, bool by_order);

    // Defined out of line because layout is incomplete here.
    ~llama_kpool();

    const llama_kv_cache & get_kv() const { return kv; }

    uint32_t get_kpool()    const { return kpool; }
    bool     get_by_order() const { return by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see stale.
    struct layout;

    const layout & layout_update();
    const layout & layout_get() const;

    // Most pools the layout can hold, the graph reserve is made for it.
    // A stream of N cells gives N / kpool pools while each cell has one sequence. Sequences that share cells
    // (seq_cp in a unified cache, tokens of several sequences) each list the shared pools: then it is per sequence.
    uint32_t n_max() const;

    // true when the sequences pass the pool bound of unshared cells with these ubatches, n_max() grows then
    bool shared_update(const std::vector<llama_ubatch> & ubatches);

    // Set when n_max() grew: the context must reserve its worst-case graph again.
    bool get_reserve_stale() const { return reserve_stale; }
    void reserve_done() { reserve_stale = false; }

    // The pooled keys persist in the indexer cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & stale_get() const { return stale; }
    void stale_clear() { stale.fill(POS_CLEAN); }

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void stale_set(llama_seq_id seq_id, llama_pos p0);

    // Sequences that share a cell share the pooled key in its row, so they must group it alike.
    // Removing cells from the middle of a sequence regroups the ones after them: false if one of these is shared.
    bool can_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;

    // the position an edit at p0 stales the sequence from, to be read before the edit
    llama_pos stale_pos(llama_seq_id seq_id, llama_pos p0) const;

private:
    const llama_kv_cache & kv;

    const uint32_t kpool;
    const bool     by_order;

    // unique_ptr because layout is incomplete here
    std::unique_ptr<layout> lay;

    stale_pos_t stale = stale_pos_clean();

    bool shared        = false; // n_max() is per sequence
    bool reserve_stale = false;
};

// The pools of one batch, owned by the memory context of the batch.
class llama_kpool_context {
public:
    class access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;

    private:
        friend class llama_kpool_context;

        access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd);

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for a full-cache context, sized for the graph reserve
    explicit llama_kpool_context(llama_kpool * pools);

    // used for a batch processing context, sinfos are the slots of the ubatches in the indexer cache
    llama_kpool_context(llama_kpool * pools, const slot_info_vec_t & sinfos);

    // Defined out of line because state is incomplete here.
    ~llama_kpool_context();

    // the cursor over the ubatches, apply() is called after the ubatch has its cells
    void next();
    void apply(const llama_ubatch & ubatch);

    // Complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_pool() const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_new () const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.

    access get_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;

    // n_kv: the cells the graph sees, padding and absent cells get this index
    // tail_idxs (I32 [kpool - 1, n_tokens] or [kpool, n_tokens]): the members of the incomplete pool that ends at the token,
    // or the members of the pool the token is in up to the token, then a token does not see its own pool as a complete one
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [n_new] or [4*n_new], can be null): position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                   ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                   const llama_ubatch * ubatch, uint32_t n_kv, ggml_tensor * new_pool_pos = nullptr) const;

private:
    llama_kpool * pools;

    // the indexer cells of each ubatch, kept for pools in cache order: token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos[u], and several cells can share a position
    const slot_info_vec_t sinfos;

    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct state;
    void build_state(const llama_ubatch & ubatch);
    const state & cur() const;

    // unique_ptr because state is incomplete here.
    std::unique_ptr<state> st;

    // The ubatch st was built for, guards against reads before apply.
    size_t i_st = SIZE_MAX;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_kpool::stale_pos_t stale_batch = llama_kpool::stale_pos_clean();
};
