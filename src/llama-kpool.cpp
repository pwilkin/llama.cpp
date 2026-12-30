#include "llama-kpool.h"

#include "llama-impl.h"
#include "llama-batch.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <type_traits>

//
// llama_kpool
//

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_kpool::layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_kpool::llama_kpool(const llama_kv_cache & kv, uint32_t kpool, bool by_order) : kv(kv), kpool(kpool), by_order(by_order) {
    GGML_ASSERT(kpool > 0);
}

llama_kpool::~llama_kpool() = default;

const llama_kpool::layout & llama_kpool::layout_get() const {
    GGML_ASSERT(lay != nullptr);

    return *lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and stale tells us it happened.
const llama_kpool::layout & llama_kpool::layout_update() {
    if (!lay) {
        lay = std::make_unique<layout>();
    }

    const uint32_t n_stream_kv = kv.get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay->n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay->seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = layout::seq();
            continue;
        }

        const auto & cells = kv.get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : kv.get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale_from = stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale_from > sq.pos_min;
        if (keep) {
            if (stale_from != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale_from, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale_from == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale_from, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay->n_pool_real += (uint32_t) sq.pools.size();
    }

    return *lay;
}

uint32_t llama_kpool::n_max() const {
    const uint64_t n_pool_stream = kv.get_size() / kpool;
    GGML_ASSERT(n_pool_stream * kv.get_n_seq_max() <= UINT32_MAX - 64);

    return (uint32_t) (n_pool_stream * (shared ? kv.get_n_seq_max() : kv.get_n_stream()));
}

bool llama_kpool::shared_update(const std::vector<llama_ubatch> & ubatches) {
    // only a unified cache shares cells between sequences
    if (shared || kv.get_n_stream() != 1) {
        return false;
    }

    const auto & cells = kv.get_cells(0);

    std::array<uint32_t, LLAMA_MAX_SEQ> n_cells;
    uint64_t n_cells_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        n_cells[s] = (uint32_t) cells.seq_pos_get(s).size();
        n_cells_all += n_cells[s];
    }

    bool any_shared = n_cells_all > cells.get_used();
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                n_cells[ubatch.seq_id[i][k]]++;
            }
            any_shared = any_shared || ubatch.n_seq_id[i] > 1;
        }
    }

    // without shared cells the pools cannot pass the bound, a batch that does not fit fails in prepare
    if (!any_shared) {
        return false;
    }

    uint64_t n_pool = 0;
    for (const uint32_t n : n_cells) {
        n_pool += n / kpool;
    }

    if (n_pool <= n_max()) {
        return false;
    }

    const uint32_t n_pool_max = n_max();

    shared        = true;
    reserve_stale = true;

    LLAMA_LOG_INFO("%s: sequences share cells, the graph reserve grows from %u to %u pools\n", __func__, n_pool_max, n_max());

    return true;
}


// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_kpool::stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    stale[seq_id] = std::min(stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_kpool::stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= kv.seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_kpool::can_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    if (seq_id < 0 || p1 < 0 || p0 <= kv.seq_pos_min(seq_id)) {
        return true;
    }

    const auto & cells = kv.get_cells(seq_id);
    const auto & sp    = cells.seq_pos_get(seq_id);

    return std::none_of(sp.lower_bound(std::make_pair(p1, uint32_t(0))), sp.end(),
            [&](const std::pair<llama_pos, uint32_t> & e) { return cells.seq_count(e.second) > 1; });
}

//
// llama_kpool_context
//

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_kpool_context::state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

llama_kpool_context::llama_kpool_context(llama_kpool * pools) : pools(pools) {
    pools->layout_update();

    st = std::make_unique<state>();
    st->n_pool_real = std::max(pools->layout_get().n_pool_real, pools->n_max());
    st->n_pool_ub   = st->n_pool_real;
    st->n_new       = st->n_pool_real;
    st->n_new_g     = std::max(st->n_new, 1u);

    i_st = 0;
}

llama_kpool_context::llama_kpool_context(llama_kpool * pools, const slot_info_vec_t & sinfos) :
    pools(pools),
    sinfos(pools->get_by_order() ? sinfos : slot_info_vec_t()),
    // Sequence edits force the touched positions to re-pool.
    stale_batch(pools->stale_get()) {}

llama_kpool_context::~llama_kpool_context() = default;

void llama_kpool_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0) {
        pools->stale_clear();
    }

    ++i_cur;
}

// Extend the pool layout with the cells of the ubatch, then pick what it must re-pool.
void llama_kpool_context::apply(const llama_ubatch & ubatch) {
    pools->layout_update();
    if (!st) {
        st = std::make_unique<state>();
    }
    build_state(ubatch);
    i_st = i_cur;
}

llama_kpool_context::access::access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key, hy_v4_flash: value | gate), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_kpool_context::access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_kpool_context::access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_kpool_context::access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_kpool_context::access llama_kpool_context::get_access(ggml_context * ctx, int32_t il, int64_t n_embd) const {
    return access(ctx, pools->get_kv().get_k_storage(il), n_embd);
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_kpool_context::build_state(const llama_ubatch & ubatch) {
    const auto & lay = pools->layout_get();
    auto & st = *this->st;

    const auto &   kv      = pools->get_kv();
    const uint32_t kv_size = kv.get_size();
    const uint32_t kpool   = pools->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*kv.get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            stale_batch[s] : llama_kpool::POS_CLEAN;
        if (stale_from == llama_kpool::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = pools->get_by_order();
    const auto *   sinfo = by_order ? &sinfos[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = pools->n_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_kpool_context::state & llama_kpool_context::cur() const {
    GGML_ASSERT(st != nullptr && i_st == i_cur && "k-pool state read before apply()");

    return *st;
}

uint32_t llama_kpool_context::get_n_pool() const {
    return kpool_pad(cur().n_pool_ub);
}

uint32_t llama_kpool_context::get_n_new() const {
    return cur().n_new_g;
}

void llama_kpool_context::set_input(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, uint32_t n_kv, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = pools->get_kpool();

    const auto & st  = cur();
    const auto & lay = pools->layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = pools->get_by_order();

    // the tail is either the whole pool the token is in, or only what is not a complete pool yet
    const bool own_pool = tail_idxs->ne[0] == (int64_t) kpool;

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT((own_pool && by_order) || tail_idxs->ne[0] == (int64_t) kpool - 1);
    GGML_ASSERT(tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == (int64_t) n_new_g || new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = pools->get_kv().get_size();
    const uint32_t n_stream_kv = pools->get_kv().get_n_stream();

    auto gcell = [&](const llama_kpool::layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    GGML_ASSERT(sel_mask == nullptr || !own_pool);

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + new_pool_pos->ne[0], 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!is_rep.empty()) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the position of its first member, the M-RoPE planes are t, y, x, t
                    npos[i_new] = sq.cells[j].first;
                    if (new_pool_pos->ne[0] > (int64_t) n_new_g) {
                        const uint32_t c = sq.cells[j].second;
                        const auto &   e = pools->get_kv().get_cells(s).ext_get(c);
                        npos[1*n_new_g + i_new] = e.y;
                        npos[2*n_new_g + i_new] = e.x;
                        npos[3*n_new_g + i_new] = sq.cells[j].first;
                    }
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) gcell(sq, rep);
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_cells && is_rep[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + (own_pool ? 0 : 1))/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    const uint32_t n_tail_max = (uint32_t) tail_idxs->ne[0];

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (own_pool ? (uint32_t) (rank[i] % kpool) + 1 : (uint32_t) ((rank[i] + 1) % kpool)) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < n_tail_max; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*n_tail_max + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
