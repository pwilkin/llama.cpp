#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#    include <fcntl.h>
#    include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        const int64_t age    = clock[il] - last_use[key];
        const float   factor = optane ? std::exp2(-age / (slow_decay ? 512.0f : 256.0f)) : decay(age);
        crf[key]             = std::fma(crf[key], factor, 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    bool                                     optane          = false;
    bool                                     slow_decay      = false;
    const moe_cache_lru *                    device_cache    = nullptr;
    bool                                     track_evictions = false;
    std::vector<std::pair<int32_t, int32_t>> evictions;

    int32_t victim(int32_t il) const {
        if (device_cache && n_filled == n_slots) {
            // Prefer a duplicate that is likely to stay hot on the GPU.
            const auto & dev = *device_cache;
            for (int c = n_class - 1; c >= 3; --c) {
                for (int s = dev.tail[c]; s >= 0; s = dev.prev[s]) {
                    const int key = dev.key_of[s];
                    const int h   = slot_map[key_layer(key)][key_expert(key)];
                    if (h < n_slots && !is_selected(il, key)) {
                        return h;
                    }
                }
            }
        }
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (track_evictions && key_of[s] >= 0) {
                evictions.emplace_back(key_of[s], s);
            }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

template <typename F>
static void llama_moe_cache_for_each_fill_run(const std::vector<moe_cache_lru::fill> & fills, F && fn) {
    for (size_t i = 0; i < fills.size();) {
        size_t n = 1;
        while (i + n < fills.size() &&
                fills[i + n].expert == fills[i].expert + (int32_t) n &&
                fills[i + n].slot == fills[i].slot + (int32_t) n) {
            n++;
        }
        fn(fills[i], n);
        i += n;
    }
}

template <typename F>
static void llama_moe_cache_for_each_host_fill_run(const std::vector<moe_cache_lru::fill> & fills,
                                                   const std::vector<uint8_t> &             host_miss,
                                                   const int32_t *                          host_slots,
                                                   bool                                     select_miss,
                                                   bool                                     padded,
                                                   F &&                                     fn) {
    GGML_ASSERT(fills.size() == host_miss.size());
    for (size_t i = 0; i < fills.size();) {
        if ((host_miss[i] != 0) != select_miss) {
            i++;
            continue;
        }
        const int32_t host_slot = host_slots[fills[i].expert];
        size_t n = 1;
        while (!padded && i + n < fills.size() && (host_miss[i + n] != 0) == select_miss &&
               fills[i + n].expert == fills[i].expert + (int32_t) n &&
               fills[i + n].slot == fills[i].slot + (int32_t) n &&
               host_slots[fills[i + n].expert] == host_slot + (int32_t) n) {
            n++;
        }
        fn(fills[i], host_slot, n);
        i += n;
    }
}

struct moe_cache_io_task {
    const llama_file * file;
    void * data;
    size_t size;
    size_t offset;
};

struct moe_cache_io_pool {
    explicit moe_cache_io_pool(size_t n_threads) {
        threads.reserve(n_threads);
        try {
            for (size_t i = 0; i < n_threads; ++i) {
                threads.emplace_back([this] { worker(); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~moe_cache_io_pool() {
        shutdown();
    }

    void run(std::vector<moe_cache_io_task> & batch) {
        if (batch.empty()) {
            return;
        }
        if (batch.size() == 1) {
            const moe_cache_io_task & task = batch[0];
            task.file->read_at(task.data, task.size, task.offset);
            batch.clear();
            return;
        }

        std::unique_lock<std::mutex> lock(mutex);
        GGML_ASSERT(tasks.empty() && pending == 0);
        tasks.swap(batch);
        next = 0;
        pending = tasks.size();
        error = nullptr;
        cv_work.notify_all();
        cv_done.wait(lock, [this] { return pending == 0; });
        tasks.clear();
        tasks.swap(batch);
        if (error != nullptr) {
            std::rethrow_exception(error);
        }
    }

private:
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread & thread : threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

    void worker() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            cv_work.wait(lock, [this] { return stop || next < tasks.size(); });
            if (stop) {
                return;
            }
            const moe_cache_io_task task = tasks[next++];
            lock.unlock();

            std::exception_ptr task_error;
            try {
                task.file->read_at(task.data, task.size, task.offset);
            } catch (...) {
                task_error = std::current_exception();
            }

            lock.lock();
            if (task_error != nullptr && error == nullptr) {
                error = task_error;
            }
            if (--pending == 0) {
                cv_done.notify_one();
            }
        }
    }

    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    std::vector<moe_cache_io_task> tasks;
    size_t next = 0;
    size_t pending = 0;
    std::exception_ptr error;
    bool stop = false;
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// Include the file offset within the first page so an aligned direct read can land in a slot.
static size_t padded_pitch(size_t size) {
    return GGML_PAD(size + 4095, 4096);
}

// reads host experts from the mmap'd model files with uncached I/O into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
        uint8_t       * host_dst = nullptr; // optional persistent host copy
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 1ull * 1024 * 1024;  // per read
    static constexpr int32_t n_slots   = 16 * n_threads;      // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        uint8_t       * host_dst;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O
    bool                                      inplace = false;

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__)
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__)
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    bool can_read(const ggml_tensor * t) const {
        return t->data != nullptr && find((const uint8_t *) t->data, ggml_nbytes(t)) != nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            if (res && p.host_dst != nullptr && p.host_dst != p.buf + p.skew) {
                memcpy(p.host_dst, p.buf + p.skew, p.n);
            }
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t             backend,
                const std::vector<range> & ranges,
                ggml_backend_t             original = nullptr,
                bool                       prompt   = false) {
        const auto it = stages.find(original ? original : backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                if (r.host_dst != nullptr) {
                    memcpy(r.host_dst, r.src, r.size);
                }
                if (r.dst) {
                    ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                }
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                if (r.host_dst != nullptr) {
                    memcpy(r.host_dst, r.src, r.size);
                }
                if (r.dst) {
                    ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                }
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t limit  = inplace && original && r.host_dst && r.dst ? 128 * 1024 : slot_size;
                GGML_ASSERT(limit > skew);
                const size_t n      = std::min(r.size - done, limit - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done,
                    r.host_dst != nullptr ? r.host_dst + done : nullptr, skew, n });
                done += n;
            }
        }
        // Prompt bank fills have their own pinned pages. Publish them before waiting on staging events.
        size_t fixed = 0;
        if (prompt && inplace && strcmp(ggml_backend_name(backend), "ROCm0") == 0) {
            auto end = std::stable_partition(pieces.begin(), pieces.end(), [](const piece & p) {
                return p.dst && p.host_dst && p.align == 4096 && (uintptr_t) p.host_dst % 4096 == p.skew;
            });
            fixed    = end - pieces.begin();
            for (size_t j = 0; j < fixed; ++j) {
                piece & p = pieces[j];
                p.buf     = p.host_dst - p.skew;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = fixed;
            n_taken = 0;
        }
        if (fixed) {
            cv_work.notify_all();
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        const bool   reuse = inplace && strcmp(ggml_backend_name(backend), "ROCm0") == 0;
        const size_t group = reuse ? 16 : 1;
        GGML_ASSERT(group <= st.slots.size());
        bool   pending = false;
        size_t n_disp  = fixed;
        for (size_t i = 0; i < pieces.size(); ++i) {
            const size_t j = i < fixed ? 0 : i - fixed;
            while (ok && n_disp < pieces.size() && n_disp - fixed < j - j % group + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp - fixed) % st.slots.size()];
                if (i < fixed && s.busy) {
                    break;
                }
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                piece & p = pieces[n_disp];
                if (inplace && p.host_dst && p.align == 4096 && (uintptr_t) p.host_dst % 4096 == p.skew) {
                    p.buf = p.host_dst - p.skew;
                } else {
                    p.buf = s.data;
                }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            const uint8_t * data = p.buf != nullptr && state[i] == 1 ? p.buf + p.skew : p.src;
            if (p.host_dst != nullptr && data == p.src) {
                memcpy(p.host_dst, data, p.n);
            }
            const bool direct = p.buf != nullptr && state[i] == 1;
            const bool bank   = reuse && p.host_dst && p.dst;
            if (p.dst) {
                // The next route read fences uploads from the persistent bank.
                ggml_backend_tensor_set_async(backend, p.dst, bank ? p.host_dst : data, p.dst_offs, p.n);
            }
            if (direct) {
                pending |= p.dst && !bank;
                bytes += p.n;
            }
            // Slots are always dispatched in order. Wait on the first slot before recycling the group.
            if (pending && ((j + 1) % group == 0 || i + 1 == pieces.size())) {
                slot & s = st.slots[(st.next + j - j % group) % st.slots.size()];
                GGML_ASSERT(!s.busy);
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                pending = false;
            }
        }

        st.next = (st.next + n_disp - fixed) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    const bool           optane                 = getenv("LLAMA_DSV41_OPTANE") != nullptr;
    ggml_backend_sched_t sched                  = nullptr;
    int                  prompt_layer           = -1;
    int                  prompt_freq[384]       = {};
    uint8_t              seed_needed[37][384]   = {};
    int                  pending_seed_tensors   = 0;
    int                  prefill_usage[37][384] = {};
    int                  next_prefill           = 0;

    uint8_t * host_slot_data(const ggml_tensor * bank, const ggml_tensor * weights, int e, int s) const {
        GGML_ASSERT(s >= 0);
        const size_t n = weights->nb[2];
        if (!optane) {
            return (uint8_t *) bank->data + s * n;
        }
        uintptr_t base = GGML_PAD((uintptr_t) bank->data, 4096);
        size_t    skew = ((uintptr_t) weights->data + e * n) % 4096;
        auto *    addr = (uint8_t *) base + padded_pitch(n) * s + skew;
        GGML_ASSERT(addr + n <= (uint8_t *) bank->data + ggml_nbytes(bank));
        return addr;
    }

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        ggml_backend_buffer_type_t host_buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        ggml_context_ptr host_ctx;
        ggml_backend_buffer_ptr host_buf;
        size_t host_buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        std::vector<ggml_tensor *> host_banks;
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        int32_t n_host_slots = 0;
        bool file_backed = false;
        moe_cache_lru lru;
        moe_cache_lru host_lru;

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        std::vector<const llama_moe_cache_source *> sources;
        std::vector<int32_t> host_slot_map;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    struct host_stats {
        size_t hits             = 0;
        size_t misses           = 0;
        size_t reads            = 0;
        size_t fallback_experts = 0;
        size_t bytes            = 0;
    };

    static constexpr int64_t max_batch = 32;
    static constexpr size_t n_io_threads = 6;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    host_stats stats_host;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    ggml_backend_buffer_ptr            route_buffer;
    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    std::vector<moe_cache_lru::fill> host_fills;
    std::vector<int32_t> host_ids;
    std::vector<uint8_t> host_miss;
    std::vector<moe_cache_io_task> io_tasks;
    std::unique_ptr<moe_cache_io_pool> io_pool;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        if (optane && (model.arch != LLM_ARCH_DEEPSEEK41 || model.hparams.n_layer() != 40 ||
                       model.hparams.n_embd != 5120 || n_expert_used != 6 ||
                       !model.moe_cache_host_size() || cpu_share != 0)) {
            throw std::runtime_error(
                "Optane preset requires DeepSeek-V4.1-Flash-1214 and a dedicated host expert cache");
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend   = backends[i];
                d.buft      = bufts[i];
                d.host_buft = model.no_host() ? nullptr : ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends[i]));
                if (d.host_buft == nullptr) {
                    d.host_buft = ggml_backend_cpu_buffer_type();
                }
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id          = id;
                it->ref         = experts;
                it->scale_rows  = scale_rows;
                it->file_backed = model.moe_cache_host_size() > 0;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };
        auto alloc_size_host = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].host_buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                const size_t bytes = optane ? 4096 + padded_pitch(t->nb[2]) * n_slots : t->nb[2] * n_slots;
                res += GGML_PAD(bytes, alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with a CPU share (the CPU needs the misses)
        // or Hadamard-folded experts, and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        const bool   in_graph     = !optane && n_zero == 0 && trace == nullptr && model.hdmd.rot.empty() &&
                              (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        std::vector<size_t> n_tensors(devices.size(), 0);
        std::vector<size_t> n_tensors_host_cache(devices.size(), 0);
        size_t n_tensors_host = 0;
        // Allocate the 94 GiB host budget by layout. Leave room for page padding.
        static constexpr int host_slots[] = { 6084, 1444, 449, 256, 112 };
        static constexpr int group_layers[] = { 26, 7, 2, 1, 1 };
        const bool tuned_split = optane && model.moe_cache_host_size() == (94ull << 30);
        if (optane) {
            if (groups.size() != 5 || layers.size() < 37) {
                throw std::runtime_error("Optane preset expects five expert layouts and 37 cached layers");
            }
            size_t bytes = 0;
            for (size_t i = 0; i < groups.size(); ++i) {
                auto & group = groups[i];
                const auto dev = ggml_backend_get_device(devices[group.id].backend);
                if (group.ref.size() != 3 || group.ref.front()->ne[2] != 384 ||
                    strcmp(ggml_backend_dev_name(dev), "ROCm0") != 0 ||
                    int(group.layers.size()) != group_layers[i] ||
                    std::any_of(group.layers.begin(), group.layers.end(), [](int il) { return il < 0 || il >= 37; })) {
                    throw std::runtime_error(format("unexpected Optane group %zu on %s with %zu layers, %zu tensors and %lld experts",
                            i, ggml_backend_dev_name(dev), group.layers.size(), group.ref.size(), (long long) group.ref.front()->ne[2]));
                }
                bytes += alloc_size_host(group, host_slots[i]);
            }
            if (tuned_split && bytes > model.moe_cache_host_size()) {
                throw std::runtime_error("padded expert banks exceed the host budget");
            }
        }
        for (group & g : groups) {
            const device & d = devices[g.id];
            const double  budget_fraction = d.split/split_sum*g.host_bytes/d.host_bytes;
            const int32_t n_expert        = g.ref[0]->ne[2];
            const size_t  budget          = (size_t) (size*budget_fraction);
            const size_t  budget_host     = (size_t) (model.moe_cache_host_size()*budget_fraction);
            const int32_t max_slots       = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (optane && g.n_slots < n_expert_used) {
                throw std::runtime_error("insufficient device cache for the Optane preset");
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            if (g.file_backed) {
                while (g.n_host_slots < max_slots && alloc_size_host(g, g.n_host_slots + 1) <= budget_host) {
                    g.n_host_slots++;
                }
                if (tuned_split) {
                    g.n_host_slots = host_slots[&g - groups.data()];
                }
                if (optane && (!g.n_host_slots || g.n_host_slots + g.n_slots > max_slots)) {
                    throw std::runtime_error("unsupported host and device cache split for the Optane preset");
                }
                g.lru.optane = optane;
                if (g.n_host_slots > 0) {
                    g.host_lru.init(model.layers.size(), n_expert, g.n_host_slots);
                    g.host_lru.optane     = optane;
                    g.host_lru.slow_decay = optane;
                    n_tensors_host_cache[g.id] += g.ref.size();
                }
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
            if (n_tensors_host_cache[id] > 0) {
                devices[id].host_ctx = init_ctx(n_tensors_host_cache[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            if (g.n_host_slots > 0) {
                ggml_context * ctx_host_cache = devices[g.id].host_ctx.get();
                for (const ggml_tensor * t : g.ref) {
                    ggml_tensor * bank =
                        optane ? ggml_new_tensor_1d(ctx_host_cache, GGML_TYPE_I8,
                                                    4096 + padded_pitch(t->nb[2]) * g.n_host_slots) :
                                 ggml_new_tensor_3d(ctx_host_cache, t->type, t->ne[0], t->ne[1], g.n_host_slots);
                    ggml_format_name(bank, "moe_cache.host.%zu.%s", ig, t->name);
                    g.host_banks.push_back(bank);
                }
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                if (g.n_host_slots > 0) {
                    for (const ggml_tensor * expert : l.experts) {
                        const llama_moe_cache_source * source = model.moe_cache_source(expert);
                        if (source == nullptr || source->stride != expert->nb[2]) {
                            throw std::runtime_error("failed to bind a routed expert tensor to its model file");
                        }
                        l.sources.push_back(source);
                    }
                    l.host_slot_map.assign(g.ref[0]->ne[2], g.host_lru.empty);
                    g.host_lru.slot_map[il] = l.host_slot_map.data();
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
            devices[g.id].host_buf_size += alloc_size_host(g, g.n_host_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
            if (d.host_ctx) {
#if defined(__linux__)
                // Release clean model pages after static uploads, before pinning the expert pool.
                if (optane && !no_alloc) {
                    for (const auto & mapping : model.get_mappings()) {
                        const int fd = ::open(mapping.path.c_str(), O_RDONLY | O_CLOEXEC);
                        if (fd >= 0) {
                            if (posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) != 0) {
                                LLAMA_LOG_WARN("%s: failed to release model pages\n", __func__);
                            }
                            ::close(fd);
                        }
                    }
                }
#endif
                d.host_buf = llama_memory_bufs::alloc_buf(d.host_ctx.get(), d.host_buft, no_alloc, "MoE host cache");
                if (!no_alloc) {
                    d.host_buf_size = ggml_backend_buffer_get_size(d.host_buf.get());
                }
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (!in_graph || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_layer  = layers.size();
            const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
            ggml_context * ctx = (g.dev.ctx = init_ctx(6)).get();
            g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
            g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
            g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
            g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
            g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
            g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
            for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                    { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
                ggml_format_name(t, "moe_cache.%zu.%s", ig, name);
            }
            if (!supports_in_graph(g)) {
                g.dev = {};
                continue;
            }
            device & d = devices[g.id];
            g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
            g.dev.ok  = true;
            if (no_alloc) {
                d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
            } else {
                ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
                const std::vector<float> tables = moe_cache_lru::device_tables();
                ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
            }
            ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph\n", __func__, g.layers.size(), (int) max_in_graph);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            if (d.host_buf) {
                LLAMA_LOG_INFO("%s: %10s MoE host cache size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(d.host_buft), d.host_buf_size/1024.0/1024.0);
            }
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                    if (g.n_host_slots > 0) {
                        LLAMA_LOG_INFO("%s: %2zu layers, host: %5d slots (%.1f%%)\n", __func__,
                            g.layers.size(), g.n_host_slots, 100.0*g.n_host_slots/(g.layers.size()*g.ref[0]->ne[2]));
                    }
                }
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    for (const ggml_tensor * expert : layers[il].experts) {
                        if (model.moe_cache_source(expert) == nullptr) {
                            experts.push_back(expert);
                        }
                    }
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
            if (optane) {
                const char * path = getenv("LLAMA_MOE_CACHE_PRELOAD");
                if (!reader || !path || !*path) {
                    throw std::runtime_error("Optane preset requires direct I/O and LLAMA_MOE_CACHE_PRELOAD");
                }
                reader->inplace = true;
                preload(path);
            }
        }
    }

    ggml_backend_ptr                     overlap;
    ggml_backend_event_ptr               finished;
    ggml_backend_buffer_ptr              mask_buf;
    ggml_backend_buffer_ptr              zero_pad;
    ggml_backend_ptr                     spill_queue;
    ggml_backend_event_ptr               spill_done;
    std::vector<int32_t>                 spilling;
    std::vector<moe_cache_reader::range> delayed;
    bool                                 preloaded    = false;
    static constexpr int                 phase_slots  = 380;
    bool                                 phase_ready  = false;
    bool                                 phase_live   = false;
    ggml_backend_buffer_t                saved_buffer = nullptr;
    void *                               saved_base   = nullptr;
    size_t                               saved_size   = 0;
    std::vector<void *>                  saved_banks;
    std::vector<ggml_tensor *>           phase_banks;
    moe_cache_lru                        phase_lru;
    std::vector<int32_t>                 phase_map;
    size_t                               phase_hits   = 0;
    size_t                               phase_misses = 0;

    static bool phase_layer(int il) { return il >= 28 && il <= 36 && il != 30 && il != 32; }

    void phase_build(const llm_graph_context & graph) {
        sched = graph.sched;
        phase_banks.clear();
        phase_live = false;
        if (!phase_ready || graph.ubatch.n_tokens != 1) {
            saved_banks.clear();
            return;
        }
        GGML_ASSERT(!n_zero && layers.size() >= 37 && layers[28].ig >= 0);
        const auto & grp = groups[layers[28].ig];
        GGML_ASSERT(!grp.dev.ok && grp.file_backed && grp.ref.size() == 3 && grp.ref[0]->ne[2] == 384);
        GGML_ASSERT(strcmp(ggml_backend_name(backend(28)), "ROCm0") == 0);
        // Keep these tensors live across all operations of the single-token graph.
        for (auto * ref : grp.ref) {
            auto * t = ggml_new_tensor_3d(graph.ctx0, ref->type, ref->ne[0], ref->ne[1], phase_slots + 1);
            ggml_format_name(t, "decode.bank.%zu", phase_banks.size());
            ggml_set_input(t);
            ggml_set_output(t);
            ggml_backend_sched_set_tensor_backend(graph.sched, t, backend(28));
            ggml_build_forward_expand(graph.gf, t);
            phase_banks.push_back(t);
        }
    }

    void phase_begin() {
        const auto start  = ggml_time_us();
        auto *     buffer = phase_banks.front()->buffer;
        GGML_ASSERT(buffer);
        auto *              base = ggml_backend_buffer_get_base(buffer);
        const size_t        size = ggml_backend_buffer_get_size(buffer);
        std::vector<void *> data;
        for (auto * bank : phase_banks) {
            GGML_ASSERT(bank->buffer == buffer && bank->data);
            data.push_back(bank->data);
        }
        // Inputs are reserved before graph execution. Outputs remain allocated until the end.
        if (data == saved_banks && buffer == saved_buffer && base == saved_base && size == saved_size) {
            phase_live = true;
            LLAMA_LOG_DEBUG("%s: decode scratch retained %zu slots\n", __func__, (size_t) phase_lru.n_filled);
            return;
        }
        saved_banks  = data;
        saved_buffer = buffer;
        saved_base   = base;
        saved_size   = size;
        phase_lru    = {};
        phase_lru.init(layers.size(), 384, phase_slots);
        phase_lru.optane = true;
        phase_map.assign(layers.size() * 384, phase_slots);
        for (int il = 28; il <= 36; ++il) {
            if (phase_layer(il)) {
                GGML_ASSERT(layers[il].ig == layers[28].ig);
                phase_lru.slot_map[il] = phase_map.data() + il * 384;
            }
        }
        size_t bytes = 0;
        for (auto * bank : phase_banks) {
            GGML_ASSERT(bank->buffer && bank->data && bank->buffer == phase_banks.front()->buffer);
            bytes += ggml_nbytes(bank);
            ggml_backend_tensor_memset(bank, 0, phase_slots * bank->nb[2], bank->nb[2]);
        }
        phase_live = true;
        LLAMA_LOG_DEBUG("%s: decode scratch %d slots %.2f MiB in %.2f MiB, reset %.3f ms\n", __func__, phase_slots,
                        bytes / 1048576.0, ggml_backend_buffer_get_size(phase_banks.front()->buffer) / 1048576.0,
                        (ggml_time_us() - start) / 1000.0);
    }

    void preload(const char * path) {
        const int64_t start = ggml_time_us();
        std::ifstream in(path);
        int32_t       count;
        if (!reader || !(in >> count) || count <= 0 || count > 1000000) {
            throw std::runtime_error("invalid MoE preload profile or direct reader unavailable");
        }
        size_t n_gpu = 0, n_ram = 0;
        for (int32_t i = 0; i < count; ++i) {
            int32_t il, e, prior;
            if (!(in >> il >> e >> prior) || il < 0 || (size_t) il >= layers.size() || layers[il].ig < 0 || prior < 1 ||
                prior > 128) {
                throw std::runtime_error("invalid MoE profile entry");
            }
            group & g = groups[layers[il].ig];
            if (!g.file_backed || !g.n_host_slots || g.dev.ok || e < 0 || e >= g.lru.n_expert ||
                std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & r) { return r[0] || r[1]; })) {
                throw std::runtime_error("unsupported MoE preload group or expert");
            }
            if (g.lru.slot_map[il][e] < g.n_slots || g.host_lru.slot_map[il][e] < g.n_host_slots) {
                throw std::runtime_error("duplicate MoE preload expert");
            }
            const bool      gpu   = g.lru.n_filled < g.n_slots;
            moe_cache_lru & cache = gpu ? g.lru : g.host_lru;
            if (cache.n_filled == cache.n_slots) {
                continue;
            }

            // Seed the existing replacement policy without advancing the token clock.
            size_t hits;
            cache.plan(il, &e, 1, 0, 1, 0, [](size_t) { return size_t(0); }, fills, cpu, hits);
            const int32_t key = cache.make_key(il, e);
            cache.crf[key]    = (float) prior;
            cache.move(cache.slot_map[il][e], cache.class_of(key));
            (gpu ? n_gpu : n_ram)++;
        }

        for (const auto & g : groups) {
            if (g.lru.n_filled != g.n_slots || g.host_lru.n_filled != g.n_host_slots) {
                throw std::runtime_error("insufficient experts in the Optane profile");
            }
        }

        // Read in file order within each tensor, independent of the ranking.
        for (group & g : groups) {
            if (!g.n_host_slots) {
                continue;
            }
            const auto backend = devices[g.id].backend;
            for (int32_t il : g.layers) {
                uploads.clear();
                for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                    const ggml_tensor * w      = layers[il].experts[ip];
                    const size_t        stride = w->nb[2];
                    for (int32_t e = 0; e < g.lru.n_expert; ++e) {
                        const int32_t   d   = g.lru.slot_map[il][e];
                        const int32_t   h   = g.host_lru.slot_map[il][e];
                        const uint8_t * src = (const uint8_t *) w->data + stride * e;
                        if (d < g.n_slots) {
                            uploads.push_back({ g.banks[ip], stride * d, src, stride });
                        } else if (h < g.n_host_slots) {
                            uploads.push_back({ nullptr, 0, src, stride, host_slot_data(g.host_banks[ip], w, e, h) });
                        }
                    }
                }
                reader->upload(backend, uploads);
            }
            ggml_backend_synchronize(backend);
        }
        uploads.clear();
        if (!reader->ok) {
            throw std::runtime_error("direct I/O failed during Optane preload");
        }
        preloaded = true;
        LLAMA_LOG_INFO("%s: loaded %zu device and %zu host experts, %.1f MiB in %.2f s\n", __func__, n_gpu, n_ram,
                       reader->bytes / 1048576.0, (ggml_time_us() - start) / 1e6);
        reader->bytes = 0;
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        for (group & g : groups) {
            download(g);
        }
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), 4, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 4;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                if (ggml_backend_buffer_get_type(w->buffer) != buft_host ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, bindings.at(w).cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;
        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        if (it != bindings.end() && !phase_banks.empty() && phase_layer(it->second.il)) {
            return phase_banks.at(it->second.ip);
        }
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    bool prepare_host_cache(int32_t il, layer & l, group & g, const std::vector<moe_cache_lru::fill> & device_fills) {
        if (!g.file_backed) {
            return false;
        }
        if (g.n_host_slots == 0) {
            stats_host.fallback_experts += device_fills.size();
            return false;
        }
        GGML_ASSERT(l.sources.size() == l.experts.size());

        host_ids.clear();
        host_ids.reserve(device_fills.size());
        for (const auto & fill : device_fills) {
            host_ids.push_back(fill.expert);
        }

        std::vector<moe_cache_lru::fill> no_cpu;
        size_t n_hit = 0;
        if (!g.host_lru.plan(
                il, host_ids.data(), host_ids.size(), 1, (int32_t) host_ids.size(), 0,
                [](size_t) { return (size_t) 0; }, host_fills, no_cpu, n_hit)) {
            stats_host.fallback_experts += device_fills.size();
            return false;
        }
        stats_host.hits   += n_hit;
        stats_host.misses += host_fills.size();
        host_miss.assign(device_fills.size(), 0);
        size_t ih = 0;
        for (size_t i = 0; i < device_fills.size(); ++i) {
            while (ih < host_fills.size() && host_fills[ih].expert < device_fills[i].expert) {
                ih++;
            }
            host_miss[i] = ih < host_fills.size() && host_fills[ih].expert == device_fills[i].expert;
        }
        io_tasks.clear();
        if (host_fills.empty()) {
            return true;
        }

        size_t bytes = 0;
        size_t reads = 0;
        for (size_t ip = 0; ip < l.sources.size(); ++ip) {
            const llama_moe_cache_source & source = *l.sources[ip];
            const bool use_reader = reader != nullptr && reader->can_read(l.experts[ip]);
            ggml_tensor * bank = g.host_banks[ip];
            llama_moe_cache_for_each_fill_run(host_fills, [&](const moe_cache_lru::fill & fill, size_t n) {
                const size_t size = n*source.stride;
                if (!use_reader) {
                    if (optane) {
                        for (size_t k = 0; k < n; ++k) {
                            io_tasks.push_back({ source.file,
                                                 host_slot_data(bank, l.experts[ip], fill.expert + k, fill.slot + k),
                                                 source.stride, source.offset + (fill.expert + k) * source.stride });
                        }
                    } else {
                        io_tasks.push_back({
                            source.file,
                            host_slot_data(bank, l.experts[ip], fill.expert, fill.slot),
                            size,
                            source.offset + (size_t) fill.expert * source.stride,
                        });
                    }
                }
                bytes += size;
                reads++;
            });
        }
        stats_host.reads += reads;

        stats_host.bytes  += bytes;
        return true;
    }

    void read_host_cache(int32_t il) {
        if (io_tasks.empty()) {
            return;
        }
        if (io_pool == nullptr) {
            io_pool = std::make_unique<moe_cache_io_pool>(n_io_threads);
        }
        try {
            io_pool->run(io_tasks);
        } catch (const std::exception & e) {
            GGML_ABORT("failed to read experts for layer %d: %s", il, e.what());
        } catch (...) {
            GGML_ABORT("failed to read experts for layer %d", il);
        }
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        if (prompt_layer >= 0 && prompt_layer != 0 && prompt_layer != next_prefill) {
            prompt_layer = -1;
            next_prefill = 0;
        }
        if (prompt_layer >= 0) {
            int il       = prompt_layer;
            prompt_layer = -1;
            GGML_ASSERT(b.il == il && w->ne[2] == 384 && preloaded && reader);
            auto & gg = groups[layers[il].ig];
            auto & h  = gg.host_lru;
            auto & d  = gg.lru;
            GGML_ASSERT(h.n_filled == h.n_slots && d.n_filled == d.n_slots && h.n_slots > 0);
            GGML_ASSERT(!pending_seed_tensors && il >= 0 && il < 37);
            if (il == 0) {
                next_prefill = 0;
            }
            GGML_ASSERT(next_prefill == il);
            ++next_prefill;
            const bool late   = il >= 21;
            const int  cutoff = late ? 1 : 8;
            const int  boost  = late ? 16 : 1;
            std::copy_n(prompt_freq, 384, prefill_usage[il]);

            // Recycle only completed layers or unselected experts in this layer.
            using entry = std::pair<int, int>;
            std::vector<entry> incoming, reclaim;
            for (int slot = 0; slot < h.n_slots; ++slot) {
                const int key = h.key_of[slot];
                const int li  = h.key_layer(key);
                const int id  = h.key_expert(key);
                if (li > il || (li == il && prompt_freq[id])) {
                    continue;
                }
                const int score = d.slot_map[li][id] < d.n_slots ? -1 : prefill_usage[li][id];
                reclaim.emplace_back(score, slot);
            }
            for (int id = 0; id < 384; ++id) {
                GGML_ASSERT(!seed_needed[il][id]);
                if (prompt_freq[id] >= cutoff && d.slot_map[il][id] >= d.n_slots && h.slot_map[il][id] >= h.n_slots) {
                    incoming.emplace_back(prefill_usage[il][id], id);
                }
            }
            std::sort(reclaim.begin(), reclaim.end());
            std::sort(incoming.rbegin(), incoming.rend());
            int inserted = 0;
            for (size_t r = 0; r < std::min(reclaim.size(), incoming.size()); ++r) {
                if (incoming[r].first <= reclaim[r].first) {
                    break;
                }
                const int id                                    = incoming[r].second;
                const int slot                                  = reclaim[r].second;
                const int old                                   = h.key_of[slot];
                h.slot_map[h.key_layer(old)][h.key_expert(old)] = h.empty;
                h.slot_map[il][id]                              = slot;
                h.key_of[slot]                                  = h.make_key(il, id);
                seed_needed[il][id]                             = 7;
                ++inserted;
            }
            for (int id = 0; id < 384; ++id) {
                if (prompt_freq[id] < cutoff || d.slot_map[il][id] < d.n_slots || h.slot_map[il][id] >= h.n_slots) {
                    continue;
                }
                const int key = h.make_key(il, id);
                h.use(il, key);
                h.crf[key] = std::max(h.crf[key], std::min(16.f, prompt_freq[id] * boost / 8.f));
                h.move(h.slot_map[il][id], h.class_of(key));
            }
            pending_seed_tensors += inserted * 3;
        }
        saved_banks.clear();
        phase_live = false;
        if (!phase_ready && preloaded) {
            phase_ready = true;
        }
        // Large batches keep the device cache intact and can populate the host tier.
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            if (preloaded && g.n_host_slots && g.host_lru.slot_map[b.il][e] < g.n_host_slots) {
                const ggml_tensor * bank = g.host_banks[b.ip];
                GGML_ASSERT(b.ip < 3 && b.il < 37 && e < 384);
                if (seed_needed[b.il][e] & (1u << b.ip)) {
                    seed_needed[b.il][e] &= ~(1u << b.ip);
                    --pending_seed_tensors;
                    auto * host = host_slot_data(bank, layers[b.il].experts[b.ip], e, g.host_lru.slot_map[b.il][e]);
                    GGML_ASSERT(reader->can_read(w) && w->nb[2] == dst->nb[2]);
                    uploads.push_back(
                        { dst, e * dst->nb[2], (const uint8_t *) w->data + e * w->nb[2], w->nb[2], host });
                    return 1;
                }
                ggml_backend_tensor_set_async(
                    backend, dst, host_slot_data(bank, layers[b.il].experts[b.ip], e, g.host_lru.slot_map[b.il][e]),
                    e * dst->nb[2], dst->nb[2]);
                return 1;
            }
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        void * target = ids.data();
        if (preloaded && ggml_nbytes(sel) <= 4096) {
            if (!route_buffer) {
                route_buffer.reset(ggml_backend_buft_alloc_buffer(devices[g.id].host_buft, 4096));
            }
            if (route_buffer) {
                target = ggml_backend_buffer_get_base(route_buffer.get());
            }
        }
        ggml_backend_tensor_get_async(backend, sel, target, 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        if (target != ids.data()) {
            memcpy(ids.data(), target, ggml_nbytes(sel));
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        GGML_ASSERT(!pending_seed_tensors && prompt_layer < 0);
        if (il == 0) {
            next_prefill = 0;
        }
        const bool extra = !phase_banks.empty() && phase_layer(il);
        if (extra) {
            GGML_ASSERT(!has_cpu && n_tokens == 1);
            if (!phase_live) {
                phase_begin();
            }
            g.lru.clock[il]++;
        }
        auto & active = extra ? phase_lru : g.lru;
        auto & banks  = extra ? phase_banks : g.banks;
        g.lru.evictions.clear();
        g.lru.track_evictions = preloaded && g.n_host_slots && g.host_lru.n_filled == g.n_host_slots &&
                                g.lru.n_filled == g.n_slots && !has_cpu && n_tokens == 1;
        // Only persistent slots displace their RAM copies. Scratch is discarded at the next prefill.
        g.host_lru.device_cache = g.lru.track_evictions ? &g.lru : nullptr;
        if (!active.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        if (extra) {
            phase_hits += n_hit;
            phase_misses += fills.size();
        }
        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        const bool use_host_cache = !fills.empty() && prepare_host_cache(il, l, g, fills);
        ggml_backend_t main_stream    = backend;
        const bool     early          = n_tokens == 1 && !phase_banks.empty();
        int32_t *      second         = nullptr;
        if (early) {
            GGML_ASSERT(!cpu_share && preloaded && ids.size() == 6);
            if (!overlap) {
                auto dev = ggml_backend_get_device(backend);
                overlap.reset(ggml_backend_dev_init(dev, nullptr));
                finished.reset(ggml_backend_event_new(dev));
                mask_buf.reset(ggml_backend_buft_alloc_buffer(devices[g.id].host_buft, 4096));
                GGML_ASSERT(overlap && finished && mask_buf);
            }
            auto * first = (int32_t *) ggml_backend_buffer_get_base(mask_buf.get());
            int    cut = -1, lookups = 0;
            for (int j = 0; j < n_nodes; j++) {
                auto * node = ggml_graph_node(graph, j);
                if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                    ++lookups;
                }
                if (node->op == GGML_OP_MUL_MAT_ID && node->ne[0] == 5120) {
                    cut = j + 1;
                    break;
                }
            }
            GGML_ASSERT(cut > 0 && cut < n_nodes && lookups == 1);
            // The first pass computes resident experts while the copy stream fills the other slots.
            memcpy(first, active.slot_map[il], 384 * sizeof(int32_t));
            second = first + 384;
            std::fill_n(second, 384, -1);
            for (const auto & f : fills) {
                first[f.expert]  = -1;
                second[f.expert] = f.slot;
            }
            ggml_backend_tensor_set_async(backend, dst, first, 0, ggml_nbytes(l.slot_map));
            ggml_backend_sched_compute_prefix(sched, backend, graph, cut);
            backend = overlap.get();
        }
        spilling.clear();
        delayed.clear();
        const bool duplex = use_host_cache && g.lru.track_evictions && strcmp(ggml_backend_name(backend), "ROCm0") == 0;
        if (duplex && !spill_queue) {
            auto dev = ggml_backend_get_device(backend);
            spill_queue.reset(ggml_backend_dev_init(dev, nullptr));
            spill_done.reset(ggml_backend_event_new(dev));
            GGML_ASSERT(spill_queue && spill_done);
        }
        if (use_host_cache && g.lru.track_evictions) {
            auto & h = g.host_lru;
            // Keep the host plan's selected slots intact until all uploads complete.
            for (auto old : g.lru.evictions) {
                const int key    = old.first;
                const int s      = old.second;
                const int old_il = h.key_layer(key);
                const int old_e  = h.key_expert(key);
                if (h.slot_map[old_il][old_e] < h.n_slots) {
                    continue;
                }
                const int dest      = h.victim(il);
                const int displaced = h.key_of[dest];
                GGML_ASSERT(displaced >= 0 && !h.is_selected(il, displaced));
                h.slot_map[h.key_layer(displaced)][h.key_expert(displaced)] = h.empty;
                h.key_of[dest]                                              = key;
                h.slot_map[old_il][old_e]                                   = dest;
                h.crf[key]                                                  = g.lru.crf[key];
                h.last_use[key]                                             = h.clock[old_il];
                h.move(dest, h.class_of(key));
                for (size_t ip = 0; ip < banks.size(); ++ip) {
                    ggml_tensor * bank = banks[ip];
                    const size_t  size = bank->nb[2];
                    auto *        host = host_slot_data(g.host_banks[ip], layers[old_il].experts[ip], old_e, dest);
                    // The route read has already completed all previous uses of these slots.
                    if (duplex && ip == 0) {
                        spilling.push_back(s);
                    }
                    ggml_backend_tensor_get_async(duplex ? spill_queue.get() : backend, bank, host, size * s, size);
                }
            }
        }
        if (!spilling.empty()) {
            ggml_backend_event_record(spill_done.get(), spill_queue.get());
        }
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor *       bank          = banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            if (use_host_cache) {
                const bool use_reader = reader != nullptr && !host_fills.empty() && reader->can_read(w);
                const ggml_tensor * bank_host  = g.host_banks[ip];
                const int32_t     * slots_host = g.host_lru.slot_map[il];
                llama_moe_cache_for_each_host_fill_run(
                    fills, host_miss, slots_host, false, optane,
                    [&](const moe_cache_lru::fill & fill, int32_t host_slot, size_t n) {
                        const uint8_t * host   = host_slot_data(bank_host, w, fill.expert, host_slot);
                        const size_t    offset = (size_t) fill.slot * expert_size;
                        if (!spilling.empty() && std::any_of(spilling.begin(), spilling.end(), [&](int s) {
                                return s >= fill.slot && size_t(s - fill.slot) < n;
                            })) {
                            delayed.push_back({ bank, offset, host, n * expert_size });
                        } else {
                            ggml_backend_tensor_set_async(backend, bank, host, offset, n * expert_size);
                        }
                    });
                if (use_reader) {
                    llama_moe_cache_for_each_host_fill_run(
                        fills, host_miss, slots_host, true, optane,
                        [&](const moe_cache_lru::fill & fill, int32_t host_slot, size_t n) {
                            const uint8_t * src  = (const uint8_t *) w->data + (size_t) fill.expert * expert_size;
                            uint8_t *       host = host_slot_data(bank_host, w, fill.expert, host_slot);
                            uploads.push_back({ bank, (size_t) fill.slot * expert_size, src, n * expert_size, host });
                        });
                }
                bytes += fills.size()*expert_size;
            } else {
                llama_moe_cache_for_each_fill_run(fills, [&](const moe_cache_lru::fill & fill, size_t n) {
                    const uint8_t * src = (const uint8_t *) w->data + fill.expert*expert_size;
                    if (use_reader) {
                        uploads.push_back({ bank, (size_t) fill.slot*expert_size, src, n*expert_size });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, (size_t) fill.slot*expert_size, n*expert_size);
                    }
                    bytes += n*expert_size;
                });
            }
            llama_moe_cache_for_each_fill_run(fills, [&](const moe_cache_lru::fill & fill, size_t n) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fill.expert*rows, fill.slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
            });
        }

        if (!spilling.empty()) {
            // Gate only the overwrites. Other host hits can upload while the victims leave the GPU.
            ggml_backend_event_wait(backend, spill_done.get());
            for (const auto & r : delayed) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
        }
        if (use_host_cache) {
            read_host_cache(il);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                if (reader != nullptr && reader->can_read(w)) {
                    continue;
                }
                ggml_tensor *       bank        = banks[ip];
                const ggml_tensor * bank_host  = g.host_banks[ip];
                const int32_t     * slots_host = g.host_lru.slot_map[il];
                const size_t expert_size = w->nb[2];
                llama_moe_cache_for_each_host_fill_run(
                    fills, host_miss, slots_host, true, optane,
                    [&](const moe_cache_lru::fill & fill, int32_t host_slot, size_t n) {
                        const uint8_t * host = host_slot_data(bank_host, w, fill.expert, host_slot);
                        ggml_backend_tensor_set_async(backend, bank, host, (size_t) fill.slot * expert_size,
                                                      n * expert_size);
                    });
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads, main_stream);
            uploads.clear();
        }
        if (early) {
            if (!fills.empty()) {
                ggml_backend_event_record(finished.get(), backend);
                ggml_backend_event_wait(main_stream, finished.get());
            }
            backend = main_stream;
        }
        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        void * map = active.slot_map[il];
        if (target != ids.data() && ggml_nbytes(l.slot_map) <= 4096) {
            // The route read and slot map upload use the same stream and pinned scratch.
            map = memcpy(target, map, ggml_nbytes(l.slot_map));
        }
        if (second) {
            ggml_backend_tensor_set_async(backend, dst, second, 0, ggml_nbytes(l.slot_map));
        } else if (!early) {
            ggml_backend_tensor_set_async(backend, dst, map, 0, ggml_nbytes(l.slot_map));
        }

        return true;
    }

    void log_stats() const {
        if (phase_hits || phase_misses) {
            LLAMA_LOG_INFO("%s: decode scratch hits %zu misses %zu\n", __func__, phase_hits, phase_misses);
        }
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
        const size_t n_host = stats_host.hits + stats_host.misses;
        if (n_host > 0 || stats_host.fallback_experts > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: device misses: host hits = %zu, host misses = %zu, fallback experts = %zu, host hit rate = %.2f%%; disk: reads = %zu, read = %.2f MiB\n",
                stats_host.hits, stats_host.misses, stats_host.fallback_experts,
                n_host > 0 ? 100.0*stats_host.hits/n_host : 0.0, stats_host.reads, stats_host.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

bool llama_moe_cache::optane_enabled() const {
    return pimpl->optane;
}

void llama_moe_cache::record_prompt_routes(int il, const std::vector<int32_t> & ids) {
    GGML_ASSERT(pimpl->prompt_layer == -1 && pimpl->preloaded && il >= 0 && il < 37);
    pimpl->prompt_layer = il;
    std::fill_n(pimpl->prompt_freq, 384, 0);
    for (int32_t id : ids) {
        GGML_ASSERT(id >= 0 && id < 384);
        ++pimpl->prompt_freq[id];
    }
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    if (il == 0 && pimpl->optane) {
        pimpl->phase_build(g);
    }

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        g.res->add_input(std::make_unique<impl::input>(pimpl.get(), ig, in_graph));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], il, ids);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    if (!pimpl->phase_banks.empty() && selected_experts->ne[1] == 1) {
        if (g.shared_expert) {
            ggml_build_forward_expand(g.gf, g.shared_expert);
        }
        ggml_tensor * misses = ggml_get_rows(ctx0, slot_map, ids);
        ggml_backend_sched_set_tensor_backend(g.sched, misses, pimpl->backend(il));
        return { il, ggml_reshape_2d(ctx0, slots, 6, 1), nullptr, ggml_reshape_2d(ctx0, misses, 6, 1) };
    }
    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    // The scheduler requests 512 padding bytes after each sparse MMQ run.
    if (pimpl->preloaded && w->ne[2] == 384 && w->nb[2] > 512 && offset % w->nb[2] == 0 && size % w->nb[2] == 512) {
        const auto it = pimpl->bindings.find(w);
        GGML_ASSERT(it != pimpl->bindings.end());
        const int    il  = it->second.il;
        const auto & dev = pimpl->devices[pimpl->groups[pimpl->layers[il].ig].id];
        GGML_ASSERT(strcmp(ggml_backend_name(dev.backend), "ROCm0") == 0);
        if (!pimpl->zero_pad) {
            pimpl->zero_pad.reset(ggml_backend_buft_alloc_buffer(dev.host_buft, 512));
            GGML_ASSERT(pimpl->zero_pad);
            memset(ggml_backend_buffer_get_base(pimpl->zero_pad.get()), 0, 512);
        }
        size -= 512;
        ggml_backend_tensor_set_async(dev.backend, dst, ggml_backend_buffer_get_base(pimpl->zero_pad.get()),
                                      offset + size, 512);
        if (!size) {
            return true;
        }
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads, nullptr, true);
        pimpl->uploads.clear();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
        if (d.host_buf) {
            res[ggml_backend_buffer_get_type(d.host_buf.get())] += d.host_buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}
