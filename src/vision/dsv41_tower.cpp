// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "vision/dsv41_tower.h"

#include "vision/dsv41_tower_kernels.h"
#include "common/safetensors.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include <pthread.h>
#include <sched.h>

namespace {

constexpr size_t dim = TT_TOWER_DIM, heads = TT_TOWER_HEADS, head_dim = TT_TOWER_HEAD_DIM, hidden = TT_TOWER_HIDDEN;
constexpr size_t patch_values = TT_TOWER_PATCH_VALUES, row_dim = TT_TOWER_ROW, align_in = TT_TOWER_ALIGN_IN;
constexpr size_t ratio = TT_TOWER_RATIO, max_patches = TT_TOWER_MAX_PATCHES, max_tokens = TT_TOWER_MAX_TOKENS;
constexpr size_t group = dsv41_tower_group, rope_half = head_dim / 2u;
// A work item's rows of a matmul and of an elementwise stage, the K pairs a matmul takes of a group at a time, an
// attention item's queries and the keys it takes at a time: a group's chunk and an item's rows stay in a core's L2.
constexpr size_t dense_rows = 96, stage_rows = 32, chunk_pairs = 512, query_rows = 96, chunk_keys = 512;
static_assert(dim % group == 0u && hidden % 16u == 0u && row_dim % group == 0u && head_dim == group &&
              chunk_keys % group == 0u && max_patches % group == 0u && patch_values % 2u == 0u);

// Memory on 64 B lines, taken once.
template<typename T> class Buffer {
  public:
    Buffer() = default;
    explicit Buffer(size_t count) : count_(count) {
        const size_t bytes = (count * sizeof(T) + 63u) / 64u * 64u;
        data_ = (T *)std::aligned_alloc(64u, std::max<size_t>(bytes, 64u));
        if (!data_) {
            throw std::bad_alloc();
        }
        std::memset((void *)data_, 0, bytes);
    }
    Buffer(Buffer &&other) noexcept : data_(other.data_), count_(other.count_) {
        other.data_ = nullptr;
        other.count_ = 0;
    }
    Buffer &operator=(Buffer &&other) noexcept {
        std::swap(data_, other.data_);
        std::swap(count_, other.count_);
        return *this;
    }
    ~Buffer() {
        std::free(data_);
    }
    T *data() const {
        return data_;
    }
    size_t size() const {
        return count_;
    }

  private:
    T *data_ = nullptr;
    size_t count_ = 0;
};

float bf16_value(uint16_t v) {
    return std::bit_cast<float>(uint32_t(v) << 16);
}

// The tower's threads: they sleep between images and take an image's work items by a shared count.
class Pool {
  public:
    Pool(uint32_t threads, const std::vector<int> &cpus) {
        if (threads == 0u || (!cpus.empty() && cpus.size() != threads)) {
            throw std::invalid_argument("tower: " + std::to_string(threads) + " threads and " +
                                        std::to_string(cpus.size()) + " cpus: one cpu a thread, of a thread or more");
        }
        for (uint32_t t = 0; t < threads; ++t) {
            workers_.emplace_back([this, t] { work(t); });
        }
        for (size_t t = 0; t < cpus.size(); ++t) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpus[t], &set);
            if (cpus[t] < 0 || pthread_setaffinity_np(workers_[t].native_handle(), sizeof(set), &set) != 0) {
                stop();
                throw std::runtime_error("tower: a thread cannot stay on cpu " + std::to_string(cpus[t]));
            }
        }
    }
    ~Pool() {
        stop();
    }
    size_t threads() const {
        return workers_.size();
    }
    // fn(item, thread) for every item below `count`; returns when all are done. fn does not throw.
    template<typename Fn> void each(size_t count, Fn &fn) {
        run(count, [](void *context, size_t item, size_t thread) { (*(Fn *)context)(item, thread); }, &fn);
    }

  private:
    using Item = void (*)(void *, size_t, size_t);

    void run(size_t count, Item item, void *context) {
        std::unique_lock<std::mutex> hold(lock_);
        item_ = item;
        context_ = context;
        count_ = count;
        next_ = 0;
        finished_ = 0;
        ++round_;
        wake_.notify_all();
        done_.wait(hold, [this] { return finished_ == workers_.size(); });
    }
    void work(size_t thread) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> hold(lock_);
                wake_.wait(hold, [&] { return stopping_ || round_ != seen; });
                if (stopping_) {
                    return;
                }
                seen = round_;
            }
            for (size_t i = next_.fetch_add(1u); i < count_; i = next_.fetch_add(1u)) {
                item_(context_, i, thread);
            }
            const std::lock_guard<std::mutex> hold(lock_);
            ++finished_;
            done_.notify_one();
        }
    }
    void stop() {
        {
            const std::lock_guard<std::mutex> hold(lock_);
            stopping_ = true;
        }
        wake_.notify_all();
        for (std::thread &worker : workers_) {
            worker.join();
        }
        workers_.clear();
    }

    std::vector<std::thread> workers_;
    std::mutex lock_;
    std::condition_variable wake_, done_;
    Item item_ = nullptr;
    void *context_ = nullptr;
    size_t count_ = 0, finished_ = 0;
    std::atomic<size_t> next_{0};
    uint64_t round_ = 0;
    bool stopping_ = false;
};

// A matrix as the dot kernel takes it: its outputs in groups of 64, a group [K pair][output][2] BF16, and its bias
// in FP32 (zeros with none).
struct Packed {
    size_t out = 0, in = 0;
    Buffer<uint16_t> pairs;
    Buffer<float> bias;

    const uint16_t *group_at(size_t g) const {
        return pairs.data() + g * in * group;
    }
};

// K position p of the packed matrix is the tensor's column column(p).
template<typename Column> Packed packed(const Dsv41TowerDense &d, size_t out, size_t in, Pool &pool, Column column) {
    const bool biased = d.bias.size() == out;
    if (d.out != out || d.in != in || d.weight.size() != out * in || !(biased || d.bias.empty()) || out % group ||
        in % 2u) {
        throw std::invalid_argument("tower: a matrix of " + std::to_string(d.out) + " by " + std::to_string(d.in) +
                                    " with a bias of " + std::to_string(d.bias.size()) + " where the tower's is " +
                                    std::to_string(out) + " by " + std::to_string(in));
    }
    Packed p{out, in, Buffer<uint16_t>(out * in), Buffer<float>(out)};
    std::transform(d.bias.begin(), d.bias.end(), p.bias.data(), bf16_value);
    auto lay = [&](size_t g, size_t) {
        uint16_t *to = p.pairs.data() + g * in * group;
        for (size_t i = 0; i < in * group; ++i) {
            const size_t kk = i / (group * 2u), j = i / 2u % group, e = i % 2u;
            to[i] = d.weight[(g * group + j) * in + column(kk * 2u + e)];
        }
    };
    pool.each(out / group, lay);
    return p;
}

Packed packed(const Dsv41TowerDense &d, size_t out, size_t in, Pool &pool) {
    return packed(d, out, in, pool, [](size_t p) { return p; });
}

Buffer<float> norm_weight(const std::vector<uint16_t> &weight) {
    if (weight.size() != dim) {
        throw std::invalid_argument("tower: a norm weight of " + std::to_string(weight.size()) + " values");
    }
    Buffer<float> w(dim);
    std::transform(weight.begin(), weight.end(), w.data(), bf16_value);
    return w;
}

Buffer<uint16_t> learned_row(const std::vector<uint16_t> &row) {
    if (row.size() != row_dim) {
        throw std::invalid_argument("tower: a learned row of " + std::to_string(row.size()) + " values");
    }
    Buffer<uint16_t> r(row_dim);
    std::copy(row.begin(), row.end(), r.data());
    return r;
}

struct Block {
    Buffer<float> norm1, norm2;
    Packed wqkv, wo, w1, w2;
};

// A thread's working memory: a matmul item's sums; an attention item's scores and weights of a chunk of keys, and
// its queries' outputs, weight sums and largest scores so far.
struct Scratch {
    Buffer<float> acc{dense_rows * group};
    Buffer<float> scores{query_rows * chunk_keys};
    Buffer<uint16_t> weights{query_rows * chunk_keys};
    Buffer<float> out{query_rows * head_dim};
    Buffer<float> sum{query_rows}, most{query_rows};
};

const Dsv41TowerKernels &kernels(bool model) {
    if (model) {
        return dsv41_tower_kernels_model;
    }
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512bf16")) {
        throw std::runtime_error("tower: this host has no AVX-512 with BF16; its kernels' model is the option");
    }
    return dsv41_tower_kernels_avx512;
}

class Lap {
  public:
    // Seconds since the last call, or the start.
    double operator()() {
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        return seconds;
    }

  private:
    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

} // namespace

struct Dsv41Tower::State {
    const Dsv41TowerKernels &k;
    Pool pool;
    Packed patch, align1, align2;
    std::vector<Block> blocks;
    Buffer<float> norm;
    Buffer<uint16_t> image_start, image_end, image_newline;
    // An image's rows: the stream, a norm's, q k and v, the attention's, a matmul's before its add, the MLP's gate
    // and up and its hidden rows; the keys and values as the attention's matmuls take them; the aligner's input and
    // hidden rows; the grid's cosines and sines.
    Buffer<uint16_t> x{max_patches * dim}, xn{max_patches * dim}, qkv{max_patches * 3u * dim}, o{max_patches * dim};
    Buffer<uint16_t> t{max_patches * dim}, gu{max_patches * 2u * hidden}, h{max_patches * hidden};
    Buffer<uint16_t> keys{max_patches * dim}, values{max_patches * dim};
    Buffer<uint16_t> ax{max_tokens * align_in}, ah{max_tokens * row_dim};
    Buffer<float> cos{max_patches * rope_half}, sin{max_patches * rope_half};
    Buffer<uint16_t> ones{chunk_keys};
    Buffer<float> zeros{group};
    std::vector<Scratch> scratch;

    State(const Dsv41TowerTensors &w, const Dsv41TowerOptions &options)
        : k(kernels(options.model)), pool(options.threads, options.cpus),
          patch(packed(w.patch, dim, patch_values, pool)),
          align1(
              packed(w.align1, row_dim, align_in, pool, [](size_t p) { return p % dim * (ratio * ratio) + p / dim; })),
          align2(packed(w.align2, row_dim, row_dim, pool)), norm(norm_weight(w.norm)),
          image_start(learned_row(w.image_start)), image_end(learned_row(w.image_end)),
          image_newline(learned_row(w.image_newline)), scratch(options.threads) {
        for (const Dsv41TowerBlock &b : w.blocks) {
            blocks.push_back({norm_weight(b.norm1), norm_weight(b.norm2), packed(b.wqkv, 3u * dim, dim, pool),
                              packed(b.wo, dim, dim, pool), packed(b.w1, 2u * hidden, dim, pool),
                              packed(b.w2, dim, hidden, pool)});
        }
        std::fill_n(ones.data(), chunk_keys, uint16_t(0x3F80u));
    }

    // fn(row) for every row below n, over the threads.
    template<typename Fn> void each_row(size_t n, Fn &fn) {
        auto item = [&](size_t i, size_t) {
            for (size_t r = i * stage_rows; r < std::min(n, (i + 1u) * stage_rows); ++r) {
                fn(r);
            }
        };
        pool.each((n + stage_rows - 1u) / stage_rows, item);
    }

    // Group g's outputs of `rows` rows of x through w, on thread `thread`.
    void dense_group(const uint16_t *x_rows, size_t rows, const Packed &w, size_t g, uint16_t *out_rows,
                     size_t thread) {
        float *acc = scratch[thread].acc.data();
        std::fill_n(acc, rows * group, 0.0f);
        for (size_t kk = 0; kk < w.in / 2u; kk += chunk_pairs) {
            k.dot(x_rows + kk * 2u, w.in, rows, w.group_at(g) + kk * group * 2u, std::min(chunk_pairs, w.in / 2u - kk),
                  acc, group);
        }
        for (size_t r = 0; r < rows; ++r) {
            k.finish(acc + r * group, w.bias.data() + g * group, group, out_rows + r * w.out + g * group);
        }
    }

    // out = x w^T + bias, [n][w.out] BF16: a row's sum over K in order, in FP32. An item is a block of rows against
    // a group, a block's groups in turn, so a small image's rows go over every thread too.
    void dense(const uint16_t *from, size_t n, const Packed &w, uint16_t *out) {
        const size_t groups = w.out / group;
        auto item = [&](size_t i, size_t thread) {
            const size_t first = i / groups * dense_rows, rows = std::min(dense_rows, n - first);
            dense_group(from + first * w.in, rows, w, i % groups, out + first * w.out, thread);
        };
        pool.each((n + dense_rows - 1u) / dense_rows * groups, item);
    }

    // RMSNorm, the release's in FP32: a row times the inverse root of its mean square and 1e-6, times the weight.
    void rms_norm(const uint16_t *from, size_t n, const float *weight, uint16_t *out) {
        auto row = [&](size_t r) {
            const uint16_t *v = from + r * dim;
            const float mean = k.dot1(v, v, dim) * (1.0f / float(dim));
            k.norm(v, weight, 1.0f / std::sqrt(mean + TT_TOWER_NORM_EPS), dim, out + r * dim);
        };
        each_row(n, row);
    }

    // The grid's 2D RoPE tables: a patch's row against 16 frequencies, then its column against the same 16.
    void lay_rope(uint32_t n_h, uint32_t n_w) {
        constexpr size_t freqs = rope_half / 2u;
        for (size_t i = 0; i < size_t(n_h) * n_w * rope_half; ++i) {
            const size_t p = i / rope_half, f = i % rope_half;
            const float inv =
                float(std::pow(double(TT_TOWER_ROPE_THETA), -double(2u * (f % freqs)) / double(rope_half)));
            const float angle = float(f < freqs ? p / n_w : p % n_w) * inv;
            cos.data()[i] = float(std::cos(double(angle)));
            sin.data()[i] = float(std::sin(double(angle)));
        }
    }

    // q's and k's heads rotated in place.
    void rope(size_t n) {
        auto row = [&](size_t r) {
            for (size_t hd = 0; hd < 2u * heads; ++hd) {
                uint16_t *head = qkv.data() + r * 3u * dim + hd * head_dim;
                k.rope(head, cos.data() + r * rope_half, sin.data() + r * rope_half, head);
            }
        };
        each_row(n, row);
    }

    static size_t padded(size_t n) {
        return (n + group - 1u) / group * group;
    }

    // A head's keys and values as the dot kernel's matrices: the keys in groups of 64 as the scores' outputs,
    // [key group][dim pair][key][2]; the values as the outputs' K, [key pair][dim][2]. Zeros past the image's.
    void lay_keys(size_t n) {
        const size_t head_values = padded(n) * head_dim;
        auto head = [&](size_t hd, size_t) {
            uint16_t *ks = keys.data() + hd * head_values, *vs = values.data() + hd * head_values;
            std::fill_n(ks, head_values, uint16_t(0));
            std::fill_n(vs, head_values, uint16_t(0));
            for (size_t i = 0; i < n * head_dim; ++i) {
                const size_t j = i / head_dim, d = i % head_dim;
                const uint16_t *row = qkv.data() + j * 3u * dim + hd * head_dim;
                ks[((j / group * (head_dim / 2u) + d / 2u) * group + j % group) * 2u + d % 2u] = row[dim + d];
                vs[((j / 2u) * head_dim + d) * 2u + j % 2u] = row[2u * dim + d];
            }
        };
        pool.each(heads, head);
    }

    // Query r of an attention item against a chunk of `count` keys whose scores are in: the row's weights
    // exp((score - most) / 8), most the row's largest score so far; what the row has summed is scaled to a new most.
    void attention_row(Scratch &s, size_t r, size_t count) {
        const float *scores = s.scores.data() + r * chunk_keys;
        const float most = k.max(scores, count), before = s.most.data()[r];
        if (most > before) {
            float exponent[16] = {(before - most) * 0.125f}, scale[16];
            k.exp(exponent, 16u, scale);
            for (size_t c = 0; c < head_dim; ++c) {
                s.out.data()[r * head_dim + c] *= scale[0];
            }
            s.sum.data()[r] *= scale[0];
            s.most.data()[r] = most;
        }
        uint16_t *weights = s.weights.data() + r * chunk_keys;
        k.weights(scores, s.most.data()[r], count, weights);
        s.sum.data()[r] += k.dot1(weights, ones.data(), count);
    }

    // `rows` queries from `first` of head hd against the keys from `key` of an image of n: their scores, weights
    // and the weights' sums and products with the values, added to the item's.
    void attention_chunk(Scratch &s, size_t hd, size_t first, size_t rows, size_t key, size_t n) {
        const size_t head_values = padded(n) * head_dim, count = std::min(chunk_keys, padded(n) - key);
        const uint16_t *q = qkv.data() + first * 3u * dim + hd * head_dim;
        for (size_t r = 0; r < rows; ++r) {
            std::fill_n(s.scores.data() + r * chunk_keys, count, 0.0f);
        }
        for (size_t g = 0; g < count / group; ++g) {
            k.dot(q, 3u * dim, rows, keys.data() + hd * head_values + (key / group + g) * group * head_dim,
                  head_dim / 2u, s.scores.data() + g * group, chunk_keys);
        }
        for (size_t r = 0; r < rows; ++r) {
            const size_t held = std::min(count, n - key);
            std::fill_n(s.scores.data() + r * chunk_keys + held, count - held, -std::numeric_limits<float>::infinity());
            attention_row(s, r, count);
        }
        k.dot(s.weights.data(), chunk_keys, rows, values.data() + hd * head_values + key * head_dim, count / 2u,
              s.out.data(), head_dim);
    }

    // The attention's core over the image's n rows of qkv: softmax(q k^T / 8) v a head, to o. A query takes the
    // keys a chunk at a time, in order.
    void attention(size_t n) {
        lay_keys(n);
        const size_t items = (n + query_rows - 1u) / query_rows;
        auto item = [&](size_t i, size_t thread) {
            Scratch &s = scratch[thread];
            const size_t hd = i / items, first = i % items * query_rows, rows = std::min(query_rows, n - first);
            std::fill_n(s.out.data(), rows * head_dim, 0.0f);
            std::fill_n(s.sum.data(), rows, 0.0f);
            std::fill_n(s.most.data(), rows, -std::numeric_limits<float>::infinity());
            for (size_t key = 0; key < n; key += chunk_keys) {
                attention_chunk(s, hd, first, rows, key, n);
            }
            for (size_t v = 0; v < rows * head_dim; ++v) {
                s.out.data()[v] /= s.sum.data()[v / head_dim];
            }
            for (size_t r = 0; r < rows; ++r) {
                k.finish(s.out.data() + r * head_dim, zeros.data(), head_dim,
                         o.data() + (first + r) * dim + hd * head_dim);
            }
        };
        pool.each(heads * items, item);
    }

    // The stream plus a matmul's rows.
    void add(size_t n) {
        auto row = [&](size_t r) { k.add(x.data() + r * dim, t.data() + r * dim, dim, x.data() + r * dim); };
        each_row(n, row);
    }

    void swiglu(size_t n) {
        auto row = [&](size_t r) {
            const uint16_t *gate = gu.data() + r * 2u * hidden;
            k.swiglu(gate, gate + hidden, hidden, h.data() + r * hidden);
        };
        each_row(n, row);
    }

    void block(const Block &b, size_t n, Dsv41TowerTimes &times) {
        Lap lap;
        rms_norm(x.data(), n, b.norm1.data(), xn.data());
        times.norm += lap();
        dense(xn.data(), n, b.wqkv, qkv.data());
        rope(n);
        times.qkv += lap();
        attention(n);
        times.attention += lap();
        dense(o.data(), n, b.wo, t.data());
        add(n);
        times.wo += lap();
        rms_norm(x.data(), n, b.norm2.data(), xn.data());
        times.norm += lap();
        dense(xn.data(), n, b.w1, gu.data());
        times.w1 += lap();
        swiglu(n);
        times.swiglu += lap();
        dense(h.data(), n, b.w2, t.data());
        add(n);
        times.w2 += lap();
    }

    // The aligner's input of the tower's rows `tower`: a token's 3 by 3 patches' rows in turn, zeros past the grid.
    void gather(const uint16_t *tower, uint32_t n_h, uint32_t n_w) {
        const size_t t_w = dsv41_tower_grid(n_w), tokens = dsv41_tower_grid(n_h) * t_w;
        auto token = [&](size_t at) {
            for (size_t p = 0; p < ratio * ratio; ++p) {
                const size_t row = at / t_w * ratio + p / ratio, col = at % t_w * ratio + p % ratio;
                uint16_t *to = ax.data() + at * align_in + p * dim;
                if (row < n_h && col < n_w) {
                    std::copy_n(tower + (row * n_w + col) * dim, dim, to);
                } else {
                    std::fill_n(to, dim, uint16_t(0));
                }
            }
        };
        each_row(tokens, token);
    }

    void align(uint32_t n_h, uint32_t n_w, uint16_t *rows) {
        const size_t tokens = size_t(dsv41_tower_grid(n_h)) * dsv41_tower_grid(n_w);
        gather(xn.data(), n_h, n_w);
        dense(ax.data(), tokens, align1, ah.data());
        auto gelu = [&](size_t r) { k.gelu(ah.data() + r * row_dim, row_dim, ah.data() + r * row_dim); };
        each_row(tokens, gelu);
        dense(ah.data(), tokens, align2, rows);
    }
};

Dsv41Tower::Dsv41Tower(const Dsv41TowerTensors &tensors, const Dsv41TowerOptions &options)
    : state_(std::make_unique<State>(tensors, options)) {}

Dsv41Tower::~Dsv41Tower() = default;

void Dsv41Tower::run(const uint16_t *patches, uint32_t n_h, uint32_t n_w, uint16_t *rows, Dsv41TowerTimes &times,
                     Dsv41TowerWatch *watch) {
    const uint64_t n = uint64_t(n_h) * n_w;
    if (n == 0u || n > max_patches) {
        throw std::invalid_argument("tower: a grid of " + std::to_string(n_h) + " by " + std::to_string(n_w) +
                                    " patches, of 1 to " + std::to_string(max_patches));
    }
    State &s = *state_;
    Lap lap;
    s.lay_rope(n_h, n_w);
    s.dense(patches, n, s.patch, s.x.data());
    times.embed += lap();
    for (size_t b = 0; b < s.blocks.size(); ++b) {
        s.block(s.blocks[b], n, times);
        if (watch) {
            watch->block(uint32_t(b), s.x.data());
        }
    }
    lap();
    s.rms_norm(s.x.data(), n, s.norm.data(), s.xn.data());
    times.norm += lap();
    s.align(n_h, n_w, rows);
    times.align += lap();
}

void Dsv41Tower::span(const uint16_t *rows, uint32_t t_h, uint32_t t_w, uint16_t *span) const {
    const State &s = *state_;
    uint16_t *to = std::copy_n(s.image_start.data(), row_dim, span);
    for (uint32_t r = 0; r < t_h; ++r) {
        to = std::copy_n(rows + size_t(r) * t_w * row_dim, size_t(t_w) * row_dim, to);
        to = std::copy_n(s.image_newline.data(), row_dim, to);
    }
    std::copy_n(s.image_end.data(), row_dim, to);
}

namespace {

std::vector<uint16_t> tensor(const SafetensorsSet &set, const std::string &name,
                             std::initializer_list<uint64_t> shape) {
    const SafetensorsTensor &t = set.require(name, st_bf16, std::span<const uint64_t>(shape.begin(), shape.size()));
    std::vector<uint16_t> values(t.bytes / 2u);
    set.read(t, 0u, t.bytes, values.data());
    return values;
}

Dsv41TowerDense dense_tensor(const SafetensorsSet &set, const std::string &name, uint64_t out, uint64_t in, bool bias) {
    return {out, in, tensor(set, name + ".weight", {out, in}),
            bias ? tensor(set, name + ".bias", {out}) : std::vector<uint16_t>()};
}

} // namespace

Dsv41TowerTensors dsv41_tower_tensors(const char *path) {
    const SafetensorsSet set(path);
    Dsv41TowerTensors w;
    w.patch = dense_tensor(set, "vision.patch_embed.proj", dim, patch_values, true);
    for (uint32_t b = 0; b < TT_TOWER_BLOCKS; ++b) {
        const std::string p = "vision.blocks." + std::to_string(b) + ".";
        w.blocks.push_back({tensor(set, p + "norm1.weight", {dim}), tensor(set, p + "norm2.weight", {dim}),
                            dense_tensor(set, p + "attn.wqkv", 3u * dim, dim, true),
                            dense_tensor(set, p + "attn.wo", dim, dim, true),
                            dense_tensor(set, p + "mlp.w1", 2u * hidden, dim, false),
                            dense_tensor(set, p + "mlp.w2", dim, hidden, false)});
    }
    w.norm = tensor(set, "vision.norm.weight", {dim});
    w.align1 = dense_tensor(set, "aligner.w1", row_dim, align_in, true);
    w.align2 = dense_tensor(set, "aligner.w2", row_dim, row_dim, true);
    w.image_start = tensor(set, "image_start", {row_dim});
    w.image_end = tensor(set, "image_end", {row_dim});
    w.image_newline = tensor(set, "image_newline", {row_dim});
    return w;
}

Dsv41TowerDistance dsv41_tower_distance(const uint16_t *got, const uint16_t *want, size_t rows, size_t cols) {
    Dsv41TowerDistance d;
    d.rows = rows;
    for (size_t r = 0; r < rows; ++r) {
        double dot = 0, gg = 0, ww = 0, diff = 0;
        for (size_t i = 0; i < cols; ++i) {
            const double g = double(bf16_value(got[r * cols + i])), w = double(bf16_value(want[r * cols + i]));
            dot += g * w;
            gg += g * g;
            ww += w * w;
            diff += (g - w) * (g - w);
        }
        const double error = std::sqrt(diff / ww), cosine = dot / std::sqrt(gg * ww);
        d.worst_error = std::max(d.worst_error, error);
        d.worst_cosine = std::min(d.worst_cosine, cosine);
        d.mean_error += error / double(rows);
        d.mean_cosine += cosine / double(rows);
        d.far += cosine < dsv41_tower_far_cosine ? 1u : 0u;
    }
    return d;
}

namespace {

// A reference case (tools/dsv41_tower_ref.py): its grid, patches and rows, and its blocks' outputs where it has them.
struct Reference {
    uint32_t n_h = 0, n_w = 0;
    std::vector<uint16_t> patches, tower, rows;
    std::vector<std::vector<uint16_t>> blocks;
};

Reference reference(const char *path) {
    const SafetensorsSet set(path);
    int32_t grid[4];
    const uint64_t four[] = {4u};
    set.read(set.require("grid", st_i32, four), 0u, sizeof(grid), grid);
    Reference ref;
    ref.n_h = uint32_t(grid[0]);
    ref.n_w = uint32_t(grid[1]);
    const uint64_t n = uint64_t(ref.n_h) * ref.n_w, tokens = uint64_t(grid[2]) * uint64_t(grid[3]);
    ref.patches = tensor(set, "patches", {n, patch_values});
    ref.tower = tensor(set, "tower", {n, dim});
    ref.rows = tensor(set, "rows", {tokens, row_dim});
    ref.blocks.resize(TT_TOWER_BLOCKS);
    for (uint32_t b = 0; b < TT_TOWER_BLOCKS; ++b) {
        const std::string name = "block." + std::to_string(b) + ".out";
        if (set.find(name)) {
            ref.blocks[b] = tensor(set, name, {n, dim});
        }
    }
    return ref;
}

// The first block whose stream has a row far from the reference's, and each compared block's far rows.
struct BlockWatch : Dsv41TowerWatch {
    const Reference &ref;
    std::string far;
    explicit BlockWatch(const Reference &r) : ref(r) {}
    void block(uint32_t b, const uint16_t *stream) override {
        if (b >= ref.blocks.size() || ref.blocks[b].empty()) {
            return;
        }
        const Dsv41TowerDistance d = dsv41_tower_distance(stream, ref.blocks[b].data(), size_t(ref.n_h) * ref.n_w, dim);
        char text[96];
        std::snprintf(text, sizeof(text), " %u:%zu(%.4f)", b, d.far, d.mean_error);
        far += text;
    }
};

std::vector<int> cpu_list(const std::string &text) {
    std::vector<int> cpus;
    for (size_t at = 0; text != "-" && at < text.size();) {
        size_t used = 0;
        cpus.push_back(std::stoi(text.substr(at), &used));
        at += used + 1u;
    }
    return cpus;
}

} // namespace

int dsv41_tower_bench_main(int argc, char **argv) {
    if (argc < 7) {
        std::fprintf(stderr,
                     "usage: %s dsv41-tower-bench WEIGHTS THREADS CPUS KERNELS RUNS REFERENCE...\n"
                     "  The image tower and aligner on this host's CPU over reference cases\n"
                     "  (tools/dsv41_tower_ref.py): each case's seconds by stage, the best of RUNS, and its\n"
                     "  aligner rows' distance to the reference's. WEIGHTS: the release's directory or the\n"
                     "  tower's one file. CPUS: a cpu a thread, comma separated, or - for threads not pinned.\n"
                     "  KERNELS: avx512 or model.\n",
                     argv[0]);
        return 2;
    }
    try {
        const std::string kind = argv[5];
        if (kind != "avx512" && kind != "model") {
            throw std::invalid_argument("tower bench: KERNELS is avx512 or model");
        }
        const Dsv41TowerOptions options{uint32_t(std::stoul(argv[3])), cpu_list(argv[4]), kind == "model"};
        const size_t runs = std::stoul(argv[6]);
        Lap lap;
        std::unique_ptr<Dsv41Tower> tower;
        {
            const Dsv41TowerTensors tensors = dsv41_tower_tensors(argv[2]);
            const double read = lap();
            tower = std::make_unique<Dsv41Tower>(tensors, options);
            std::printf("dsv41 tower: %u threads, %s kernels; the tensors read in %.2f s, packed in %.2f s\n",
                        options.threads, kind.c_str(), read, lap());
        }
        std::vector<uint16_t> rows(max_tokens * row_dim);
        for (int a = 7; a < argc; ++a) {
            const Reference ref = reference(argv[a]);
            const size_t tokens = size_t(dsv41_tower_grid(ref.n_h)) * dsv41_tower_grid(ref.n_w);
            double best = 0;
            Dsv41TowerTimes best_times;
            BlockWatch watch(ref);
            for (size_t run = 0; run < runs; ++run) {
                Dsv41TowerTimes times;
                lap();
                tower->run(ref.patches.data(), ref.n_h, ref.n_w, rows.data(), times, run == 0u ? &watch : nullptr);
                const double seconds = lap();
                if (run == 0u || seconds < best) {
                    best = seconds;
                    best_times = times;
                }
            }
            const Dsv41TowerDistance d = dsv41_tower_distance(rows.data(), ref.rows.data(), tokens, row_dim);
            const Dsv41TowerTimes &t = best_times;
            std::printf("dsv41 tower: %s: %u by %u = %zu patches, %zu tokens: %.3f s an image (embed %.3f, norm "
                        "%.3f, qkv %.3f, attention %.3f, wo %.3f, w1 %.3f, swiglu %.3f, w2 %.3f, the aligner "
                        "%.3f); its rows against the reference: relative error %.4f mean, %.4f worst, cosine %.6f "
                        "mean, %.6f worst, %zu of %zu rows under %.2f\n",
                        argv[a], ref.n_h, ref.n_w, size_t(ref.n_h) * ref.n_w, tokens, best, t.embed, t.norm, t.qkv,
                        t.attention, t.wo, t.w1, t.swiglu, t.w2, t.align, d.mean_error, d.worst_error, d.mean_cosine,
                        d.worst_cosine, d.far, d.rows, dsv41_tower_far_cosine);
            std::printf("dsv41 tower: %s: the stream's far rows and mean error by block:%s\n", argv[a],
                        watch.far.c_str());
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
