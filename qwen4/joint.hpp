#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace juan_joint {

// JUANJH01 is the fixed v5 architecture emitted by scripts/export_joint.py.
class Head {
    static constexpr int hidden_size = 2048, width = 128, heads = 4;
    static constexpr int head_size = width / heads;
    static constexpr std::array<int, 14> tokens{
        13602, 8725, 13421, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41};
    template<int N> using Row = std::array<float, N>;

    static void read(std::istream& src, float* dst, size_t count) {
        if (!src.read(reinterpret_cast<char*>(dst), count * sizeof(float)) ||
            !std::all_of(dst, dst + count, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid Juan joint tensor");
    }

    template<int N> struct Norm {
        Row<N> weight, bias;

        void load(std::istream& src) {
            read(src, weight.data(), N);
            read(src, bias.data(), N);
        }

        Row<N> operator()(const float* x) const {
            double mean = 0, variance = 0;
            for (int i = 0; i < N; ++i) mean += x[i];
            mean /= N;
            for (int i = 0; i < N; ++i) variance += (x[i] - mean) * (x[i] - mean);
            const double scale = 1.0 / std::sqrt(variance / N + 1e-5);
            Row<N> y;
            for (int i = 0; i < N; ++i) y[i] = (x[i] - mean) * scale * weight[i] + bias[i];
            return y;
        }
    };

    template<int In, int Out> struct Linear {
        std::vector<float> weight;
        Row<Out> bias;

        void load(std::istream& src) {
            weight.resize(In * Out);
            read(src, weight.data(), weight.size());
            read(src, bias.data(), Out);
        }

        Row<Out> operator()(const Row<In>& x) const {
            auto y = bias;
            for (int i = 0; i < In; ++i)
                for (int j = 0; j < Out; ++j)
                    y[j] += x[i] * weight[i * Out + j];
            return y;
        }
    };

    Norm<hidden_size> input_norm;
    Linear<hidden_size, width> query;
    std::array<Row<width>, tokens.size()> label;
    Linear<1, width> score;
    Linear<width, 3 * width> qkv;
    Linear<width, width> projection;
    Linear<width, 2 * width> up;
    Linear<2 * width, width> down;
    Norm<width> norm1, norm2;
    Linear<width, 1> delta;

    void mix(std::vector<Row<width>>& x) const {
        const size_t n = x.size();
        std::vector<Row<3 * width>> packed;
        packed.reserve(n);
        for (const auto& pair : x) packed.push_back(qkv(norm1(pair.data())));
        std::vector<float> attn(n);
        for (size_t i = 0; i < n; ++i) {
            Row<width> context{};
            for (int h = 0; h < width; h += head_size) {
                for (size_t j = 0; j < n; ++j) {
                    float dot = 0;
                    for (int k = h; k < h + head_size; ++k)
                        dot += packed[i][k] * packed[j][width + k];
                    attn[j] = dot / std::sqrt(float(head_size));
                }
                const float peak = *std::max_element(attn.begin(), attn.end());
                float sum = 0;
                for (float& a : attn) {
                    a = std::exp(a - peak);
                    sum += a;
                }
                for (size_t j = 0; j < n; ++j) {
                    const float p = attn[j] / sum;
                    for (int k = h; k < h + head_size; ++k)
                        context[k] += p * packed[j][2 * width + k];
                }
            }
            const auto update = projection(context);
            for (int k = 0; k < width; ++k) x[i][k] += update[k];
            auto mid = up(norm2(x[i].data()));
            for (float& v : mid) v = std::max(0.f, v);
            const auto residual = down(mid);
            for (int k = 0; k < width; ++k) x[i][k] += residual[k];
        }
    }

    static double log_mass(const double* row, size_t n) {
        const double peak = *std::max_element(row, row + n);
        double total = 0;
        for (size_t j = 0; j < n; ++j) total += std::exp(row[j] - peak);
        const double value = peak + std::log(total);
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite Juan joint scores");
        return value;
    }

public:
    explicit Head(const char* path) {
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
        if (!path || !*path) throw std::invalid_argument("missing Juan joint checkpoint");
        std::ifstream src(path, std::ios::binary);
        char magic[8];
        if (!src.read(magic, sizeof magic) || !std::equal(magic, magic + 8, "JUANJH01"))
            throw std::runtime_error("expected JUANJH01 checkpoint");
        for (int expected : tokens) {
            int32_t id;
            if (!src.read(reinterpret_cast<char*>(&id), sizeof id) || id != expected)
                throw std::runtime_error("unexpected Juan joint label order");
        }
        input_norm.load(src);
        query.load(src);
        for (auto& embedding : label) read(src, embedding.data(), width);
        score.load(src);
        qkv.load(src);
        projection.load(src);
        up.load(src);
        down.load(src);
        norm1.load(src);
        norm2.load(src);
        delta.load(src);
        if (src.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("unexpected data after Juan joint checkpoint");
    }

    void apply(const float* hidden, int hidden_width, const std::vector<std::vector<int>>& choices,
               std::vector<double>& scores) const {
        if (!hidden || hidden_width != hidden_size || choices.empty() || choices.size() > 8)
            throw std::invalid_argument("invalid Juan joint hidden shape");
        std::vector<Row<width>> pairs;
        pairs.reserve(choices.size() * tokens.size());
        for (size_t i = 0; i < choices.size(); ++i) {
            const auto& ids = choices[i];
            const size_t offset = pairs.size();
            if (ids.empty() || ids.size() > tokens.size() || offset + ids.size() > scores.size())
                throw std::invalid_argument("invalid Juan joint option count");
            const auto q = query(input_norm(hidden + i * hidden_size));
            const double mass = log_mass(scores.data() + offset, ids.size());
            std::array<bool, tokens.size()> seen{};
            for (int id : ids) {
                const size_t index = std::find(tokens.begin(), tokens.end(), id) - tokens.begin();
                if (index == tokens.size() || seen[index])
                    throw std::invalid_argument("unsupported or repeated Juan joint token");
                seen[index] = true;
                auto pair = score({float(scores[pairs.size()] - mass)});
                for (int k = 0; k < width; ++k) pair[k] += q[k] + label[index][k];
                pairs.push_back(pair);
            }
        }
        if (pairs.size() != scores.size()) throw std::invalid_argument("extra Juan joint scores");
        mix(pairs);
        // Keep the full-vocabulary valid mass used by Juan's refusal policy.
        auto adjusted = scores;
        size_t start = 0;
        for (const auto& ids : choices) {
            const size_t stop = start + ids.size();
            for (size_t j = start; j < stop; ++j) adjusted[j] += delta(pairs[j])[0];
            const double shift = log_mass(scores.data() + start, ids.size()) -
                                 log_mass(adjusted.data() + start, ids.size());
            for (size_t j = start; j < stop; ++j) adjusted[j] += shift;
            start = stop;
        }
        scores.swap(adjusted);
    }
};

} // namespace juan_joint
