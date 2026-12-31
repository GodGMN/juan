#include <algorithm>
#include "gpu_engine.hpp"
#include "joint.hpp"
#include "image.hpp"
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <cmath>
#include <stdexcept>

namespace {
using Model = qwen4::GpuModel;
constexpr auto end = Model::PrefixPoint::PromptEnd;
constexpr auto branch = Model::PrefixPoint::ChunkBoundary;
std::unique_ptr<qwen4::Weights> weights;
std::unique_ptr<Model> model;
std::unique_ptr<juan_joint::Head> joint;
Model::PrefixSnapshot prefixes[2];
int active = -1;
std::vector<int> shared;
std::mutex workspace;

void warm(const std::vector<int>& input, int lang) {
    if (!model) {
        const char* path = std::getenv("JUAN_QWEN4_GGUF");
        if (!path || !*path) throw std::invalid_argument("missing GGUF path");
        std::vector<std::string> adapters;
        if (const char* adapter = std::getenv("JUAN_QWEN4_LORA"); adapter && *adapter)
            adapters.emplace_back(adapter);
        if (const char* file = std::getenv("JUAN_QWEN4_JOINT"); file && *file) {
            if (adapters.empty()) throw std::invalid_argument("Juan joint head requires the v5 LoRA");
            joint = std::make_unique<juan_joint::Head>(file);
        }
        weights = std::make_unique<qwen4::Weights>(path, "", adapters);
        model = std::make_unique<Model>(*weights, 4096, false);
    }
    shared.clear();
    model->reset();
    model->prefill(input, false);
    model->save_prefix(end);
    prefixes[lang] = model->snapshot_prefix(0);
    active = lang;
}

void restore(int lang, const std::vector<int>& input, size_t reuse) {
    const auto& prefix = prefixes[lang];
    if (active != lang) {
        shared.clear();
        model->import_prefix(prefix);
        active = lang;
    }
    if (reuse && shared.size() == reuse && std::equal(shared.begin(), shared.end(), input.begin())) {
        if (model->restore_prefix(branch) != prefix.position + int(reuse))
            throw std::runtime_error("invalid context checkpoint");
    } else {
        shared.clear();
        if (model->restore_prefix(end) != prefix.position)
            throw std::runtime_error("invalid system checkpoint");
        if (reuse) {
            shared.assign(input.begin(), input.begin()+reuse);
            model->prefill(shared, false);
            model->save_prefix(branch);
        }
    }
}

struct Row {
    std::vector<int> ids;
    const uint64_t* choices;
    size_t n, reuse;
    double* scores;
};

void score(const float* logits, size_t vocab, const Row& row) {
    if (!vocab) throw std::runtime_error("empty Qwen4 logits");
    const double peak = *std::max_element(logits, logits+vocab);
    double sum = 0;
    for (size_t i=0; i<vocab; ++i) sum += std::exp(logits[i]-peak);
    const double z = peak + std::log(sum);
    if (!std::isfinite(z)) throw std::runtime_error("non-finite Qwen4 logits");
    for (size_t i=0; i<row.n; ++i) {
        if (row.choices[i] >= vocab) throw std::invalid_argument("token outside vocabulary");
        row.scores[i] = logits[row.choices[i]] - z;
    }
}

void predict(int lang, const std::vector<Row>& rows) {
    if (!model || prefixes[lang].position <= 0) throw std::runtime_error("cold Qwen4 prefix");
    const bool trace = std::getenv("JUAN_QWEN4_TRACE") != nullptr;
    for (size_t i=0; i<rows.size();) {
        const auto& first = rows[i];
        const auto reuse = first.reuse;
        const auto before = trace ? model->expert_counters().upload_bytes : 0;
        restore(lang, first.ids, reuse);
        std::vector<int> tokens(first.ids.begin()+reuse, first.ids.end());
        size_t next = i+1;
#ifdef JUAN_MOE_BATCH
        std::vector<int> ends{int(tokens.size())};
        const size_t limit = std::min(model->prefill_chunk_size(), 4096-model->position());
        // Tintero uses FP16 down projections for short IQ3 rows. Keep those
        // prompts on that path instead of crossing the INT8 threshold by packing.
        while (tokens.size() >= 32 && next < rows.size()) {
            const auto& r = rows[next];
            if (r.reuse != reuse || r.ids.size()-reuse < 32 || tokens.size()+r.ids.size()-reuse > limit ||
                !std::equal(first.ids.begin(), first.ids.begin()+reuse, r.ids.begin())) break;
            tokens.insert(tokens.end(), r.ids.begin()+reuse, r.ids.end());
            ends.push_back(int(tokens.size()));
            ++next;
        }
        if (ends.size() > 1) {
            auto logits = model->juan_batch(tokens, ends, reuse ? branch : end);
            if (logits.empty() || logits.size()%ends.size()) throw std::runtime_error("invalid batch logits");
            const size_t vocab = logits.size()/ends.size();
            for (size_t j=i; j<next; ++j) {
                const auto& row = rows[j];
                score(logits.data()+(j-i)*vocab, vocab, row);
                // Quantized routing can move a close decision across a threshold.
                // Recheck uncertain rows with the original single-prompt arithmetic.
                double mass = 0, best = 0;
                for (size_t k=0; k<row.n; ++k) {
                    const double p = std::exp(row.scores[k]);
                    mass += p;
                    best = std::max(best, p);
                }
                if (best < 0.8*mass || mass < 0.1) {
                    restore(lang, row.ids, reuse);
                    std::vector<int> suffix(row.ids.begin()+reuse, row.ids.end());
                    auto single = model->prefill(suffix);
                    score(single.data(), single.size(), row);
                }
            }
        } else
#endif
        {
            next = i+1;
            tokens.resize(first.ids.size()-reuse);
            auto logits = model->prefill(tokens);
            score(logits.data(), logits.size(), first);
        }
        if (trace) std::fprintf(stderr, "juan moe rows=%zu tokens=%zu expert_upload=%zu\n",
            next-i, tokens.size(), model->expert_counters().upload_bytes-before);
        i = next;
    }
}

int failed(const std::exception& e) {
    active = -1;
    std::fprintf(stderr, "juan qwen4: %s\n", e.what());
    return 1;
}
}

#ifdef JUAN_MOE_BATCH
namespace {
std::vector<Row> unpack(uint64_t lang, const uint64_t* data, size_t length, double* out, size_t capacity) {
    std::vector<Row> rows;
    if (lang > 1 || !length || !data || !out) throw std::invalid_argument("invalid Juan request");
    while (length) {
        if (length < 3 || rows.size() >= 8) throw std::invalid_argument("invalid Juan header");
        const size_t count = data[0], n = data[1], reuse = data[2];
        data += 3;
        length -= 3;
        if (reuse >= count || count > 4096 || !n || n > capacity || count > length || n > length-count)
            throw std::invalid_argument("invalid Juan row");
        if (std::any_of(data, data+count+n, [](uint64_t id) { return id >= 248320; }))
            throw std::invalid_argument("invalid Juan token");
        rows.push_back({std::vector<int>(data,data+count),data+count,n,reuse,out});
        data += count+n;
        length -= count+n;
        out += n;
        capacity -= n;
    }
    if (capacity) throw std::invalid_argument("invalid Juan output size");
    return rows;
}
}

extern "C" int juan_qwen4_batch(uint64_t lang, const uint64_t* data, size_t length,
                                 double* out, size_t capacity) {
    std::lock_guard lock(workspace);
    try {
        auto rows = unpack(lang, data, length, out, capacity);
        for (const auto& row : rows)
            if (row.ids.size()+prefixes[lang].position > 4096) return 1;
        predict(lang,rows);
        return 0;
    } catch (const std::exception& e) { return failed(e); }
}

extern "C" int juan_qwen4_image(uint64_t lang, const uint64_t* data, size_t length, const char* image, size_t bytes,
                                 double* out, size_t capacity) {
    std::lock_guard lock(workspace);
    if (!joint || !model || lang > 1 || prefixes[lang].position <= 0) return 1;
    try {
        auto rows = unpack(lang, data, length, out, capacity);
        std::vector<int> tokens, ends;
        if (bytes) {
            tokens.push_back(248053);
            tokens.insert(tokens.end(),196,248056);
            tokens.push_back(248054);
            tokens.push_back(198);
        }
        std::vector<std::vector<int>> choices;
        for (const auto& row : rows) {
            if (row.reuse || row.n > 14) return 1;
            // Status 2 lets the caller retry independent questions from the original prompts.
            if (tokens.size()+row.ids.size()+prefixes[lang].position > 4096) return 2;
            tokens.insert(tokens.end(), row.ids.begin(), row.ids.end());
            ends.push_back(int(tokens.size()));
            choices.emplace_back(row.choices, row.choices+row.n);
        }
        restore(lang, tokens, 0);
        if (bytes) {
            std::vector<int> full(prefixes[lang].position,0);
            full.insert(full.end(),tokens.begin(),tokens.end());
            model->set_image_prompt(juan_image::encode(full,image,bytes));
        }
        qwen4::Vec hidden;
        auto logits = model->juan_batch(tokens, ends, end, &hidden);
        if (logits.empty() || logits.size()%rows.size() || hidden.size() != rows.size()*2048)
            throw std::runtime_error("invalid Juan joint tensor dimensions");
        const size_t vocab = logits.size()/rows.size();
        for (size_t i=0; i<rows.size(); ++i)
            score(logits.data()+i*vocab, vocab, rows[i]);
        std::vector<double> scores(out, out+capacity);
        joint->apply(hidden.data(), 2048, choices, scores);
        std::copy(scores.begin(), scores.end(), out);
        if (std::getenv("JUAN_QWEN4_TRACE"))
            std::fprintf(stderr, "juan joint rows=%zu tokens=%zu\n", rows.size(), tokens.size());
        return 0;
    } catch (const std::exception& e) { return failed(e); }
}
extern "C" int juan_qwen4_joint(uint64_t lang, const uint64_t* data, size_t length,
                                 double* out, size_t capacity) {
    return juan_qwen4_image(lang,data,length,nullptr,0,out,capacity);
}
#endif

extern "C" int juan_qwen4_group(const uint64_t* ids, size_t count, uint64_t language,
                           const uint64_t* choices, size_t n, double* out, size_t capacity, size_t reuse) {
    std::lock_guard lock(workspace);
    if (language > 1 || !count || count > 4096 || n != capacity || reuse >= count) return 1;
    try {
        std::vector<int> input(ids, ids+count);
        if (!n) warm(input, language);
        else {
            if (count+prefixes[language].position > 4096) return 1;
            predict(language, {{std::move(input), choices, n, reuse, out}});
        }
        return 0;
    } catch (const std::exception& e) { return failed(e); }
}

extern "C" int juan_qwen4(const uint64_t* ids, size_t count, uint64_t language,
                           const uint64_t* choices, size_t n, double* out, size_t capacity) {
    return juan_qwen4_group(ids, count, language, choices, n, out, capacity, 0);
}

// A distinct symbol prevents older libraries silently running the base model.
extern "C" int juan_qwen4_v5(const uint64_t* ids, size_t count, uint64_t language,
                              const uint64_t* choices, size_t n, double* out, size_t capacity) {
    const char* path = std::getenv("JUAN_QWEN4_LORA");
    if (!path || !*path) return 1;
    return juan_qwen4(ids, count, language, choices, n, out, capacity);
}
