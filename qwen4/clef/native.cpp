#include <torch/script.h>
#include <filesystem>
#include <mutex>

void clef_load(int);
std::vector<float> clef_prefill(const uint32_t*, size_t, const char*, size_t);
using Predict = int (*)(const uint32_t*, size_t, const int64_t*, size_t, const int64_t*, size_t, float*, const char*, size_t);
extern "C" int clef_tokenizer_init();
extern "C" int clef_request(const char*, size_t, char*, size_t, size_t, size_t, Predict);

namespace {
std::mutex workspace;
torch::jit::Module head;
at::Tensor embedding;
size_t context;
size_t questions;
using Rows = c10::List<c10::List<int64_t>>;

Rows rows(const int64_t* data, size_t n, size_t stride) {
    Rows result;
    for (size_t i = 0; i < n; ++i, data += stride)
        result.push_back(c10::List<int64_t>(at::ArrayRef<int64_t>(data, stride)));
    return result;
}

int predict(const uint32_t* ids, size_t n, const int64_t* fields, size_t nf,
            const int64_t* options, size_t no, float* scores, const char* image, size_t bytes) {
    try {
        c10::InferenceMode guard;
        auto hidden = clef_prefill(ids, n, image, bytes);
        if (hidden.size() != n * 2048) throw std::runtime_error("invalid prefill shape");
        const auto device = head.parameters().begin().operator*().device();
        auto h = at::from_blob(hidden.data(), {int64_t(n), 2048}, at::kFloat).to(device);
        std::vector<int64_t> indices(ids, ids+n);
        auto index = at::from_blob(indices.data(), {int64_t(n)}, at::kLong);
        auto lexical = embedding.index_select(0, index).to(device, at::kFloat);
        auto out = head.forward({h, lexical, rows(fields,nf,5), rows(options,no,3)})
                       .toTensor().cpu().contiguous();
        if (out.numel() != int64_t(no)) throw std::runtime_error("invalid logits shape");
        std::copy_n(out.data_ptr<float>(), no, scores);
        return 0;
    } catch (const std::invalid_argument&) { return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Clef inference: %s\n", e.what());
        return -1;
    }
}
}

extern "C" int juan_clef_init(uint64_t limit, uint64_t max_questions) {
    try {
        const auto* path = std::getenv("JUAN_CLEF_DIR");
        if (!path || limit < 128 || limit > 16384 || !max_questions || clef_tokenizer_init())
            throw std::invalid_argument("invalid Clef tokenizer or limits");
        context = limit;
        questions = max_questions;
        const std::string dir(path);
        const auto file = dir + "/lm_head.bf16";
        constexpr int64_t count = 248320LL * 2048;
        if (std::filesystem::file_size(file) != count * 2) throw std::invalid_argument("invalid lm_head");
        embedding = at::from_file(file, false, count, at::kBFloat16).view({248320,2048});
        clef_load(limit);
#ifdef CLEF_TEST_CPU
        head = torch::jit::load(dir + "/clef.pt", at::kCPU);
#else
        head = torch::jit::load(dir + "/clef.pt", at::Device(at::kCUDA, 0));
#endif
        head.eval();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Clef startup: %s\n", e.what());
        return -1;
    }
}

extern "C" int juan_clef(const char* body, size_t n, char* out, size_t capacity) {
    std::lock_guard lock(workspace);
    return clef_request(body, n, out, capacity, context, questions, predict);
}
