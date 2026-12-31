#include "gpu_engine.hpp"
#include <cstdlib>
#include "../image.hpp"

namespace {
std::unique_ptr<qwen4::Weights> weights;
std::unique_ptr<qwen4::GpuModel> model;
}

void clef_load(int context) {
    const char* path = std::getenv("JUAN_QWEN4_GGUF");
    if (!path || !*path) throw std::invalid_argument("missing JUAN_QWEN4_GGUF");
    weights = std::make_unique<qwen4::Weights>(path);
    model = std::make_unique<qwen4::GpuModel>(*weights, context, false);
}

std::vector<float> clef_prefill(const uint32_t* ids, size_t count, const char* image, size_t bytes) {
    std::vector<int> tokens(ids, ids+count);
    auto plan = bytes ? juan_image::encode(tokens,image,bytes) : qwen4::VisionPrompt{};
    return model->clef_hidden(tokens,std::move(plan));
}
