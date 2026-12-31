#include <torch/script.h>
#include <mutex>

extern "C" int juan_rgb(const char*, size_t, uint8_t*);

extern "C" int juan_image(const char* input, size_t n, float* rows) {
    static std::mutex lock;
    std::lock_guard guard(lock);
    try {
        const auto path = std::getenv("JUAN_VISION");
        if (!path || !*path) return 1;
        c10::InferenceMode inference;
        auto rgb = at::empty({448,448,3}, at::kByte);
        if (juan_rgb(input,n,rgb.data_ptr<uint8_t>())) return 1;
        static auto encoder = torch::jit::load(path,at::kCPU);
        auto result = encoder.forward({rgb}).toTensor().contiguous();
        if (result.dim()!=2 || result.size(0)!=196 || result.size(1)!=2048) return 2;
        std::copy_n(result.data_ptr<float>(),196*2048,rows);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"Juan vision: %s\n",e.what());
        return 2;
    }
}
