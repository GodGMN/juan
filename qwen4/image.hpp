#pragma once
#include "vision.hpp"
#include <cstdlib>
#include <dlfcn.h>
#include <sstream>

namespace juan_image {
inline qwen4::VisionPrompt encode(const std::vector<int>& ids, const char* data, size_t size) {
    using Encode = int (*)(const char*, size_t, float*);
    static auto fn = []() -> Encode {
        auto lib = dlopen("libjuan_vision.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) throw std::runtime_error(dlerror());
        auto encoder = reinterpret_cast<Encode>(dlsym(lib, "juan_image"));
        if (!encoder) throw std::runtime_error("missing juan_image");
        return encoder;
    }();
    std::vector<float> rows(196*2048);
    int status = fn(data,size,rows.data());
    if (status == 1) throw std::invalid_argument("expected a base64 PNG or JPEG with JUAN_VISION enabled");
    if (status) throw std::runtime_error("vision encoder failed");
    const int32_t header[] = {0x31455653,196,14,14,2048};
    std::stringstream stream;
    stream.write(reinterpret_cast<const char*>(header),sizeof header);
    stream.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(float));
    return qwen4::read_images(stream,ids,0,2048);
}
}
