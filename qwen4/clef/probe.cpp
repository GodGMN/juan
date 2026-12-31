// Test-only bridge to the same full-sequence prefill used in production.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <exception>
#include <cstdio>

std::vector<float> clef_prefill(const uint32_t*, size_t, const char*, size_t);
extern "C" int inspect_prefill(const uint32_t* ids, size_t count, float* states) {
    try {
        const auto result = clef_prefill(ids, count, nullptr, 0);
        if (result.size() != count * 2048) return -1;
        std::copy(result.begin(), result.end(), states);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Clef probe: %s\n", e.what());
        return -1;
    }
}
