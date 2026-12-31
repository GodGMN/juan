// Deterministic substitute for the GPU only in the CPU equivalence test.
#include <cstdint>
#include <vector>
void clef_load(int) {}
std::vector<float> clef_prefill(const uint32_t* ids, std::size_t n) {
    std::vector<float> hidden(n*2048);
    for (std::size_t i = 0; i < hidden.size(); ++i)
        hidden[i] = float(int((i + ids[i/2048]) % 127) - 63) / 64;
    return hidden;
}
