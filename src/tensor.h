#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

namespace vsx {

struct Tensor {
    int rows = 0, cols = 0;
    std::vector<float> d;

    void resize(int r, int c) { rows = r; cols = c; d.assign((size_t)r * c, 0.f); }
    void zeros() { std::fill(d.begin(), d.end(), 0.f); }
    float* data() { return d.data(); }
    const float* data() const { return d.data(); }
    float& at(int r, int c) { return d[(size_t)r * cols + c]; }
    float at(int r, int c) const { return d[(size_t)r * cols + c]; }
};

inline uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

inline void fill_rand(Tensor& t, float scale, uint64_t& seed) {
    for (float& v : t.d) v = (float)(xorshift64(seed) >> 40) * 2.0f / 16777216.0f - 1.0f * scale;
}

// Scalar correctness oracle used by tests to validate the SIMD GEMM kernel.
// Accumulates C += A*B: the caller MUST zero C first.
inline void matmul(const Tensor& A, const Tensor& B, Tensor& C) {
    assert(A.cols == B.rows);
    assert(C.rows == A.rows && C.cols == B.cols);
    for (int i = 0; i < A.rows; i++)
        for (int j = 0; j < B.cols; j++) {
            float s = 0.f;
            for (int k = 0; k < A.cols; k++)
                s += A.at(i, k) * B.at(k, j);
            C.at(i, j) += s;
        }
}

}  // namespace vsx
