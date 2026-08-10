#pragma once
#include <algorithm>
#include <thread>
#include <vector>
#include <immintrin.h>

namespace vsx {

inline void gemm_kernel_8x8(int M, int N, int K, const float* A, const float* B,
                            float* C, int r0, int r1) {
    const int KB = 64;
    for (int i = r0; i < r1; i += 8) {
        int iend = std::min(i + 8, r1), rows = iend - i;
        for (int jb = 0; jb < N; jb += 8) {
            __m256 acc[8];
            for (int r = 0; r < rows; r++) acc[r] = _mm256_setzero_ps();
            for (int kb = 0; kb < K; kb += KB) {
                int kend = std::min(kb + KB, K);
                for (int k = kb; k < kend; k++) {
                    __m256 b = _mm256_loadu_ps(B + (size_t)k * N + jb);
                    for (int r = 0; r < rows; r++) {
                        __m256 a = _mm256_set1_ps(A[(size_t)(i + r) * K + k]);
                        acc[r] = _mm256_fmadd_ps(a, b, acc[r]);
                    }
                }
            }
            for (int r = 0; r < rows; r++)
                _mm256_storeu_ps(C + (size_t)(i + r) * N + jb,
                                 _mm256_add_ps(
                                     _mm256_loadu_ps(C + (size_t)(i + r) * N + jb),
                                     acc[r]));
        }
    }
}

inline void gemm_tail_scalar(int M, int N, int K, const float* A, const float* B,
                             float* C, int r0, int r1) {
    for (int i = r0; i < r1; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.f;
            for (int k = 0; k < K; k++) s += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] += s;
        }
}

inline void gemm(int M, int N, int K, const float* A, const float* B, float* C,
                 int threads) {
    if (N % 8 != 0) {
        if (threads <= 1) gemm_tail_scalar(M, N, K, A, B, C, 0, M);
        else {
            std::vector<std::thread> ts;
            int chunk = (M + threads - 1) / threads;
            for (int t = 0; t < threads; t++) {
                int r0 = t * chunk, r1 = std::min(r0 + chunk, M);
                if (r0 < r1) ts.emplace_back([&, r0, r1] { gemm_tail_scalar(M, N, K, A, B, C, r0, r1); });
            }
            for (auto& t : ts) t.join();
        }
        return;
    }
    if (threads <= 1) gemm_kernel_8x8(M, N, K, A, B, C, 0, M);
    else {
        std::vector<std::thread> ts;
        int chunk = (M + threads - 1) / threads;
        for (int t = 0; t < threads; t++) {
            int r0 = t * chunk, r1 = std::min(r0 + chunk, M);
            if (r0 < r1) ts.emplace_back([&, r0, r1] { gemm_kernel_8x8(M, N, K, A, B, C, r0, r1); });
        }
        for (auto& t : ts) t.join();
    }
}

}  // namespace vsx
