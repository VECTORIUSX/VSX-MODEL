#include <cstdio>
#include "test_util.hpp"
#include "../src/tensor.h"
#include "../src/gemm.h"
#include "../src/config.h"

using namespace vsx;

void test_tensor();
void test_gemm();

void run_all_tests() {
    std::printf("test suite started\n");
    test_tensor();
    test_gemm();
}

void test_tensor() {
    vsx::Tensor A, B, C;
    A.resize(3, 4); B.resize(4, 5); C.resize(3, 5); C.zeros();
    uint64_t seed = 42;
    fill_rand(A, 1.0f, seed);
    fill_rand(B, 1.0f, seed);
    matmul(A, B, C);
    // hand-computed reference using the same fill (deterministic xorshift)
    vsx::Tensor D; D.resize(3, 5); D.zeros();
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 5; j++)
            for (int k = 0; k < 4; k++)
                D.at(i, j) += A.at(i, k) * B.at(k, j);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 5; j++)
            CHECK_NEAR(C.at(i, j), D.at(i, j), 1e-4);
}

void test_gemm() {
    uint64_t seed = 7;
    const int M = 96, N = 256, K = 256;   // N%8==0, K%8==0
    vsx::Tensor A, B, C, R;
    A.resize(M, K); B.resize(K, N); C.resize(M, N); R.resize(M, N);
    fill_rand(A, 1.0f, seed); fill_rand(B, 1.0f, seed); C.zeros(); R.zeros();
    vsx::matmul(A, B, R);
    vsx::gemm(M, N, K, A.data(), B.data(), C.data(), vsx::kThreads);
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            CHECK_NEAR(C.at(i, j), R.at(i, j), 2e-2);

    auto check_case = [](int m, int n, int k, int threads) {
        uint64_t s = 3;
        vsx::Tensor a, b, c, r;
        a.resize(m, k); b.resize(k, n); c.resize(m, n); r.resize(m, n);
        fill_rand(a, 1.0f, s); fill_rand(b, 1.0f, s); c.zeros(); r.zeros();
        vsx::matmul(a, b, r);
        vsx::gemm(m, n, k, a.data(), b.data(), c.data(), threads);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                CHECK_NEAR(c.at(i, j), r.at(i, j), 2e-2);
    };

    check_case(13, 15, 257, vsx::kThreads);  // scalar tail (N%8!=0), threaded
    check_case(5, 8, 8, vsx::kThreads);      // threads > M
    check_case(16, 16, 13, vsx::kThreads);   // K%8!=0
    check_case(96, 256, 256, 1);             // single-threaded path
}
