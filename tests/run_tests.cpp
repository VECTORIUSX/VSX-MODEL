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
}
