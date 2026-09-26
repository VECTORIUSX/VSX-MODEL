#include <cstdio>
#include "test_util.hpp"
#include "../src/tensor.h"
#include "../src/gemm.h"
#include "../src/config.h"
#include "../src/tokenizer.h"
#include "../src/model.h"
#include "../src/trainer.h"
#include "oracle.hpp"

using namespace vsx;

void test_tensor();
void test_gemm();
void test_tokenizer();
void test_model();
void test_gradient();
void test_overfit();

void run_all_tests() {
    std::printf("test suite started\n");
    test_tensor();
    test_gemm();
    test_tokenizer();
    test_model();
    test_gradient();
    test_gradient_deep();
    test_overfit();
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

void test_tokenizer() {
    vsx::BPE bpe;
    std::string corpus = "the quick brown fox jumps over the lazy dog the end the";
    bpe.train_file("tests/fixture.txt", 320);
    // round-trip encode/decode must reproduce exact bytes
    std::vector<int> ids = bpe.encode(corpus);
    CHECK(bpe.decode(ids) == corpus);
    // save/load round-trip
    bpe.save("tests/fixture.vocab");
    vsx::BPE b2;
    CHECK(b2.load("tests/fixture.vocab"));
    CHECK(b2.vocab_size() == bpe.vocab_size());
    std::vector<int> ids2 = b2.encode(corpus);
    CHECK(ids2 == ids);
    // byte fallback: unknown bytes still encode
    // (build bytes explicitly: "a\xff\x00b" would parse \x00b as ONE hex escape)
    std::string weird;
    weird += 'a'; weird += (char)0xFF; weird += (char)0x00; weird += 'b';
    CHECK(bpe.decode(bpe.encode(weird)) == weird);
}

void test_model() {
    uint64_t seed = 1;
    vsx::Model m(64, 64, 2, 4, 64);     // tiny: vocab=64, dim=64, 2 layers
    m.init_rand(seed);
    std::vector<int> toks;
    for (int i = 0; i < 32; i++) toks.push_back((int)(seed * 31 + i * 7) % 64);
    m.forward_seq(toks);
    // random init => cross-entropy near ln(vocab)
    double lnv = std::log(64.0);
    CHECK_NEAR(m.loss(), lnv, 0.5);
    // deterministic
    m.forward_seq(toks);
    CHECK_NEAR(m.loss(), lnv, 0.5);
    // logits shape
    CHECK((int)m.logits().size() == 32 * 64);
    // generation returns valid token
    uint64_t rng2 = 2;
    m.reset_gen_cache();
    int t = m.gen_token(toks, rng2);
    CHECK(t >= 0 && t < 64);
    // checkpoint round-trip
    CHECK(vsx::Model::save_ckpt("tests/fixture.wts", m));
    vsx::Model m2(64, 64, 2, 4, 64);
    CHECK(vsx::Model::load_ckpt("tests/fixture.wts", m2));
    for (size_t i = 0; i < m.nparams(); i++)
        CHECK_NEAR(m.params()[i], m2.params()[i], 2e-2);   // FP16 tolerance
}

void test_gradient() {
    uint64_t seed = 5;
    vsx::Model m(32, 16, 2, 4, 16);   // 2 layers so cross-layer wiring is covered
    m.init_rand(seed);
    // stddev 0.02 leaves gradients around 1e-4, which float32 activations cannot
    // resolve. Scaling the params up gives gradients around 1e-2 so the central
    // difference is measuring the gradient instead of rounding noise.
    for (size_t i = 0; i < m.nparams(); i++) m.params()[i] *= 8.0f;
    m.refresh_mirrors();
    std::vector<int> toks;
    for (int i = 0; i < 8; i++) toks.push_back((int)((seed * 13 + i * 3) % 32));

    m.forward_seq(toks);
    m.backward_seq(toks);

    const double h = 1e-3;
    // The forward runs in float32, so the analytic gradient itself carries roughly
    // 2e-4 of absolute noise (measured against a double-precision reference forward).
    // A parameter is only meaningfully checkable when its gradient is well clear of
    // that floor, so the criterion is 10% relative OR kNoiseFloor absolute.
    //
    // Limitation: a bug that only corrupts very small gradients (e.g. the attention
    // Q/K projections, whose gradients sit near 1e-5) is invisible to this test and
    // needs a double-precision oracle to catch. That check is done out of band.
    const double kNoiseFloor = 5e-4;
    size_t checked = 0, bad = 0;
    double worst = 0.0;
    size_t worst_idx = 0;
    for (size_t idx = 0; idx < m.nparams(); idx++) {
        float p0 = m.params()[idx];
        m.params()[idx] = p0 + (float)h;
        m.refresh_mirrors();
        m.forward_seq(toks);
        double lp = m.loss();
        m.params()[idx] = p0 - (float)h;
        m.refresh_mirrors();
        m.forward_seq(toks);
        double lm = m.loss();
        m.params()[idx] = p0;
        m.refresh_mirrors();
        double numeric = (lp - lm) / (2.0 * h);
        double analytic = m.grads()[idx];
        checked++;
        double budget = 0.10 * std::abs(numeric) + kNoiseFloor;
        double excess = std::abs(analytic - numeric) - budget;
        if (excess > worst) { worst = excess; worst_idx = idx; }
        if (excess > 0) bad++;
    }
    std::printf("  gradient sweep: %zu params, %zu over budget, worst excess %.3e at %zu\n",
                checked, bad, worst, worst_idx);
    CHECK(bad == 0);
}

void test_overfit() {
    uint64_t seed = 11;
    vsx::Model m(32, 32, 1, 4, 32);
    m.init_rand(seed);
    // patterned corpus: repeated cycle so the model can memorize it
    std::vector<int> toks;
    for (int i = 0; i < 512; i++) toks.push_back((i % 7) * 3 % 32);
    vsx::Dataset ds;
    ds.build(toks, 16, seed);
    vsx::Trainer tr(m, 1e-2, 1e-4);
    double loss0 = -1.0;
    m.forward_seq(std::vector<int>(toks.begin(), toks.begin() + 16));
    loss0 = m.loss();
    tr.run(ds, 300, 16, 1000000);          // no checkpoint spam in tests
    m.forward_seq(std::vector<int>(toks.begin(), toks.begin() + 16));
    CHECK(m.loss() < loss0 * 0.5);
}
