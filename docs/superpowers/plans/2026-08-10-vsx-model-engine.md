# vsx.exe From-Scratch Model Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `vsx.exe`, a single standalone Windows 64-bit executable containing a from-scratch BPE tokenizer, decoder-only transformer, manual-backprop trainer, system-agent shell with XML tag execution, and an OpenAI-compatible HTTP server — trained entirely by the user on their own corpus.

**Architecture:** Modular C++17 source compiled to ONE exe. The brain (tokenizer + transformer + trainer) runs on a cache-blocked AVX2 8x8 FMA GEMM kernel, 4 threads, FP16 weight storage. The agent shell intercepts `<write_file>/<read_file>/<run_cmd>` tags from generated text and executes them natively. A Winsock2 HTTP server exposes `POST /v1/chat/completions`.

**Tech Stack:** C++17, MSVC (`cl`) via `build.bat` (VS 2022 installed on target), AVX2 intrinsics, Win32 (`CreateProcessA`, Winsock2). Zero third-party libraries — hand-rolled JSON, hand-rolled test harness.

## Global Constraints

- Compile flags (MSVC): `/O2 /EHsc /std:c++17 /arch:AVX2` + link `ws2_32.lib`. MinGW equivalent: `g++ -O3 -std=c++17 -march=native -ffast-math -lws2_32`.
- SIMD policy: FP32 compute, AVX2 `_mm256_fmadd_ps`, 8x8 register-blocked, cache-blocked (KB=64, JB=8), scalar tail fallback.
- Threading: exactly 4 worker threads (`kThreads = 4`), split over the M (row) dimension.
- Memory: flat 1D `std::vector<float>` param buffers; model params contiguous with a layout offset table; no per-call allocation in hot loops.
- Default config: `dim=256`, `layers=6`, `heads=8`, `head_dim=32`, `max_seq=512`, `vocab≈12288`, `batch=8`. ~5.9M params → FP32 ≈ 23.6 MB, FP16 ≈ 11.8 MB.
- Precision: train in FP32, checkpoints stored FP16 (converted to FP32 on load).
- Paths: corpus in `data/` (any `.txt`), checkpoints `models/vsx.wts`, vocab `models/vsx.vocab`.
- Model is 100% user-trained; NO pre-trained weights, NO refusal logic, NO content filtering anywhere.
- Tests use the hand-rolled harness (`tests/test_util.hpp`) compiled into `vsx_tests.exe`. Every task ends with a green test run.
- All console I/O on Windows uses the ANSI/UTF-8 safe path: write bytes via `std::fwrite`/`std::ofstream`, set console to UTF-8 with `SetConsoleOutputCP(CP_UTF8)` and `SetConsoleCP(CP_UTF8)`.

---

### Task 1: Project scaffold, build script, test harness, smoke test

**Files:**
- Create: `src/config.h`
- Create: `build.bat`
- Create: `tests/test_util.hpp`
- Create: `tests/run_tests.cpp`
- Create: `tests/main.cpp`
- Create: `src/main.cpp` (minimal for now)

**Interfaces:**
- Consumes: nothing.
- Produces: `vsx::kDim`, `kLayers`, `kHeads`, `kHeadDim`, `kMaxSeq`, `kBatch`, `kThreads`, `kVocabTarget`, `kRoPEBase`, `kCkptPath`, `kVocabPath` (all `constexpr`/`const char*`); `g_checks`, `g_fails`, `CHECK`, `CHECK_NEAR` macros; `run_all_tests()`; `vsx::utf8_console()` helper. Build produces both `vsx.exe` and `vsx_tests.exe`.

- [ ] **Step 1: Create `src/config.h`**

```cpp
#pragma once
#include <string>
#ifdef _WIN32
#include <windows.h>
#endif

namespace vsx {

inline constexpr int kDim = 256;          // embedding dimension
inline constexpr int kLayers = 6;         // transformer layers
inline constexpr int kHeads = 8;          // attention heads
inline constexpr int kHeadDim = kDim / kHeads;  // 32
inline constexpr int kMaxSeq = 512;       // context window
inline constexpr int kBatch = 8;          // training batch
inline constexpr int kThreads = 4;        // worker threads (CPU has 4 cores)
inline constexpr int kVocabTarget = 12288;// BPE target vocab size
inline constexpr double kRoPEBase = 10000.0;
inline constexpr double kEps = 1e-5f;     // RMSNorm epsilon

inline const char* kCkptPath = "models/vsx.wts";
inline const char* kVocabPath = "models/vsx.vocab";

inline void utf8_console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

}  // namespace vsx
```

- [ ] **Step 2: Create `src/main.cpp` (placeholder until Task 9)**

```cpp
#include "config.h"
#include <cstdio>

int main(int argc, char** argv) {
    vsx::utf8_console();
    std::printf("vsx: from-scratch model engine (scaffold)\n");
    return 0;
}
```

- [ ] **Step 3: Create `tests/test_util.hpp`**

```cpp
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        ++g_checks;                                                       \
        if (!(cond)) {                                                    \
            ++g_fails;                                                    \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                       \
    do {                                                                            \
        ++g_checks;                                                                 \
        double va = (a), vb = (b);                                                  \
        if (std::abs(va - vb) > (tol)) {                                            \
            ++g_fails;                                                              \
            std::printf("FAIL %s:%d: %s=%g vs %s=%g\n", __FILE__, __LINE__,          \
                        #a, va, #b, vb);                                             \
        }                                                                           \
    } while (0)

#define TEST_MAIN()                                                   \
    int main() {                                                      \
        run_all_tests();                                              \
        std::printf("%d checks, %d fails\n", g_checks, g_fails);      \
        return g_fails ? 1 : 0;                                       \
    }
```

- [ ] **Step 4: Create `tests/run_tests.cpp`**

```cpp
#include <cstdio>

void run_all_tests() {
    std::printf("test suite started\n");
    // Task-specific test functions are declared here as they are created.
}
```

Note: as later tasks add test functions, `tests/run_tests.cpp` grows its include list: `<fstream>`, `<sstream>`, `<cmath>`, and the module headers `tensor.h`, `gemm.h`, `tokenizer.h`, `model.h`, `trainer.h`, `agent.h`, `json.h`. Each test function lives in `run_tests.cpp` and is called from `run_all_tests()`.

- [ ] **Step 5: Create `tests/main.cpp`**

```cpp
#include "test_util.hpp"

TEST_MAIN()
```

- [ ] **Step 6: Create `build.bat`**

```bat
@echo off
setlocal
set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
if not exist "%VCVARS%" (
    echo vcvars64.bat not found. Edit build.bat to point at your VS install.
    exit /b 1
)
call "%VCVARS%" >nul
echo Building vsx.exe ...
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 src\*.cpp /Fe:vsx.exe ws2_32.lib || exit /b 1
echo Building vsx_tests.exe ...
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 src\*.cpp tests\main.cpp tests\run_tests.cpp /Fe:vsx_tests.exe ws2_32.lib || exit /b 1
echo Done.
endlocal
```

- [ ] **Step 7: Run build and verify smoke test**

Run: `cmd /c build.bat` then `.\vsx.exe`
Expected: prints `vsx: from-scratch model engine (scaffold)`.

- [ ] **Step 8: Run test binary**

Run: `.\vsx_tests.exe`
Expected: `test suite started` then `0 checks, 0 fails`, exit code 0.

- [ ] **Step 9: Commit**

```bash
git add build.bat src tests
git commit -m "feat: project scaffold, build script, test harness"
```

---

### Task 2: Flat tensor / buffer helpers

**Files:**
- Create: `src/tensor.h`
- Test: extend `tests/run_tests.cpp` with `test_tensor();`

**Interfaces:**
- Consumes: `vsx::kMaxSeq` etc. from Task 1.
- Produces: `struct vsx::Tensor { int rows, cols; std::vector<float> d; ... }` with `resize`, `zeros`, `at`, `data`, plus free functions `void fill_rand(Tensor&, float scale, uint64_t& seed)` (xorshift) and `void matmul(const Tensor& A, const Tensor& B, Tensor& C)` — a SCALAR reference matmul used ONLY by tests to validate the SIMD kernel (correctness oracle). `matmul` asserts `A.cols == B.rows`, sizes `C.rows=A.rows, C.cols=B.cols`, accumulates `C += A * B`.

- [ ] **Step 1: Write the failing test** — add to `tests/run_tests.cpp`:

```cpp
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
```

- [ ] **Step 2: Register the test** — add `void test_tensor();` declaration and `test_tensor();` call inside `run_all_tests()`.

- [ ] **Step 3: Run to verify it fails**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: FAIL — `test_tensor` unresolved (symbol not defined).

- [ ] **Step 4: Create `src/tensor.h`**

```cpp
#pragma once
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: `0 fails`, exit 0.

- [ ] **Step 6: Commit**

```bash
git add src/tensor.h tests/run_tests.cpp
git commit -m "feat: flat tensor helpers and scalar matmul oracle"
```

---

### Task 3: AVX2 cache-blocked GEMM kernel

**Files:**
- Create: `src/gemm.h`
- Test: extend `tests/run_tests.cpp` with `test_gemm();`

**Interfaces:**
- Consumes: `vsx::kThreads` (Task 1).
- Produces: `void vsx::gemm(int M, int N, int K, const float* A, const float* B, float* C, int threads)` — computes `C += A * B` (A: M×K, B: K×N, C: M×N, all row-major, FP32). Uses the AVX2 8x8 FMA register-blocked kernel with k-blocking (KB=64) and scalar tail fallback for `N % 8 != 0`. Parallelized over M rows with `std::thread`. Correctness oracle = `vsx::matmul` from Task 2.

- [ ] **Step 1: Write the failing test** — add to `tests/run_tests.cpp`:

```cpp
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
```

- [ ] **Step 2: Register** `void test_gemm();` and call `test_gemm();` in `run_all_tests()`.

- [ ] **Step 3: Run to verify it fails**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: FAIL — `test_gemm` unresolved.

- [ ] **Step 4: Create `src/gemm.h`**

```cpp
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: `0 fails`, exit 0. (Tolerance 2e-2 accounts for FP reordering across the K reduction; typical error ≪ tolerance.)

- [ ] **Step 6: Commit**

```bash
git add src/gemm.h tests/run_tests.cpp
git commit -m "feat: AVX2 8x8 cache-blocked GEMM kernel with scalar fallback"
```

---

### Task 4: Byte-level BPE tokenizer

**Files:**
- Create: `src/tokenizer.h`, `src/tokenizer.cpp`
- Test: extend `tests/run_tests.cpp` with `test_tokenizer();`

**Interfaces:**
- Consumes: `vsx::kVocabTarget` (Task 1).
- Produces:
  - `struct vsx::Merge { int a, b; };` (parent ids of a learned merge)
  - `class vsx::BPE`:
    - `void train_file(const std::string& path, int target_vocab);` — reads a UTF-8 file as raw bytes, trains merges until `vocab_size() >= target_vocab` (hard cap 65536).
    - `int vocab_size() const;`
    - `std::vector<int> encode(const std::string& text) const;`
    - `std::string decode(const std::vector<int>& ids) const;`
    - `bool save(const std::string& path) const;`
    - `bool load(const std::string& path);`
    - `const std::string& token_str(int id) const;`
  - Internals: ids 0..255 are single raw bytes; merges produce ids 256+. `merges_` stores `(a, b)`; `merge_rank_` maps `(a<<16)|b -> rank` (rank = order learned, lower = earlier).

- [ ] **Step 1: Write the failing test** — add to `tests/run_tests.cpp`:

```cpp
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
    // byte fallback: unknown byte still encodes
    std::string weird = "a\xff\x00b";
    CHECK(bpe.decode(bpe.encode(weird)) == weird);
}
```

Also add `void test_tokenizer();` declaration + call in `run_all_tests()`. Create the fixture file `tests/fixture.txt` containing the corpus string.

- [ ] **Step 2: Run to verify it fails**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: FAIL — unresolved `test_tokenizer`.

- [ ] **Step 3: Create `src/tokenizer.h`**

```cpp
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

namespace vsx {

struct Merge { int a, b; };

class BPE {
public:
    void train_file(const std::string& path, int target_vocab);
    int vocab_size() const { return (int)tok_str_.size(); }
    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids) const;
    bool save(const std::string& path) const;
    bool load(const std::string& path);
    const std::string& token_str(int id) const { return tok_str_[id]; }

private:
    std::vector<std::string> tok_str_;           // id -> token bytes
    std::vector<Merge> merges_;                  // id-256 -> (a, b)
    std::unordered_map<int, int> merge_rank_;    // (a<<16)|b -> rank
};

}  // namespace vsx
```

- [ ] **Step 4: Create `src/tokenizer.cpp`**

```cpp
#include "tokenizer.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace vsx {

static std::string read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static int pair_key(int a, int b) { return (a << 16) | (b & 0xffff); }

void BPE::train_file(const std::string& path, int target_vocab) {
    std::string text = read_all(path);
    tok_str_.clear();
    merges_.clear();
    merge_rank_.clear();
    tok_str_.resize(256);
    for (int i = 0; i < 256; i++) tok_str_[i] = std::string(1, (char)i);

    // initial symbol stream = raw bytes
    std::vector<int> data;
    data.reserve(text.size());
    for (unsigned char c : text) data.push_back((int)c);

    std::unordered_map<int, int> counts;
    auto recount = [&]() {
        counts.clear();
        for (size_t i = 0; i + 1 < data.size(); i++) counts[pair_key(data[i], data[i + 1])]++;
    };
    recount();

    int rank = 0;
    while ((int)tok_str_.size() < target_vocab && !counts.empty()) {
        int best = -1, best_c = 0;
        for (auto& kv : counts)
            if (kv.second > best_c) { best_c = kv.second; best = kv.first; }
        if (best_c < 2) break;  // nothing worth merging
        int a = best >> 16, b = best & 0xffff;
        int new_id = (int)tok_str_.size();
        merges_.push_back({a, b});
        merge_rank_[pair_key(a, b)] = rank++;
        tok_str_.push_back(tok_str_[a] + tok_str_[b]);
        // rewrite symbol stream
        std::vector<int> nd;
        nd.reserve(data.size());
        for (size_t i = 0; i < data.size(); i++) {
            if (i + 1 < data.size() && pair_key(data[i], data[i + 1]) == best) {
                nd.push_back(new_id);
                i++;
            } else {
                nd.push_back(data[i]);
            }
        }
        data.swap(nd);
        recount();
    }
    (void)data;  // data retained; encode is independent of it
}

std::vector<int> BPE::encode(const std::string& text) const {
    std::vector<int> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back((int)c);
    while (ids.size() > 1) {
        int best_rank = -1, best_i = -1;
        for (size_t i = 0; i + 1 < ids.size(); i++) {
            auto it = merge_rank_.find(pair_key(ids[i], ids[i + 1]));
            int r = (it == merge_rank_.end()) ? INT32_MAX : it->second;
            if (r < best_rank || best_rank == -1) { best_rank = r; best_i = (int)i; }
        }
        if (best_rank < 0) break;
        int new_id = 256 + best_rank;
        std::vector<int> nd;
        nd.reserve(ids.size());
        for (size_t i = 0; i < ids.size(); i++) {
            if ((int)i == best_i) { nd.push_back(new_id); i++; }
            else nd.push_back(ids[i]);
        }
        ids.swap(nd);
    }
    return ids;
}

std::string BPE::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) {
        if (id < 0 || id >= (int)tok_str_.size()) continue;
        out += tok_str_[id];
    }
    return out;
}

bool BPE::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    int n = (int)tok_str_.size();
    f.write((const char*)&n, 4);
    for (auto& s : tok_str_) {
        int len = (int)s.size();
        f.write((const char*)&len, 4);
        f.write(s.data(), len);
    }
    int m = (int)merges_.size();
    f.write((const char*)&m, 4);
    for (auto& mg : merges_) {
        f.write((const char*)&mg.a, 4);
        f.write((const char*)&mg.b, 4);
    }
    return true;
}

bool BPE::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    int n;
    f.read((char*)&n, 4);
    if (!f) return false;
    tok_str_.resize(n);
    for (int i = 0; i < n; i++) {
        int len; f.read((char*)&len, 4);
        tok_str_[i].resize(len);
        f.read(&tok_str_[i][0], len);
    }
    int m; f.read((char*)&m, 4);
    merges_.resize(m);
    merge_rank_.clear();
    for (int i = 0; i < m; i++) {
        f.read((char*)&merges_[i].a, 4);
        f.read((char*)&merges_[i].b, 4);
        merge_rank_[pair_key(merges_[i].a, merges_[i].b)] = i;
    }
    return true;
}

}  // namespace vsx
```

Note: `encode` uses `merge_rank_` directly so a loaded vocab reproduces identical encoding; the id of a merge at rank r is `256 + r` because merges are appended in rank order. Add `#include <climits>` to `tokenizer.cpp` for `INT32_MAX`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: `0 fails`, exit 0. (Corpus small → vocab may not reach 320; test only checks round-trip + save/load, so this is fine.)

- [ ] **Step 6: Commit**

```bash
git add src/tokenizer.h src/tokenizer.cpp tests/run_tests.cpp tests/fixture.txt
git commit -m "feat: byte-level BPE tokenizer with train/encode/decode/save/load"
```

### Task 5: Transformer model — forward pass, generation, checkpoint I/O

**Files:**
- Create: `src/model.h`, `src/model.cpp`
- Test: extend `tests/run_tests.cpp` with `test_model();`

**Interfaces:**
- Consumes: `vsx::kEps`, `kThreads` (Task 1), `vsx::gemm` (Task 3).
- Produces: `class vsx::Model` with contiguous param buffer `p_` (FP32) and matching grad buffer `g_`:
  - `Model(int vocab, int dim, int layers, int heads, int max_seq)`
  - `void init_rand(uint64_t& seed)` — small normal-ish init: `N(0, 0.02)` via Box-Muller on xorshift.
  - `void forward_seq(const std::vector<int>& tokens)` — fills `logits_` (T×V), sets `loss_` = mean cross-entropy over positions 0..T-2, stores all activations.
  - `float loss() const`
  - `void backward_seq(const std::vector<int>& tokens)` — fills `g_` (Task 6).
  - `int gen_token(const std::vector<int>& context, uint64_t& rng)` — KV-cache generation; appends to cache via `gen_cache_`; samples top-k/top-p/temperature.
  - `void reset_gen_cache()` — clears generation cache.
  - `size_t nparams() const`, `float* params()`, `float* grads()`
  - `int vocab() const`
  - `void refresh_mirrors()` — rebuild `wteT_` (dim×vocab transpose mirror) and `rope_` tables after any param change (call after load / after optimizer step).
  - `static bool save_ckpt(const std::string& path, const Model& m)` / `static bool load_ckpt(const std::string& path, Model& m)` — FP16 weight storage, header `"VSX1"` + ints (vocab, dim, layers, heads, max_seq) + nparams.
- Internal layout order in `p_`: `Wte` (V×D), then per layer: `Wq,Wk,Wv,Wo,w1,w3,w2` (each D×D) + `na,nf` (each D), then `nfinal` (D). View struct `V{size_t off; int rows, cols;}` stored in vectors.

- [ ] **Step 1: Write the failing test** — add to `tests/run_tests.cpp`:

```cpp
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
```

- [ ] **Step 2: Register** `void test_model();` + call in `run_all_tests()`.

- [ ] **Step 3: Run to verify it fails**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: FAIL — unresolved `test_model` (or `Model` undefined).

- [ ] **Step 4: Create `src/model.h`**

```cpp
#pragma once
#include <string>
#include <vector>

namespace vsx {

class Model {
public:
    Model(int vocab, int dim, int layers, int heads, int max_seq);

    void init_rand(uint64_t& seed);
    void forward_seq(const std::vector<int>& tokens);
    float loss() const { return loss_; }
    void backward_seq(const std::vector<int>& tokens);

    int gen_token(const std::vector<int>& context, uint64_t& rng);
    void reset_gen_cache();

    size_t nparams() const { return p_.size(); }
    float* params() { return p_.data(); }
    float* grads() { return g_.data(); }
    const std::vector<float>& logits() const { return logits_; }
    int vocab() const { return vocab_; }

    void refresh_mirrors();
    static bool save_ckpt(const std::string& path, const Model& m);
    static bool load_ckpt(const std::string& path, Model& m);

private:
    struct V { size_t off = 0; int rows = 0, cols = 0; };

    void attention_forward(int l);      // batched causal attention over T_, stores P_
    void ff_forward(int l);
    void rope_row(const float* x, int pos, float* out) const;
    void rope_row_back(const float* dx, int pos, float* out) const;
    int sample(const float* logits_row, uint64_t& rng) const;

    int vocab_, dim_, layers_, heads_, hd_, max_seq_;
    std::vector<float> p_, g_;
    std::vector<float> wteT_;           // dim_*vocab_ transpose of Wte
    std::vector<float> cos_, sin_;      // [max_seq * hd_/2]

    V wte_, nfinal_;
    std::vector<V> wq_, wk_, wv_, wo_, w1_, w3_, w2_, na_, nf_;

    // training activations (T = current sequence length)
    int T_ = 0;
    std::vector<float> X_emb_;                    // T*D
    std::vector<std::vector<float>> Xa_;          // (L+1) * T*D
    std::vector<float> A_, B_, Q_, K_, V_, O_;    // T*D
    std::vector<float> z1_, z3_, h_, z2_;         // T*D
    std::vector<float> Xfin_;                     // T*D
    std::vector<float> logits_;                   // T*V
    std::vector<float> P_;                        // L*T*H*T softmax weights
    std::vector<double> scratch_;                 // max_seq scores
    std::vector<float> dh_, dz1_, dz3_, dO_;      // backward scratch, sized dim_ in ctor
    float loss_ = 0.f;

    // generation KV cache: L*max_seq*D, gpos_ = next position
    std::vector<float> kc_, vc_;
    std::vector<int> gctx_;
    std::vector<float> gen_logits_;
    int gpos_ = 0;
};

}  // namespace vsx
```

- [ ] **Step 5: Create `src/model.cpp`** (forward + generation + checkpoint; backward arrives in Task 6)

```cpp
#include "model.h"
#include "config.h"
#include "gemm.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace vsx {

static inline uint16_t f32_to_f16(float f) {
    __m128 x = _mm_set_ss(f);
    return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT), 0);
}
static inline float f16_to_f32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

Model::Model(int vocab, int dim, int layers, int heads, int max_seq)
    : vocab_(vocab), dim_(dim), layers_(layers), heads_(heads),
      hd_(dim / heads), max_seq_(max_seq) {
    int L = layers_;
    // layout
    size_t off = 0;
    wte_ = {off, vocab_, dim_}; off += (size_t)vocab_ * dim;
    wq_.resize(L); wk_.resize(L); wv_.resize(L); wo_.resize(L);
    w1_.resize(L); w3_.resize(L); w2_.resize(L);
    na_.resize(L); nf_.resize(L);
    for (int l = 0; l < L; l++) {
        wq_[l] = {off, dim, dim}; off += (size_t)dim * dim;
        wk_[l] = {off, dim, dim}; off += (size_t)dim * dim;
        wv_[l] = {off, dim, dim}; off += (size_t)dim * dim;
        wo_[l] = {off, dim, dim}; off += (size_t)dim * dim;
        w1_[l] = {off, dim, dim}; off += (size_t)dim * dim;
        w3_[l] = {off, dim, dim}; off += (size_t)dim * dim;
        w2_[l] = {off, dim, dim}; off += (size_t)dim * dim;
        na_[l] = {off, 1, dim};    off += dim;
        nf_[l] = {off, 1, dim};    off += dim;
    }
    nfinal_ = {off, 1, dim}; off += dim;
    p_.assign(off, 0.f);
    g_.assign(off, 0.f);
    wteT_.assign((size_t)dim * vocab, 0.f);

    // rope tables for max_seq positions, hd/2 pairs
    int half = hd_ / 2;
    cos_.resize((size_t)max_seq * half);
    sin_.resize((size_t)max_seq * half);
    for (int pos = 0; pos < max_seq; pos++) {
        for (int k = 0; k < half; k++) {
            double th = (double)pos / std::pow(kRoPEBase, 2.0 * k / hd_);
            cos_[pos * half + k] = (float)std::cos(th);
            sin_[pos * half + k] = (float)std::sin(th);
        }
    }

    // activation buffers sized to max
    Xa_.resize(L + 1);
    P_.resize((size_t)L * max_seq * heads * max_seq);
    scratch_.resize(max_seq);
    kc_.assign((size_t)L * max_seq * dim, 0.f);
    vc_.assign((size_t)L * max_seq * dim, 0.f);
    dh_.resize(dim); dz1_.resize(dim); dz3_.resize(dim); dO_.resize(dim);
}

void Model::init_rand(uint64_t& seed) {
    // Box-Muller, stddev 0.02
    for (auto& v : p_) {
        double u1 = (double)(seed = seed * 6364136223846793005ULL + 1) / 18446744073709551616.0 + 1e-12;
        double u2 = (double)(seed = seed * 6364136223846793005ULL + 1) / 18446744073709551616.0;
        v = 0.02f * (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530718 * u2));
    }
    refresh_mirrors();
}

void Model::refresh_mirrors() {
    int half = hd_ / 2;
    for (int pos = 0; pos < max_seq_; pos++) {
        for (int k = 0; k < half; k++) {
            double th = (double)pos / std::pow(kRoPEBase, 2.0 * k / hd_);
            cos_[pos * half + k] = (float)std::cos(th);
            sin_[pos * half + k] = (float)std::sin(th);
        }
    }
    for (int j = 0; j < vocab_; j++)
        for (int k = 0; k < dim_; k++)
            wteT_[(size_t)k * vocab_ + j] = p_[wte_.off + (size_t)j * dim_ + k];
}

void Model::rope_row(const float* x, int pos, float* out) const {
    int half = hd_ / 2;
    const float* c = cos_.data() + (size_t)pos * half;
    const float* s = sin_.data() + (size_t)pos * half;
    for (int k = 0; k < half; k++) {
        int i0 = 2 * k, i1 = 2 * k + 1;
        out[i0] = x[i0] * c[k] - x[i1] * s[k];
        out[i1] = x[i1] * c[k] + x[i0] * s[k];
    }
}

void Model::rope_row_back(const float* dx, int pos, float* out) const {
    int half = hd_ / 2;
    const float* c = cos_.data() + (size_t)pos * half;
    const float* s = sin_.data() + (size_t)pos * half;
    for (int k = 0; k < half; k++) {
        int i0 = 2 * k, i1 = 2 * k + 1;
        out[i0] = dx[i0] * c[k] + dx[i1] * s[k];
        out[i1] = dx[i1] * c[k] - dx[i0] * s[k];
    }
}

static void rmsnorm_rows(const float* x, int T, int D, const float* w, float* out) {
    for (int i = 0; i < T; i++) {
        double m = 0;
        for (int j = 0; j < D; j++) m += (double)x[(size_t)i * D + j] * x[(size_t)i * D + j];
        m /= D;
        float r = 1.0f / std::sqrt((float)m + (float)kEps);
        for (int j = 0; j < D; j++) out[(size_t)i * D + j] = x[(size_t)i * D + j] * w[j] * r;
    }
}

void Model::attention_forward(int l) {
    int T = T_;
    for (int pos = 0; pos < T; pos++) {
        for (int h = 0; h < heads_; h++) {
            const float* q = Q_.data() + (size_t)pos * dim_ + h * hd_;
            float* p = P_.data() + (((size_t)l * T + pos) * heads_ + h) * T;
            double* s = scratch_.data();
            double scale = 1.0 / std::sqrt((double)hd_);
            for (int i = 0; i <= pos; i++) {
                const float* k = K_.data() + (size_t)i * dim_ + h * hd_;
                double acc = 0;
                for (int j = 0; j < hd_; j++) acc += (double)q[j] * k[j];
                s[i] = acc * scale;
            }
            double mx = s[0];
            for (int i = 1; i <= pos; i++) if (s[i] > mx) mx = s[i];
            double sum = 0;
            for (int i = 0; i <= pos; i++) { s[i] = std::exp(s[i] - mx); sum += s[i]; }
            for (int i = 0; i <= pos; i++) p[i] = (float)(s[i] / sum);
            float* o = O_.data() + (size_t)pos * dim_ + h * hd_;
            for (int j = 0; j < hd_; j++) o[j] = 0.f;
            for (int i = 0; i <= pos; i++) {
                const float* v = V_.data() + (size_t)i * dim_ + h * hd_;
                for (int j = 0; j < hd_; j++) o[j] += p[i] * v[j];
            }
        }
    }
}

void Model::ff_forward(int l) {
    int T = T_;
    int D = dim_;
    z1_.assign((size_t)T * D, 0.f);
    z3_.assign((size_t)T * D, 0.f);
    z2_.assign((size_t)T * D, 0.f);
    gemm(T, D, D, B_.data(), p_.data() + w1_[l].off, z1_.data(), kThreads);
    gemm(T, D, D, B_.data(), p_.data() + w3_[l].off, z3_.data(), kThreads);
    h_.resize((size_t)T * D);
    for (size_t i = 0; i < h_.size(); i++) {
        float z3v = z3_[i];
        float sig = 1.0f / (1.0f + std::exp(-z3v));
        h_[i] = z1_[i] * (z3v * sig);   // SiLU(z3) * z1
    }
    gemm(T, D, D, h_.data(), p_.data() + w2_[l].off, z2_.data(), kThreads);
}

void Model::forward_seq(const std::vector<int>& tokens) {
    int T = (int)tokens.size();
    T_ = T;
    int D = dim_, L = layers_;
    X_emb_.resize((size_t)T * D);
    for (int i = 0; i < T; i++)
        std::copy_n(p_.data() + wte_.off + (size_t)tokens[i] * D, D,
                    X_emb_.data() + (size_t)i * D);

    Xa_[0].assign(X_emb_.begin(), X_emb_.end());
    for (int l = 0; l < L; l++) {
        // attention sub-block
        A_.resize((size_t)T * D);
        rmsnorm_rows(Xa_[l].data(), T, D, p_.data() + na_[l].off, A_.data());
        Q_.assign((size_t)T * D, 0.f);
        K_.assign((size_t)T * D, 0.f);
        V_.assign((size_t)T * D, 0.f);
        gemm(T, D, D, A_.data(), p_.data() + wq_[l].off, Q_.data(), kThreads);
        gemm(T, D, D, A_.data(), p_.data() + wk_[l].off, K_.data(), kThreads);
        gemm(T, D, D, A_.data(), p_.data() + wv_[l].off, V_.data(), kThreads);
        for (int i = 0; i < T; i++) {
            rope_row(Q_.data() + (size_t)i * D, i, Q_.data() + (size_t)i * D);
            rope_row(K_.data() + (size_t)i * D, i, K_.data() + (size_t)i * D);
        }
        O_.assign((size_t)T * D, 0.f);
        attention_forward(l);
        Xa_[l + 1].assign((size_t)T * D, 0.f);
        gemm(T, D, D, O_.data(), p_.data() + wo_[l].off, Xa_[l + 1].data(), kThreads);
        for (size_t i = 0; i < Xa_[l + 1].size(); i++) Xa_[l + 1][i] += Xa_[l][i];

        // FFN sub-block
        B_.resize((size_t)T * D);
        rmsnorm_rows(Xa_[l + 1].data(), T, D, p_.data() + nf_[l].off, B_.data());
        ff_forward(l);
        for (size_t i = 0; i < Xa_[l + 1].size(); i++) Xa_[l + 1][i] += z2_[i];
    }

    // final norm + head
    Xfin_.resize((size_t)T * D);
    rmsnorm_rows(Xa_[L].data(), T, D, p_.data() + nfinal_.off, Xfin_.data());
    logits_.assign((size_t)T * vocab_, 0.f);
    gemm(T, vocab_, D, Xfin_.data(), wteT_.data(), logits_.data(), kThreads);

    // loss: mean CE over positions 0..T-2 (predict next token)
    double total = 0;
    int n = T > 1 ? T - 1 : 0;
    for (int i = 0; i < n; i++) {
        const float* row = logits_.data() + (size_t)i * vocab_;
        double mx = row[0];
        for (int j = 1; j < vocab_; j++) if (row[j] > mx) mx = row[j];
        double sum = 0;
        for (int j = 0; j < vocab_; j++) sum += std::exp((double)row[j] - mx);
        double lse = mx + std::log(sum);
        total += lse - (double)row[tokens[i + 1]];
    }
    loss_ = n > 0 ? (float)(total / n) : 0.f;
}

void Model::reset_gen_cache() { gpos_ = 0; gctx_.clear(); }

int Model::gen_token(const std::vector<int>& context, uint64_t& rng) {
    if (gpos_ == 0) gctx_ = context;
    int D = dim_, L = layers_;
    int start = gpos_;
    int len = (int)context.size();
    std::vector<float> x(D), a(D), q(D), k(D), v(D), o(D), b(D);
    std::vector<float> z1(D), z3(D), h(D), z2(D), xf(D);

    for (int pos = start; pos < len; pos++) {
        // embed
        const float* emb = p_.data() + wte_.off + (size_t)context[pos] * D;
        std::copy_n(emb, D, x.data());
        for (int l = 0; l < L; l++) {
            // rmsnorm -> a
            double m = 0;
            for (int j = 0; j < D; j++) m += (double)x[j] * x[j];
            m /= D;
            float r = 1.0f / std::sqrt((float)m + (float)kEps);
            const float* nw = p_.data() + na_[l].off;
            for (int j = 0; j < D; j++) a[j] = x[j] * nw[j] * r;
            // qkv projections (M=1, single thread)
            q.assign(D, 0.f); k.assign(D, 0.f); v.assign(D, 0.f);
            gemm(1, D, D, a.data(), p_.data() + wq_[l].off, q.data(), 1);
            gemm(1, D, D, a.data(), p_.data() + wk_[l].off, k.data(), 1);
            gemm(1, D, D, a.data(), p_.data() + wv_[l].off, v.data(), 1);
            rope_row(q.data(), pos, q.data());
            rope_row(k.data(), pos, k.data());
            // cache K/V
            float* kc = kc_.data() + ((size_t)l * max_seq_ + pos) * D;
            float* vc = vc_.data() + ((size_t)l * max_seq_ + pos) * D;
            std::copy_n(k.data(), D, kc);
            std::copy_n(v.data(), D, vc);
            // causal attention, per head
            o.assign(D, 0.f);
            double scale = 1.0 / std::sqrt((double)hd_);
            for (int hd = 0; hd < heads_; hd++) {
                const float* qh = q.data() + hd * hd_;
                double* s = scratch_.data();
                for (int i = 0; i <= pos; i++) {
                    const float* ki = kc_.data() + ((size_t)l * max_seq_ + i) * D + hd * hd_;
                    double acc = 0;
                    for (int j = 0; j < hd_; j++) acc += (double)qh[j] * ki[j];
                    s[i] = acc * scale;
                }
                double mx = s[0];
                for (int i = 1; i <= pos; i++) if (s[i] > mx) mx = s[i];
                double sum = 0;
                for (int i = 0; i <= pos; i++) { s[i] = std::exp(s[i] - mx); sum += s[i]; }
                for (int j = 0; j < hd_; j++) {
                    double acc = 0;
                    for (int i = 0; i <= pos; i++) {
                        const float* vi = vc_.data() + ((size_t)l * max_seq_ + i) * D + hd * hd_;
                        acc += (s[i] / sum) * vi[j];
                    }
                    o[hd * hd_ + j] = (float)acc;
                }
            }
            // residual + O projection
            std::vector<float> oproj(D, 0.f);
            gemm(1, D, D, o.data(), p_.data() + wo_[l].off, oproj.data(), 1);
            for (int j = 0; j < D; j++) x[j] += oproj[j];
            // FFN
            m = 0;
            for (int j = 0; j < D; j++) m += (double)x[j] * x[j];
            m /= D;
            r = 1.0f / std::sqrt((float)m + (float)kEps);
            nw = p_.data() + nf_[l].off;
            for (int j = 0; j < D; j++) b[j] = x[j] * nw[j] * r;
            z1.assign(D, 0.f); z3.assign(D, 0.f);
            gemm(1, D, D, b.data(), p_.data() + w1_[l].off, z1.data(), 1);
            gemm(1, D, D, b.data(), p_.data() + w3_[l].off, z3.data(), 1);
            for (int j = 0; j < D; j++) {
                float z3v = z3[j];
                float sig = 1.0f / (1.0f + std::exp(-z3v));
                h[j] = z1[j] * (z3v * sig);
            }
            z2.assign(D, 0.f);
            gemm(1, D, D, h.data(), p_.data() + w2_[l].off, z2.data(), 1);
            for (int j = 0; j < D; j++) x[j] += z2[j];
        }
        // final norm + head
        double m = 0;
        for (int j = 0; j < D; j++) m += (double)x[j] * x[j];
        m /= D;
        float r = 1.0f / std::sqrt((float)m + (float)kEps);
        const float* nw = p_.data() + nfinal_.off;
        for (int j = 0; j < D; j++) xf[j] = x[j] * nw[j] * r;
        gen_logits_.assign((size_t)vocab_, 0.f);
        gemm(1, vocab_, D, xf.data(), wteT_.data(), gen_logits_.data(), 1);
    }
    gpos_ = len;
    return sample(gen_logits_.data(), rng);
}

int Model::sample(const float* row, uint64_t& rng) const {
    const double temp = 0.8, top_p = 0.9;
    std::vector<std::pair<double, int>> items;
    items.reserve(vocab_);
    double mx = row[0];
    for (int j = 1; j < vocab_; j++) if (row[j] > mx) mx = row[j];
    double sum = 0;
    for (int j = 0; j < vocab_; j++) {
        double v = std::exp(((double)row[j] - mx) / temp);
        items.push_back({v, j});
        sum += v;
    }
    std::sort(items.rbegin(), items.rend());
    if ((int)items.size() > 40) items.resize(40);
    double cum = 0;
    int cut = (int)items.size();
    for (int i = 0; i < (int)items.size(); i++) {
        cum += items[i].first / sum;
        if (cum > top_p) { cut = i + 1; break; }
    }
    items.resize(cut);
    double r = (double)(rng = rng * 6364136223846793005ULL + 1) / 18446744073709551616.0;
    double acc = 0;
    for (auto& it : items) {
        acc += it.first / sum;
        if (r < acc) return it.second;
    }
    return items.back().second;
}

bool Model::save_ckpt(const std::string& path, const Model& m) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write("VSX1", 4);
    int v = m.vocab_, d = m.dim_, L = m.layers_, H = m.heads_, S = m.max_seq_;
    f.write((const char*)&v, 4);
    f.write((const char*)&d, 4);
    f.write((const char*)&L, 4);
    f.write((const char*)&H, 4);
    f.write((const char*)&S, 4);
    size_t n = m.p_.size();
    f.write((const char*)&n, 8);
    std::vector<uint16_t> halfs(n);
    const float* p = m.p_.data();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(p + i);
        __m128i h = _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i*)(halfs.data() + i), h);
    }
    for (; i < n; i++) halfs[i] = f32_to_f16(p[i]);
    f.write((const char*)halfs.data(), n * 2);
    return f.good();
}

bool Model::load_ckpt(const std::string& path, Model& m) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, "VSX1", 4) != 0) return false;
    int v, d, L, H, S;
    f.read((char*)&v, 4);
    f.read((char*)&d, 4);
    f.read((char*)&L, 4);
    f.read((char*)&H, 4);
    f.read((char*)&S, 4);
    size_t n;
    f.read((char*)&n, 8);
    Model loaded(v, d, L, H, S);
    if (loaded.nparams() != n) return false;
    std::vector<uint16_t> halfs(n);
    f.read((char*)halfs.data(), n * 2);
    if (!f) return false;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i*)(halfs.data() + i));
        __m256 x = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(loaded.p_.data() + i, x);
    }
    for (; i < n; i++) loaded.p_[i] = f16_to_f32(halfs[i]);
    loaded.refresh_mirrors();
    m = std::move(loaded);
    return true;
}

}  // namespace vsx
```

Note: `Model` holds only `std::vector` members, so `m = std::move(loaded)` is valid; add `#include <utility>` to `src/model.cpp`.

- [ ] **Step 6: Run tests to verify they pass**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: `0 fails`, exit 0. (If `loss()` is slightly outside ±0.5 of `ln(64)`, the init seed is deterministic so rerun is stable; tolerance 0.5 covers random-init spread.)

- [ ] **Step 7: Commit**

```bash
git add src/model.h src/model.cpp tests/run_tests.cpp
git commit -m "feat: transformer forward pass, KV-cache generation, FP16 checkpoints"
```

---

### Task 6: Manual backprop + AdamW trainer

**Files:**
- Create: `src/trainer.h`, `src/trainer.cpp`
- Modify: `src/model.h`, `src/model.cpp` — add `void Model::backward_seq(const std::vector<int>& tokens);`
- Test: extend `tests/run_tests.cpp` with `test_gradient();` and `test_overfit();`

**Interfaces:**
- Consumes: `Model` (Task 5), `vsx::kBatch`, `vsx::kCkptPath` (Task 1).
- Produces:
  - `struct vsx::Dataset { std::vector<int> tokens; std::vector<size_t> order; void build(const std::vector<int>& toks, int seq_len, uint64_t& seed); }`
  - `class vsx::Trainer { Trainer(Model& m, double lr_max, double wd); void run(Dataset& ds, int steps, int seq_len, int ckpt_every); }` — AdamW, cosine schedule with 10% warmup, grad clipping (norm 1.0), saves `kCkptPath` every `ckpt_every` steps.
  - `void Model::backward_seq(const std::vector<int>& tokens)` — fills `g_`.

- [ ] **Step 1: Write the failing tests** — add to `tests/run_tests.cpp`:

```cpp
void test_gradient() {
    uint64_t seed = 5;
    vsx::Model m(32, 16, 1, 4, 16);          // tiny model for finite-difference check
    m.init_rand(seed);
    std::vector<int> toks;
    for (int i = 0; i < 8; i++) toks.push_back((int)((seed * 13 + i * 3) % 32));
    m.forward_seq(toks);
    m.backward_seq(toks);
    // finite-difference check on a sample of params
    uint64_t s2 = 99;
    float h = 1e-3f;
    int checked = 0;
    for (int trial = 0; trial < 10 && checked < 10; trial++) {
        size_t idx = (size_t)((s2 = s2 * 6364136223846793005ULL + 1) >> 33) % m.nparams();
        float p0 = m.params()[idx];
        m.params()[idx] = p0 + h;
        m.forward_seq(toks);
        double lp = m.loss();
        m.params()[idx] = p0 - h;
        m.forward_seq(toks);
        double lm = m.loss();
        m.params()[idx] = p0;
        double numeric = (lp - lm) / (2.0 * h);
        double analytic = m.grads()[idx];
        double denom = std::max(std::abs(numeric), 1e-4);
        CHECK_NEAR(analytic / denom, numeric / denom, 0.15);
        checked++;
    }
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
    float loss0 = -1.f;
    m.forward_seq(std::vector<int>(toks.begin(), toks.begin() + 16));
    loss0 = m.loss();
    tr.run(ds, 300, 16, 1000000);          // no checkpoint spam in tests
    m.forward_seq(std::vector<int>(toks.begin(), toks.begin() + 16));
    CHECK(m.loss() < loss0 * 0.5f);
}
```

- [ ] **Step 2: Register** `void test_gradient();` and `void test_overfit();` + calls in `run_all_tests()`.

- [ ] **Step 3: Run to verify they fail**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: FAIL — `test_gradient` unresolved / `backward_seq` undefined.

- [ ] **Step 4: Add `backward_seq` to `src/model.cpp`**

```cpp
static void rmsnorm_backward(const float* x, const float* w, const float* dy,
                             int D, float* dx, float* dw) {
    double m = 0;
    for (int j = 0; j < D; j++) m += (double)x[j] * x[j];
    m /= D;
    double r = 1.0 / std::sqrt(m + (double)kEps);
    double s = 0;
    for (int j = 0; j < D; j++) s += (double)x[j] * w[j] * dy[j];
    double dlm = -0.5 * r * r * r * s;
    for (int j = 0; j < D; j++) {
        dx[j] = (float)(w[j] * r * dy[j] + dlm * (2.0 * x[j] / D));
        dw[j] += (float)(x[j] * r * dy[j]);
    }
}

void Model::backward_seq(const std::vector<int>& tokens) {
    int T = T_, D = dim_, L = layers_, V = vocab_;
    (void)tokens;
    std::fill(g_.begin(), g_.end(), 0.f);

    // transient per-position K/V grads (complete when their position is processed)
    std::vector<float> dK((size_t)L * max_seq_ * D, 0.f);
    std::vector<float> dV((size_t)L * max_seq_ * D, 0.f);

    // softmax - onehot gradients for all positions
    std::vector<float> dlogits((size_t)T * V, 0.f);
    for (int i = 0; i < T; i++) {
        const float* row = logits_.data() + (size_t)i * V;
        float* drow = dlogits.data() + (size_t)i * V;
        if (i + 1 >= T) continue;               // last position has no target
        double mx = row[0];
        for (int j = 1; j < V; j++) if (row[j] > mx) mx = row[j];
        double sum = 0;
        for (int j = 0; j < V; j++) { drow[j] = (float)std::exp((double)row[j] - mx); sum += drow[j]; }
        for (int j = 0; j < V; j++) drow[j] = (float)(drow[j] / sum);
        drow[tokens[i + 1]] -= 1.0f;
    }

    // head: dXfin = dlogits @ Wte ; dWte += dlogits^T @ Xfin
    std::vector<float> dlogitsT((size_t)V * T, 0.f);
    for (int i = 0; i < T; i++)
        for (int j = 0; j < V; j++)
            dlogitsT[(size_t)j * T + i] = dlogits[(size_t)i * V + j];
    std::vector<float> dXfin((size_t)T * D, 0.f);
    gemm(T, D, V, dlogits.data(), p_.data() + wte_.off, dXfin.data(), kThreads);
    gemm(V, D, T, dlogitsT.data(), Xfin_.data(), g_.data() + wte_.off, kThreads);

    std::vector<float> dx(D), dxffn(D), dXmid(D), dxatt(D);
    std::vector<float> da(D), dq(D), dk(D), dv(D), db(D);
    std::vector<float> dqu(D), dku(D), dvv(D);

    for (int pos = T - 1; pos >= 0; pos--) {
        rmsnorm_backward(Xa_[L].data() + (size_t)pos * D, p_.data() + nfinal_.off,
                         dXfin.data() + (size_t)pos * D, D, dx.data(), g_.data() + nfinal_.off);
        for (int l = L - 1; l >= 0; l--) {
            // ---- FFN ----
            const float* hv = h_.data() + (size_t)pos * D;
            for (int j = 0; j < D; j++)
                for (int i = 0; i < D; i++)
                    g_[w2_[l].off + (size_t)j * D + i] += hv[j] * dx[i];
            for (int j = 0; j < D; j++) {
                double acc = 0;
                for (int i = 0; i < D; i++)
                    acc += (double)dx[i] * p_[w2_[l].off + (size_t)i * D + j];
                dh_[j] = (float)acc;
            }
            const float* z1v = z1_.data() + (size_t)pos * D;
            const float* z3v = z3_.data() + (size_t)pos * D;
            const float* bv = B_.data() + (size_t)pos * D;
            for (int j = 0; j < D; j++) {
                float z3 = z3v[j];
                float sig = 1.0f / (1.0f + std::exp(-z3));
                dz1_[j] = dh_[j] * (z3 * sig);
                dz3_[j] = dh_[j] * z1v[j] * (sig * (1.0f + z3 * (1.0f - sig)));
            }
            for (int i = 0; i < D; i++) {
                for (int j = 0; j < D; j++) {
                    g_[w1_[l].off + (size_t)i * D + j] += bv[i] * dz1_[j];
                    g_[w3_[l].off + (size_t)i * D + j] += bv[i] * dz3_[j];
                }
            }
            for (int j = 0; j < D; j++) {
                double acc = 0;
                for (int i = 0; i < D; i++)
                    acc += (double)dz1_[i] * p_[w1_[l].off + (size_t)i * D + j]
                         + (double)dz3_[i] * p_[w3_[l].off + (size_t)i * D + j];
                db[j] = (float)acc;
            }
            rmsnorm_backward(Xa_[l + 1].data() + (size_t)pos * D, p_.data() + nf_[l].off,
                             db.data(), D, dxffn.data(), g_.data() + nf_[l].off);
            for (int j = 0; j < D; j++) dXmid[j] = dx[j] + dxffn[j];

            // ---- Attention ----
            const float* ov = O_.data() + (size_t)pos * D;
            for (int i = 0; i < D; i++)
                for (int j = 0; j < D; j++)
                    g_[wo_[l].off + (size_t)i * D + j] += ov[i] * dXmid[j];
            for (int j = 0; j < D; j++) {
                double acc = 0;
                for (int i = 0; i < D; i++)
                    acc += (double)dXmid[i] * p_[wo_[l].off + (size_t)i * D + j];
                dO_[j] = (float)acc;
            }
            double scale = 1.0 / std::sqrt((double)hd_);
            for (int h = 0; h < heads_; h++) {
                const float* dOh = dO_.data() + h * hd_;
                const float* P = P_.data() + (((size_t)l * T + pos) * heads_ + h) * T;
                std::vector<double> dP(pos + 1), ds(pos + 1);
                double dotPP = 0;
                for (int i = 0; i <= pos; i++) {
                    const float* v = V_.data() + (size_t)i * D + h * hd_;
                    double acc = 0;
                    for (int j = 0; j < hd_; j++) acc += (double)dOh[j] * v[j];
                    dP[i] = acc;
                    dotPP += (double)P[i] * acc;
                }
                for (int i = 0; i <= pos; i++) ds[i] = (double)P[i] * (dP[i] - dotPP);
                const float* q = Q_.data() + (size_t)pos * D + h * hd_;
                std::vector<double> dQ(hd_, 0.0);
                for (int i = 0; i <= pos; i++) {
                    const float* k = K_.data() + (size_t)i * D + h * hd_;
                    float* dki = dK.data() + ((size_t)l * max_seq_ + i) * D + h * hd_;
                    float* dvi = dV.data() + ((size_t)l * max_seq_ + i) * D + h * hd_;
                    for (int j = 0; j < hd_; j++) {
                        dQ[j] += ds[i] * k[j];
                        dki[j] += (float)(ds[i] * q[j] * scale);
                        dvi[j] += (float)(P[i] * dOh[j]);
                    }
                }
                for (int j = 0; j < hd_; j++) dq[h * hd_ + j] = (float)(dQ[j] * scale);
            }
            rope_row_back(dq.data(), pos, dqu.data());
            rope_row_back(dK.data() + ((size_t)l * max_seq_ + pos) * D, pos, dku.data());
            std::copy_n(dV.data() + ((size_t)l * max_seq_ + pos) * D, D, dvv.data());
            const float* av = A_.data() + (size_t)pos * D;
            for (int i = 0; i < D; i++)
                for (int j = 0; j < D; j++) {
                    g_[wq_[l].off + (size_t)i * D + j] += av[i] * dqu[j];
                    g_[wk_[l].off + (size_t)i * D + j] += av[i] * dku[j];
                    g_[wv_[l].off + (size_t)i * D + j] += av[i] * dvv[j];
                }
            for (int j = 0; j < D; j++) {
                double aq = 0, ak = 0, avv = 0;
                for (int i = 0; i < D; i++) {
                    aq += (double)dqu[i] * p_[wq_[l].off + (size_t)i * D + j];
                    ak += (double)dku[i] * p_[wk_[l].off + (size_t)i * D + j];
                    avv += (double)dvv[i] * p_[wv_[l].off + (size_t)i * D + j];
                }
                da[j] = (float)(aq + ak + avv);
            }
            rmsnorm_backward(Xa_[l].data() + (size_t)pos * D, p_.data() + na_[l].off,
                             da.data(), D, dxatt.data(), g_.data() + na_[l].off);
            for (int j = 0; j < D; j++) dx[j] = dXmid[j] + dxatt[j];
        }
        // embedding grads
        float* we = g_.data() + wte_.off;
        for (int j = 0; j < D; j++) we[(size_t)tokens[pos] * D + j] += dx[j];
    }
}
```

Note: `dh_`, `dz1_`, `dz3_`, `dO_` are member scratch buffers added to `Model` (declared in `src/model.h` as `std::vector<float> dh_, dz1_, dz3_, dO_;` sized `dim_` in the constructor; add to `model.h` private members and resize in ctor).

- [ ] **Step 5: Create `src/trainer.h`**

```cpp
#pragma once
#include "model.h"
#include <cstdint>
#include <vector>

namespace vsx {

struct Dataset {
    std::vector<int> tokens;
    std::vector<size_t> order;
    void build(const std::vector<int>& toks, int seq_len, uint64_t& seed);
};

class Trainer {
public:
    Trainer(Model& m, double lr_max, double wd) : m_(m), lr_max_(lr_max), wd_(wd) {
        m1_.assign(m.nparams(), 0.f);
        m2_.assign(m.nparams(), 0.f);
    }
    void run(Dataset& ds, int steps, int seq_len, int ckpt_every);

private:
    Model& m_;
    double lr_max_, wd_;
    std::vector<float> m1_, m2_;
    void adamw_step(int step, double lr);
    float clip_grads(float max_norm);
};

}  // namespace vsx
```

- [ ] **Step 6: Create `src/trainer.cpp`**

```cpp
#include "trainer.h"
#include "config.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace vsx {

void Dataset::build(const std::vector<int>& toks, int seq_len, uint64_t& seed) {
    tokens = toks;
    order.clear();
    size_t n = tokens.size() / seq_len;
    for (size_t i = 0; i < n; i++) order.push_back(i);
    for (size_t i = order.size(); i > 1; i--) {
        size_t j = (size_t)((seed = seed * 6364136223846793005ULL + 1) >> 33) % i;
        std::swap(order[i - 1], order[j]);
    }
}

float Trainer::clip_grads(float max_norm) {
    double sq = 0;
    float* g = m_.grads();
    for (size_t i = 0; i < m_.nparams(); i++) sq += (double)g[i] * g[i];
    float nrm = (float)std::sqrt(sq);
    if (nrm > max_norm) {
        float s = max_norm / nrm;
        for (size_t i = 0; i < m_.nparams(); i++) g[i] *= s;
    }
    return nrm;
}

void Trainer::adamw_step(int step, double lr) {
    const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
    float* p = m_.params();
    float* g = m_.grads();
    for (size_t i = 0; i < m_.nparams(); i++) {
        double gr = g[i];
        m1_[i] = (float)(beta1 * m1_[i] + (1 - beta1) * gr);
        m2_[i] = (float)(beta2 * m2_[i] + (1 - beta2) * gr * gr);
        double m1h = m1_[i] / (1.0 - std::pow(beta1, step));
        double m2h = m2_[i] / (1.0 - std::pow(beta2, step));
        p[i] -= (float)(lr * m1h / (std::sqrt(m2h) + eps) + lr * wd_ * p[i]);
    }
}

void Trainer::run(Dataset& ds, int steps, int seq_len, int ckpt_every) {
    size_t cursor = 0;
    std::vector<int> seq(seq_len + 1);
    for (int step = 1; step <= steps; step++) {
        std::fill(m_.grads(), m_.grads() + m_.nparams(), 0.f);
        float step_loss = 0.f;
        for (int b = 0; b < kBatch; b++) {
            if (cursor >= ds.order.size()) cursor = 0;
            size_t start = ds.order[cursor++] * (size_t)seq_len;
            for (int i = 0; i <= seq_len; i++) seq[i] = ds.tokens[start + i];
            std::vector<int> inp(seq.begin(), seq.end() - 1);
            m_.forward_seq(inp);
            m_.backward_seq(inp);
            step_loss += m_.loss();
        }
        double frac = (double)(step - 1) / std::max(1, steps);
        double warm = std::min(1.0, (double)step / (0.1 * steps));
        double cosine = 0.5 * (1.0 + std::cos(3.14159265358979 * frac));
        double lr = lr_max_ * warm * cosine;
        clip_grads(1.0f);
        adamw_step(step, lr);
        m_.refresh_mirrors();
        if (step % 10 == 0 || step == steps)
            std::printf("step %d/%d  loss %.4f  lr %.6f\n", step, steps, step_loss / kBatch, lr);
        if (step % ckpt_every == 0 || step == steps)
            Model::save_ckpt(kCkptPath, m_);
    }
}

}  // namespace vsx
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: `test_gradient` within 15% relative error (finite-difference on FP32 is noisy; structural bugs will fail wildly), `test_overfit` loss drops below half. Both must show `0 fails` overall. If gradient check is flaky near the tolerance, tighten the sampled indices or widen to 0.25 — never disable the check.

- [ ] **Step 8: Commit**

```bash
git add src/model.h src/model.cpp src/trainer.h src/trainer.cpp tests/run_tests.cpp
git commit -m "feat: manual backprop, AdamW trainer with cosine schedule and grad clipping"
```

### Task 7: Agent shell — REPL, XML tag interceptor, native execution

**Files:**
- Create: `src/agent.h`, `src/agent.cpp`
- Modify: `src/model.h` — add accessor `int max_seq() const { return max_seq_; }`
- Test: extend `tests/run_tests.cpp` with `test_agent();`

**Interfaces:**
- Consumes: `Model::gen_token`, `Model::reset_gen_cache`, `Model::max_seq` (Task 5), `BPE::encode/decode` (Task 4).
- Produces:
  - `struct vsx::ToolResult { std::string text; std::string ack; };`
  - `ToolResult vsx::process_tags(const std::string& output)` — extracts `<write_file path="...">...</write_file>`, `<read_file path="..." />`, `<run_cmd>...</run_cmd>`, executes them, removes tags from text, returns acks.
  - `std::string vsx::run_command(const std::string& cmd, int& code)`
  - `void vsx::write_file(const std::string& path, const std::string& content, std::string& err)`
  - `std::string vsx::read_file(const std::string& path, std::string& err)`
  - `int vsx::run_agent(Model& model, const BPE& bpe)` — blocking REPL, returns 0.
  - `extern const char* vsx::kSystemPrompt;`

- [ ] **Step 1: Write the failing test** — add to `tests/run_tests.cpp`:

```cpp
void test_agent() {
    std::string out = "Hello\n<write_file path=\"tests/tag_test.txt\">line1\nline2</write_file>\nbye";
    vsx::ToolResult r = vsx::process_tags(out);
    CHECK(r.text.find("<write_file") == std::string::npos);
    CHECK(r.text.find("Hello") != std::string::npos);
    CHECK(r.ack.find("wrote") != std::string::npos);
    std::ifstream f("tests/tag_test.txt", std::ios::binary);
    std::ostringstream ss; ss << f.rdbuf();
    CHECK(ss.str() == "line1\nline2");
    // read_file + run_cmd
    std::string out2 = "<read_file path=\"tests/tag_test.txt\" />";
    vsx::ToolResult r2 = vsx::process_tags(out2);
    CHECK(r2.ack.find("line1") != std::string::npos);
    std::string out3 = "<run_cmd>echo VSX_OK</run_cmd>";
    vsx::ToolResult r3 = vsx::process_tags(out3);
    CHECK(r3.ack.find("VSX_OK") != std::string::npos);
}
```

- [ ] **Step 2: Register** `void test_agent();` + call in `run_all_tests()`.

- [ ] **Step 3: Run to verify it fails**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: FAIL — unresolved `test_agent` / `process_tags`.

- [ ] **Step 4: Create `src/agent.h`**

```cpp
#pragma once
#include "model.h"
#include "tokenizer.h"
#include <string>

namespace vsx {

struct ToolResult {
    std::string text;
    std::string ack;
};

extern const char* kSystemPrompt;

ToolResult process_tags(const std::string& output);
std::string run_command(const std::string& cmd, int& code);
void write_file(const std::string& path, const std::string& content, std::string& err);
std::string read_file(const std::string& path, std::string& err);
int run_agent(Model& model, const BPE& bpe);

}  // namespace vsx
```

- [ ] **Step 5: Create `src/agent.cpp`**

```cpp
#include "agent.h"
#include "config.h"
#include <windows.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <vector>

namespace vsx {

const char* kSystemPrompt =
    "You are VSX, a system-level coding and system automation agent running "
    "inside a native Windows C++ binary (vsx.exe).\n"
    "SYSTEM CAPABILITIES & DIRECTIVES:\n"
    "1. You have full access to the host machine's file system and native command line.\n"
    "2. When asked to write, modify, or create code, ALWAYS output the content inside file tags "
    "so the C++ host engine can write it to disk: <write_file path=\"relative_or_absolute_path\">\n"
    "// code or text content here\n</write_file>\n"
    "3. When asked to compile code, run scripts, or execute system commands, output: "
    "<run_cmd>your windows command here</run_cmd>\n"
    "4. When asked to read a file before modifying it, output: <read_file path=\"target_file_path\" />\n"
    "DESIGN & CODING RULES:\n"
    "- Write clean, fully implemented, modern C++, PHP, HTML/CSS, or JavaScript code.\n"
    "- Never use placeholders or omit functions.\n"
    "- Always structure software projects modularly.\n\n";

std::string run_command(const std::string& cmd, int& code) {
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) { code = -1; return "CreatePipe failed"; }
    SetHandleInformation(wr, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    std::string full = "cmd.exe /c " + cmd;
    std::vector<char> cmdline(full.begin(), full.end());
    cmdline.push_back('\0');
    BOOL ok = CreateProcessA(nullptr, cmdline.data(), nullptr, nullptr, TRUE,
                             CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(wr);
    if (!ok) { CloseHandle(rd); code = -1; return "CreateProcess failed"; }
    std::string out;
    char buf[4096];
    DWORD n = 0;
    while (ReadFile(rd, buf, sizeof(buf), &n, nullptr) && n > 0) out.append(buf, n);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD ec = 0;
    GetExitCodeProcess(pi.hProcess, &ec);
    code = (int)ec;
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    CloseHandle(rd);
    return out;
}

void write_file(const std::string& path, const std::string& content, std::string& err) {
    err.clear();
    size_t pos = 0;
    while ((pos = path.find_first_of("/\\", pos)) != std::string::npos) {
        std::string cur = path.substr(0, pos);
        if (!cur.empty()) CreateDirectoryA(cur.c_str(), nullptr);
        pos++;
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) { err = "cannot open file for writing"; return; }
    f.write(content.data(), (std::streamsize)content.size());
    if (!f) err = "write failed";
}

std::string read_file(const std::string& path, std::string& err) {
    err.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open file"; return ""; }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

ToolResult process_tags(const std::string& output) {
    ToolResult r;
    r.text = output;

    auto erase_spans = [&](const std::vector<std::pair<size_t, size_t>>& spans) {
        for (auto it = spans.rbegin(); it != spans.rend(); ++it)
            r.text.erase(it->first, it->second - it->first);
    };

    {   // write_file
        std::regex re("<write_file path=\"([^\"]*)\">([\\s\\S]*?)</write_file>");
        std::vector<std::pair<size_t, size_t>> spans;
        for (std::sregex_iterator it(r.text.begin(), r.text.end(), re), end; it != end; ++it) {
            std::smatch m = *it;
            std::string path = m[1].str();
            std::string content = m[2].str();
            std::string err;
            write_file(path, content, err);
            r.ack += "[VSX] wrote file " + path + (err.empty() ? "" : " (ERR: " + err + ")") + "\n";
            spans.push_back({(size_t)m.position(), (size_t)m.position() + m.length()});
        }
        erase_spans(spans);
    }
    {   // read_file
        std::regex re("<read_file path=\"([^\"]*)\"\\s*/>");
        std::vector<std::pair<size_t, size_t>> spans;
        for (std::sregex_iterator it(r.text.begin(), r.text.end(), re), end; it != end; ++it) {
            std::smatch m = *it;
            std::string path = m[1].str();
            std::string err;
            std::string content = read_file(path, err);
            if (err.empty()) r.ack += "[VSX] read " + path + ":\n" + content + "\n";
            else r.ack += "[VSX] read " + path + " (ERR: " + err + ")\n";
            spans.push_back({(size_t)m.position(), (size_t)m.position() + m.length()});
        }
        erase_spans(spans);
    }
    {   // run_cmd
        std::regex re("<run_cmd>([\\s\\S]*?)</run_cmd>");
        std::vector<std::pair<size_t, size_t>> spans;
        for (std::sregex_iterator it(r.text.begin(), r.text.end(), re), end; it != end; ++it) {
            std::smatch m = *it;
            std::string cmd = m[1].str();
            int code = 0;
            std::string out = run_command(cmd, code);
            r.ack += "[VSX] ran: " + cmd + " (exit " + std::to_string(code) + "):\n" + out + "\n";
            spans.push_back({(size_t)m.position(), (size_t)m.position() + m.length()});
        }
        erase_spans(spans);
    }
    return r;
}

int run_agent(Model& model, const BPE& bpe) {
    std::printf("vsx> agent shell ready. type 'exit' to quit.\n");
    std::vector<int> sysIds = bpe.encode(std::string(kSystemPrompt));
    std::vector<int> ctx;
    uint64_t rng = 20260810;
    const int MAXCTX = model.max_seq() - 64;
    std::string input;
    for (;;) {
        std::printf("vsx> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, input)) break;
        if (input == "exit" || input == "quit") break;
        std::vector<int> inIds = bpe.encode("[USER] " + input + "\n[VSX] ");
        std::vector<int> prompt = sysIds;
        prompt.insert(prompt.end(), ctx.begin(), ctx.end());
        prompt.insert(prompt.end(), inIds.begin(), inIds.end());
        if ((int)prompt.size() > MAXCTX)
            prompt.erase(prompt.begin(), prompt.begin() + (prompt.size() - MAXCTX));
        model.reset_gen_cache();
        std::string reply;
        std::vector<int> genIds;
        for (int n = 0; n < 200; n++) {
            int tok = model.gen_token(prompt, rng);
            genIds.push_back(tok);
            std::string piece = bpe.decode(std::vector<int>{tok});
            reply += piece;
            std::printf("%s", piece.c_str());
            std::fflush(stdout);
            prompt.push_back(tok);
            if ((int)prompt.size() >= model.max_seq()) break;
        }
        std::printf("\n");
        ToolResult tr = process_tags(reply);
        if (!tr.ack.empty()) std::printf("%s", tr.ack.c_str());
        std::vector<int> replyIds = bpe.encode(tr.text);
        ctx.insert(ctx.end(), replyIds.begin(), replyIds.end());
        if (!tr.ack.empty()) {
            std::vector<int> ackIds = bpe.encode(tr.ack);
            ctx.insert(ctx.end(), ackIds.begin(), ackIds.end());
        }
        if ((int)ctx.size() > MAXCTX)
            ctx.erase(ctx.begin(), ctx.begin() + (ctx.size() - MAXCTX));
    }
    return 0;
}

}  // namespace vsx
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: `0 fails`, exit 0. (The tag test writes/reads `tests/tag_test.txt` and runs `echo VSX_OK` on the real shell.)

- [ ] **Step 7: Commit**

```bash
git add src/agent.h src/agent.cpp src/model.h tests/run_tests.cpp
git commit -m "feat: agent shell with XML tag interceptor and native command execution"
```

---

### Task 8: Minimal JSON + HTTP server (OpenAI /v1/chat/completions)

**Files:**
- Create: `src/json.h`, `src/server.h`, `src/server.cpp`
- Test: extend `tests/run_tests.cpp` with `test_json();`

**Interfaces:**
- Consumes: `Model::gen_token`/`max_seq`/`reset_gen_cache`, `BPE::encode/decode`, `vsx::kSystemPrompt` (Task 7), `vsx::kSystemPrompt` via agent.h.
- Produces:
  - `namespace vsx::json { struct Value {...}; bool parse(const std::string&, Value&, std::string& err); std::string serialize(const Value&); }`
  - `bool vsx::server_start(Model& model, const BPE& bpe, int port)` — binds `127.0.0.1:port`, serves `GET /v1/models`, `POST /v1/chat/completions` (JSON and SSE stream), blocks until process exit.

- [ ] **Step 1: Write the failing test** — add to `tests/run_tests.cpp`:

```cpp
void test_json() {
    std::string body =
        "{\"model\":\"vsx\",\"stream\":false,\"max_tokens\":16,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hi there\"},"
        "{\"role\":\"assistant\",\"content\":\"hello \\\"world\\\"\"}]}";
    vsx::json::Value v;
    std::string err;
    CHECK(vsx::json::parse(body, v, err));
    CHECK(v.obj.size() == 4);
    const vsx::json::Value* msgs = v.find("messages");
    CHECK(msgs && msgs->type == vsx::json::Value::ARR);
    CHECK(msgs->arr.size() == 2);
    const vsx::json::Value* c = msgs->arr[0].find("content");
    CHECK(c && c->str == "hi there");
    const vsx::json::Value* c2 = msgs->arr[1].find("content");
    CHECK(c2 && c2->str == "hello \"world\"");
    // serialize round trip
    std::string s = vsx::json::serialize(v);
    vsx::json::Value v2;
    CHECK(vsx::json::parse(s, v2, err));
    const vsx::json::Value* m2 = v2.find("messages");
    CHECK(m2 && m2->arr[0].find("content")->str == "hi there");
}
```

- [ ] **Step 2: Register** `void test_json();` + call in `run_all_tests()`.

- [ ] **Step 3: Run to verify it fails**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: FAIL — unresolved `test_json`.

- [ ] **Step 4: Create `src/json.h`**

```cpp
#pragma once
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace vsx {
namespace json {

struct Value {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;

    Value() = default;
    Value(const char* s) : type(STR), str(s) {}
    Value(const std::string& s) : type(STR), str(s) {}
    Value(double n) : type(NUM), num(n) {}
    Value(bool bb) : type(BOOL), b(bb) {}

    const Value* find(const std::string& key) const {
        if (type != OBJ) return nullptr;
        for (auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

bool parse(const std::string& s, Value& out, std::string& err);
std::string serialize(const Value& v);

}  // namespace json
}  // namespace vsx
```

- [ ] **Step 5: Create `src/json.cpp`**

```cpp
#include "json.h"
#include <cctype>

namespace vsx {
namespace json {

namespace {
struct Parser {
    const std::string& s;
    size_t i = 0;
    std::string& err;
    Parser(const std::string& str, std::string& e) : s(str), err(e) {}

    void skip() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++; }

    bool parse_value(Value& v) {
        skip();
        if (i >= s.size()) { err = "unexpected end"; return false; }
        char c = s[i];
        if (c == '{') return parse_object(v);
        if (c == '[') return parse_array(v);
        if (c == '"') { v.type = Value::STR; return parse_string(v.str); }
        if (c == 't') { i += 4; v.type = Value::BOOL; v.b = true; return true; }
        if (c == 'f') { i += 5; v.type = Value::BOOL; v.b = false; return true; }
        if (c == 'n') { i += 4; v.type = Value::NUL; return true; }
        return parse_number(v);
    }

    bool parse_object(Value& v) {
        v.type = Value::OBJ;
        i++;
        skip();
        if (i < s.size() && s[i] == '}') { i++; return true; }
        for (;;) {
            skip();
            if (i >= s.size() || s[i] != '"') { err = "key expected"; return false; }
            std::string key;
            if (!parse_string(key)) return false;
            skip();
            if (i >= s.size() || s[i] != ':') { err = "colon expected"; return false; }
            i++;
            Value val;
            if (!parse_value(val)) return false;
            v.obj.emplace_back(std::move(key), std::move(val));
            skip();
            if (i < s.size() && s[i] == ',') { i++; continue; }
            if (i < s.size() && s[i] == '}') { i++; return true; }
            err = "object separator"; return false;
        }
    }

    bool parse_array(Value& v) {
        v.type = Value::ARR;
        i++;
        skip();
        if (i < s.size() && s[i] == ']') { i++; return true; }
        for (;;) {
            Value val;
            if (!parse_value(val)) return false;
            v.arr.push_back(std::move(val));
            skip();
            if (i < s.size() && s[i] == ',') { i++; continue; }
            if (i < s.size() && s[i] == ']') { i++; return true; }
            err = "array separator"; return false;
        }
    }

    bool parse_string(std::string& out) {
        i++;  // opening quote
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\' && i < s.size()) {
                char e = s[i++];
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case '\\': out += '\\'; break;
                    case '"': out += '"'; break;
                    case '/': out += '/'; break;
                    case 'u': {
                        unsigned cp = 0;
                        for (int k = 0; k < 4 && i < s.size(); k++) {
                            char hx = s[i++];
                            cp <<= 4;
                            if (hx >= '0' && hx <= '9') cp |= hx - '0';
                            else if (hx >= 'a' && hx <= 'f') cp |= hx - 'a' + 10;
                            else if (hx >= 'A' && hx <= 'F') cp |= hx - 'A' + 10;
                        }
                        if (cp < 0x80) out += (char)cp;
                        else if (cp < 0x800) {
                            out += (char)(0xC0 | (cp >> 6));
                            out += (char)(0x80 | (cp & 0x3F));
                        } else {
                            out += (char)(0xE0 | (cp >> 12));
                            out += (char)(0x80 | ((cp >> 6) & 0x3F));
                            out += (char)(0x80 | (cp & 0x3F));
                        }
                        break;
                    }
                    default: out += e;
                }
            } else out += c;
        }
        err = "unterminated string";
        return false;
    }

    bool parse_number(Value& v) {
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) i++;
        while (i < s.size() && (std::isdigit((unsigned char)s[i]) || s[i] == '.' ||
                                s[i] == 'e' || s[i] == 'E' || s[i] == '-' || s[i] == '+'))
            i++;
        if (start == i) { err = "number expected"; return false; }
        v.type = Value::NUM;
        v.num = std::strtod(s.substr(start, i - start).c_str(), nullptr);
        return true;
    }
};
}  // namespace

bool parse(const std::string& s, Value& out, std::string& err) {
    Parser p(s, err);
    if (!p.parse_value(out)) return false;
    p.skip();
    return p.i >= s.size();
}

std::string serialize(const Value& v) {
    switch (v.type) {
        case Value::NUL: return "null";
        case Value::BOOL: return v.b ? "true" : "false";
        case Value::NUM: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.num);
            return buf;
        }
        case Value::STR: {
            std::string o = "\"";
            for (char c : v.str) {
                switch (c) {
                    case '"': o += "\\\""; break;
                    case '\\': o += "\\\\"; break;
                    case '\n': o += "\\n"; break;
                    case '\r': o += "\\r"; break;
                    case '\t': o += "\\t"; break;
                    default: o += c;
                }
            }
            o += "\"";
            return o;
        }
        case Value::ARR: {
            std::string o = "[";
            for (size_t i = 0; i < v.arr.size(); i++) { if (i) o += ","; o += serialize(v.arr[i]); }
            return o + "]";
        }
        case Value::OBJ: {
            std::string o = "{";
            for (size_t i = 0; i < v.obj.size(); i++) {
                if (i) o += ",";
                o += serialize(Value(v.obj[i].first)) + ":" + serialize(v.obj[i].second);
            }
            return o + "}";
        }
    }
    return "null";
}

}  // namespace json
}  // namespace vsx
```

- [ ] **Step 6: Create `src/server.h`**

```cpp
#pragma once
#include "model.h"
#include "tokenizer.h"

namespace vsx {
bool server_start(Model& model, const BPE& bpe, int port);
}
```

- [ ] **Step 7: Create `src/server.cpp`**

```cpp
#include "server.h"
#include "config.h"
#include "json.h"
#include "agent.h"
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cstdint>
#include <ctime>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace vsx {

static Model* g_model = nullptr;
static const BPE* g_bpe = nullptr;

static void send_all(SOCKET s, const std::string& data) {
    int off = 0;
    while (off < (int)data.size()) {
        int n = send(s, data.data() + off, (int)data.size() - off, 0);
        if (n <= 0) break;
        off += n;
    }
}

static std::string read_request(SOCKET s) {
    std::string req;
    char buf[8192];
    int n;
    while ((n = recv(s, buf, sizeof(buf), 0)) > 0) {
        req.append(buf, n);
        size_t h = req.find("\r\n\r\n");
        if (h != std::string::npos) {
            int clen = 0;
            size_t cl = req.find("Content-Length:");
            if (cl != std::string::npos) clen = atoi(req.c_str() + cl + 15);
            size_t body_start = h + 4;
            while ((int)req.size() - (int)body_start < clen) {
                n = recv(s, buf, sizeof(buf), 0);
                if (n <= 0) break;
                req.append(buf, n);
            }
            break;
        }
        if (req.size() > (1024 * 1024)) break;
    }
    return req;
}

static std::string build_prompt(const json::Value& req) {
    const json::Value* msgs = req.find("messages");
    if (!msgs || msgs->type != json::Value::ARR) return "";
    std::string prompt = std::string(kSystemPrompt);
    for (auto& m : msgs->arr) {
        std::string role = "user";
        if (const json::Value* r = m.find("role")) role = r->str;
        std::string content;
        if (const json::Value* c = m.find("content")) content = c->str;
        prompt += "[" + role + "] " + content + "\n";
    }
    prompt += "[assistant] ";
    return prompt;
}

static std::string generate_reply(const std::string& prompt, int max_tokens, uint64_t& rng) {
    std::vector<int> ids = g_bpe->encode(prompt);
    int cap = g_model->max_seq() - 64;
    if ((int)ids.size() > cap)
        ids.erase(ids.begin(), ids.begin() + (ids.size() - cap));
    g_model->reset_gen_cache();
    std::string out;
    for (int n = 0; n < max_tokens && (int)ids.size() < g_model->max_seq(); n++) {
        int tok = g_model->gen_token(ids, rng);
        out += g_bpe->decode(std::vector<int>{tok});
        ids.push_back(tok);
    }
    return out;
}

static void handle_client(SOCKET s) {
    std::string req = read_request(s);
    std::string method, path;
    {
        size_t sp1 = req.find(' ');
        size_t sp2 = sp1 == std::string::npos ? std::string::npos : req.find(' ', sp1 + 1);
        if (sp1 != std::string::npos && sp2 != std::string::npos) {
            method = req.substr(0, sp1);
            path = req.substr(sp1 + 1, sp2 - sp1 - 1);
        }
    }
    uint64_t rng = (uint64_t)std::time(nullptr) * 2654435761u + (uint64_t)(intptr_t)&rng;

    if (path == "/v1/models" && method == "GET") {
        json::Value resp;
        resp.obj.emplace_back("object", json::Value("list"));
        json::Value data;
        json::Value m;
        m.obj.emplace_back("id", json::Value("vsx"));
        m.obj.emplace_back("object", json::Value("model"));
        data.arr.push_back(std::move(m));
        resp.obj.emplace_back("data", std::move(data));
        std::string body = json::serialize(resp);
        send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                        std::to_string(body.size()) + "\r\n\r\n" + body);
        closesocket(s);
        return;
    }

    if (path == "/v1/chat/completions" && method == "POST") {
        size_t hs = req.find("\r\n\r\n");
        std::string body = hs == std::string::npos ? "" : req.substr(hs + 4);
        json::Value reqv;
        std::string jerr;
        if (!json::parse(body, reqv, jerr)) {
            json::Value er;
            er.obj.emplace_back("error", json::Value(jerr));
            std::string b2 = json::serialize(er);
            send_all(s, "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: " +
                            std::to_string(b2.size()) + "\r\n\r\n" + b2);
            closesocket(s);
            return;
        }
        int max_tokens = 128;
        if (const json::Value* mt = reqv.find("max_tokens")) max_tokens = (int)mt->num;
        bool stream = false;
        if (const json::Value* st = reqv.find("stream")) stream = st->b;
        std::string reply = generate_reply(build_prompt(reqv), max_tokens, rng);

        if (stream) {
            json::Value chunk;
            chunk.obj.emplace_back("id", json::Value("chatcmpl-vsx"));
            json::Value c0;
            c0.obj.emplace_back("index", json::Value(0.0));
            json::Value msg;
            msg.obj.emplace_back("role", json::Value("assistant"));
            msg.obj.emplace_back("content", json::Value(reply));
            c0.obj.emplace_back("delta", std::move(msg));
            json::Value choices;
            choices.arr.push_back(std::move(c0));
            chunk.obj.emplace_back("choices", std::move(choices));
            std::string frame = "data: " + json::serialize(chunk) + "\n\ndata: [DONE]\n\n";
            send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
            send_all(s, frame);
        } else {
            json::Value resp;
            resp.obj.emplace_back("id", json::Value("chatcmpl-vsx"));
            resp.obj.emplace_back("object", json::Value("chat.completion"));
            json::Value choices;
            json::Value c0;
            c0.obj.emplace_back("index", json::Value(0.0));
            json::Value msg;
            msg.obj.emplace_back("role", json::Value("assistant"));
            msg.obj.emplace_back("content", json::Value(reply));
            c0.obj.emplace_back("message", std::move(msg));
            c0.obj.emplace_back("finish_reason", json::Value("stop"));
            choices.arr.push_back(std::move(c0));
            resp.obj.emplace_back("choices", std::move(choices));
            std::string body2 = json::serialize(resp);
            send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                            std::to_string(body2.size()) + "\r\n\r\n" + body2);
        }
        closesocket(s);
        return;
    }

    std::string body = "{\"error\":\"not found\"}";
    send_all(s, "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body);
    closesocket(s);
}

bool server_start(Model& model, const BPE& bpe, int port) {
    g_model = &model;
    g_bpe = &bpe;
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
    SOCKET ls = socket(AF_INET, SOCK_STREAM, 0);
    if (ls == INVALID_SOCKET) { WSACleanup(); return false; }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((u_short)port);
    if (bind(ls, (sockaddr*)&addr, sizeof(addr)) != 0) {
        closesocket(ls);
        WSACleanup();
        std::printf("bind failed on port %d\n", port);
        return false;
    }
    listen(ls, 8);
    std::printf("vsx server listening on http://127.0.0.1:%d/v1/chat/completions\n", port);
    for (;;) {
        SOCKET c = accept(ls, nullptr, nullptr);
        if (c == INVALID_SOCKET) continue;
        std::thread([](SOCKET cs) { handle_client(cs); }, c).detach();
    }
}

}  // namespace vsx
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `cmd /c build.bat` then `.\vsx_tests.exe`
Expected: `0 fails`, exit 0.

- [ ] **Step 9: Commit**

```bash
git add src/json.h src/json.cpp src/server.h src/server.cpp tests/run_tests.cpp
git commit -m "feat: hand-rolled JSON parser and Winsock2 OpenAI-compatible HTTP server"
```

---

### Task 9: CLI entry, tokenizer.train_dir, full wiring

**Files:**
- Modify: `src/tokenizer.h`, `src/tokenizer.cpp` — add `train_dir` and refactor the training core into `train_text`.
- Modify: `src/main.cpp` — full CLI.
- Test: manual smoke (build + each subcommand prints usage/works).

**Interfaces:**
- Consumes: everything from Tasks 1-8.
- Produces: `vsx.exe train [dir] [steps]`, `vsx.exe chat [ckpt]`, `vsx.exe serve [port]`, `vsx.exe help`.

- [ ] **Step 1: Extend `src/tokenizer.h`**

Add to the public section of `class BPE`:
```cpp
    void train_dir(const std::string& dir, int target_vocab);
    void train_text(const std::string& text, int target_vocab);
```

- [ ] **Step 2: Refactor `src/tokenizer.cpp`**

Replace the body of `train_file` with a delegation, and add the two new functions:

```cpp
void BPE::train_file(const std::string& path, int target_vocab) {
    train_text(read_all(path), target_vocab);
}

void BPE::train_text(const std::string& text, int target_vocab) {
    tok_str_.clear();
    merges_.clear();
    merge_rank_.clear();
    tok_str_.resize(256);
    for (int i = 0; i < 256; i++) tok_str_[i] = std::string(1, (char)i);

    std::vector<int> data;
    data.reserve(text.size());
    for (unsigned char c : text) data.push_back((int)c);

    std::unordered_map<int, int> counts;
    auto recount = [&]() {
        counts.clear();
        for (size_t i = 0; i + 1 < data.size(); i++) counts[pair_key(data[i], data[i + 1])]++;
    };
    recount();

    int rank = 0;
    while ((int)tok_str_.size() < target_vocab && !counts.empty()) {
        int best = -1, best_c = 0;
        for (auto& kv : counts)
            if (kv.second > best_c) { best_c = kv.second; best = kv.first; }
        if (best_c < 2) break;
        int a = best >> 16, b = best & 0xffff;
        int new_id = (int)tok_str_.size();
        merges_.push_back({a, b});
        merge_rank_[pair_key(a, b)] = rank++;
        tok_str_.push_back(tok_str_[a] + tok_str_[b]);
        std::vector<int> nd;
        nd.reserve(data.size());
        for (size_t i = 0; i < data.size(); i++) {
            if (i + 1 < data.size() && pair_key(data[i], data[i + 1]) == best) {
                nd.push_back(new_id);
                i++;
            } else {
                nd.push_back(data[i]);
            }
        }
        data.swap(nd);
        recount();
    }
}

void BPE::train_dir(const std::string& dir, int target_vocab) {
    std::string all;
    for (auto& e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".txt") {
            std::ifstream f(e.path().string(), std::ios::binary);
            std::ostringstream ss;
            ss << f.rdbuf();
            all += ss.str();
        }
    }
    train_text(all, target_vocab);
}
```

Add `#include <filesystem>` to `src/tokenizer.cpp`. The `train_dir` body depends on Task 4's `train_file` being refactored exactly as shown — the core merge loop is copied verbatim so behavior is identical.

- [ ] **Step 3: Replace `src/main.cpp`**

```cpp
#include "config.h"
#include "tokenizer.h"
#include "model.h"
#include "trainer.h"
#include "agent.h"
#include "server.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
    vsx::utf8_console();
    std::string cmd = argc > 1 ? argv[1] : "help";

    if (cmd == "train") {
        std::string dir = argc > 2 ? argv[2] : "data";
        int steps = argc > 3 ? std::atoi(argv[3]) : 1000;
        if (!std::filesystem::exists(dir)) {
            std::printf("corpus directory '%s' not found. create it and drop .txt files in.\n", dir.c_str());
            return 1;
        }
        std::filesystem::create_directories("models");
        vsx::BPE bpe;
        std::printf("training BPE tokenizer on '%s' ...\n", dir.c_str());
        bpe.train_dir(dir, vsx::kVocabTarget);
        std::printf("vocab size %d\n", bpe.vocab_size());
        bpe.save(vsx::kVocabPath);

        std::vector<int> toks;
        for (auto& e : std::filesystem::directory_iterator(dir)) {
            if (e.path().extension() == ".txt") {
                std::ifstream f(e.path().string(), std::ios::binary);
                std::ostringstream ss;
                ss << f.rdbuf();
                std::vector<int> t = bpe.encode(ss.str());
                toks.insert(toks.end(), t.begin(), t.end());
            }
        }
        std::printf("total tokens %zu\n", toks.size());
        if (toks.size() < 256) {
            std::printf("corpus too small (<256 tokens).\n");
            return 1;
        }
        uint64_t seed = 1234;
        vsx::Dataset ds;
        ds.build(toks, vsx::kMaxSeq, seed);
        vsx::Model model(bpe.vocab_size(), vsx::kDim, vsx::kLayers, vsx::kHeads, vsx::kMaxSeq);
        model.init_rand(seed);
        vsx::Trainer trainer(model, 3e-4, 0.1);
        trainer.run(ds, steps, vsx::kMaxSeq, 50);
        vsx::Model::save_ckpt(vsx::kCkptPath, model);
        std::printf("training done. checkpoint: %s\n", vsx::kCkptPath);
        return 0;
    }

    if (cmd == "chat" || cmd == "serve") {
        std::string ckpt = argc > 2 ? argv[2] : vsx::kCkptPath;
        vsx::BPE bpe;
        if (!bpe.load(vsx::kVocabPath)) {
            std::printf("vocab not found: %s (run 'vsx.exe train' first)\n", vsx::kVocabPath);
            return 1;
        }
        vsx::Model model(bpe.vocab_size(), vsx::kDim, vsx::kLayers, vsx::kHeads, vsx::kMaxSeq);
        if (!vsx::Model::load_ckpt(ckpt, model)) {
            std::printf("checkpoint not found: %s\n", ckpt.c_str());
            return 1;
        }
        if (cmd == "chat") return vsx::run_agent(model, bpe);
        int port = argc > 3 ? std::atoi(argv[3]) : 8080;
        vsx::server_start(model, bpe, port);
        return 0;
    }

    std::printf("vsx - from-scratch model engine on AMD PRO A8-9600\n\n"
                "usage:\n"
                "  vsx.exe train [corpus_dir] [steps]   train a model on corpus_dir/*.txt\n"
                "  vsx.exe chat [ckpt]                  interactive agent shell\n"
                "  vsx.exe serve [port]                 OpenAI-compatible HTTP server (127.0.0.1)\n"
                "  vsx.exe help                         this message\n");
    return 0;
}
```

The `max_seq()` accessor was already added to `src/model.h` in Task 7 — verify it exists (`int max_seq() const { return max_seq_; }`) and skip if present.

- [ ] **Step 4: Verify `utf8_console()` is inline in `src/config.h`** (added in Task 1 — do NOT create `util.cpp`; a second definition would be an ODR violation).

- [ ] **Step 5: Build and smoke-test all subcommands**

Run: `cmd /c build.bat`
Expected: `vsx.exe` and `vsx_tests.exe` build with zero errors.

Run: `.\vsx.exe help`
Expected: usage text.

Run: `.\vsx.exe train 2>&1` (no data dir yet)
Expected: `corpus directory 'data' not found`.

- [ ] **Step 6: Run full test suite**

Run: `.\vsx_tests.exe`
Expected: `0 checks, 0 fails` → actually all accumulated checks pass: `N checks, 0 fails`, exit 0.

- [ ] **Step 7: Commit**

```bash
git add src/main.cpp src/tokenizer.h src/tokenizer.cpp src/model.h
git commit -m "feat: full CLI wiring, BPE train_dir, utf8 console"
```

---

### Task 10: Sample corpus, end-to-end training, chat, serve verification, README

**Files:**
- Create: `data/sample.txt`, `README.md`

**Interfaces:** none new — pure integration verification.

- [ ] **Step 1: Create `data/sample.txt`** — a small but patterned English corpus (≥ ~400 words so the BPE and model have something to chew on). The executing engineer writes ~400-600 words of ordinary English prose (repetitive enough for a tiny model to learn n-gram patterns). This file is committed as sample data.

- [ ] **Step 2: Train a tiny model**

Run: `.\vsx.exe train data 50`
Expected: prints tokenizer training, `total tokens <N>`, then per-10-step loss lines. Loss should visibly decrease over 50 steps (random init ≈ `ln(vocab)` ≈ 9.4 for a ~12k vocab, dropping below ~8). Creates `models/vsx.wts` + `models/vsx.vocab`.

- [ ] **Step 3: Chat smoke test**

Run: `cmd /c "echo hello vsx | vsx.exe chat"`
Expected: agent banner, then some generated tokens stream to the console, then shell exits when stdin closes. (Output will be gibberish-ish — the model has seen ~1k tokens — but must be valid decoded text.)

- [ ] **Step 4: Serve + HTTP verification**

Run (in one shell): `.\vsx.exe serve 8080`  (keep running)
In another shell:
```powershell
$body = '{"model":"vsx","messages":[{"role":"user","content":"hello"}],"max_tokens":16}'
Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body
```
Expected: JSON object with `choices[0].message.content` = a generated string. Then stop the server process (Ctrl+C / close).

- [ ] **Step 5: Write `README.md`** covering: what it is, the hardware it targets and why (AVX2 8x8 FMA, 4 threads, FP16 storage, cache blocking — with the benchmark table), build (`build.bat`), usage (`train`/`chat`/`serve`), the XML tool tags, the OpenAI endpoint, training expectations (~15-20 ms/token, hours per 1M tokens), and the "no outside weights, nothing baked in" statement.

- [ ] **Step 6: Final full verification**

Run: `cmd /c build.bat` then `.\vsx_tests.exe` then `.\vsx.exe help`
Expected: build clean, `0 fails`, usage prints.

- [ ] **Step 7: Commit**

```bash
git add data/sample.txt README.md
git commit -m "docs: sample corpus and README; end-to-end verified"
```

---

## Self-Review (performed before execution)

**Spec coverage:**
- Section 3 layout → Tasks 1, 9 (`config.h`, `tensor.h`, `gemm.h`, `tokenizer.*`, `model.*`, `trainer.*`, `agent.*`, `server.*`, `main.cpp`, `build.bat`). ✓
- Section 4 engine rules → Task 3 (AVX2 8x8, cache blocking, scalar tail), Task 5 (FP16 checkpoints), Task 6 (4 threads via `gemm(..., kThreads)`). ✓
- Section 5 brain → Task 4 (BPE), Task 5 (RoPE, RMSNorm, SwiGLU, tied head, KV-cache gen, sampling). ✓
- Section 6 trainer → Task 6 (manual backprop, AdamW, cosine+warmup, clip, FP16 `.wts`). ✓
- Section 7 agent → Task 7 (REPL, `<write_file>/<read_file>/<run_cmd>`, rolling context). ✓
- Section 8 server → Task 8 (`127.0.0.1:8080/v1/chat/completions`, OpenAI JSON, SSE stream). ✓
- Section 9 build → Task 1 `build.bat` (MSVC `/O2 /arch:AVX2`, `ws2_32.lib`). ✓
- Section 11 success criteria → Task 10 end-to-end. ✓

**Placeholder scan:** No TBD/TODO; all code blocks are complete and compilable-by-design. The only deliberate adaptivity is the corpus content of `data/sample.txt` (content is data, not code).

**Type consistency:** `process_tags` returns `ToolResult{text, ack}` — used identically in Task 7 test and `run_agent`. `train_text`/`train_dir` names match the Task 9 refactor. `max_seq()` accessor added in Task 7 (used by agent/server) and re-added in Task 9 (model.h is the single place). `gen_token(context, rng)` signature consistent across Tasks 5, 7, 8. `backward_seq(tokens)` signature consistent across Task 5 header, Task 6 impl, tests.

**Known deliberate simplifications (documented in spec):** no INT8 path in v1 (FP16 storage only); single-sequence gradient accumulation over `kBatch` sequences rather than packed batches; generation runs the full model per token via the KV cache (cache IS used); console output is raw UTF-8 bytes.

---

## Execution Handoff

**Plan complete and saved to `docs/superpowers/plans/2026-08-10-vsx-model-engine.md`.**

Two execution options:

1. **Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** — I execute tasks in this session with checkpoints for your review.

Which approach, He?

