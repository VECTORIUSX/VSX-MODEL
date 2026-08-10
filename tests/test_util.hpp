#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>

inline int g_checks = 0;
inline int g_fails = 0;

void run_all_tests();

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
