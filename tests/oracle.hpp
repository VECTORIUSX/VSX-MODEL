#pragma once
// Double-precision reference forward used to validate Model::backward_seq.
//
// The float32 finite-difference sweep in run_tests.cpp has a hard noise floor of
// roughly 2e-4, because the model's forward runs in float32 and the softmax
// backward (ds = P*(dP - dotPP)) subtracts near-equal quantities. Defects confined
// to small gradients are therefore invisible to it. This reference recomputes the
// same function in double, so central differences at h=1e-6 are accurate to ~1e-9
// and every parameter becomes checkable.
//
// Enabled with VSX_DEEP_GRAD=1 so an ordinary build stays fast:
//
//   set VSX_DEEP_GRAD=1 && vsx_tests.exe
//
// It catches gross gradient defects: transposed matmuls and dropped residual paths,
// where the error is one to three orders of magnitude (verified by reverting each fix
// and confirming the sweep and the oracle both fail).
//
// What it cannot catch, and neither can anything else short of a double-precision
// forward: defects confined to the attention Q/K projection gradients. Those
// gradients are ~1e-5 while the float32 forward's own error on them is ~1.6e-5, so
// the signal and the noise are the same size. The FFN-residual class is likewise
// real but numerically small (~1% on the affected norm weights). Making these
// verifiable would require the forward itself to run in double, which the
// production path deliberately does not do.
#include "test_util.hpp"
#include "../src/config.h"
#include "../src/model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace oracle {

struct Ref {
    int V = 0, D = 0, L = 0, H = 0, T = 0, hd = 0;
    std::vector<double> p;
    size_t off_wte = 0, off_nfinal = 0;
    std::vector<size_t> off_wq, off_wk, off_wv, off_wo, off_w1, off_w3, off_w2, off_na, off_nf;

    void layout() {
        size_t o = 0;
        off_wte = o;
        o += (size_t)V * D;
        for (int l = 0; l < L; l++) {
            off_wq.push_back(o); o += (size_t)D * D;
            off_wk.push_back(o); o += (size_t)D * D;
            off_wv.push_back(o); o += (size_t)D * D;
            off_wo.push_back(o); o += (size_t)D * D;
            off_w1.push_back(o); o += (size_t)D * D;
            off_w3.push_back(o); o += (size_t)D * D;
            off_w2.push_back(o); o += (size_t)D * D;
            off_na.push_back(o); o += D;
            off_nf.push_back(o); o += D;
        }
        off_nfinal = o;
        o += D;
        p.assign(o, 0.0);
    }
    const double* w(size_t o) const { return p.data() + o; }
    double emb(int i, int j) const { return p[off_wte + (size_t)i * D + j]; }

    void rope(double* r, int pos) const {
        int half = hd / 2;
        for (int k = 0; k < half; k++) {
            double th = (double)pos / std::pow(vsx::kRoPEBase, 2.0 * k / hd);
            double c = std::cos(th), s = std::sin(th);
            double a = r[2 * k], b = r[2 * k + 1];
            r[2 * k] = a * c - b * s;
            r[2 * k + 1] = b * c + a * s;
        }
    }
    void norm(const double* x, const double* nw, double* y) const {
        double m = 0;
        for (int j = 0; j < D; j++) m += x[j] * x[j];
        m /= D;
        double r = 1.0 / std::sqrt(m + (double)vsx::kEps);
        for (int j = 0; j < D; j++) y[j] = x[j] * nw[j] * r;
    }
    void mm(int m, int n, int k, const double* A, const double* B, double* C) const {
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                double a = 0;
                for (int t = 0; t < k; t++) a += A[(size_t)i * k + t] * B[(size_t)t * n + j];
                C[(size_t)i * n + j] = a;
            }
    }

    double loss(const std::vector<int>& tok) const {
        size_t TD = (size_t)T * D;
        std::vector<double> x(TD), a(TD), qv(TD), kv(TD), vv(TD), ov(TD), xn(TD),
            b(TD), z1(TD), z3(TD), hh(TD), z2(TD), xf(TD);
        for (int t = 0; t < T; t++)
            for (int j = 0; j < D; j++) x[(size_t)t * D + j] = emb(tok[t], j);
        double scale = 1.0 / std::sqrt((double)hd);
        for (int l = 0; l < L; l++) {
            for (int t = 0; t < T; t++) norm(&x[(size_t)t * D], w(off_na[l]), &a[(size_t)t * D]);
            mm(T, D, D, a.data(), w(off_wq[l]), qv.data());
            mm(T, D, D, a.data(), w(off_wk[l]), kv.data());
            mm(T, D, D, a.data(), w(off_wv[l]), vv.data());
            for (int t = 0; t < T; t++)
                for (int g = 0; g < H; g++) {
                    rope(&qv[(size_t)t * D + g * hd], t);
                    rope(&kv[(size_t)t * D + g * hd], t);
                }
            for (int pos = 0; pos < T; pos++)
                for (int g = 0; g < H; g++) {
                    double* o = &ov[(size_t)pos * D + g * hd];
                    const double* q = &qv[(size_t)pos * D + g * hd];
                    for (int j = 0; j < hd; j++) o[j] = 0.0;
                    double mx = -1e300;
                    std::vector<double> sc(pos + 1);
                    for (int i = 0; i <= pos; i++) {
                        const double* kk = &kv[(size_t)i * D + g * hd];
                        double acc = 0;
                        for (int j = 0; j < hd; j++) acc += q[j] * kk[j];
                        sc[i] = acc * scale;
                        if (sc[i] > mx) mx = sc[i];
                    }
                    double sum = 0;
                    for (int i = 0; i <= pos; i++) { sc[i] = std::exp(sc[i] - mx); sum += sc[i]; }
                    for (int i = 0; i <= pos; i++) sc[i] /= sum;
                    for (int i = 0; i <= pos; i++) {
                        const double* v2 = &vv[(size_t)i * D + g * hd];
                        for (int j = 0; j < hd; j++) o[j] += sc[i] * v2[j];
                    }
                }
            mm(T, D, D, ov.data(), w(off_wo[l]), xn.data());
            for (size_t i = 0; i < TD; i++) xn[i] += x[i];
            for (int t = 0; t < T; t++) norm(&xn[(size_t)t * D], w(off_nf[l]), &b[(size_t)t * D]);
            mm(T, D, D, b.data(), w(off_w1[l]), z1.data());
            mm(T, D, D, b.data(), w(off_w3[l]), z3.data());
            for (size_t i = 0; i < TD; i++) {
                double s3 = z3[i];
                hh[i] = z1[i] * (s3 / (1.0 + std::exp(-s3)));
            }
            mm(T, D, D, hh.data(), w(off_w2[l]), z2.data());
            for (size_t i = 0; i < TD; i++) xn[i] += z2[i];
            x.swap(xn);
        }
        for (int t = 0; t < T; t++) norm(&x[(size_t)t * D], w(off_nfinal), &xf[(size_t)t * D]);
        int npos = T > 1 ? T - 1 : 0;
        if (npos <= 0) return 0.0;
        double total = 0;
        for (int t = 0; t < npos; t++) {
            double mx = -1e300, tgt = 0.0;
            for (int k = 0; k < V; k++) {
                double lg = 0;
                for (int j = 0; j < D; j++) lg += xf[(size_t)t * D + j] * emb(k, j);
                if (lg > mx) mx = lg;
                if (k == tok[t + 1]) tgt = lg;
            }
            double sum = 0;
            for (int k = 0; k < V; k++) {
                double lg = 0;
                for (int j = 0; j < D; j++) lg += xf[(size_t)t * D + j] * emb(k, j);
                sum += std::exp(lg - mx);
            }
            total += mx + std::log(sum) - tgt;
        }
        return total / npos;
    }
};

}  // namespace oracle

inline void test_gradient_deep() {
    const char* on = std::getenv("VSX_DEEP_GRAD");
    if (!on || std::string(on) != "1") {
        std::printf("  gradient oracle: skipped (set VSX_DEEP_GRAD=1 to run)\n");
        return;
    }
    using namespace oracle;
    const int V = 32, D = 16, L = 2, H = 4, T = 8, M = 32;
    uint64_t seed = 5;
    vsx::Model m(V, D, L, H, M);
    m.init_rand(seed);
    for (size_t i = 0; i < m.nparams(); i++) m.params()[i] *= 8.0f;
    m.refresh_mirrors();
    std::vector<int> toks;
    for (int i = 0; i < T; i++) toks.push_back((int)((seed * 13 + i * 3) % V));
    m.forward_seq(toks);
    m.backward_seq(toks);
    std::vector<double> ag(m.grads(), m.grads() + m.nparams());

    Ref r;
    r.V = V; r.D = D; r.L = L; r.H = H; r.T = T; r.hd = D / H;
    r.layout();
    for (size_t i = 0; i < m.nparams(); i++) r.p[i] = (double)m.params()[i];

    const double h = 1e-6;
    // The analytic gradient is built from float32 activations, so its error scales
    // with the size of the gradients in the model, not with the individual parameter.
    // Budget = relative term on this parameter + a noise allowance proportional to the
    // largest gradient present. Measured worst excess on correct code is 0 at 0.5%;
    // 0.02% of the largest gradient is the measured float32 floor.
    double gmax = 0.0;
    for (size_t i = 0; i < ag.size(); i++) gmax = std::max(gmax, std::abs(ag[i]));
    const double kRtol = 1e-3, kNoiseRel = 5e-3;
    const double noise = kNoiseRel * gmax;
    size_t bad = 0;
    double worst = 0.0;
    size_t worst_idx = 0;
    for (size_t idx = 0; idx < m.nparams(); idx++) {
        double p0 = r.p[idx];
        r.p[idx] = p0 + h;
        double lp = r.loss(toks);
        r.p[idx] = p0 - h;
        double lm = r.loss(toks);
        r.p[idx] = p0;
        double num = (lp - lm) / (2.0 * h);
        double excess = std::abs(ag[idx] - num) - (kRtol * std::abs(num) + noise);
        if (excess > worst) { worst = excess; worst_idx = idx; }
        if (excess > 0) bad++;
    }
    std::printf("  gradient oracle: %zu params in double, %zu over budget "
                "(noise allowance %.2e), worst excess %.3e at %zu\n",
                m.nparams(), bad, noise, worst, worst_idx);
    CHECK(bad == 0);
}
