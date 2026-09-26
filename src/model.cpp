#include "model.h"
#include "config.h"
#include "gemm.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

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
    A_.resize(L); B_.resize(L); Q_.resize(L); K_.resize(L); V_.resize(L); O_.resize(L);
    z1_.resize(L); z3_.resize(L); h_.resize(L); z2_.resize(L);
    P_.resize((size_t)L * max_seq * heads * max_seq);
    scratch_.resize(max_seq);
    kc_.assign((size_t)L * max_seq * dim, 0.f);
    vc_.assign((size_t)L * max_seq * dim, 0.f);
    oproj_.resize(dim);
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
            const float* q = Q_[l].data() + (size_t)pos * dim_ + h * hd_;
            float* p = P_.data() + (((size_t)l * T + pos) * heads_ + h) * T;
            double* s = scratch_.data();
            double scale = 1.0 / std::sqrt((double)hd_);
            for (int i = 0; i <= pos; i++) {
                const float* k = K_[l].data() + (size_t)i * dim_ + h * hd_;
                double acc = 0;
                for (int j = 0; j < hd_; j++) acc += (double)q[j] * k[j];
                s[i] = acc * scale;
            }
            double mx = s[0];
            for (int i = 1; i <= pos; i++) if (s[i] > mx) mx = s[i];
            double sum = 0;
            for (int i = 0; i <= pos; i++) { s[i] = std::exp(s[i] - mx); sum += s[i]; }
            for (int i = 0; i <= pos; i++) p[i] = (float)(s[i] / sum);
            float* o = O_[l].data() + (size_t)pos * dim_ + h * hd_;
            for (int j = 0; j < hd_; j++) o[j] = 0.f;
            for (int i = 0; i <= pos; i++) {
                const float* v = V_[l].data() + (size_t)i * dim_ + h * hd_;
                for (int j = 0; j < hd_; j++) o[j] += p[i] * v[j];
            }
        }
    }
}

void Model::ff_forward(int l) {
    int T = T_;
    int D = dim_;
    z1_[l].assign((size_t)T * D, 0.f);
    z3_[l].assign((size_t)T * D, 0.f);
    z2_[l].assign((size_t)T * D, 0.f);
    gemm(T, D, D, B_[l].data(), p_.data() + w1_[l].off, z1_[l].data(), kThreads);
    gemm(T, D, D, B_[l].data(), p_.data() + w3_[l].off, z3_[l].data(), kThreads);
    h_[l].resize((size_t)T * D);
    for (size_t i = 0; i < h_[l].size(); i++) {
        float z3v = z3_[l][i];
        float sig = 1.0f / (1.0f + std::exp(-z3v));
        h_[l][i] = z1_[l][i] * (z3v * sig);   // SiLU(z3) * z1
    }
    gemm(T, D, D, h_[l].data(), p_.data() + w2_[l].off, z2_[l].data(), kThreads);
}

void Model::forward_seq(const std::vector<int>& tokens) {
    int T = (int)tokens.size();
    if (T > max_seq_) T = max_seq_;   // clamp: P_/scratch_/cos_/sin_ are max_seq-sized
    T_ = T;
    int D = dim_, L = layers_;
    X_emb_.resize((size_t)T * D);
    for (int i = 0; i < T; i++)
        std::copy_n(p_.data() + wte_.off + (size_t)tokens[i] * D, D,
                    X_emb_.data() + (size_t)i * D);

    Xa_[0].assign(X_emb_.begin(), X_emb_.end());
    for (int l = 0; l < L; l++) {
        // attention sub-block
        A_[l].resize((size_t)T * D);
        rmsnorm_rows(Xa_[l].data(), T, D, p_.data() + na_[l].off, A_[l].data());
        Q_[l].assign((size_t)T * D, 0.f);
        K_[l].assign((size_t)T * D, 0.f);
        V_[l].assign((size_t)T * D, 0.f);
        gemm(T, D, D, A_[l].data(), p_.data() + wq_[l].off, Q_[l].data(), kThreads);
        gemm(T, D, D, A_[l].data(), p_.data() + wk_[l].off, K_[l].data(), kThreads);
        gemm(T, D, D, A_[l].data(), p_.data() + wv_[l].off, V_[l].data(), kThreads);
        for (int i = 0; i < T; i++)
            for (int hh = 0; hh < heads_; hh++) {
                float* qp = Q_[l].data() + (size_t)i * D + hh * hd_;
                float* kp = K_[l].data() + (size_t)i * D + hh * hd_;
                rope_row(qp, i, qp);
                rope_row(kp, i, kp);
            }
        O_[l].assign((size_t)T * D, 0.f);
        attention_forward(l);
        Xa_[l + 1].assign((size_t)T * D, 0.f);
        gemm(T, D, D, O_[l].data(), p_.data() + wo_[l].off, Xa_[l + 1].data(), kThreads);
        for (size_t i = 0; i < Xa_[l + 1].size(); i++) Xa_[l + 1][i] += Xa_[l][i];

        // FFN sub-block
        B_[l].resize((size_t)T * D);
        rmsnorm_rows(Xa_[l + 1].data(), T, D, p_.data() + nf_[l].off, B_[l].data());
        ff_forward(l);
        for (size_t i = 0; i < Xa_[l + 1].size(); i++) Xa_[l + 1][i] += z2_[l][i];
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
    loss_ = n > 0 ? (total / n) : 0.0;
}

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
    int npos = T > 1 ? T - 1 : 0;
    if (npos > 0) {
        float inv_n = 1.0f / (float)npos;   // forward loss is the mean over T-1 targets
        for (size_t i = 0; i < dlogits.size(); i++) dlogits[i] *= inv_n;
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
    std::vector<float> dqu(D), dku(D), dvv(D), dyres(D);

    for (int pos = T - 1; pos >= 0; pos--) {
        rmsnorm_backward(Xa_[L].data() + (size_t)pos * D, p_.data() + nfinal_.off,
                         dXfin.data() + (size_t)pos * D, D, dx.data(), g_.data() + nfinal_.off);
        for (int l = L - 1; l >= 0; l--) {
            // ---- FFN ----
            const float* hv = h_[l].data() + (size_t)pos * D;
            for (int j = 0; j < D; j++)
                for (int i = 0; i < D; i++)
                    g_[w2_[l].off + (size_t)j * D + i] += hv[j] * dx[i];
            for (int i = 0; i < D; i++) {
                double acc = 0;
                for (int j = 0; j < D; j++)
                    acc += (double)dx[j] * p_[w2_[l].off + (size_t)i * D + j];
                dh_[i] = (float)acc;
            }
            const float* z1v = z1_[l].data() + (size_t)pos * D;
            const float* z3v = z3_[l].data() + (size_t)pos * D;
            const float* bv = B_[l].data() + (size_t)pos * D;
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
            for (int i = 0; i < D; i++) {
                double acc = 0;
                for (int j = 0; j < D; j++)
                    acc += (double)dz1_[j] * p_[w1_[l].off + (size_t)i * D + j]
                         + (double)dz3_[j] * p_[w3_[l].off + (size_t)i * D + j];
                db[i] = (float)acc;
            }
            // forward_seq runs the FFN norm on Y = Xa[l+1] - z2[l] and only afterwards
            // adds z2 into Xa[l+1], so the stored activation is Y + z2. Reconstruct Y
            // here: passing Xa[l+1] directly corrupts m, r and s, and with them every
            // gradient below this point.
            {
                const float* xa = Xa_[l + 1].data() + (size_t)pos * D;
                const float* zz = z2_[l].data() + (size_t)pos * D;
                for (int j = 0; j < D; j++) dyres[j] = xa[j] - zz[j];
            }
            rmsnorm_backward(dyres.data(), p_.data() + nf_[l].off,
                             db.data(), D, dxffn.data(), g_.data() + nf_[l].off);
            for (int j = 0; j < D; j++) dXmid[j] = dx[j] + dxffn[j];

            // ---- Attention ----
            const float* ov = O_[l].data() + (size_t)pos * D;
            for (int i = 0; i < D; i++)
                for (int j = 0; j < D; j++)
                    g_[wo_[l].off + (size_t)i * D + j] += ov[i] * dXmid[j];
            for (int i = 0; i < D; i++) {
                double acc = 0;
                for (int j = 0; j < D; j++)
                    acc += (double)dXmid[j] * p_[wo_[l].off + (size_t)i * D + j];
                dO_[i] = (float)acc;
            }
            double scale = 1.0 / std::sqrt((double)hd_);
            for (int h = 0; h < heads_; h++) {
                const float* dOh = dO_.data() + h * hd_;
                const float* P = P_.data() + (((size_t)l * T + pos) * heads_ + h) * T;
                std::vector<double> dP(pos + 1), ds(pos + 1);
                double dotPP = 0;
                for (int i = 0; i <= pos; i++) {
                    const float* v = V_[l].data() + (size_t)i * D + h * hd_;
                    double acc = 0;
                    for (int j = 0; j < hd_; j++) acc += (double)dOh[j] * v[j];
                    dP[i] = acc;
                    dotPP += (double)P[i] * acc;
                }
                for (int i = 0; i <= pos; i++) ds[i] = (double)P[i] * (dP[i] - dotPP);
                const float* q = Q_[l].data() + (size_t)pos * D + h * hd_;
                std::vector<double> dQ(hd_, 0.0);
                for (int i = 0; i <= pos; i++) {
                    const float* k = K_[l].data() + (size_t)i * D + h * hd_;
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
            for (int hh = 0; hh < heads_; hh++) {
                rope_row_back(dq.data() + hh * hd_, pos, dqu.data() + hh * hd_);
                rope_row_back(dK.data() + ((size_t)l * max_seq_ + pos) * D + hh * hd_,
                              pos, dku.data() + hh * hd_);
            }
            std::copy_n(dV.data() + ((size_t)l * max_seq_ + pos) * D, D, dvv.data());
            const float* av = A_[l].data() + (size_t)pos * D;
            for (int i = 0; i < D; i++)
                for (int j = 0; j < D; j++) {
                    g_[wq_[l].off + (size_t)i * D + j] += av[i] * dqu[j];
                    g_[wk_[l].off + (size_t)i * D + j] += av[i] * dku[j];
                    g_[wv_[l].off + (size_t)i * D + j] += av[i] * dvv[j];
                }
            for (int i = 0; i < D; i++) {
                double acc = 0;
                for (int j = 0; j < D; j++) {
                    acc += (double)dqu[j] * p_[wq_[l].off + (size_t)i * D + j];
                    acc += (double)dku[j] * p_[wk_[l].off + (size_t)i * D + j];
                    acc += (double)dvv[j] * p_[wv_[l].off + (size_t)i * D + j];
                }
                da[i] = (float)acc;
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

void Model::reset_gen_cache() { gpos_ = 0; gctx_.clear(); }

int Model::gen_token(const std::vector<int>& context, uint64_t& rng) {
    if (gpos_ == 0) gctx_ = context;
    int D = dim_, L = layers_;
    int start = gpos_;
    int len = (int)context.size();
    if (len > max_seq_) len = max_seq_;   // clamp: kc_/vc_/cos_/sin_ are max_seq-sized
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
            for (int hh = 0; hh < heads_; hh++) {
                rope_row(q.data() + hh * hd_, pos, q.data() + hh * hd_);
                rope_row(k.data() + hh * hd_, pos, k.data() + hh * hd_);
            }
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
            oproj_.assign((size_t)D, 0.f);
            gemm(1, D, D, o.data(), p_.data() + wo_[l].off, oproj_.data(), 1);
            for (int j = 0; j < D; j++) x[j] += oproj_[j];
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
    if (!f) return false;
    if (v <= 0 || d <= 0 || L <= 0 || H <= 0 || S <= 0) return false;
    if (v > 1000000 || d > 100000 || L > 10000 || H > 10000 || S > 1000000) return false;
    if (d % H != 0) return false;   // hd_ = d/H must divide evenly
    size_t n;
    f.read((char*)&n, 8);
    if (!f) return false;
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
