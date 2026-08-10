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
