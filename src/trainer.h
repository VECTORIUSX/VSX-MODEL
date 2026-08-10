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
