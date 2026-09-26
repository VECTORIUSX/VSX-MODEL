#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace vsx {

class Model {
public:
    Model(int vocab, int dim, int layers, int heads, int max_seq);

    void init_rand(uint64_t& seed);
    void forward_seq(const std::vector<int>& tokens);
    double loss() const { return loss_; }
    void backward_seq(const std::vector<int>& tokens);

    int gen_token(const std::vector<int>& context, uint64_t& rng);
    void reset_gen_cache();

    size_t nparams() const { return p_.size(); }
    float* params() { return p_.data(); }
    float* grads() { return g_.data(); }
    const std::vector<float>& logits() const { return logits_; }
    int vocab() const { return vocab_; }
    int max_seq() const { return max_seq_; }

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
    std::vector<std::vector<float>> A_, B_, Q_, K_, V_, O_;   // per-layer T*D (needed by backward)
    std::vector<std::vector<float>> z1_, z3_, h_, z2_;        // per-layer T*D
    std::vector<float> Xfin_;                     // T*D
    std::vector<float> logits_;                   // T*V
    std::vector<float> P_;                        // L*T*H*T softmax weights
    std::vector<double> scratch_;                 // max_seq scores
    std::vector<float> oproj_;                    // D, gen hot-loop scratch
    std::vector<float> dh_, dz1_, dz3_, dO_;      // backward scratch, sized dim_ in ctor
    double loss_ = 0.0;

    // generation KV cache: L*max_seq*D, gpos_ = next position
    std::vector<float> kc_, vc_;
    std::vector<int> gctx_;
    std::vector<float> gen_logits_;
    int gpos_ = 0;
};

}  // namespace vsx
