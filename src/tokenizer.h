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
