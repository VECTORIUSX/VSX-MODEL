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
            if (it == merge_rank_.end()) continue;   // never-trained pairs are left alone
            if (best_rank == -1 || it->second < best_rank) { best_rank = it->second; best_i = (int)i; }
        }
        if (best_rank < 0) break;   // no known pair remains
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
