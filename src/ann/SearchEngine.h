#pragma once

#include "ann/IndexIVFPQ.h"
#include <string>

namespace celerity {
namespace ann {

class SearchEngine {
public:
    SearchEngine();
    SearchEngine(size_t dim, size_t nlist, size_t m);
    void train(const std::string& vectorFile, size_t iterations);
    void add(const std::vector<std::vector<float>>& data) { index_.add(data); }
    std::vector<std::pair<size_t, float>> search(const std::vector<float>& query, size_t k, size_t nprobe) const;
    void save(const std::string& prefix) const { index_.save(prefix); }
    void load(const std::string& prefix) { index_.load(prefix); }
private:
    IndexIVFPQ index_;
    size_t dim_ = 0;
};

} // namespace ann
} // namespace celerity
