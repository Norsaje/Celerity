#pragma once

#include "ann/KMeans.h"
#include "ann/ProductQuantizer.h"
#include <vector>
#include <string>
#include <cstddef>

namespace celerity {
namespace ann {

class IndexIVFPQ {
public:
    IndexIVFPQ() = default;
    IndexIVFPQ(size_t dim, size_t nlist, size_t m);
    void train(const std::vector<std::vector<float>>& data, size_t iterations);
    void add(const std::vector<std::vector<float>>& data);
    std::vector<std::pair<size_t, float>> search(const std::vector<float>& query, size_t k, size_t nprobe) const;
    void save(const std::string& prefix) const;
    void load(const std::string& prefix);
    size_t size() const { return total_; }
    size_t dim() const { return dim_; }
    size_t nlist() const { return nlist_; }
    size_t m() const { return pq_.m(); }
private:
    size_t dim_ = 0;
    size_t nlist_ = 0;
    size_t total_ = 0;
    KMeans coarse_;
    ProductQuantizer pq_;
    std::vector<std::vector<std::vector<uint8_t>>> codes_; // codes per cluster
    std::vector<std::vector<std::vector<float>>> vectors_; // original vectors per cluster
    std::vector<std::vector<size_t>> ids_; // global id per vector per cluster
    bool trained_ = false;
};

} // namespace ann
} // namespace celerity