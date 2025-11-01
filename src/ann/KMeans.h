#pragma once

#include <vector>
#include <cstddef>

namespace celerity {
namespace ann {

class KMeans {
public:
    KMeans(size_t k, size_t dim, size_t iterations);
    void train(const std::vector<std::vector<float>>& data);
    size_t assign(const std::vector<float>& vec) const;
    const std::vector<std::vector<float>>& centroids() const { return centroids_; }
private:
    size_t k_;
    size_t dim_;
    size_t iterations_;
    std::vector<std::vector<float>> centroids_;
};

} // namespace ann
} // namespace celerity