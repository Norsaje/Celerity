#pragma once

#include <vector>
#include <cstddef>

namespace celerity {
namespace ann {

class ProductQuantizer {
public:
    ProductQuantizer(size_t dim, size_t m, size_t ks = 256, size_t iterations = 20);
    void train(const std::vector<std::vector<float>>& data);
    std::vector<uint8_t> encode(const std::vector<float>& vec) const;
    std::vector<float> decode(const std::vector<uint8_t>& code) const;
    size_t m() const { return m_; }
    size_t subDim() const { return subDim_; }
private:
    size_t dim_;
    size_t m_;
    size_t ks_;
    size_t iterations_;
    size_t subDim_;
    std::vector<std::vector<std::vector<float>>> codebooks_;
};

} // namespace ann
} // namespace celerity