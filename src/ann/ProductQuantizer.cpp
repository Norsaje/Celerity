#include "ann/ProductQuantizer.h"
#include <random>
#include <limits>
#include <algorithm>

using namespace celerity::ann;

ProductQuantizer::ProductQuantizer(size_t dim, size_t m, size_t ks, size_t iterations)
    : dim_(dim), m_(m), ks_(ks), iterations_(iterations) {
    subDim_ = dim_ / m_;
    codebooks_.resize(m_);
    for (size_t i = 0; i < m_; ++i) {
        codebooks_[i].resize(ks_);
        for (size_t j = 0; j < ks_; ++j) {
            codebooks_[i][j].resize(subDim_);
        }
    }
}

void ProductQuantizer::train(const std::vector<std::vector<float>>& data) {
    std::mt19937 rng(123);
    for (size_t sub = 0; sub < m_; ++sub) {
        // initialize centroids
        std::uniform_int_distribution<size_t> dist(0, data.size() - 1);
        for (size_t k = 0; k < ks_; ++k) {
            size_t idx = dist(rng);
            for (size_t j = 0; j < subDim_; ++j) {
                codebooks_[sub][k][j] = data[idx][sub * subDim_ + j];
            }
        }
        std::vector<size_t> assignments(data.size());
        for (size_t iter = 0; iter < iterations_; ++iter) {
            for (size_t i = 0; i < data.size(); ++i) {
                float bestDist = std::numeric_limits<float>::max();
                size_t best = 0;
                for (size_t k = 0; k < ks_; ++k) {
                    float d = 0.0f;
                    for (size_t j = 0; j < subDim_; ++j) {
                        float diff = data[i][sub * subDim_ + j] - codebooks_[sub][k][j];
                        d += diff * diff;
                    }
                    if (d < bestDist) {
                        bestDist = d;
                        best = k;
                    }
                }
                assignments[i] = best;
            }
            std::vector<std::vector<float>> newCentroids(ks_, std::vector<float>(subDim_, 0.0f));
            std::vector<size_t> counts(ks_, 0);
            for (size_t i = 0; i < data.size(); ++i) {
                size_t c = assignments[i];
                counts[c] += 1;
                for (size_t j = 0; j < subDim_; ++j) {
                    newCentroids[c][j] += data[i][sub * subDim_ + j];
                }
            }
            for (size_t k = 0; k < ks_; ++k) {
                if (counts[k] == 0) continue;
                for (size_t j = 0; j < subDim_; ++j) {
                    newCentroids[k][j] /= static_cast<float>(counts[k]);
                }
            }
            codebooks_[sub] = newCentroids;
        }
    }
}

std::vector<uint8_t> ProductQuantizer::encode(const std::vector<float>& vec) const {
    std::vector<uint8_t> code(m_);
    for (size_t sub = 0; sub < m_; ++sub) {
        float bestDist = std::numeric_limits<float>::max();
        uint8_t best = 0;
        for (size_t k = 0; k < ks_; ++k) {
            float d = 0.0f;
            for (size_t j = 0; j < subDim_; ++j) {
                float diff = vec[sub * subDim_ + j] - codebooks_[sub][k][j];
                d += diff * diff;
            }
            if (d < bestDist) {
                bestDist = d;
                best = static_cast<uint8_t>(k);
            }
        }
        code[sub] = best;
    }
    return code;
}

std::vector<float> ProductQuantizer::decode(const std::vector<uint8_t>& code) const {
    std::vector<float> vec(dim_);
    for (size_t sub = 0; sub < m_; ++sub) {
        uint8_t idx = code[sub];
        for (size_t j = 0; j < subDim_; ++j) {
            vec[sub * subDim_ + j] = codebooks_[sub][idx][j];
        }
    }
    return vec;
}