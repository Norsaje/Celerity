#include "ann/KMeans.h"
#include <random>
#include <limits>
#include <algorithm>
#include <numeric>

using namespace celerity::ann;

KMeans::KMeans(size_t k, size_t dim, size_t iterations)
    : k_(k), dim_(dim), iterations_(iterations) {}

void KMeans::train(const std::vector<std::vector<float>>& data) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> dist(0, data.size() - 1);
    centroids_.resize(k_);
    for (size_t i = 0; i < k_; ++i) {
        centroids_[i] = data[dist(rng)];
    }
    std::vector<size_t> assignments(data.size());
    for (size_t iter = 0; iter < iterations_; ++iter) {
        for (size_t i = 0; i < data.size(); ++i) {
            float bestDist = std::numeric_limits<float>::max();
            size_t best = 0;
            for (size_t j = 0; j < k_; ++j) {
                float d = 0.0f;
                for (size_t dIdx = 0; dIdx < dim_; ++dIdx) {
                    float diff = data[i][dIdx] - centroids_[j][dIdx];
                    d += diff * diff;
                }
                if (d < bestDist) {
                    bestDist = d;
                    best = j;
                }
            }
            assignments[i] = best;
        }
        std::vector<std::vector<float>> newCentroids(k_, std::vector<float>(dim_, 0.0f));
        std::vector<size_t> counts(k_, 0);
        for (size_t i = 0; i < data.size(); ++i) {
            size_t c = assignments[i];
            counts[c] += 1;
            for (size_t dIdx = 0; dIdx < dim_; ++dIdx) {
                newCentroids[c][dIdx] += data[i][dIdx];
            }
        }
        for (size_t j = 0; j < k_; ++j) {
            if (counts[j] == 0) continue;
            for (size_t dIdx = 0; dIdx < dim_; ++dIdx) {
                newCentroids[j][dIdx] /= static_cast<float>(counts[j]);
            }
        }
        centroids_ = newCentroids;
    }
}

size_t KMeans::assign(const std::vector<float>& vec) const {
    float bestDist = std::numeric_limits<float>::max();
    size_t best = 0;
    for (size_t j = 0; j < k_; ++j) {
        float d = 0.0f;
        for (size_t dIdx = 0; dIdx < dim_; ++dIdx) {
            float diff = vec[dIdx] - centroids_[j][dIdx];
            d += diff * diff;
        }
        if (d < bestDist) {
            bestDist = d;
            best = j;
        }
    }
    return best;
}