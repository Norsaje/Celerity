#include "ann/SearchEngine.h"
#include <fstream>
#include <sstream>
#include <iostream>

using namespace celerity::ann;

SearchEngine::SearchEngine() : index_(1,1,1), dim_(1) {}

SearchEngine::SearchEngine(size_t dim, size_t nlist, size_t m)
    : index_(dim, nlist, m), dim_(dim) {}

void SearchEngine::train(const std::string& vectorFile, size_t iterations) {
    std::vector<std::vector<float>> data;
    std::ifstream in(vectorFile);
    if (!in) {
        std::cerr << "Cannot open vector file\n";
        return;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string token;
        std::vector<float> v;
        while (std::getline(ss, token, ',')) {
            v.push_back(static_cast<float>(std::stof(token)));
        }
        if (v.size() == dim_) data.push_back(v);
    }
    index_.train(data, iterations);
}

std::vector<std::pair<size_t, float>> SearchEngine::search(const std::vector<float>& query, size_t k, size_t nprobe) const {
    return index_.search(query, k, nprobe);
}
