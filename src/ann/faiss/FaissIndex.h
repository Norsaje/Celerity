#pragma once

#include <string>
#include <vector>

namespace celerity {
namespace ann {
namespace faisswrap {

class FaissIndex {
public:
    FaissIndex();
    FaissIndex(size_t dim, size_t nlist, size_t m);
    void train(const std::vector<std::vector<float>>& data);
    void add(const std::vector<std::vector<float>>& data);
    std::vector<std::pair<size_t, float>> search(const std::vector<float>& query, size_t k, size_t nprobe) const;
    void save(const std::string& prefix) const;
    void load(const std::string& prefix);
private:
    size_t dim_ = 0;
    size_t nlist_ = 0;
    size_t m_ = 0;
#ifdef HAVE_FAISS
    class Impl; Impl* impl_;
#endif
};

} // namespace faisswrap
} // namespace ann
} // namespace celerity

