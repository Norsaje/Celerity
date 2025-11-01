#pragma once

#include <unordered_map>
#include <list>
#include <string>

namespace celerity {
namespace gen {

class KVCachePager {
public:
    KVCachePager(size_t capacity);
    std::string get(const std::string& key);
    void put(const std::string& key, const std::string& value);
private:
    size_t capacity_;
    std::list<std::pair<std::string, std::string>> items_;
    std::unordered_map<std::string, std::list<std::pair<std::string, std::string>>::iterator> map_;
};

} // namespace gen
} // namespace celerity