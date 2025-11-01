#pragma once

#include <string>
#include <unordered_map>

namespace celerity {
namespace storage {

class MetadataDB {
public:
    MetadataDB() = default;
    void open(const std::string& path);
    void put(size_t id, const std::string& value);
    std::string get(size_t id) const;
    void save() const;
    void load();
private:
    std::unordered_map<size_t, std::string> meta_;
    std::string path_;
};

} // namespace storage
} // namespace celerity