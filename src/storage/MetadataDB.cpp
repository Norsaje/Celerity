#include "storage/MetadataDB.h"
#include <fstream>
#include <sstream>

using namespace celerity::storage;

void MetadataDB::open(const std::string& path) {
    path_ = path;
    load();
}

void MetadataDB::put(size_t id, const std::string& value) {
    meta_[id] = value;
}

std::string MetadataDB::get(size_t id) const {
    auto it = meta_.find(id);
    if (it != meta_.end()) return it->second;
    return {};
}

void MetadataDB::save() const {
    std::ofstream out(path_);
    for (const auto& kv : meta_) {
        out << kv.first << "|" << kv.second << "\n";
    }
}

void MetadataDB::load() {
    meta_.clear();
    std::ifstream in(path_);
    if (!in) return;
    std::string line;
    while (std::getline(in, line)) {
        auto pos = line.find('|');
        if (pos == std::string::npos) continue;
        size_t id = std::stoull(line.substr(0, pos));
        std::string value = line.substr(pos + 1);
        meta_[id] = value;
    }
}