#include "gen/KVCachePager.h"

using namespace celerity::gen;

KVCachePager::KVCachePager(size_t capacity) : capacity_(capacity) {}

std::string KVCachePager::get(const std::string& key) {
    auto it = map_.find(key);
    if (it == map_.end()) return {};
    items_.splice(items_.begin(), items_, it->second);
    return it->second->second;
}

void KVCachePager::put(const std::string& key, const std::string& value) {
    auto it = map_.find(key);
    if (it != map_.end()) {
        it->second->second = value;
        items_.splice(items_.begin(), items_, it->second);
        return;
    }
    if (items_.size() >= capacity_) {
        auto last = items_.back();
        map_.erase(last.first);
        items_.pop_back();
    }
    items_.emplace_front(key, value);
    map_[key] = items_.begin();
}