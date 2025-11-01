#pragma once

#include "ann/SearchEngine.h"
#include "ingest/VideoIngestor.h"
#include "storage/MetadataDB.h"
#include "gen/KVCachePager.h"
#include "gen/Generator.h"
#include <string>

namespace celerity {
namespace server {

class Gateway {
public:
    Gateway(size_t dim, size_t nlist, size_t m, size_t cacheCapacity);
    void run(unsigned short port);
private:
    ann::SearchEngine searchEngine_;
    ingest::VideoIngestor ingestor_;
    storage::MetadataDB metadata_;
    gen::KVCachePager cache_;
    gen::Generator generator_;
};

} // namespace server
} // namespace celerity