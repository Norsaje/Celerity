#pragma once

#include <vector>
#include <string>

namespace celerity {
namespace dl { namespace encoders { class ClipEncoder; } }
namespace ingest {

class VideoIngestor {
public:
    // If encoder is provided, use it to extract embeddings per frame; otherwise stub.
    VideoIngestor(size_t dim, celerity::dl::encoders::ClipEncoder* encoder = nullptr);
    std::vector<std::vector<float>> ingestVideo(const std::string& path);
private:
    size_t dim_;
    celerity::dl::encoders::ClipEncoder* encoder_ = nullptr; // not owned
};

} // namespace ingest
} // namespace celerity
