#pragma once

#include <string>

namespace celerity {
namespace ingest {

class AudioTranscriber {
public:
    // model can be: tiny, base, small, small.en, etc.
    explicit AudioTranscriber(const std::string& model = "tiny");
    // Returns plain text transcript (best segment concatenation)
    std::string transcribe(const std::string& audio_path) const;
private:
    std::string model_;
};

} // namespace ingest
} // namespace celerity

