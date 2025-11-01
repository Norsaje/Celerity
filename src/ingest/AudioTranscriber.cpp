#include "ingest/AudioTranscriber.h"
#include <stdexcept>
#include <string>

#include <cstdio>

namespace celerity {
namespace ingest {

AudioTranscriber::AudioTranscriber(const std::string& model) : model_(model) {}

std::string AudioTranscriber::transcribe(const std::string& audio_path) const {
#ifndef ENABLE_PY_TOOLS
    (void)audio_path;
    throw std::runtime_error("Python tools disabled. Enable -DENABLE_PY_TOOLS=ON to use faster-whisper helper.");
#else
    // Use tools/transcribe.py (faster-whisper) to get transcript
    std::string cmd = "python \"tools/transcribe.py\" --model \"" + model_ + "\" --audio \"" + audio_path + "\"";
#ifdef _WIN32
    FILE* pipe = _popen(cmd.c_str(), "r");
#else
    FILE* pipe = popen(cmd.c_str(), "r");
#endif
    if (!pipe) throw std::runtime_error("Failed to invoke transcribe.py");
    char buffer[4096];
    std::string output;
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        output += buffer;
    }
#ifdef _WIN32
    _pclose(pipe);
#else
    pclose(pipe);
#endif
    // Output is plain text
    return output;
#endif
}

} // namespace ingest
} // namespace celerity
