#include "ingest/VideoIngestor.h"
#include "dl/encoders/ClipEncoder.h"
#include <random>
#ifdef HAVE_OPENCV
#include <opencv2/opencv.hpp>
#endif

using namespace celerity::ingest;

VideoIngestor::VideoIngestor(size_t dim, celerity::dl::encoders::ClipEncoder* encoder)
    : dim_(dim), encoder_(encoder) {}

std::vector<std::vector<float>> VideoIngestor::ingestVideo(const std::string& path) {
#if defined(HAVE_OPENCV)
    if (encoder_ == nullptr) {
        // No encoder provided, fall back to stub
    } else {
        cv::VideoCapture cap(path);
        if (!cap.isOpened()) {
            // Fallback to stub if cannot open
        } else {
            double fps = cap.get(cv::CAP_PROP_FPS);
            if (fps <= 0) fps = 30.0;
            int frame_interval = static_cast<int>(fps); // sample ~1 frame per second
            std::vector<std::vector<float>> embeddings;
            cv::Mat frame;
            int idx = 0;
            while (cap.read(frame)) {
                if (frame.empty()) break;
                if (idx % frame_interval == 0) {
                    auto emb = encoder_->encodeImageBGR(&frame);
                    embeddings.push_back(std::move(emb));
                }
                ++idx;
            }
            if (!embeddings.empty()) return embeddings;
        }
    }
#endif
    // Stub fallback
    std::mt19937 rng(456);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    size_t numFrames = 16;
    std::vector<std::vector<float>> embeddings(numFrames, std::vector<float>(dim_));
    for (size_t i = 0; i < numFrames; ++i) {
        for (size_t j = 0; j < dim_; ++j) {
            embeddings[i][j] = dist(rng);
        }
    }
    return embeddings;
}
