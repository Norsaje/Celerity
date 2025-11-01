#include "dl/encoders/ClipEncoder.h"
#include <stdexcept>
#include <cmath>
#include <sstream>

#ifdef HAVE_OPENCV
#include <opencv2/opencv.hpp>
#endif

#include <cstdio>

namespace celerity {
namespace dl {
namespace encoders {

static std::vector<float> preprocess_clip_image_bgr(
#ifdef HAVE_OPENCV
    const cv::Mat& bgr,
#else
    void*,
#endif
    int target = 224) {
#ifndef HAVE_OPENCV
    (void)target;
    throw std::runtime_error("OpenCV not enabled. Rebuild with -DENABLE_OPENCV=ON for image preprocessing");
#else
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(target, target), 0, 0, cv::INTER_AREA);
    resized.convertTo(resized, CV_32F, 1.0/255.0);
    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    std::vector<float> nchw(1 * 3 * target * target);
    // HWC -> NCHW
    size_t c_stride = target * target;
    for (int y = 0; y < target; ++y) {
        for (int x = 0; x < target; ++x) {
            cv::Vec3f px = resized.at<cv::Vec3f>(y, x);
            for (int c = 0; c < 3; ++c) {
                float v = (px[c] - mean[c]) / stdv[c];
                nchw[c * c_stride + y * target + x] = v;
            }
        }
    }
    return nchw;
#endif
}

ClipEncoder::ClipEncoder(const ClipConfig& cfg, int intra_threads)
    : cfg_(cfg), img_runner_(cfg.image_model, cfg.ep, intra_threads), txt_runner_(cfg.text_model, cfg.ep, intra_threads) {}

std::vector<float> ClipEncoder::encodeImageFile(const std::string& image_path) {
#ifndef HAVE_OPENCV
    (void)image_path; 
    throw std::runtime_error("OpenCV not enabled. Rebuild with -DENABLE_OPENCV=ON");
#else
    cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr.empty()) throw std::runtime_error("Failed to load image: " + image_path);
    auto input = preprocess_clip_image_bgr(bgr, 224);
    std::vector<int64_t> shape{1, 3, 224, 224};
    auto out = img_runner_.runFloat(input, shape, cfg_.image_input_name, cfg_.image_output_name);
    return l2normalize(out);
#endif
}

std::vector<float> ClipEncoder::encodeImageBGR(void* cv_mat_ptr) {
#ifndef HAVE_OPENCV
    (void)cv_mat_ptr;
    throw std::runtime_error("OpenCV not enabled. Rebuild with -DENABLE_OPENCV=ON");
#else
    cv::Mat* mat = reinterpret_cast<cv::Mat*>(cv_mat_ptr);
    auto input = preprocess_clip_image_bgr(*mat, 224);
    std::vector<int64_t> shape{1, 3, 224, 224};
    auto out = img_runner_.runFloat(input, shape, cfg_.image_input_name, cfg_.image_output_name);
    return l2normalize(out);
#endif
}

std::vector<float> ClipEncoder::encodeText(const std::string& text) {
#ifndef ENABLE_PY_TOOLS
    (void)text;
    throw std::runtime_error("Text tokenization disabled. Build with -DENABLE_PY_TOOLS=ON and ensure Python tools available.");
#else
    // Call Python tokenizer to get input_ids and attention_mask
    // tools/clip_tokenize.py should output two lines: ids as space-separated ints, mask as space-separated ints
    std::string cmd = "python \"tools/clip_tokenize.py\" --text \"" + text + "\"";
#ifdef _WIN32
    FILE* pipe = _popen(cmd.c_str(), "r");
#else
    FILE* pipe = popen(cmd.c_str(), "r");
#endif
    if (!pipe) throw std::runtime_error("Failed to invoke clip_tokenize.py");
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
    // Parse output
    std::vector<int64_t> ids, mask;
    size_t pos = output.find('\n');
    std::string line1 = pos == std::string::npos ? output : output.substr(0, pos);
    std::string line2 = pos == std::string::npos ? std::string() : output.substr(pos + 1);
    {
        std::istringstream iss(line1);
        long long v; while (iss >> v) ids.push_back(static_cast<int64_t>(v));
    }
    {
        std::istringstream iss(line2);
        long long v; while (iss >> v) mask.push_back(static_cast<int64_t>(v));
    }
    if (ids.empty() || ids.size() != mask.size()) throw std::runtime_error("Tokenizer returned invalid ids/mask");
    auto out = txt_runner_.runText(ids, mask, "input_ids", "attention_mask", cfg_.text_output_name);
    return l2normalize(out);
#endif
}

std::vector<float> ClipEncoder::l2normalize(const std::vector<float>& v) {
    double s = 0.0; for (float x : v) s += double(x) * double(x);
    s = std::sqrt(s);
    if (s <= 0.0) return v;
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i] / s);
    return out;
}

} // namespace encoders
} // namespace dl
} // namespace celerity
