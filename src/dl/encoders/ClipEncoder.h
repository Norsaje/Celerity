#pragma once

#include "dl/onnx/OnnxRunner.h"
#include <string>
#include <vector>

namespace celerity {
namespace dl {
namespace encoders {

struct ClipConfig {
    std::string image_model; // path to image encoder .onnx (ViT-B/32)
    std::string text_model;  // path to text encoder .onnx
    // Optional custom I/O names if they differ
    std::string image_input_name = "pixel_values";
    std::string image_output_name = "image_embeds"; // may be "visual_embeds" or first output
    std::string text_output_name = "text_embeds";   // may be "last_hidden_state" pooled
    std::string ep = "cpu"; // or "openvino"
};

class ClipEncoder {
public:
    explicit ClipEncoder(const ClipConfig& cfg, int intra_threads = 0);

    // Preprocess BGR/RGB image path and return L2-normalized embedding (length 512 for ViT-B/32)
    std::vector<float> encodeImageFile(const std::string& image_path);

    // Encode an already loaded image (BGR Mat) when OpenCV is enabled
    std::vector<float> encodeImageBGR(void* cv_mat_ptr); // expects cv::Mat* when HAVE_OPENCV

    // Encode text by delegating tokenization to Python helper if enabled
    std::vector<float> encodeText(const std::string& text);

    static std::vector<float> l2normalize(const std::vector<float>& v);

private:
    ClipConfig cfg_;
    onnx::OnnxRunner img_runner_;
    onnx::OnnxRunner txt_runner_;
};

} // namespace encoders
} // namespace dl
} // namespace celerity

