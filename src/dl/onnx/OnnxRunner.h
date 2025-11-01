#pragma once

#include <string>
#include <vector>
#include <stdexcept>

namespace celerity {
namespace dl {
namespace onnx {

// Minimal runner wrapper for ONNX Runtime with optional EP selection.
class OnnxRunner {
public:
    // ep can be: "cpu" (default) or "openvino" (if available)
    OnnxRunner(const std::string& model_path, const std::string& ep = "cpu", int intra_op_threads = 0);

    // Run a single float tensor input -> float tensor output.
    // shape is in NCHW or appropriate; names default to the first input/output when empty.
    std::vector<float> runFloat(
        const std::vector<float>& input,
        const std::vector<int64_t>& shape,
        const std::string& input_name = "",
        const std::string& output_name = "");

    // Run text tower with ids + attention mask -> float embedding
    std::vector<float> runText(
        const std::vector<int64_t>& input_ids,
        const std::vector<int64_t>& attention_mask,
        const std::string& input_ids_name = "input_ids",
        const std::string& attention_mask_name = "attention_mask",
        const std::string& output_name = "");

private:
#ifdef HAVE_ONNXRUNTIME
    struct Impl;
    Impl* impl_;
#else
    // Fallback stub when ONNX Runtime is disabled
    std::string model_;
    std::string ep_;
#endif
};

} // namespace onnx
} // namespace dl
} // namespace celerity

