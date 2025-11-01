#include "dl/onnx/OnnxRunner.h"

#ifdef HAVE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

#include <stdexcept>

namespace celerity {
namespace dl {
namespace onnx {

#ifdef HAVE_ONNXRUNTIME
static Ort::Env& get_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "celerity-onnx");
    return env;
}

struct OnnxRunner::Impl {
    Ort::Session session;
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;

    Impl(const std::string& model_path, const std::string& ep, int intra_threads)
        : session(nullptr) {
        Ort::SessionOptions opts;
        if (intra_threads > 0) opts.SetIntraOpNumThreads(intra_threads);
        // CPU EP by default; EPs can be enabled via ORT build/runtime configuration
        session = Ort::Session(get_env(), model_path.c_str(), opts);

        size_t num_inputs = session.GetInputCount();
        for (size_t i = 0; i < num_inputs; ++i) {
            char* name = session.GetInputName(i, allocator);
            input_names.emplace_back(name);
            allocator.Free(name);
        }
        size_t num_outputs = session.GetOutputCount();
        for (size_t i = 0; i < num_outputs; ++i) {
            char* name = session.GetOutputName(i, allocator);
            output_names.emplace_back(name);
            allocator.Free(name);
        }
    }
};
#endif

OnnxRunner::OnnxRunner(const std::string& model_path, const std::string& ep, int intra_op_threads)
#ifdef HAVE_ONNXRUNTIME
    : impl_(new Impl(model_path, ep, intra_op_threads))
#else
    : model_(model_path), ep_(ep)
#endif
{
#ifndef HAVE_ONNXRUNTIME
    (void)model_path; (void)ep; (void)intra_op_threads;
#endif
}

std::vector<float> OnnxRunner::runFloat(
    const std::vector<float>& input,
    const std::vector<int64_t>& shape,
    const std::string& input_name,
    const std::string& output_name) {
#ifdef HAVE_ONNXRUNTIME
    if (shape.empty()) throw std::invalid_argument("Shape must not be empty");
    size_t numel = 1; for (auto s : shape) numel *= static_cast<size_t>(s);
    if (numel != input.size()) throw std::invalid_argument("Input size does not match shape");

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(mem_info, const_cast<float*>(input.data()), input.size(), shape.data(), shape.size());

    const char* in_name_c = input_name.empty() ? impl_->input_names.at(0).c_str() : input_name.c_str();
    const char* out_name_c = output_name.empty() ? impl_->output_names.at(0).c_str() : output_name.c_str();
    std::array<const char*,1> input_names{in_name_c};
    std::array<const char*,1> output_names{out_name_c};

    auto output_tensors = impl_->session.Run(Ort::RunOptions{nullptr}, input_names.data(), &in_tensor, 1, output_names.data(), 1);
    if (output_tensors.size() != 1) throw std::runtime_error("Unexpected number of outputs");
    Ort::Value& out = output_tensors.front();
    float* out_data = out.GetTensorMutableData<float>();
    auto out_info = out.GetTensorTypeAndShapeInfo();
    size_t out_count = out_info.GetElementCount();
    return std::vector<float>(out_data, out_data + out_count);
#else
    (void)input; (void)shape; (void)input_name; (void)output_name;
    throw std::runtime_error("ONNX Runtime not enabled (rebuild with -DENABLE_ONNXRUNTIME=ON)");
#endif
}

std::vector<float> OnnxRunner::runText(
    const std::vector<int64_t>& input_ids,
    const std::vector<int64_t>& attention_mask,
    const std::string& input_ids_name,
    const std::string& attention_mask_name,
    const std::string& output_name) {
#ifdef HAVE_ONNXRUNTIME
    if (input_ids.size() != attention_mask.size()) throw std::invalid_argument("Mismatched text input lengths");
    std::vector<int64_t> shape{1, static_cast<int64_t>(input_ids.size())};

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value ids_tensor = Ort::Value::CreateTensor<int64_t>(mem_info, const_cast<int64_t*>(input_ids.data()), input_ids.size(), shape.data(), shape.size());
    Ort::Value mask_tensor = Ort::Value::CreateTensor<int64_t>(mem_info, const_cast<int64_t*>(attention_mask.data()), attention_mask.size(), shape.data(), shape.size());

    const char* out_name_c = output_name.empty() ? impl_->output_names.at(0).c_str() : output_name.c_str();
    const char* in_names_c[2] = { input_ids_name.c_str(), attention_mask_name.c_str() };
    Ort::Value inputs[2] = { std::move(ids_tensor), std::move(mask_tensor) };
    const char* out_names_c[1] = { out_name_c };

    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, in_names_c, inputs, 2, out_names_c, 1);
    if (outputs.size() != 1) throw std::runtime_error("Unexpected number of outputs");
    Ort::Value& out = outputs.front();
    float* out_data = out.GetTensorMutableData<float>();
    auto out_info = out.GetTensorTypeAndShapeInfo();
    size_t out_count = out_info.GetElementCount();
    return std::vector<float>(out_data, out_data + out_count);
#else
    (void)input_ids; (void)attention_mask; (void)input_ids_name; (void)attention_mask_name; (void)output_name;
    throw std::runtime_error("ONNX Runtime not enabled (rebuild with -DENABLE_ONNXRUNTIME=ON)");
#endif
}

} // namespace onnx
} // namespace dl
} // namespace celerity
