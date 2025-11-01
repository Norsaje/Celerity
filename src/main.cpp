#include "ann/SearchEngine.h"
#include "ingest/VideoIngestor.h"
#include "dl/encoders/ClipEncoder.h"
#include "ingest/AudioTranscriber.h"
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: celerity <command> [args]\n";
        std::cerr << "Commands:\n";
        std::cerr << "  build <vector_file> <dim> <nlist> <pq_m> <n_iter> - build index from a CSV file of vectors\n";
        std::cerr << "  search <index_prefix> <query_file> <k> <nprobe> - search using built index (CSV vectors)\n";
        std::cerr << "  ingest-image <index_prefix> <image_path> [model_dir] - encode image via CLIP and add to index\n";
        std::cerr << "  ingest-video <index_prefix> <video_path> [model_dir] - sample frames, encode via CLIP and add to index\n";
        std::cerr << "  ingest-audio <index_prefix> <audio_path> [model_dir] [asr_model] - ASR->text->CLIP and add to index\n";
        std::cerr << "  search-text <index_prefix> <k> <nprobe> <text...> [model_dir] - encode text and search\n";
        std::cerr << "  search-image <index_prefix> <k> <nprobe> <image_path> [model_dir] - encode image and search\n";
        std::cerr << "  search-audio <index_prefix> <k> <nprobe> <audio_path> [model_dir] [asr_model] - ASR->text->search\n";
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "build") {
        if (argc < 7) {
            std::cerr << "Usage: celerity build <vector_file> <dim> <nlist> <pq_m> <n_iter>\n";
            return 1;
        }
        std::string vecFile = argv[2];
        size_t dim = static_cast<size_t>(std::stoul(argv[3]));
        size_t nlist = static_cast<size_t>(std::stoul(argv[4]));
        size_t pqM = static_cast<size_t>(std::stoul(argv[5]));
        size_t nIter = static_cast<size_t>(std::stoul(argv[6]));
        celerity::ann::SearchEngine engine(dim, nlist, pqM);
        engine.train(vecFile, nIter);
        engine.save("index");
        std::cout << "Index built and saved to prefix 'index'\n";
    } else if (cmd == "search") {
        if (argc < 6) {
            std::cerr << "Usage: celerity search <index_prefix> <query_file> <k> <nprobe>\n";
            return 1;
        }
        std::string prefix = argv[2];
        std::string qFile = argv[3];
        size_t k = static_cast<size_t>(std::stoul(argv[4]));
        size_t nprobe = static_cast<size_t>(std::stoul(argv[5]));
        // Load index
        celerity::ann::SearchEngine engine;
        engine.load(prefix);
        std::vector<std::vector<float>> queries;
        {
            std::ifstream ifs(qFile);
            if (!ifs) {
                std::cerr << "Cannot open query file" << std::endl;
                return 1;
            }
            std::string line;
            while (std::getline(ifs, line)) {
                if (line.empty()) continue;
                std::stringstream ss(line);
                std::string token;
                std::vector<float> q;
                while (std::getline(ss, token, ',')) {
                    q.push_back(static_cast<float>(std::stof(token)));
                }
                queries.push_back(q);
            }
        }
        for (const auto& q : queries) {
            auto results = engine.search(q, k, nprobe);
            for (size_t i = 0; i < results.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << results[i].first;
            }
            std::cout << std::endl;
        }
    } else if (cmd == "ingest-image") {
        if (argc < 4) { std::cerr << "Usage: celerity ingest-image <index_prefix> <image_path> [model_dir]\n"; return 1; }
        std::string prefix = argv[2];
        std::string img_path = argv[3];
        std::string model_dir = (argc >= 5) ? argv[4] : std::string("models/clip/onnx");
        celerity::dl::encoders::ClipConfig cfg{ (std::filesystem::path(model_dir)/"clip_img.onnx").string(), (std::filesystem::path(model_dir)/"clip_txt.onnx").string() };
        celerity::dl::encoders::ClipEncoder enc(cfg);
        std::vector<float> emb;
        try { emb = enc.encodeImageFile(img_path); }
        catch (const std::exception& e) { std::cerr << e.what() << std::endl; return 2; }
        celerity::ann::SearchEngine engine; engine.load(prefix);
        engine.add({emb}); engine.save(prefix);
        std::cout << "Added 1 image embedding to index '" << prefix << "'\n";
    } else if (cmd == "ingest-video") {
        if (argc < 4) { std::cerr << "Usage: celerity ingest-video <index_prefix> <video_path> [model_dir]\n"; return 1; }
        std::string prefix = argv[2];
        std::string vid_path = argv[3];
        std::string model_dir = (argc >= 5) ? argv[4] : std::string("models/clip/onnx");
        celerity::dl::encoders::ClipConfig cfg{ (std::filesystem::path(model_dir)/"clip_img.onnx").string(), (std::filesystem::path(model_dir)/"clip_txt.onnx").string() };
        celerity::dl::encoders::ClipEncoder enc(cfg);
        celerity::ingest::VideoIngestor vi(512, &enc);
        auto embs = vi.ingestVideo(vid_path);
        celerity::ann::SearchEngine engine; engine.load(prefix);
        engine.add(embs); engine.save(prefix);
        std::cout << "Added " << embs.size() << " frame embeddings to index '" << prefix << "'\n";
    } else if (cmd == "ingest-audio") {
        if (argc < 4) { std::cerr << "Usage: celerity ingest-audio <index_prefix> <audio_path> [model_dir] [asr_model]\n"; return 1; }
        std::string prefix = argv[2];
        std::string aud_path = argv[3];
        std::string model_dir = (argc >= 5) ? argv[4] : std::string("models/clip/onnx");
        std::string asr_model = (argc >= 6) ? argv[5] : std::string("tiny");
        celerity::ingest::AudioTranscriber at(asr_model);
        std::string text = at.transcribe(aud_path);
        celerity::dl::encoders::ClipConfig cfg{ (std::filesystem::path(model_dir)/"clip_img.onnx").string(), (std::filesystem::path(model_dir)/"clip_txt.onnx").string() };
        celerity::dl::encoders::ClipEncoder enc(cfg);
        auto emb = enc.encodeText(text);
        celerity::ann::SearchEngine engine; engine.load(prefix);
        engine.add({emb}); engine.save(prefix);
        std::cout << "Added 1 audio(text) embedding to index '" << prefix << "'\n";
    } else if (cmd == "search-text") {
        if (argc < 6) { std::cerr << "Usage: celerity search-text <index_prefix> <k> <nprobe> <text...> [model_dir]\n"; return 1; }
        std::string prefix = argv[2];
        size_t k = static_cast<size_t>(std::stoul(argv[3]));
        size_t nprobe = static_cast<size_t>(std::stoul(argv[4]));
        // Remaining args up to optional model_dir form the text
        std::string model_dir = "models/clip/onnx";
        std::string text;
        for (int i = 5; i < argc; ++i) {
            if (i == argc - 1 && std::filesystem::exists(argv[i])) { model_dir = argv[i]; break; }
            if (!text.empty()) text += " ";
            text += argv[i];
        }
        celerity::dl::encoders::ClipConfig cfg{ (std::filesystem::path(model_dir)/"clip_img.onnx").string(), (std::filesystem::path(model_dir)/"clip_txt.onnx").string() };
        celerity::dl::encoders::ClipEncoder enc(cfg);
        auto q = enc.encodeText(text);
        celerity::ann::SearchEngine engine; engine.load(prefix);
        auto results = engine.search(q, k, nprobe);
        for (size_t i = 0; i < results.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << results[i].first;
        }
        std::cout << std::endl;
    } else if (cmd == "search-image") {
        if (argc < 6) { std::cerr << "Usage: celerity search-image <index_prefix> <k> <nprobe> <image_path> [model_dir]\n"; return 1; }
        std::string prefix = argv[2];
        size_t k = static_cast<size_t>(std::stoul(argv[3]));
        size_t nprobe = static_cast<size_t>(std::stoul(argv[4]));
        std::string img_path = argv[5];
        std::string model_dir = (argc >= 7) ? argv[6] : std::string("models/clip/onnx");
        celerity::dl::encoders::ClipConfig cfg{ (std::filesystem::path(model_dir)/"clip_img.onnx").string(), (std::filesystem::path(model_dir)/"clip_txt.onnx").string() };
        celerity::dl::encoders::ClipEncoder enc(cfg);
        auto q = enc.encodeImageFile(img_path);
        celerity::ann::SearchEngine engine; engine.load(prefix);
        auto results = engine.search(q, k, nprobe);
        for (size_t i = 0; i < results.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << results[i].first;
        }
        std::cout << std::endl;
    } else if (cmd == "search-audio") {
        if (argc < 6) { std::cerr << "Usage: celerity search-audio <index_prefix> <k> <nprobe> <audio_path> [model_dir] [asr_model]\n"; return 1; }
        std::string prefix = argv[2];
        size_t k = static_cast<size_t>(std::stoul(argv[3]));
        size_t nprobe = static_cast<size_t>(std::stoul(argv[4]));
        std::string aud_path = argv[5];
        std::string model_dir = (argc >= 7) ? argv[6] : std::string("models/clip/onnx");
        std::string asr_model = (argc >= 8) ? argv[7] : std::string("tiny");
        celerity::ingest::AudioTranscriber at(asr_model);
        std::string text = at.transcribe(aud_path);
        celerity::dl::encoders::ClipConfig cfg{ (std::filesystem::path(model_dir)/"clip_img.onnx").string(), (std::filesystem::path(model_dir)/"clip_txt.onnx").string() };
        celerity::dl::encoders::ClipEncoder enc(cfg);
        auto q = enc.encodeText(text);
        celerity::ann::SearchEngine engine; engine.load(prefix);
        auto results = engine.search(q, k, nprobe);
        for (size_t i = 0; i < results.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << results[i].first;
        }
        std::cout << std::endl;
    } else {
        std::cerr << "Unknown command" << std::endl;
        return 1;
    }
    return 0;
}


