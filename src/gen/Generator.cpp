#include "gen/Generator.h"

using namespace celerity::gen;

std::string Generator::generate(const std::string& prompt, const std::string& context) {
    return "Generated response: " + prompt;
}