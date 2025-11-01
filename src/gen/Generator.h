#pragma once

#include <string>

namespace celerity {
namespace gen {

class Generator {
public:
    Generator() = default;
    std::string generate(const std::string& prompt, const std::string& context);
};

} // namespace gen
} // namespace celerity