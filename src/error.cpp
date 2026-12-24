#include <hcbr/error.hpp>

#include <string>
#include <string_view>
#include <utility>

namespace hcbr {

std::string_view to_string(Errc code) noexcept {
    switch (code) {
    case Errc::io:
        return "io";
    case Errc::parse:
        return "parse";
    case Errc::out_of_range:
        return "out_of_range";
    case Errc::invalid_case:
        return "invalid_case";
    case Errc::invalid_label:
        return "invalid_label";
    case Errc::size_mismatch:
        return "size_mismatch";
    case Errc::invalid_csr:
        return "invalid_csr";
    case Errc::invalid_argument:
        return "invalid_argument";
    case Errc::invalid_model:
        return "invalid_model";
    }
    std::unreachable();
}

std::string Error::describe() const {
    std::string text;
    if (!source.empty()) {
        text += source;
        text += ':';
        if (line != 0) {
            text += std::to_string(line);
            text += ':';
        }
        text += ' ';
    } else if (line != 0) {
        text += "line ";
        text += std::to_string(line);
        text += ": ";
    }
    text += to_string(code);
    text += ": ";
    text += message;
    return text;
}

} // namespace hcbr
