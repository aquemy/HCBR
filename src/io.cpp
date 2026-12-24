#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/error.hpp>
#include <hcbr/io.hpp>
#include <hcbr/types.hpp>

#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace hcbr {

namespace {

constexpr bool is_blank(char c) noexcept {
    return c == ' ' || c == '\t';
}

/// Splits off the next line of `rest`, without its LF or CRLF. False when nothing is left.
bool next_line(std::string_view& rest, std::string_view& line) {
    if (rest.empty()) {
        return false;
    }
    const auto end = rest.find('\n');
    if (end == std::string_view::npos) {
        line = rest;
        rest = {};
    } else {
        line = rest.substr(0, end);
        rest.remove_prefix(end + 1);
    }
    if (line.ends_with('\r')) {
        line.remove_suffix(1);
    }
    return true;
}

std::string_view trim(std::string_view text) noexcept {
    while (!text.empty() && is_blank(text.front())) {
        text.remove_prefix(1);
    }
    while (!text.empty() && is_blank(text.back())) {
        text.remove_suffix(1);
    }
    return text;
}

/// The run of non-blank characters at the start of `text`.
std::string_view first_token(std::string_view text) {
    std::size_t length = 0;
    while (length < text.size() && !is_blank(text[length])) {
        ++length;
    }
    return text.substr(0, length);
}

/// Parses the feature ids of one line into `out`, in the order they are written.
Result<void> parse_case_line(std::string_view line, std::vector<FeatureId>& out) {
    out.clear();
    while (true) {
        while (!line.empty() && is_blank(line.front())) {
            line.remove_prefix(1);
        }
        if (line.empty()) {
            return {};
        }
        const std::string_view token = first_token(line);
        std::uint32_t value = 0;
        // from_chars on an unsigned type accepts digits only: no sign, no space, no locale.
        const char* const begin = token.data();
        const char* const end = begin + token.size();
        const auto [stop, status] = std::from_chars(begin, end, value);
        if (status == std::errc::result_out_of_range) {
            return fail(Errc::out_of_range,
                        "feature id '" + std::string{token} + "' does not fit 32 bits");
        }
        if (status != std::errc{} || stop != end) {
            return fail(Errc::parse,
                        "expected a non-negative integer, found '" + std::string{token} + "'");
        }
        out.emplace_back(value);
        line.remove_prefix(token.size());
    }
}

/// Adds where the error happened.
std::unexpected<Error> located(Error error, std::string_view source, std::size_t line) {
    error.source = source;
    error.line = line;
    return std::unexpected<Error>{std::move(error)};
}

} // namespace

Result<Csr<FeatureId>> parse_cases(std::string_view text, CasePolicy policy,
                                   std::string_view source) {
    Csr<FeatureId> cases;
    std::vector<FeatureId> features;
    std::string_view line;
    std::size_t line_number = 0;
    while (next_line(text, line)) {
        ++line_number;
        if (auto parsed = parse_case_line(line, features); !parsed) {
            return located(std::move(parsed).error(), source, line_number);
        }
        if (auto normalized = normalize_case(features, policy); !normalized) {
            return located(std::move(normalized).error(), source, line_number);
        }
        cases.push_row(features);
    }
    return cases;
}

Result<std::vector<Label>> parse_labels(std::string_view text, std::string_view source) {
    std::vector<Label> labels;
    std::string_view line;
    std::size_t line_number = 0;
    // `0` and `-1` both mean the negative class, but one file must not use both: a file that does
    // was most likely merged from two sources with different conventions.
    std::size_t first_zero_line = 0;
    std::size_t first_minus_one_line = 0;
    while (next_line(text, line)) {
        ++line_number;
        const std::string_view token = trim(line);
        if (token == "1" || token == "+1") {
            labels.push_back(Label::positive);
        } else if (token == "0") {
            labels.push_back(Label::negative);
            if (first_zero_line == 0) {
                first_zero_line = line_number;
            }
        } else if (token == "-1") {
            labels.push_back(Label::negative);
            if (first_minus_one_line == 0) {
                first_minus_one_line = line_number;
            }
        } else {
            return located(Error{Errc::invalid_label,
                                 "expected 0, 1, -1 or +1, found '" + std::string{token} + "'"},
                           source, line_number);
        }
        if (first_zero_line != 0 && first_minus_one_line != 0) {
            const std::size_t other =
                line_number == first_zero_line ? first_minus_one_line : first_zero_line;
            return located(
                Error{Errc::invalid_label, "the negative class is written both as 0 and as -1 "
                                           "(the other spelling first occurs on line " +
                                               std::to_string(other) + ")"},
                source, line_number);
        }
    }
    return labels;
}

Result<std::string> read_file(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        // errno is the only portable source of the reason; streams do not carry one.
        const std::error_code reason{errno, std::generic_category()};
        return std::unexpected<Error>{
            Error{Errc::io, "cannot open: " + reason.message(), path.string()}};
    }
    std::string content;
    file.seekg(0, std::ios::end);
    const auto size = file.tellg();
    if (size > 0) {
        content.resize(static_cast<std::size_t>(size));
        file.seekg(0, std::ios::beg);
        file.read(content.data(), size);
    }
    if (!file) {
        return std::unexpected<Error>{Error{Errc::io, "cannot read", path.string()}};
    }
    return content;
}

Result<CaseSet> load_case_set(const std::filesystem::path& cases_path,
                              const std::filesystem::path& labels_path, CasePolicy policy) {
    auto cases_text = read_file(cases_path);
    if (!cases_text) {
        return std::unexpected<Error>{std::move(cases_text).error()};
    }
    auto labels_text = read_file(labels_path);
    if (!labels_text) {
        return std::unexpected<Error>{std::move(labels_text).error()};
    }
    auto cases = parse_cases(*cases_text, policy, cases_path.string());
    if (!cases) {
        return std::unexpected<Error>{std::move(cases).error()};
    }
    auto labels = parse_labels(*labels_text, labels_path.string());
    if (!labels) {
        return std::unexpected<Error>{std::move(labels).error()};
    }
    if (cases->rows() != labels->size()) {
        return fail(Errc::size_mismatch, cases_path.string() + " has " +
                                             std::to_string(cases->rows()) + " cases but " +
                                             labels_path.string() + " has " +
                                             std::to_string(labels->size()) + " labels");
    }
    return CaseSet::from_parts(std::move(*cases), std::move(*labels));
}

} // namespace hcbr
