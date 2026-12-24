#ifndef HCBR_TESTS_SUPPORT_HPP
#define HCBR_TESTS_SUPPORT_HPP

#include <hcbr/types.hpp>

#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

namespace hcbr::test {

/// Feature ids from plain numbers: `ids({1, 2, 3})`.
[[nodiscard]] inline std::vector<FeatureId> ids(std::initializer_list<std::uint32_t> values) {
    std::vector<FeatureId> out;
    out.reserve(values.size());
    for (const auto value : values) {
        out.emplace_back(value);
    }
    return out;
}

/// Plain numbers from feature ids, so that a failed comparison prints its operands.
[[nodiscard]] inline std::vector<std::uint32_t> numbers(std::span<const FeatureId> features) {
    std::vector<std::uint32_t> out;
    out.reserve(features.size());
    for (const auto feature : features) {
        out.push_back(feature.value());
    }
    return out;
}

} // namespace hcbr::test

#endif // HCBR_TESTS_SUPPORT_HPP
