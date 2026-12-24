#ifndef HCBR_TESTS_SUPPORT_HPP
#define HCBR_TESTS_SUPPORT_HPP

#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/types.hpp>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <ranges>
#include <stdexcept>
#include <utility>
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

using RawCases = std::vector<std::vector<std::uint32_t>>;

/// A case set from plain numbers. Labels alternate, starting with the positive class, unless
/// given. The cases must be canonical: a test that is not about validation should not pass it by
/// accident.
[[nodiscard]] inline CaseSet case_set(const RawCases& cases, std::vector<Label> labels = {}) {
    Csr<FeatureId> csr;
    for (const auto& features : cases) {
        std::vector<FeatureId> row;
        row.reserve(features.size());
        for (const auto feature : features) {
            row.emplace_back(feature);
        }
        csr.push_row(row);
    }
    if (labels.empty()) {
        labels.reserve(cases.size());
        for (std::size_t i = 0; i < cases.size(); ++i) {
            labels.push_back(i % 2 == 0 ? Label::positive : Label::negative);
        }
    }
    auto set = CaseSet::from_parts(std::move(csr), std::move(labels));
    if (!set) {
        throw std::invalid_argument{set.error().describe()};
    }
    return std::move(*set);
}

/// Plain numbers from any range of ids, so that a failed comparison prints its operands.
template <std::ranges::sized_range Ids>
[[nodiscard]] std::vector<std::uint32_t> numbers(const Ids& ids) {
    std::vector<std::uint32_t> out;
    out.reserve(std::ranges::size(ids));
    for (const auto id : ids) {
        out.push_back(id.value());
    }
    return out;
}

} // namespace hcbr::test

#endif // HCBR_TESTS_SUPPORT_HPP
