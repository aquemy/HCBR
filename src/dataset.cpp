#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/error.hpp>
#include <hcbr/types.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace hcbr {

bool is_canonical(std::span<const FeatureId> features) noexcept {
    return std::ranges::adjacent_find(features, std::greater_equal{}) == features.end();
}

Result<void> normalize_case(std::vector<FeatureId>& features, CasePolicy policy) {
    const auto violation = std::ranges::adjacent_find(features, std::greater_equal{});
    if (violation == features.end()) {
        return {}; // already canonical; an empty case is
    }
    switch (policy) {
    case CasePolicy::strict: {
        const auto first = violation->value();
        const auto second = std::next(violation)->value();
        if (first == second) {
            return fail(Errc::invalid_case,
                        "feature id " + std::to_string(first) + " occurs more than once");
        }
        return fail(Errc::invalid_case, "feature id " + std::to_string(second) + " follows " +
                                            std::to_string(first) +
                                            "; ids must be strictly increasing");
    }
    case CasePolicy::repair: {
        // A case is a set, so neither step loses information.
        std::ranges::sort(features);
        const auto repeated = std::ranges::unique(features);
        features.erase(repeated.begin(), repeated.end());
        return {};
    }
    }
    std::unreachable();
}

Result<CaseSet> CaseSet::from_parts(Csr<FeatureId> cases, std::vector<Label> labels) {
    if (cases.rows() != labels.size()) {
        return fail(Errc::size_mismatch, std::to_string(cases.rows()) + " cases but " +
                                             std::to_string(labels.size()) + " labels");
    }

    CaseSet set;
    for (std::size_t i = 0; i < cases.rows(); ++i) {
        const auto features = cases.row(i);
        if (!is_canonical(features)) {
            return fail(Errc::invalid_case,
                        "case " + std::to_string(i) + ": feature ids must be strictly increasing");
        }
        if (!features.empty()) {
            set.feature_bound_ = std::max(set.feature_bound_, features.back().index() + 1);
        }
        if (index(labels[i]) >= label_count) {
            return fail(Errc::invalid_label,
                        "case " + std::to_string(i) + ": the label is not one of the two classes");
        }
        ++set.class_counts_[index(labels[i])];
    }
    set.cases_ = std::move(cases);
    set.labels_ = std::move(labels);
    return set;
}

} // namespace hcbr
