#ifndef HCBR_PARTITION_HPP
#define HCBR_PARTITION_HPP

#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/error.hpp>
#include <hcbr/types.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace hcbr {

/// The partition of the feature space induced by a set of cases.
///
/// Two features belong to the same element exactly when they occur in the same cases. The elements
/// are therefore the non-empty intersections of the cases and their complements, every case is a
/// disjoint union of elements, and no coarser partition has that property.
///
/// Elements are numbered by their smallest feature: element 0 holds the smallest feature that
/// occurs at all, element 1 the smallest feature not in element 0, and so on. The numbering depends
/// on the set of cases only, not on the order they are given in.
class Partition {
public:
    /// In `feature_map()`, marks a feature that occurs in no case.
    static constexpr std::uint32_t no_element = std::numeric_limits<std::uint32_t>::max();

    Partition() = default;

    /// Builds the partition by refinement, in time linear in `cases.nnz() + cases.feature_bound()`.
    ///
    /// Fails with `Errc::out_of_range` when the cases do not fit 32-bit indices, or when the
    /// feature ids are so sparse that the feature map would dwarf the cases themselves.
    [[nodiscard]] static Result<Partition> build(const CaseSet& cases);

    /// Assembles a partition from the two arrays that determine it: the feature map and the
    /// elements of each case. The other indices are derived, so they cannot disagree with these.
    ///
    /// Fails with `Errc::invalid_model` unless the arrays have the shape `build` produces:
    /// elements numbered 0, 1, 2, ... in the order their smallest feature appears, every case a
    /// strictly increasing list of existing elements, and every element in at least one case.
    [[nodiscard]] static Result<Partition> from_parts(std::vector<std::uint32_t> feature_map,
                                                      Csr<ElementId> case_elements);

    /// Number of elements.
    [[nodiscard]] std::size_t size() const noexcept {
        return element_features_.rows();
    }

    [[nodiscard]] bool empty() const noexcept {
        return size() == 0;
    }

    /// Number of cases the partition was built from.
    [[nodiscard]] std::size_t case_count() const noexcept {
        return case_elements_.rows();
    }

    /// Number of distinct features that occur in at least one case.
    [[nodiscard]] std::size_t universe() const noexcept {
        return element_features_.nnz();
    }

    /// The element a feature belongs to; nothing for a feature that occurs in no case.
    [[nodiscard]] std::optional<ElementId> element_of(FeatureId feature) const noexcept {
        if (feature.index() >= feature_map_.size() || feature_map_[feature.index()] == no_element) {
            return std::nullopt;
        }
        return ElementId{feature_map_[feature.index()]};
    }

    /// `element_of` as a flat array indexed by feature id, with `no_element` for absent features.
    /// Its length is the `feature_bound()` of the cases.
    [[nodiscard]] std::span<const std::uint32_t> feature_map() const noexcept {
        return feature_map_;
    }

    /// The features of an element, increasing. Precondition: `e.index() < size()`.
    [[nodiscard]] std::span<const FeatureId> features(ElementId e) const noexcept {
        return element_features_.row(e.index());
    }

    /// Number of features in an element; at least 1. Precondition: `e.index() < size()`.
    [[nodiscard]] std::size_t cardinality(ElementId e) const noexcept {
        return element_features_.row(e.index()).size();
    }

    /// The elements a case is the union of, increasing. Precondition: `c.index() < case_count()`.
    [[nodiscard]] std::span<const ElementId> elements(CaseId c) const noexcept {
        return case_elements_.row(c.index());
    }

    /// The cases that contain an element, increasing; never empty.
    /// Precondition: `e.index() < size()`.
    [[nodiscard]] std::span<const CaseId> cases(ElementId e) const noexcept {
        return element_cases_.row(e.index());
    }

    [[nodiscard]] const Csr<FeatureId>& element_features() const noexcept {
        return element_features_;
    }

    [[nodiscard]] const Csr<ElementId>& case_elements() const noexcept {
        return case_elements_;
    }

    [[nodiscard]] const Csr<CaseId>& element_cases() const noexcept {
        return element_cases_;
    }

    [[nodiscard]] friend bool operator==(const Partition&, const Partition&) = default;

private:
    /// Fills `element_features_` and `element_cases_` from the other two members.
    void derive_indices(std::size_t element_count);

    std::vector<std::uint32_t> feature_map_;
    Csr<FeatureId> element_features_;
    Csr<ElementId> case_elements_;
    Csr<CaseId> element_cases_;
};

} // namespace hcbr

#endif // HCBR_PARTITION_HPP
