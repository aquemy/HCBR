#ifndef HCBR_DATASET_HPP
#define HCBR_DATASET_HPP

#include <hcbr/csr.hpp>
#include <hcbr/error.hpp>
#include <hcbr/types.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hcbr {

/// What to do with a case whose feature ids are not in canonical form.
enum class CasePolicy : std::uint8_t {
    /// Refuse ids that are out of order or repeated. A file written by a correct encoder never has
    /// either, so one that does is more likely a symptom than a formatting accident.
    strict,
    /// Sort the ids and drop the repeats. A case is a set, so this loses nothing.
    repair,
};

/// Brings one case to canonical form, a strictly increasing list of feature ids, or says why not.
///
/// A case is a *set* of features. Every algorithm downstream (partition refinement, projection,
/// exact-match lookup) relies on the canonical form and none of them re-checks it, so this
/// function is the single place where the rule is enforced.
///
/// On success `features` is canonical. On failure it is left in an unspecified but valid state.
[[nodiscard]] Result<void> normalize_case(std::vector<FeatureId>& features, CasePolicy policy);

/// True when `features` is strictly increasing (which implies no duplicates).
[[nodiscard]] bool is_canonical(std::span<const FeatureId> features) noexcept;

/// A labelled set of cases.
///
/// Invariants, established at construction and never broken afterwards: one label per case, and
/// every case in canonical form.
class CaseSet {
public:
    CaseSet() = default;

    /// Takes ownership of the parts after checking the invariants, in time linear in their size.
    [[nodiscard]] static Result<CaseSet> from_parts(Csr<FeatureId> cases,
                                                    std::vector<Label> labels);

    /// Number of cases.
    [[nodiscard]] std::size_t size() const noexcept {
        return labels_.size();
    }

    [[nodiscard]] bool empty() const noexcept {
        return labels_.empty();
    }

    /// Total number of features over all cases.
    [[nodiscard]] std::size_t nnz() const noexcept {
        return cases_.nnz();
    }

    /// The features of one case, strictly increasing. Precondition: `c.index() < size()`.
    [[nodiscard]] std::span<const FeatureId> features(CaseId c) const noexcept {
        return cases_.row(c.index());
    }

    /// Precondition: `c.index() < size()`.
    [[nodiscard]] Label label(CaseId c) const noexcept {
        return labels_[c.index()];
    }

    [[nodiscard]] const Csr<FeatureId>& cases() const noexcept {
        return cases_;
    }

    [[nodiscard]] std::span<const Label> labels() const noexcept {
        return labels_;
    }

    /// One more than the largest feature id that occurs; 0 when no case has a feature.
    [[nodiscard]] std::size_t feature_bound() const noexcept {
        return feature_bound_;
    }

    /// Number of cases of one class.
    [[nodiscard]] std::size_t count(Label label) const noexcept {
        return class_counts_[index(label)];
    }

    [[nodiscard]] friend bool operator==(const CaseSet&, const CaseSet&) = default;

private:
    Csr<FeatureId> cases_;
    std::vector<Label> labels_;
    std::size_t feature_bound_ = 0;
    std::array<std::size_t, label_count> class_counts_{};
};

} // namespace hcbr

#endif // HCBR_DATASET_HPP
