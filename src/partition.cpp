#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/error.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/types.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace hcbr {

namespace {

constexpr std::uint32_t none = Partition::no_element;

// The feature map is a dense array indexed by feature id, so its size follows the largest id, not
// the amount of data. Encoders number features 0, 1, 2, ...; a file with a few enormous ids would
// otherwise ask for gigabytes. Maps up to `always_allowed` entries are accepted as they are; above
// that, the map may be at most `max_sparsity` times larger than the cases.
constexpr std::size_t always_allowed = std::size_t{1} << 20U;
constexpr std::size_t max_sparsity = 64;

Result<void> check_fits(const CaseSet& cases) {
    if (cases.size() >= none || cases.nnz() >= none) {
        return fail(Errc::out_of_range, std::to_string(cases.size()) + " cases with " +
                                            std::to_string(cases.nnz()) +
                                            " features in total do not fit 32-bit indices");
    }
    const std::size_t bound = cases.feature_bound();
    if (bound > always_allowed && bound / max_sparsity > cases.nnz()) {
        return fail(Errc::out_of_range, "feature ids are too sparse: the largest id is " +
                                            std::to_string(bound - 1) + " for " +
                                            std::to_string(cases.nnz()) +
                                            " features in total; renumber the features from 0");
    }
    return {};
}

/// Refines the trivial partition by one case at a time.
///
/// State: `element[f]` is the element of feature `f` (or `none`), `size[e]` the number of features
/// of element `e`. Elements are numbered in order of creation here; `Partition::build` renumbers
/// them afterwards.
class Refiner {
public:
    explicit Refiner(std::size_t feature_bound)
        : element_(feature_bound, none) {}

    /// Splits every element that `x` cuts in two, and gathers the features seen for the first
    /// time into one new element. Linear in the size of `x`.
    void add(std::span<const FeatureId> x) {
        // Pass 1: how much of each existing element does x contain?
        touched_.clear();
        std::uint32_t fresh = 0;
        for (const FeatureId f : x) {
            const std::uint32_t e = element_[f.index()];
            if (e == none) {
                ++fresh;
            } else if (hits_[e]++ == 0) {
                touched_.push_back(e);
            }
        }

        // An element that x contains only in part splits: the part inside x becomes a new element,
        // the rest keeps the old number. An element x contains entirely stays as it is.
        for (const std::uint32_t e : touched_) {
            if (hits_[e] < size_[e]) {
                size_[e] -= hits_[e];
                moved_to_[e] = create(hits_[e]);
            }
        }
        const std::uint32_t fresh_element = fresh == 0 ? none : create(fresh);

        // Pass 2: relabel. Each feature of x is read once, before it is written, so the labels
        // assigned in this pass are never taken for old ones.
        for (const FeatureId f : x) {
            std::uint32_t& e = element_[f.index()];
            if (e == none) {
                e = fresh_element;
            } else if (moved_to_[e] != none) {
                e = moved_to_[e];
            }
        }

        for (const std::uint32_t e : touched_) {
            hits_[e] = 0;
            moved_to_[e] = none;
        }
    }

    [[nodiscard]] std::size_t element_count() const noexcept {
        return size_.size();
    }

    [[nodiscard]] std::span<const std::uint32_t> element() const noexcept {
        return element_;
    }

private:
    std::uint32_t create(std::uint32_t feature_count) {
        const auto id = static_cast<std::uint32_t>(size_.size());
        size_.push_back(feature_count);
        hits_.push_back(0);
        moved_to_.push_back(none);
        return id;
    }

    std::vector<std::uint32_t> element_;
    std::vector<std::uint32_t> size_;
    // Scratch, indexed by element and all-zero / all-none between calls: clearing only the entries
    // a case touched keeps `add` linear in the case, not in the number of elements.
    std::vector<std::uint32_t> hits_;
    std::vector<std::uint32_t> moved_to_;
    std::vector<std::uint32_t> touched_;
};

} // namespace

Result<Partition> Partition::build(const CaseSet& cases) {
    if (auto fits = check_fits(cases); !fits) {
        return std::unexpected<Error>{std::move(fits).error()};
    }

    Refiner refiner{cases.feature_bound()};
    for (std::size_t c = 0; c < cases.size(); ++c) {
        refiner.add(cases.cases().row(c));
    }
    const std::span<const std::uint32_t> created = refiner.element();
    const std::size_t element_count = refiner.element_count();

    Partition partition;

    // Renumber by smallest feature: walking the features in increasing order, an element gets the
    // next number the first time one of its features is met.
    std::vector<std::uint32_t> renumbered(element_count, none);
    partition.feature_map_.assign(created.size(), none);
    std::uint32_t next = 0;
    for (std::size_t f = 0; f < created.size(); ++f) {
        if (created[f] == none) {
            continue;
        }
        std::uint32_t& e = renumbered[created[f]];
        if (e == none) {
            e = next++;
        }
        partition.feature_map_[f] = e;
    }
    assert(next == element_count);

    // Case -> elements. A case contains each of its elements entirely, in particular the element's
    // smallest feature, so walking the case's features in increasing order meets its elements in
    // increasing order: no sort is needed.
    std::vector<std::size_t> last_case(element_count, cases.size());
    std::vector<ElementId> elements;
    partition.case_elements_.reserve(cases.size(), cases.nnz());
    for (std::size_t c = 0; c < cases.size(); ++c) {
        elements.clear();
        for (const FeatureId f : cases.cases().row(c)) {
            const std::uint32_t e = partition.feature_map_[f.index()];
            if (last_case[e] != c) {
                last_case[e] = c;
                assert(elements.empty() || elements.back().value() < e);
                elements.emplace_back(e);
            }
        }
        partition.case_elements_.push_row(elements);
    }

    partition.derive_indices(element_count);
    return partition;
}

void Partition::derive_indices(std::size_t element_count) {
    // Element -> features, by counting sort. Features are visited in increasing order, so each
    // row comes out sorted.
    std::vector<std::size_t> offsets(element_count + 1, 0);
    for (const std::uint32_t e : feature_map_) {
        if (e != none) {
            ++offsets[e + 1];
        }
    }
    for (std::size_t e = 0; e < element_count; ++e) {
        offsets[e + 1] += offsets[e];
    }
    std::vector<FeatureId> features(offsets.back());
    std::vector<std::size_t> slot(offsets.begin(), offsets.end() - 1);
    for (std::size_t f = 0; f < feature_map_.size(); ++f) {
        const std::uint32_t e = feature_map_[f];
        if (e != none) {
            features[slot[e]++] = FeatureId{static_cast<std::uint32_t>(f)};
        }
    }
    element_features_ =
        Csr<FeatureId>::from_parts_unchecked(std::move(offsets), std::move(features));
    element_cases_ = transpose<CaseId>(case_elements_, element_count);
}

Result<Partition> Partition::from_parts(std::vector<std::uint32_t> feature_map,
                                        Csr<ElementId> case_elements) {
    if (case_elements.rows() >= none || feature_map.size() > none) {
        return fail(Errc::invalid_model, "the partition does not fit 32-bit indices");
    }
    // Elements must be numbered in the order their smallest feature appears.
    std::uint32_t element_count = 0;
    for (std::size_t f = 0; f < feature_map.size(); ++f) {
        const std::uint32_t e = feature_map[f];
        if (e == none) {
            continue;
        }
        if (e > element_count) {
            return fail(Errc::invalid_model, "feature " + std::to_string(f) +
                                                 " is mapped to element " + std::to_string(e) +
                                                 " before element " +
                                                 std::to_string(element_count) + " has appeared");
        }
        if (e == element_count) {
            ++element_count;
        }
    }
    for (std::size_t c = 0; c < case_elements.rows(); ++c) {
        const auto elements = case_elements.row(c);
        for (std::size_t i = 0; i < elements.size(); ++i) {
            if (elements[i].value() >= element_count) {
                return fail(Errc::invalid_model, "case " + std::to_string(c) +
                                                     " refers to an element that does not exist");
            }
            if (i > 0 && elements[i - 1] >= elements[i]) {
                return fail(Errc::invalid_model, "the elements of case " + std::to_string(c) +
                                                     " are not strictly increasing");
            }
        }
    }

    Partition partition;
    partition.feature_map_ = std::move(feature_map);
    partition.case_elements_ = std::move(case_elements);
    partition.derive_indices(element_count);
    for (std::size_t e = 0; e < element_count; ++e) {
        if (partition.element_cases_.row(e).empty()) {
            return fail(Errc::invalid_model,
                        "element " + std::to_string(e) + " belongs to no case");
        }
    }
    return partition;
}

} // namespace hcbr
