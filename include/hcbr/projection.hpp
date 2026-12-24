#ifndef HCBR_PROJECTION_HPP
#define HCBR_PROJECTION_HPP

#include <hcbr/partition.hpp>
#include <hcbr/types.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hcbr {

/// How much of a case lies in one element of the partition.
struct Overlap {
    ElementId element;
    std::uint32_t count = 0; ///< number of features the case shares with the element; at least 1

    [[nodiscard]] friend bool operator==(const Overlap&, const Overlap&) = default;
};

/// The projection of a case on a partition: the elements it meets, and what is left over.
struct Projection {
    /// One entry per element the case meets, in the order the case's features meet them.
    /// The view is valid until the next call on the `Projector` that returned it.
    std::span<const Overlap> overlaps;
    std::size_t size = 0;          ///< number of features of the case
    std::size_t discretionary = 0; ///< features of the case that occur in no case of the partition
};

/// Projects cases on a partition, reusing its scratch memory from one call to the next.
///
/// One projector per thread: `project` writes to the projector, never to the partition.
class Projector {
public:
    /// Linear in the size of `x`, whatever the number of elements.
    /// Precondition: the features of `x` are distinct.
    [[nodiscard]] Projection project(const Partition& partition, std::span<const FeatureId> x);

    /// Scratch memory for a query that accumulates one number per training case: `count` values,
    /// all zero. Whoever writes to it sets what it wrote back to zero before returning, so that
    /// the next query finds zeros without anyone clearing the whole array.
    [[nodiscard]] std::span<double> per_case(std::size_t count) {
        if (per_case_.size() < count) {
            per_case_.resize(count, 0.0);
        }
        return std::span<double>{per_case_}.first(count);
    }

private:
    std::vector<Overlap> overlaps_;
    // Per element: the call that last met it, and its position in `overlaps_` during that call.
    // Comparing with the number of the current call replaces clearing the arrays.
    std::vector<std::uint64_t> met_in_call_;
    std::vector<std::uint32_t> position_;
    std::uint64_t call_ = 0;
    std::vector<double> per_case_;
};

} // namespace hcbr

#endif // HCBR_PROJECTION_HPP
