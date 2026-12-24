#ifndef HCBR_TYPES_HPP
#define HCBR_TYPES_HPP

#include <compare>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace hcbr {

/// A 32-bit index that cannot be confused with an index of another kind.
///
/// Features, cases and partition elements are all "small non-negative integers", and almost every
/// function here takes two of the three. A distinct type per kind turns a swapped argument into a
/// compile error. The representation is exactly one `std::uint32_t`, so an array of ids can be
/// handed to NumPy without a copy.
template <class Tag>
class Id {
public:
    using Underlying = std::uint32_t;

    constexpr Id() noexcept = default;

    constexpr explicit Id(Underlying value) noexcept
        : value_{value} {}

    [[nodiscard]] constexpr Underlying value() const noexcept {
        return value_;
    }

    /// The id as an array index.
    [[nodiscard]] constexpr std::size_t index() const noexcept {
        return value_;
    }

    [[nodiscard]] friend constexpr auto operator<=>(Id, Id) noexcept = default;

private:
    Underlying value_{0};
};

namespace detail {
struct FeatureTag;
struct CaseTag;
struct ElementTag;
} // namespace detail

using FeatureId = Id<detail::FeatureTag>; ///< a vertex of the hypergraph
using CaseId = Id<detail::CaseTag>;       ///< a hyperedge: one training case
using ElementId = Id<detail::ElementTag>; ///< an element of the partition induced by the cases

static_assert(sizeof(FeatureId) == sizeof(std::uint32_t));
static_assert(std::is_trivially_copyable_v<FeatureId>);

/// The two classes. The numeric values index per-class arrays.
enum class Label : std::uint8_t {
    negative = 0,
    positive = 1,
};

inline constexpr std::size_t label_count = 2;

[[nodiscard]] constexpr std::size_t index(Label label) noexcept {
    return static_cast<std::size_t>(label);
}

} // namespace hcbr

#endif // HCBR_TYPES_HPP
