#ifndef HCBR_STRENGTH_HPP
#define HCBR_STRENGTH_HPP

#include <hcbr/partition.hpp>
#include <hcbr/types.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace hcbr {

/// One value per element, for each of the two classes: `values[index(label)][element]`.
using PerClass = std::array<std::vector<double>, label_count>;

/// Which cases the intrinsic strength of an element is summed over.
///
/// The paper defines `S^(l)(e) = |e| / |F| * sum over x of S-bar^(l)(e, x)` and states the range of
/// the sum in two ways that differ.
enum class SupportPolicy : std::uint8_t {
    /// Every case that contains `e`. This is the matrix form (`||S-bar_i:||_1`) and the one the
    /// worked example follows.
    all_cases,
    /// Only the cases of class `l` that contain `e`. This is the subscript `x in d^(l)(e)` of the
    /// definition.
    same_class,
};

/// The intrinsic strength `S^(l)(e)` of every element toward each class, before normalisation.
///
/// For a case `x` of the training set and an element `e` of its projection,
/// `S-bar^(l)(e, x) = n_l(e) |e| / sum over e' in x of n_l(e') |e'|`, where `n_l(e)` is the number
/// of cases of class `l` that contain `e`. Linear in the size of the partition's incidence.
///
/// Runs on up to `threads` threads (0: one per hardware thread). Each value is summed in the same
/// order whatever their number, so the result is the same to the last bit.
///
/// Precondition: `labels.size() == partition.case_count()`.
[[nodiscard]] PerClass intrinsic_strength(const Partition& partition, std::span<const Label> labels,
                                          SupportPolicy policy, std::size_t threads = 1);

/// `mu^(l)(e) = S^(l)(e) / sum over e' of S^(l)(e')`: each class sums to 1. A class with no
/// strength at all, which happens when no case has that label, stays at 0.
[[nodiscard]] PerClass normalized(PerClass strength);

} // namespace hcbr

#endif // HCBR_STRENGTH_HPP
