#ifndef HCBR_TRAINER_HPP
#define HCBR_TRAINER_HPP

#include <hcbr/partition.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/types.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hcbr {

/// The order in which an epoch visits the training cases. Training corrects the strengths one
/// misclassified case at a time, and each correction changes the support of every case that shares
/// an element with it, so the order changes the result.
enum class VisitOrder : std::uint8_t {
    as_given, ///< the order of the training set, every epoch: the loop the paper writes
    shuffled, ///< a new random order each epoch, drawn from the seed
};

struct TrainOptions {
    /// `k`, the number of passes over the training set. Training stops earlier after a pass
    /// without a mistake, since further passes would change nothing.
    std::size_t epochs = 1;
    VisitOrder order = VisitOrder::as_given;
};

/// Adjusts the strengths on the training set (Algorithm 1 of the paper).
///
/// Each case is classified with the rule (R1), the sign of `s(x)`. When that is wrong, every
/// element `e` of the case moves toward the right class by `w(e, x) |mu(e)|`, with
/// `mu(e) = mu^(1)(e) - mu^(-1)(e)` taken before the move: added to the strength of the right
/// class, subtracted from the other one.
///
/// Returns the number of misclassified cases met in each epoch that ran. One epoch is linear in
/// the size of the partition's incidence.
///
/// Preconditions: `labels.size() == partition.case_count()`, and each class of `mu` has one value
/// per element.
std::vector<std::size_t> train(const Partition& partition, std::span<const Label> labels,
                               PerClass& mu, const TrainOptions& options, std::uint64_t seed);

} // namespace hcbr

#endif // HCBR_TRAINER_HPP
