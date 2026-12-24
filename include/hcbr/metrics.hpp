#ifndef HCBR_METRICS_HPP
#define HCBR_METRICS_HPP

#include <hcbr/types.hpp>

#include <cstdint>

namespace hcbr {

/// Counts of predictions against the truth. "Positive" is `Label::positive`.
struct ConfusionMatrix {
    std::uint64_t true_positive = 0;
    std::uint64_t false_positive = 0;
    std::uint64_t true_negative = 0;
    std::uint64_t false_negative = 0;

    void add(Label truth, Label predicted) noexcept;

    [[nodiscard]] std::uint64_t total() const noexcept {
        return true_positive + false_positive + true_negative + false_negative;
    }

    [[nodiscard]] friend bool operator==(const ConfusionMatrix&, const ConfusionMatrix&) = default;
};

// Every ratio below is 0 when its denominator is 0, the convention scikit-learn follows. All are
// computed in floating point, so the counts of a dataset of any size cannot overflow.

/// (TP + TN) / total.
[[nodiscard]] double accuracy(const ConfusionMatrix& m) noexcept;
/// TP / (TP + FP).
[[nodiscard]] double precision(const ConfusionMatrix& m) noexcept;
/// TP / (TP + FN); also called sensitivity.
[[nodiscard]] double recall(const ConfusionMatrix& m) noexcept;
/// TN / (TN + FP).
[[nodiscard]] double specificity(const ConfusionMatrix& m) noexcept;
/// 2 TP / (2 TP + FP + FN).
[[nodiscard]] double f1(const ConfusionMatrix& m) noexcept;
/// Matthews correlation coefficient, in [-1, 1].
[[nodiscard]] double matthews(const ConfusionMatrix& m) noexcept;

} // namespace hcbr

#endif // HCBR_METRICS_HPP
