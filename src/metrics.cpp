#include <hcbr/metrics.hpp>
#include <hcbr/types.hpp>

#include <cmath>
#include <cstdint>

namespace hcbr {

namespace {

double ratio(double numerator, double denominator) noexcept {
    return denominator > 0.0 ? numerator / denominator : 0.0;
}

double real(std::uint64_t count) noexcept {
    return static_cast<double>(count);
}

} // namespace

void ConfusionMatrix::add(Label truth, Label predicted) noexcept {
    if (predicted == Label::positive) {
        ++(truth == Label::positive ? true_positive : false_positive);
    } else {
        ++(truth == Label::negative ? true_negative : false_negative);
    }
}

double accuracy(const ConfusionMatrix& m) noexcept {
    return ratio(real(m.true_positive) + real(m.true_negative), real(m.total()));
}

double precision(const ConfusionMatrix& m) noexcept {
    return ratio(real(m.true_positive), real(m.true_positive) + real(m.false_positive));
}

double recall(const ConfusionMatrix& m) noexcept {
    return ratio(real(m.true_positive), real(m.true_positive) + real(m.false_negative));
}

double specificity(const ConfusionMatrix& m) noexcept {
    return ratio(real(m.true_negative), real(m.true_negative) + real(m.false_positive));
}

double f1(const ConfusionMatrix& m) noexcept {
    return ratio(2.0 * real(m.true_positive),
                 (2.0 * real(m.true_positive)) + real(m.false_positive) + real(m.false_negative));
}

double matthews(const ConfusionMatrix& m) noexcept {
    const double tp = real(m.true_positive);
    const double fp = real(m.false_positive);
    const double tn = real(m.true_negative);
    const double fn = real(m.false_negative);
    // The square root is taken factor by factor: the product of the four sums can exceed the
    // range in which integers are exact long before it exceeds the range of a double.
    const double denominator =
        std::sqrt(tp + fp) * std::sqrt(tp + fn) * std::sqrt(tn + fp) * std::sqrt(tn + fn);
    return ratio((tp * tn) - (fp * fn), denominator);
}

} // namespace hcbr
