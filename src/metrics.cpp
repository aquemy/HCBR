#include <hcbr/metrics.hpp>
#include <hcbr/types.hpp>

#include <algorithm>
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
    // The four sums are multiplied two by two and each product gets its own square root: the
    // product of all four can exceed the range in which integers are exact long before it
    // exceeds the range of a double. This pairing also makes the two extremes exact: without a
    // mistake the products are tp^2 and tn^2, whose square roots are exact, and with nothing but
    // mistakes both products are fp * fn.
    const double predicted = (tp + fp) * (tp + fn);
    const double rejected = (tn + fp) * (tn + fn);
    const double denominator =
        predicted == rejected ? predicted : std::sqrt(predicted) * std::sqrt(rejected);
    return std::clamp(ratio((tp * tn) - (fp * fn), denominator), -1.0, 1.0);
}

} // namespace hcbr
