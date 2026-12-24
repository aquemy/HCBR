#ifndef HCBR_DETAIL_RANDOM_HPP
#define HCBR_DETAIL_RANDOM_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

// Random numbers that are the same on every platform.
//
// The standard engines are specified exactly, but the standard distributions and std::shuffle are
// not: libstdc++, libc++ and MSVC give different sequences for the same seed. A model must not
// depend on which standard library built it, so the few random choices the library makes go
// through the functions below.

namespace hcbr::detail {

/// The SplitMix64 finaliser: a bijection on 64-bit integers that spreads every input bit over the
/// whole output.
[[nodiscard]] constexpr std::uint64_t mix(std::uint64_t x) noexcept {
    x ^= x >> 30U;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27U;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31U;
    return x;
}

/// SplitMix64 (Steele, Lea and Flood, 2014): 64 bits of state, period 2^64.
class SplitMix64 {
public:
    constexpr explicit SplitMix64(std::uint64_t seed) noexcept
        : state_{seed} {}

    constexpr std::uint64_t operator()() noexcept {
        state_ += 0x9E3779B97F4A7C15ULL;
        return mix(state_);
    }

    /// A uniform integer in [0, bound), without modulo bias. Precondition: `bound > 0`.
    constexpr std::uint64_t below(std::uint64_t bound) noexcept {
        // Values under `reject` are the ones that would make some remainders more likely.
        const std::uint64_t reject = (0 - bound) % bound;
        std::uint64_t value = (*this)();
        while (value < reject) {
            value = (*this)();
        }
        return value % bound;
    }

private:
    std::uint64_t state_;
};

/// The top 53 bits of `x` as a number in [0, 1): every representable value is equally likely.
[[nodiscard]] constexpr double unit_interval(std::uint64_t x) noexcept {
    return static_cast<double>(x >> 11U) * 0x1.0p-53;
}

/// Fisher-Yates shuffle.
template <class T>
constexpr void shuffle(std::span<T> values, SplitMix64& rng) noexcept {
    for (std::size_t i = values.size(); i > 1; --i) {
        using std::swap;
        swap(values[i - 1], values[rng.below(i)]);
    }
}

} // namespace hcbr::detail

#endif // HCBR_DETAIL_RANDOM_HPP
