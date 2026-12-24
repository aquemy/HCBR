#ifndef HCBR_CSR_HPP
#define HCBR_CSR_HPP

#include <hcbr/error.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace hcbr {

/// A list of variable-length rows in two flat arrays (compressed sparse rows).
///
/// Row `i` is `values[offsets[i] .. offsets[i + 1])`. Every adjacency of the model (case to
/// features, case to elements, element to cases) has this shape, and stored this way a pass over
/// all rows is one linear scan of contiguous memory.
///
/// Invariant: `offsets` is non-empty, starts at 0, never decreases, and ends at `values.size()`.
template <class T>
class Csr {
public:
    Csr() = default;

    /// Takes ownership of the two arrays after checking the invariant.
    [[nodiscard]] static Result<Csr> from_parts(std::vector<std::size_t> offsets,
                                                std::vector<T> values) {
        if (offsets.empty() || offsets.front() != 0) {
            return fail(Errc::invalid_csr, "offsets must start with 0");
        }
        if (!std::ranges::is_sorted(offsets)) {
            return fail(Errc::invalid_csr, "offsets must not decrease");
        }
        if (offsets.back() != values.size()) {
            return fail(Errc::invalid_csr, "the last offset is " + std::to_string(offsets.back()) +
                                               " but there are " + std::to_string(values.size()) +
                                               " values");
        }
        Csr csr;
        csr.offsets_ = std::move(offsets);
        csr.values_ = std::move(values);
        return csr;
    }

    /// Takes ownership of the two arrays without checking them, for code that has just built them
    /// and knows the invariant holds. Precondition: `from_parts` would accept the same arguments.
    [[nodiscard]] static Csr from_parts_unchecked(std::vector<std::size_t> offsets,
                                                  std::vector<T> values) {
        assert(!offsets.empty() && offsets.front() == 0 && offsets.back() == values.size() &&
               std::ranges::is_sorted(offsets));
        Csr csr;
        csr.offsets_ = std::move(offsets);
        csr.values_ = std::move(values);
        return csr;
    }

    [[nodiscard]] std::size_t rows() const noexcept {
        return offsets_.size() - 1;
    }

    /// Number of stored values over all rows.
    [[nodiscard]] std::size_t nnz() const noexcept {
        return values_.size();
    }

    [[nodiscard]] bool empty() const noexcept {
        return rows() == 0;
    }

    /// Row `i`. Precondition: `i < rows()`.
    [[nodiscard]] std::span<const T> row(std::size_t i) const noexcept {
        return std::span<const T>{values_}.subspan(offsets_[i], offsets_[i + 1] - offsets_[i]);
    }

    [[nodiscard]] std::span<const T> operator[](std::size_t i) const noexcept {
        return row(i);
    }

    [[nodiscard]] std::span<const std::size_t> offsets() const noexcept {
        return offsets_;
    }

    [[nodiscard]] std::span<const T> values() const noexcept {
        return values_;
    }

    void reserve(std::size_t row_count, std::size_t value_count) {
        offsets_.reserve(row_count + 1);
        values_.reserve(value_count);
    }

    /// Appends one row.
    void push_row(std::span<const T> row) {
        values_.insert(values_.end(), row.begin(), row.end());
        offsets_.push_back(values_.size());
    }

    [[nodiscard]] friend bool operator==(const Csr&, const Csr&) = default;

private:
    std::vector<std::size_t> offsets_{0};
    std::vector<T> values_;
};

/// The same incidence seen from the other side: row `j` of the result lists, in increasing order,
/// the rows of `incidence` that contain `j`.
///
/// `In` and `Out` are id types. Preconditions: every value of `incidence` has an index below
/// `column_count`, and the number of rows fits the id type `Out`. Linear in rows + values +
/// columns.
template <class Out, class In>
[[nodiscard]] Csr<Out> transpose(const Csr<In>& incidence, std::size_t column_count) {
    // Counting sort: count per column, turn counts into start offsets, then drop each row index
    // into its column's next free slot. Rows are visited in increasing order, so each output row
    // comes out sorted.
    std::vector<std::size_t> offsets(column_count + 1, 0);
    for (const In value : incidence.values()) {
        ++offsets[value.index() + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

    std::vector<Out> values(incidence.nnz());
    std::vector<std::size_t> next(offsets.begin(), offsets.end() - 1);
    for (std::size_t row = 0; row < incidence.rows(); ++row) {
        for (const In value : incidence.row(row)) {
            values[next[value.index()]++] = Out{static_cast<Out::Underlying>(row)};
        }
    }
    return Csr<Out>::from_parts_unchecked(std::move(offsets), std::move(values));
}

} // namespace hcbr

#endif // HCBR_CSR_HPP
