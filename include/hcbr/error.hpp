#ifndef HCBR_ERROR_HPP
#define HCBR_ERROR_HPP

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <utility>

namespace hcbr {

/// What went wrong, as a value a caller can branch on.
enum class Errc : std::uint8_t {
    io,               ///< a file could not be opened or read
    parse,            ///< text is not in the documented format
    out_of_range,     ///< a number does not fit the type that holds it
    invalid_case,     ///< a case is not a strictly increasing list of feature ids
    invalid_label,    ///< a label is not one of the two classes
    size_mismatch,    ///< two inputs that must have the same length do not
    invalid_csr,      ///< offsets and values do not describe a row-compressed array
    invalid_argument, ///< an option is outside its documented range
    invalid_model,    ///< the parts of a model, or a model file, are malformed or inconsistent
};

[[nodiscard]] std::string_view to_string(Errc code) noexcept;

/// An error with enough context to be fixed without a debugger.
struct Error {
    Errc code;
    std::string message;
    std::string source;   ///< where the input came from (a file name); empty when unknown
    std::size_t line = 0; ///< 1-based line in `source`; 0 when it does not apply

    Error(Errc what, std::string why, std::string where = {}, std::size_t where_line = 0)
        : code{what}
        , message{std::move(why)}
        , source{std::move(where)}
        , line{where_line} {}

    /// `<source>:<line>: <code>: <message>`, leaving out the parts that are not set.
    [[nodiscard]] std::string describe() const;
};

/// The library reports failures by value: no function here throws on bad input.
template <class T>
using Result = std::expected<T, Error>;

[[nodiscard]] inline std::unexpected<Error> fail(Errc code, std::string message) {
    return std::unexpected<Error>{Error{code, std::move(message)}};
}

} // namespace hcbr

#endif // HCBR_ERROR_HPP
