#include <hcbr/csr.hpp>
#include <hcbr/error.hpp>
#include <hcbr/io.hpp>
#include <hcbr/model.hpp>
#include <hcbr/model_io.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include <array>
#include <bit>
#include <cerrno>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace hcbr {

namespace {

constexpr std::string_view magic = "HCBRMODL";

/// The value as stored in a file: byte-swapped on a big-endian machine.
template <std::unsigned_integral T>
constexpr T little_endian(T value) noexcept {
    return std::endian::native == std::endian::little ? value : std::byteswap(value);
}

/// Converts between unsigned types of possibly different widths. A template because
/// `std::uint64_t` and `std::size_t` are one type on some platforms and two on others, and a cast
/// written out at the call site is reported as useless on the former.
template <std::unsigned_integral To, std::unsigned_integral From>
constexpr To convert(From value) noexcept {
    return static_cast<To>(value);
}

class Writer {
public:
    void text(std::string_view characters) {
        const auto* first = reinterpret_cast<const std::byte*>(characters.data()); // NOLINT
        bytes_.insert(bytes_.end(), first, first + characters.size());
    }

    template <std::unsigned_integral T>
    void number(T value) {
        const T stored = little_endian(value);
        std::array<std::byte, sizeof(T)> raw{};
        std::memcpy(raw.data(), &stored, sizeof(T));
        bytes_.insert(bytes_.end(), raw.begin(), raw.end());
    }

    void real(double value) {
        number(std::bit_cast<std::uint64_t>(value));
    }

    [[nodiscard]] std::vector<std::byte> take() noexcept {
        return std::move(bytes_);
    }

private:
    std::vector<std::byte> bytes_;
};

/// A cursor over untrusted bytes. A read past the end fails and leaves the cursor at the end, so
/// a sequence of reads needs one check at the end, not one per read.
class Reader {
public:
    explicit Reader(std::span<const std::byte> bytes) noexcept
        : rest_{bytes} {}

    [[nodiscard]] bool failed() const noexcept {
        return failed_;
    }

    [[nodiscard]] std::size_t remaining() const noexcept {
        return rest_.size();
    }

    [[nodiscard]] bool text(std::string_view expected) noexcept {
        if (rest_.size() < expected.size() ||
            std::memcmp(rest_.data(), expected.data(), expected.size()) != 0) {
            failed_ = true;
            rest_ = {};
            return false;
        }
        rest_ = rest_.subspan(expected.size());
        return true;
    }

    template <std::unsigned_integral T>
    [[nodiscard]] T number() noexcept {
        if (rest_.size() < sizeof(T)) {
            failed_ = true;
            rest_ = {};
            return T{};
        }
        T stored{};
        std::memcpy(&stored, rest_.data(), sizeof(T));
        rest_ = rest_.subspan(sizeof(T));
        return little_endian(stored);
    }

    [[nodiscard]] double real() noexcept {
        return std::bit_cast<double>(number<std::uint64_t>());
    }

    /// A 64-bit field that is used as a size in memory. A value this platform cannot hold in a
    /// `std::size_t` is a failed read.
    [[nodiscard]] std::size_t size() noexcept {
        const auto value = number<std::uint64_t>();
        if (!std::in_range<std::size_t>(value)) {
            failed_ = true;
            rest_ = {};
            return 0;
        }
        return convert<std::size_t>(value);
    }

    /// True when `count` values of `width` bytes each are still there to be read. Checked before
    /// any allocation, so a length field cannot ask for more memory than the file is long.
    [[nodiscard]] bool has(std::size_t count, std::size_t width) const noexcept {
        return count <= rest_.size() / width;
    }

private:
    std::span<const std::byte> rest_;
    bool failed_ = false;
};

std::unexpected<Error> malformed(std::string message, std::string_view source) {
    return std::unexpected<Error>{
        Error{Errc::invalid_model, std::move(message), std::string{source}}};
}

} // namespace

std::vector<std::byte> serialize(const Model& model) {
    const Partition& partition = model.partition();
    const FitOptions& options = model.options();
    const Csr<ElementId>& case_elements = partition.case_elements();

    Writer out;
    out.text(magic);
    out.number(model_format_version);
    out.number(std::to_underlying(options.support));
    out.number(std::to_underlying(options.training.order));
    out.number(std::uint16_t{0});
    out.number(std::uint64_t{options.training.epochs});
    out.number(options.seed);
    out.number(std::uint64_t{partition.feature_map().size()});
    out.number(std::uint64_t{partition.case_count()});
    out.number(std::uint64_t{case_elements.nnz()});
    out.number(std::uint64_t{partition.size()});
    out.number(std::uint64_t{model.mistakes_per_epoch().size()});

    for (const std::uint32_t element : partition.feature_map()) {
        out.number(element);
    }
    for (std::size_t c = 0; c < case_elements.rows(); ++c) {
        out.number(static_cast<std::uint32_t>(case_elements.row(c).size()));
    }
    for (const ElementId element : case_elements.values()) {
        out.number(element.value());
    }
    for (const Label label : model.labels()) {
        out.number(std::to_underlying(label));
    }
    for (const Label label : {Label::negative, Label::positive}) {
        for (const double strength : model.mu(label)) {
            out.real(strength);
        }
    }
    for (const std::size_t mistakes : model.mistakes_per_epoch()) {
        out.number(std::uint64_t{mistakes});
    }
    return out.take();
}

Result<Model> deserialize(std::span<const std::byte> bytes, std::string_view source) {
    Reader in{bytes};
    if (!in.text(magic)) {
        return malformed("not a model file: it does not start with HCBRMODL", source);
    }
    const auto version = in.number<std::uint32_t>();
    if (!in.failed() && version != model_format_version) {
        return malformed("format version " + std::to_string(version) +
                             " is not supported (this build reads version " +
                             std::to_string(model_format_version) + ")",
                         source);
    }
    const auto policy = in.number<std::uint8_t>();
    const auto order = in.number<std::uint8_t>();
    const auto reserved = in.number<std::uint16_t>();
    const std::size_t epochs = in.size();
    const auto seed = in.number<std::uint64_t>();
    const std::size_t feature_count = in.size();
    const std::size_t case_count = in.size();
    const std::size_t incidence_count = in.size();
    const std::size_t element_count = in.size();
    const std::size_t epoch_count = in.size();
    if (in.failed()) {
        return malformed("the file ends inside its header", source);
    }
    if (reserved != 0) {
        return malformed("a reserved field is not zero", source);
    }
    if (policy > std::to_underlying(SupportPolicy::same_class)) {
        return malformed("unknown support policy " + std::to_string(policy), source);
    }
    if (order > std::to_underlying(VisitOrder::shuffled)) {
        return malformed("unknown visit order " + std::to_string(order), source);
    }

    // Each array is read only after its announced length has been checked against what is left.
    if (!in.has(feature_count, sizeof(std::uint32_t))) {
        return malformed("the file is too short for its feature map", source);
    }
    std::vector<std::uint32_t> feature_map(feature_count);
    for (auto& element : feature_map) {
        element = in.number<std::uint32_t>();
    }

    if (!in.has(case_count, sizeof(std::uint32_t))) {
        return malformed("the file is too short for its cases", source);
    }
    std::vector<std::size_t> offsets;
    offsets.reserve(case_count + 1);
    offsets.push_back(0);
    for (std::size_t c = 0; c < case_count; ++c) {
        offsets.push_back(offsets.back() + in.number<std::uint32_t>());
    }
    if (offsets.back() != incidence_count) {
        return malformed("the cases hold " + std::to_string(offsets.back()) +
                             " elements in total, the header says " +
                             std::to_string(incidence_count),
                         source);
    }
    if (!in.has(incidence_count, sizeof(std::uint32_t))) {
        return malformed("the file is too short for the elements of its cases", source);
    }
    std::vector<ElementId> elements;
    elements.reserve(incidence_count);
    for (std::size_t i = 0; i < incidence_count; ++i) {
        elements.emplace_back(in.number<std::uint32_t>());
    }

    if (!in.has(case_count, sizeof(std::uint8_t))) {
        return malformed("the file is too short for its labels", source);
    }
    std::vector<Label> labels;
    labels.reserve(case_count);
    for (std::size_t c = 0; c < case_count; ++c) {
        const auto label = in.number<std::uint8_t>();
        if (label >= label_count) {
            return malformed("label " + std::to_string(label) + " of case " + std::to_string(c) +
                                 " is not 0 or 1",
                             source);
        }
        labels.push_back(static_cast<Label>(label));
    }

    // The two strength arrays together.
    if (!in.has(element_count, 2 * sizeof(double))) {
        return malformed("the file is too short for its strengths", source);
    }
    PerClass mu;
    for (auto& values : mu) {
        values.resize(element_count);
        for (double& strength : values) {
            strength = in.real();
        }
    }

    if (!in.has(epoch_count, sizeof(std::uint64_t))) {
        return malformed("the file is too short for its training history", source);
    }
    std::vector<std::size_t> mistakes(epoch_count);
    for (auto& count : mistakes) {
        count = in.size();
    }
    if (in.failed()) {
        return malformed("the file ends before its content does", source);
    }
    if (in.remaining() != 0) {
        return malformed(std::to_string(in.remaining()) + " bytes follow the end of the model",
                         source);
    }

    auto partition = Partition::from_parts(
        std::move(feature_map),
        Csr<ElementId>::from_parts_unchecked(std::move(offsets), std::move(elements)));
    if (!partition) {
        return malformed(std::move(partition).error().message, source);
    }
    FitOptions options;
    options.support = static_cast<SupportPolicy>(policy);
    options.training.order = static_cast<VisitOrder>(order);
    options.training.epochs = epochs;
    options.seed = seed;
    auto model = Model::from_parts(std::move(*partition), std::move(mu), std::move(labels), options,
                                   std::move(mistakes));
    if (!model) {
        return malformed(std::move(model).error().message, source);
    }
    return model;
}

Result<void> save_model(const Model& model, const std::filesystem::path& path) {
    const std::vector<std::byte> bytes = serialize(model);
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    if (!file) {
        const std::error_code reason{errno, std::generic_category()};
        return std::unexpected<Error>{
            Error{Errc::io, "cannot open for writing: " + reason.message(), path.string()}};
    }
    file.write(reinterpret_cast<const char*>(bytes.data()), // NOLINT
               static_cast<std::streamsize>(bytes.size()));
    file.flush();
    if (!file) {
        return std::unexpected<Error>{Error{Errc::io, "cannot write", path.string()}};
    }
    return {};
}

Result<Model> load_model(const std::filesystem::path& path) {
    auto content = read_file(path);
    if (!content) {
        return std::unexpected<Error>{std::move(content).error()};
    }
    return deserialize(std::as_bytes(std::span<const char>{*content}), path.string());
}

} // namespace hcbr
