#include <hcbr/error.hpp>
#include <hcbr/model.hpp>
#include <hcbr/model_io.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include "reference.hpp"
#include "support.hpp"
#include "temp_dir.hpp"
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <utility>
#include <vector>

using hcbr::Errc;
using hcbr::FitOptions;
using hcbr::Label;
using hcbr::Model;
using hcbr::SupportPolicy;
using hcbr::VisitOrder;
using hcbr::test::case_set;
using hcbr::test::ids;
using hcbr::test::paper_example;
using hcbr::test::TempDir;
namespace reference = hcbr::test::reference;

namespace {

Model fit(const reference::Sample& sample, const FitOptions& options = {}) {
    auto model = Model::fit(case_set(sample.cases, sample.labels), options);
    REQUIRE(model.has_value());
    return std::move(*model);
}

/// Everything a model is made of is the same in both.
void check_same(const Model& a, const Model& b) {
    CHECK(a.partition() == b.partition());
    for (const auto label : {Label::negative, Label::positive}) {
        CHECK(std::ranges::equal(a.mu(label), b.mu(label)));
    }
    CHECK(std::ranges::equal(a.labels(), b.labels()));
    CHECK(std::ranges::equal(a.mistakes_per_epoch(), b.mistakes_per_epoch()));
    CHECK(a.prevalence() == b.prevalence());
    CHECK(a.options().support == b.options().support);
    CHECK(a.options().training.epochs == b.options().training.epochs);
    CHECK(a.options().training.order == b.options().training.order);
    CHECK(a.options().seed == b.options().seed);
}

/// Overwrites the little-endian 64-bit field at `offset`.
void put_u64(std::vector<std::byte>& bytes, std::size_t offset, std::uint64_t value) {
    for (std::size_t i = 0; i < 8; ++i) {
        bytes[offset + i] = static_cast<std::byte>((value >> (8 * i)) & 0xFFU);
    }
}

// Offsets of the header fields, from the layout documented in model_io.hpp.
constexpr std::size_t version_offset = 8;
constexpr std::size_t policy_offset = 12;
constexpr std::size_t feature_count_offset = 32;
constexpr std::size_t case_count_offset = 40;
constexpr std::size_t element_count_offset = 56;
constexpr std::size_t header_size = 72;

} // namespace

TEST_CASE("a model read back from its bytes is the same model", "[model_io]") {
    const Model model =
        fit(paper_example(), {.support = SupportPolicy::same_class,
                              .training = {.epochs = 3, .order = VisitOrder::shuffled},
                              .seed = 42});
    const auto bytes = hcbr::serialize(model);
    const auto restored = hcbr::deserialize(bytes);
    REQUIRE(restored.has_value());
    check_same(model, *restored);

    SECTION("and gives the same bytes again") {
        CHECK(hcbr::serialize(*restored) == bytes);
    }
    SECTION("and the same answers, including the draws") {
        hcbr::Projector projector;
        for (std::uint32_t f = 0; f < 200; ++f) {
            const auto x = ids({f, f + 3, f + 1000});
            const auto expected = model.predict(x, {}, projector);
            const auto actual = restored->predict(x, {}, projector);
            REQUIRE(actual.label == expected.label);
            REQUIRE(actual.basis == expected.basis);
            REQUIRE(actual.support.net == expected.support.net);
        }
    }
}

TEST_CASE("the file starts with its name and version", "[model_io]") {
    const auto bytes = hcbr::serialize(fit(paper_example()));
    REQUIRE(bytes.size() > header_size);
    CHECK(std::memcmp(bytes.data(), "HCBRMODL", 8) == 0);
    CHECK(bytes[version_offset] == std::byte{1});
    // 3 cases, 14 features, 7 elements, 12 incidences, 1 epoch:
    // header + 14*4 + 3*4 + 12*4 + 3 + 2*7*8 + 8.
    CHECK(bytes.size() == header_size + 56 + 12 + 48 + 3 + 112 + 8);
}

TEST_CASE("models round-trip on random cases", "[model_io]") {
    std::mt19937_64 rng{0xC2B2AE3D27D4EB4FULL};
    for (int trial = 0; trial < 300; ++trial) {
        const auto sample = reference::random_sample(rng, 20);
        const Model model = fit(sample, {.training = {.epochs = 1 + (rng() % 4)}, .seed = rng()});
        const auto bytes = hcbr::serialize(model);
        const auto restored = hcbr::deserialize(bytes);
        CAPTURE(trial, sample.cases);
        REQUIRE(restored.has_value());
        REQUIRE(hcbr::serialize(*restored) == bytes);
        REQUIRE(restored->partition() == model.partition());
    }
}

TEST_CASE("a model is saved to a file and loaded from it", "[model_io]") {
    const TempDir dir;
    const Model model = fit(paper_example(), {.seed = 7});
    const auto path = dir.path() / "model.hcbr";

    REQUIRE(hcbr::save_model(model, path).has_value());
    const auto loaded = hcbr::load_model(path);
    REQUIRE(loaded.has_value());
    check_same(model, *loaded);

    SECTION("a missing file is an input/output error that names the file") {
        const auto missing = hcbr::load_model(dir.path() / "nowhere.hcbr");
        REQUIRE_FALSE(missing.has_value());
        CHECK(missing.error().code == Errc::io);
        CHECK(missing.error().source == (dir.path() / "nowhere.hcbr").string());
    }
    SECTION("a file that is not a model is refused, and the error names it") {
        const auto text = dir.write("cases.txt", "1 2 3\n");
        const auto loaded_text = hcbr::load_model(text);
        REQUIRE_FALSE(loaded_text.has_value());
        CHECK(loaded_text.error().code == Errc::invalid_model);
        CHECK(loaded_text.error().source == text.string());
    }
    SECTION("a directory that does not exist cannot be written to") {
        const auto saved = hcbr::save_model(model, dir.path() / "no" / "such" / "dir" / "m.hcbr");
        REQUIRE_FALSE(saved.has_value());
        CHECK(saved.error().code == Errc::io);
    }
}

TEST_CASE("damaged model files are refused", "[model_io]") {
    const auto good = hcbr::serialize(fit(paper_example()));
    const auto refused = [](const std::vector<std::byte>& bytes) {
        const auto model = hcbr::deserialize(bytes);
        return !model.has_value() && model.error().code == Errc::invalid_model &&
               !model.error().message.empty();
    };
    REQUIRE(hcbr::deserialize(good).has_value());

    SECTION("empty, or cut anywhere") {
        CHECK(refused({}));
        for (std::size_t length = 0; length < good.size(); ++length) {
            CAPTURE(length);
            REQUIRE(refused({good.begin(), good.begin() + static_cast<std::ptrdiff_t>(length)}));
        }
    }
    SECTION("extra bytes at the end") {
        auto bytes = good;
        bytes.push_back(std::byte{0});
        CHECK(refused(bytes));
    }
    SECTION("another format version") {
        auto bytes = good;
        bytes[version_offset] = std::byte{2};
        const auto model = hcbr::deserialize(bytes);
        REQUIRE_FALSE(model.has_value());
        CHECK(model.error().message.starts_with("format version 2 is not supported"));
    }
    SECTION("a reserved field that is not zero") {
        auto bytes = good;
        bytes[policy_offset + 2] = std::byte{1};
        CHECK(refused(bytes));
    }
    SECTION("an unknown policy") {
        auto bytes = good;
        bytes[policy_offset] = std::byte{9};
        CHECK(refused(bytes));
    }
    SECTION("a length far beyond the size of the file does not allocate") {
        for (const auto offset : {feature_count_offset, case_count_offset, element_count_offset}) {
            auto bytes = good;
            put_u64(bytes, offset, 0x0FFF'FFFF'FFFF'FFFFULL);
            CAPTURE(offset);
            CHECK(refused(bytes));
        }
    }
    SECTION("a label that is not 0 or 1") {
        auto bytes = good;
        const std::size_t labels_offset = header_size + 56 + 12 + 48;
        bytes[labels_offset] = std::byte{7};
        CHECK(refused(bytes));
    }
    SECTION("a strength that is not a number") {
        auto bytes = good;
        const std::size_t mu_offset = header_size + 56 + 12 + 48 + 3;
        put_u64(bytes, mu_offset, 0x7FF8'0000'0000'0000ULL); // a NaN
        CHECK(refused(bytes));
    }
    SECTION("a feature mapped to an element that does not exist") {
        auto bytes = good;
        bytes[header_size] = std::byte{200}; // feature 0 -> element 200
        CHECK(refused(bytes));
    }
    SECTION("a case that refers to an element that does not exist") {
        auto bytes = good;
        const std::size_t elements_offset = header_size + 56 + 12;
        bytes[elements_offset] = std::byte{99};
        CHECK(refused(bytes));
    }
}

TEST_CASE("no single flipped byte makes the reader crash", "[model_io]") {
    // Each byte of a valid file is replaced in turn by a few other values. The reader may accept
    // the result (a flipped strength is still a model) or refuse it; under the sanitizers this
    // test checks that it never reads or writes out of bounds while deciding.
    const auto good = hcbr::serialize(fit(paper_example()));
    std::size_t accepted = 0;
    for (std::size_t i = 0; i < good.size(); ++i) {
        for (const auto value :
             {std::byte{0x00}, std::byte{0x01}, std::byte{0x7F}, std::byte{0xFF}}) {
            auto bytes = good;
            bytes[i] = value;
            const auto model = hcbr::deserialize(bytes);
            if (model.has_value()) {
                ++accepted;
                // What was accepted is exactly what would have been written.
                REQUIRE(hcbr::serialize(*model) == bytes);
                // What was accepted must be usable.
                hcbr::Projector projector;
                static_cast<void>(model->predict(ids({0, 3, 8, 50}), {}, projector));
            }
        }
    }
    CHECK(accepted > 0);
}
