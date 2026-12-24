#ifndef HCBR_MODEL_IO_HPP
#define HCBR_MODEL_IO_HPP

#include <hcbr/error.hpp>
#include <hcbr/model.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace hcbr {

// The model file
// --------------
// A binary file, little-endian on every platform:
//
//   bytes 0-7    the characters "HCBRMODL"
//   u32          format version (currently 1)
//   u8           support policy   u8  visit order   u16  reserved, 0
//   u64          epochs requested
//   u64          seed
//   u64          F: length of the feature map
//   u64          N: number of training cases
//   u64          I: number of (case, element) incidences
//   u64          M: number of elements
//   u64          K: number of epochs that ran
//   u32 x F      feature map (0xFFFFFFFF for a feature in no case)
//   u32 x N      number of elements of each case
//   u32 x I      elements of each case, case after case
//   u8  x N      labels (0 negative, 1 positive)
//   f64 x M      strengths toward the negative class
//   f64 x M      strengths toward the positive class
//   u64 x K      mistakes in each epoch
//
// Nothing else is stored: the other indices of the model are derived from these when a file is
// read, so a file cannot describe a model whose parts disagree. The same model always gives the
// same bytes.

inline constexpr std::uint32_t model_format_version = 1;

/// The bytes of a model file.
[[nodiscard]] std::vector<std::byte> serialize(const Model& model);

/// Reads the bytes of a model file. Every length is checked against the bytes that remain before
/// anything is allocated, and every index against the array it points into: bytes from an
/// untrusted source give an error (`Errc::invalid_model`), never a crash. Bytes that are accepted
/// are exactly the bytes `serialize` gives for the model returned. `source` only labels error
/// messages.
[[nodiscard]] Result<Model> deserialize(std::span<const std::byte> bytes,
                                        std::string_view source = {});

[[nodiscard]] Result<void> save_model(const Model& model, const std::filesystem::path& path);
[[nodiscard]] Result<Model> load_model(const std::filesystem::path& path);

} // namespace hcbr

#endif // HCBR_MODEL_IO_HPP
