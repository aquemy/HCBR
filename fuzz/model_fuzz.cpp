// Feeds arbitrary bytes to the model reader.
//
// The reader must never crash. What it accepts must be a usable model, and exactly the model the
// bytes describe: writing it again gives the same bytes. A rejection always says why.

#include <hcbr/decision.hpp>
#include <hcbr/model.hpp>
#include <hcbr/model_io.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

// NOLINTNEXTLINE(readability-identifier-naming): the name libFuzzer looks for
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::span<const std::byte> bytes = std::as_bytes(std::span{data, size});

    const auto model = hcbr::deserialize(bytes);
    if (!model) {
        if (model.error().message.empty()) {
            std::abort();
        }
        return 0;
    }
    if (!std::ranges::equal(hcbr::serialize(*model), bytes)) {
        std::abort();
    }

    // A case made of the input's own bytes: known and unknown features, in increasing order.
    std::vector<hcbr::FeatureId> x;
    std::uint32_t feature = 0;
    for (std::size_t i = 0; i < std::min<std::size_t>(size, 64); ++i) {
        feature += 1U + (data[i] % 7U);
        x.emplace_back(feature);
    }
    hcbr::Projector projector;
    const hcbr::Explanation explanation = model->explain(x, hcbr::DecisionRule{}, projector);
    if (explanation.prediction.support.size != x.size()) {
        std::abort();
    }
    for (const hcbr::Neighbour& neighbour : model->nearest_cases(x, 8, projector)) {
        if (neighbour.id.index() >= model->labels().size()) {
            std::abort();
        }
    }
    return 0;
}
