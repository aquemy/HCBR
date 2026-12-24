#include <hcbr/partition.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/types.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace hcbr {

Projection Projector::project(const Partition& partition, std::span<const FeatureId> x) {
    if (met_in_call_.size() != partition.size()) {
        met_in_call_.assign(partition.size(), 0);
        position_.assign(partition.size(), 0);
    }
    ++call_;
    overlaps_.clear();

    const std::span<const std::uint32_t> element_of = partition.feature_map();
    std::size_t discretionary = 0;
    for (const FeatureId f : x) {
        const std::uint32_t e =
            f.index() < element_of.size() ? element_of[f.index()] : Partition::no_element;
        if (e == Partition::no_element) {
            ++discretionary;
        } else if (met_in_call_[e] == call_) {
            ++overlaps_[position_[e]].count;
        } else {
            met_in_call_[e] = call_;
            position_[e] = static_cast<std::uint32_t>(overlaps_.size());
            overlaps_.push_back(Overlap{.element = ElementId{e}, .count = 1});
        }
    }

    Projection projection;
    projection.overlaps = overlaps_;
    projection.size = x.size();
    projection.discretionary = discretionary;
    return projection;
}

} // namespace hcbr
