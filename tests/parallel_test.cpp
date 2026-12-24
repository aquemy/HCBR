#include <hcbr/parallel.hpp>

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <vector>

using hcbr::parallel_for;
using hcbr::thread_count;

TEST_CASE("a thread count of 0 stands for the hardware's", "[parallel]") {
    CHECK(thread_count(0) >= 1U);
    CHECK(thread_count(1) == 1U);
    CHECK(thread_count(3) == 3U);
}

TEST_CASE("the blocks cover every item exactly once", "[parallel]") {
    for (const std::size_t count : std::array<std::size_t, 8>{0, 1, 2, 7, 64, 65, 1000, 4097}) {
        for (const std::size_t threads : std::array<std::size_t, 5>{0, 1, 2, 3, 16}) {
            for (const std::size_t block : std::array<std::size_t, 5>{0, 1, 3, 64, 5000}) {
                CAPTURE(count, threads, block);
                // One slot per item, written by the block that owns it and by no other.
                std::vector<int> visits(count, 0);
                std::atomic<std::size_t> largest_block{0};
                parallel_for(count, threads, block,
                             [&](std::size_t first, std::size_t last, std::size_t) {
                                 std::size_t seen = largest_block.load();
                                 while (seen < last - first &&
                                        !largest_block.compare_exchange_weak(seen, last - first)) {
                                 }
                                 for (std::size_t i = first; i < last; ++i) {
                                     ++visits[i];
                                 }
                             });
                std::size_t once = 0;
                for (const int visit : visits) {
                    once += visit == 1 ? 1U : 0U;
                }
                CHECK(once == count);
                if (thread_count(threads) > 1 && count > (block == 0 ? 1 : block)) {
                    // On one thread everything is one block.
                    CHECK(largest_block.load() <= (block == 0 ? 1 : block));
                }
            }
        }
    }
}

TEST_CASE("a worker number is never used by two blocks at once", "[parallel]") {
    constexpr std::size_t threads = 4;
    std::array<std::atomic<int>, threads> busy{};
    std::atomic<bool> shared_worker{false};
    std::atomic<bool> out_of_range{false};
    std::atomic<std::size_t> total{0};
    parallel_for(20'000, threads, 16, [&](std::size_t first, std::size_t last, std::size_t worker) {
        if (worker >= threads) {
            out_of_range = true;
            return;
        }
        if (busy.at(worker).fetch_add(1) != 0) {
            shared_worker = true;
        }
        total += last - first;
        busy.at(worker).fetch_sub(1);
    });
    CHECK_FALSE(out_of_range.load());
    CHECK_FALSE(shared_worker.load());
    CHECK(total.load() == 20'000U);
}

TEST_CASE("an exception in a block reaches the caller after every thread has stopped",
          "[parallel]") {
    for (const std::size_t threads : std::array<std::size_t, 3>{1, 2, 8}) {
        CAPTURE(threads);
        std::atomic<int> running{0};
        const auto failing = [&](std::size_t first, std::size_t, std::size_t) {
            ++running;
            if (first == 0) {
                --running;
                throw std::runtime_error("block 0 failed");
            }
            --running;
        };
        CHECK_THROWS_AS(parallel_for(10'000, threads, 10, failing), std::runtime_error);
        CHECK(running.load() == 0);
    }
}
