#ifndef HCBR_PARALLEL_HPP
#define HCBR_PARALLEL_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace hcbr {

/// The number of threads a request stands for: 0 asks for one per hardware thread, anything else
/// is taken as given. Never 0.
[[nodiscard]] inline std::size_t thread_count(std::size_t requested) noexcept {
    if (requested != 0) {
        return requested;
    }
    return std::max<std::size_t>(1, std::thread::hardware_concurrency());
}

/// Runs `body(first, last, worker)` over consecutive blocks `[first, last)` that together cover
/// `[0, count)` exactly once, on up to `threads` threads (0: one per hardware thread).
///
/// `worker` is below the number of threads and is never shared by two calls running at the same
/// time: it indexes per-thread scratch memory. Blocks have at most `block` items and are handed
/// out as threads become free, so rows of uneven cost do not leave a thread idle.
///
/// Which thread runs which block is not specified. A body that writes only to slots owned by the
/// items of its block therefore gives the same result for any number of threads.
///
/// `body` is called from several threads at once and must allow it. The calling thread takes
/// part, and the function returns when every block is done. If a body throws, the remaining blocks
/// are skipped and the first exception is rethrown here.
template <class Body>
void parallel_for(std::size_t count, std::size_t threads, std::size_t block, const Body& body) {
    block = std::max<std::size_t>(1, block);
    const std::size_t blocks = (count / block) + (count % block != 0 ? 1 : 0);
    const std::size_t workers = std::min(thread_count(threads), blocks);
    if (workers <= 1) {
        if (count != 0) {
            body(std::size_t{0}, count, std::size_t{0});
        }
        return;
    }

    std::atomic<std::size_t> next{0};
    std::atomic<bool> stop{false};
    std::exception_ptr failure;
    std::mutex failure_mutex;

    const auto run = [&](std::size_t worker) noexcept {
        try {
            while (!stop.load(std::memory_order_relaxed)) {
                const std::size_t first = next.fetch_add(block, std::memory_order_relaxed);
                if (first >= count) {
                    return;
                }
                body(first, std::min(first + block, count), worker);
            }
        } catch (...) {
            const std::scoped_lock lock{failure_mutex};
            if (!failure) {
                failure = std::current_exception();
            }
            stop.store(true, std::memory_order_relaxed);
        }
    };

    {
        // Joined on every path out of this scope, including when a thread cannot be started.
        struct Joined {
            std::vector<std::thread> threads;
            Joined() = default;
            Joined(const Joined&) = delete;
            Joined& operator=(const Joined&) = delete;
            Joined(Joined&&) = delete;
            Joined& operator=(Joined&&) = delete;

            ~Joined() {
                for (std::thread& thread : threads) {
                    thread.join();
                }
            }
        } joined;

        joined.threads.reserve(workers - 1);
        try {
            for (std::size_t worker = 1; worker < workers; ++worker) {
                joined.threads.emplace_back(run, worker);
            }
        } catch (...) { // NOLINT(bugprone-empty-catch)
            // A thread could not be started. The blocks are handed out on demand, so the threads
            // that did start finish the work together with this one: nothing is lost.
        }
        run(0);
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
}

} // namespace hcbr

#endif // HCBR_PARALLEL_HPP
