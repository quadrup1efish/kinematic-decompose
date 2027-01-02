#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace potential_threads {
// Never derive concurrency from machine size or environment variables.
inline std::atomic<int>& limit()
{
    static std::atomic<int> value(1);
    return value;
}

/// Smallest array length worth splitting across threads: below this the thread
/// launch overhead dominates, so the evaluation stays serial.
const size_t MIN_POINTS_PER_THREAD = 4096;

/// Run body(lo, hi) for disjoint ranges covering [0, n) on up to numThreads threads. Each point is
/// independent; exceptions are rethrown on the calling thread after joining.
template<typename Body>
void forRanges(const size_t n, const int numThreads, Body body, size_t minPoints=MIN_POINTS_PER_THREAD)
{
    const size_t nThreads = numThreads <= 1 ? 1 :
        std::min(static_cast<size_t>(numThreads), n / minPoints);
    if(nThreads <= 1) {
        body(0, n);
        return;
    }

    const size_t chunk = (n + nThreads - 1) / nThreads;
    std::vector<std::thread> workers;
    workers.reserve(nThreads - 1);
    std::mutex errorMutex;
    std::exception_ptr error;
    auto run = [&](size_t lo, size_t hi) {
        try {
            body(lo, hi);
        } catch(...) {
            std::lock_guard<std::mutex> lock(errorMutex);
            if(!error) error = std::current_exception();
        }
    };
    auto join = [&]() {
        for(std::thread& worker: workers)
            if(worker.joinable()) worker.join();
    };
    try {
        for(size_t t=1; t<nThreads; ++t) {
            const size_t lo = t*chunk, hi = std::min(n, lo + chunk);
            if(lo >= hi) break;
            workers.emplace_back([&, lo, hi]() { run(lo, hi); });
        }
    } catch(...) {
        join();
        throw;
    }
    run(0, std::min(n, chunk));
    join();
    if(error)
        std::rethrow_exception(error);
}

} // namespace potential_threads
