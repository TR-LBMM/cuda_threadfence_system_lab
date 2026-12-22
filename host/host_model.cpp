// CPU-only semantic self-check. This validates the four litmus shapes with the
// C++ memory model; it does not test NVIDIA hardware or CUDA code generation.
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <thread>

namespace {

bool message_passing() {
    int payload = 0;
    std::atomic<int> flag{0};
    int observed = 0;
    std::thread producer([&] {
        payload = 0x12345678;
        std::atomic_thread_fence(std::memory_order_release);  // StoreStore
        flag.store(1, std::memory_order_relaxed);
    });
    std::thread consumer([&] {
        while (flag.load(std::memory_order_relaxed) == 0) {
        }
        std::atomic_thread_fence(std::memory_order_acquire);  // LoadLoad
        observed = payload;
    });
    producer.join();
    consumer.join();
    return observed == 0x12345678;
}

bool store_load_dekker() {
    std::atomic<int> x{0}, y{0};
    int rx = -1, ry = -1;
    std::thread left([&] {
        x.store(1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);  // StoreLoad
        ry = y.load(std::memory_order_relaxed);
    });
    std::thread right([&] {
        y.store(1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);  // StoreLoad
        rx = x.load(std::memory_order_relaxed);
    });
    left.join();
    right.join();
    return !(rx == 0 && ry == 0);
}

bool load_store_buffer_reuse() {
    std::atomic<int> payload{7};
    std::atomic<int> acknowledgement{0};
    int first_read = 0;
    std::thread consumer([&] {
        first_read = payload.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);  // LoadStore
        acknowledgement.store(1, std::memory_order_relaxed);
    });
    std::thread producer([&] {
        while (acknowledgement.load(std::memory_order_relaxed) == 0) {
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        payload.store(99, std::memory_order_relaxed);
    });
    consumer.join();
    producer.join();
    return first_read == 7 && payload.load(std::memory_order_relaxed) == 99;
}

}  // namespace

int main(int argc, char** argv) {
    const std::uint64_t iterations = argc > 1 ? std::strtoull(argv[1], nullptr, 0) : 1000;
    std::uint64_t message_failures = 0, dekker_failures = 0, reuse_failures = 0;
    for (std::uint64_t i = 0; i < iterations; ++i) {
        message_failures += !message_passing();
        dekker_failures += !store_load_dekker();
        reuse_failures += !load_store_buffer_reuse();
    }
    std::cout << "C++ host model, iterations=" << iterations << "\n"
              << "  StoreStore + LoadLoad failures: " << message_failures << "\n"
              << "  StoreLoad (Dekker) failures:    " << dekker_failures << "\n"
              << "  LoadStore (buffer reuse) failures: " << reuse_failures << "\n";
    return (message_failures || dekker_failures || reuse_failures) ? 2 : 0;
}
