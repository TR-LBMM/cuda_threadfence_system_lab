#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace lab {

constexpr int kPayloadWords = 64;
constexpr long long kDefaultTimeoutCycles = 2000000000LL;

// Negative controls are intentional litmus experiments, not recommended code.
enum class FenceMode {
    kSafe = 0,       // system fence on producer and consumer
    kNone,           // no fence
    kProducerOnly,   // missing acquire-side fence
    kConsumerOnly,   // missing release-side fence
    kDeviceOnly,     // device scope where system scope may be required
    kBlockOnly,      // block scope where a wider scope may be required
    kLateFlag        // producer publishes flag before its fence
};

struct Channel {
    int data[kPayloadWords];
    int flag;
    int observed[kPayloadWords];
    int status;  // 0 = match, >0 = mismatches, -2 = timeout

    // Extra locations used by the host/device StoreLoad (Dekker) test.
    int x;
    int y;
    int rx;
    int ry;
    int start;
    int done;
};

struct Result {
    Result() = default;
    explicit Result(std::string result_name) : name(std::move(result_name)) {}

    std::string name;
    std::uint64_t runs = 0;
    std::uint64_t mismatches = 0;
    std::uint64_t timeouts = 0;
    bool skipped = false;
    std::string detail;
};

inline const char* mode_name(FenceMode mode) {
    switch (mode) {
        case FenceMode::kSafe: return "safe";
        case FenceMode::kNone: return "none";
        case FenceMode::kProducerOnly: return "producer-only";
        case FenceMode::kConsumerOnly: return "consumer-only";
        case FenceMode::kDeviceOnly: return "device-only";
        case FenceMode::kBlockOnly: return "block-only";
        case FenceMode::kLateFlag: return "late-flag";
    }
    return "unknown";
}

__host__ __device__ inline int expected_word(int sequence, int index) {
    // Unsigned arithmetic makes stress-test wraparound well defined.
    const unsigned int value = static_cast<unsigned int>(sequence) * 0x10001u +
        static_cast<unsigned int>(index) * 17u + 31u;
    return static_cast<int>(value);
}

__device__ inline void device_store(int* address, int value) {
    *reinterpret_cast<volatile int*>(address) = value;
}

__device__ inline int device_load(const int* address) {
    return *reinterpret_cast<const volatile int*>(address);
}

__device__ inline void producer_fence(FenceMode mode) {
    switch (mode) {
        case FenceMode::kSafe:
        case FenceMode::kProducerOnly:
        case FenceMode::kLateFlag:
            __threadfence_system();
            break;
        case FenceMode::kDeviceOnly:
            __threadfence();
            break;
        case FenceMode::kBlockOnly:
            __threadfence_block();
            break;
        case FenceMode::kNone:
        case FenceMode::kConsumerOnly:
            break;
    }
}

__device__ inline void consumer_fence(FenceMode mode) {
    switch (mode) {
        case FenceMode::kSafe:
        case FenceMode::kConsumerOnly:
        case FenceMode::kLateFlag:
            __threadfence_system();
            break;
        case FenceMode::kDeviceOnly:
            __threadfence();
            break;
        case FenceMode::kBlockOnly:
            __threadfence_block();
            break;
        case FenceMode::kNone:
        case FenceMode::kProducerOnly:
            break;
    }
}

__device__ inline bool wait_flag_device(
    const int* address, int wanted, long long timeout_cycles) {
    const long long begin = clock64();
    while (device_load(address) != wanted) {
        if (static_cast<long long>(clock64() - begin) > timeout_cycles) {
            return false;
        }
    }
    return true;
}

__device__ inline void publish_device(Channel* channel, int sequence, FenceMode mode) {
    for (int i = 0; i < kPayloadWords; ++i) {
        device_store(&channel->data[i], expected_word(sequence, i));
    }

    if (mode == FenceMode::kLateFlag) {
        // Anti-pattern: the payload stores are not ordered before publication.
        device_store(&channel->flag, sequence);
        __threadfence_system();
    } else {
        // StoreStore: payload stores become visible before the flag store.
        producer_fence(mode);
        device_store(&channel->flag, sequence);
    }
}

__device__ inline void consume_device(
    Channel* channel, int sequence, FenceMode mode, long long timeout_cycles) {
    if (!wait_flag_device(&channel->flag, sequence, timeout_cycles)) {
        channel->status = -2;
        return;
    }

    // LoadLoad: the flag read is ordered before payload reads.
    consumer_fence(mode);
    int mismatches = 0;
    for (int i = 0; i < kPayloadWords; ++i) {
        const int value = device_load(&channel->data[i]);
        channel->observed[i] = value;
        mismatches += value != expected_word(sequence, i) ? 1 : 0;
    }
    channel->status = mismatches;
}

inline void cuda_check(cudaError_t status, const char* expression) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(expression) + ": " + cudaGetErrorString(status));
    }
}

}  // namespace lab

#define LAB_CUDA_CHECK(expression) ::lab::cuda_check((expression), #expression)
