#include "scenarios.cuh"

#include "kernels.cuh"

#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

namespace lab {
namespace {

class DeviceChannel {
public:
    DeviceChannel() { LAB_CUDA_CHECK(cudaMalloc(&pointer_, sizeof(Channel))); }
    ~DeviceChannel() { cudaFree(pointer_); }

    Channel* get() const { return pointer_; }
    void reset() { LAB_CUDA_CHECK(cudaMemset(pointer_, 0, sizeof(Channel))); }
    void download(Channel& host) const {
        LAB_CUDA_CHECK(cudaMemcpy(
            &host, pointer_, sizeof(Channel), cudaMemcpyDeviceToHost));
    }

private:
    Channel* pointer_ = nullptr;
};

class PinnedChannel {
public:
    PinnedChannel() {
        LAB_CUDA_CHECK(cudaHostAlloc(
            reinterpret_cast<void**>(&host_), sizeof(Channel), cudaHostAllocMapped));
        LAB_CUDA_CHECK(cudaHostGetDevicePointer(
            reinterpret_cast<void**>(&device_), host_, 0));
        reset();
    }
    ~PinnedChannel() { cudaFreeHost(host_); }

    Channel* host() const { return host_; }
    Channel* device() const { return device_; }
    void reset() { std::memset(host_, 0, sizeof(Channel)); }

private:
    Channel* host_ = nullptr;
    Channel* device_ = nullptr;
};

void host_store(int* address, int value) {
    *reinterpret_cast<volatile int*>(address) = value;
}

int host_load(const int* address) {
    return *reinterpret_cast<const volatile int*>(address);
}

void host_producer_fence(FenceMode mode) {
    if (mode != FenceMode::kNone && mode != FenceMode::kConsumerOnly &&
        mode != FenceMode::kLateFlag) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

void host_consumer_fence(FenceMode mode) {
    if (mode != FenceMode::kNone && mode != FenceMode::kProducerOnly) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

bool host_wait(const int* address, int wanted, int timeout_ms = 5000) {
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeout_ms);
    while (host_load(address) != wanted) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::yield();
    }
    return true;
}

void host_publish(Channel* channel, int sequence, FenceMode mode) {
    for (int i = 0; i < kPayloadWords; ++i) {
        host_store(&channel->data[i], expected_word(sequence, i));
    }
    if (mode == FenceMode::kLateFlag) {
        host_store(&channel->flag, sequence);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    } else {
        host_producer_fence(mode);
        host_store(&channel->flag, sequence);
    }
}

int host_validate_payload(const Channel* channel, int sequence) {
    int mismatches = 0;
    for (int i = 0; i < kPayloadWords; ++i) {
        mismatches += host_load(&channel->data[i]) != expected_word(sequence, i) ? 1 : 0;
    }
    return mismatches;
}

void account_status(Result& result, const Channel& channel) {
    ++result.runs;
    if (channel.status == -2) {
        ++result.timeouts;
    } else if (channel.status > 0) {
        ++result.mismatches;
    }
}

}  // namespace

Result run_shared(std::uint64_t iterations, FenceMode mode, long long timeout_cycles) {
    Result result{"shared-memory / two warps in one CTA"};
    DeviceChannel channel;
    for (std::uint64_t i = 0; i < iterations; ++i) {
        channel.reset();
        shared_message_kernel<<<1, 64>>>(
            channel.get(), static_cast<int>(i + 1), mode, timeout_cycles);
        LAB_CUDA_CHECK(cudaGetLastError());
        LAB_CUDA_CHECK(cudaDeviceSynchronize());
        Channel host{};
        channel.download(host);
        account_status(result, host);
    }
    result.detail = "System scope is correct but block scope is sufficient here.";
    return result;
}

Result run_grid(std::uint64_t iterations, FenceMode mode, long long timeout_cycles) {
    Result result{"global memory / two CTAs in one grid"};
    DeviceChannel channel;
    for (std::uint64_t i = 0; i < iterations; ++i) {
        channel.reset();
        interblock_message_kernel<<<2, 32>>>(
            channel.get(), static_cast<int>(i + 1), mode, timeout_cycles);
        LAB_CUDA_CHECK(cudaGetLastError());
        LAB_CUDA_CHECK(cudaDeviceSynchronize());
        Channel host{};
        channel.download(host);
        account_status(result, host);
    }
    result.detail = "No CTA co-scheduling assumption: the consumer has a timeout.";
    return result;
}

Result run_streams(std::uint64_t iterations, FenceMode mode, long long timeout_cycles) {
    Result result{"global memory / producer and consumer in two streams"};
    DeviceChannel channel;
    cudaStream_t producer_stream{};
    cudaStream_t consumer_stream{};
    LAB_CUDA_CHECK(cudaStreamCreateWithFlags(&producer_stream, cudaStreamNonBlocking));
    LAB_CUDA_CHECK(cudaStreamCreateWithFlags(&consumer_stream, cudaStreamNonBlocking));
    try {
        for (std::uint64_t i = 0; i < iterations; ++i) {
            channel.reset();
            consumer_kernel<<<1, 32, 0, consumer_stream>>>(
                channel.get(), static_cast<int>(i + 1), mode, timeout_cycles);
            LAB_CUDA_CHECK(cudaGetLastError());
            producer_kernel<<<1, 32, 0, producer_stream>>>(
                channel.get(), static_cast<int>(i + 1), mode);
            LAB_CUDA_CHECK(cudaGetLastError());
            LAB_CUDA_CHECK(cudaStreamSynchronize(producer_stream));
            LAB_CUDA_CHECK(cudaStreamSynchronize(consumer_stream));
            Channel host{};
            channel.download(host);
            account_status(result, host);
        }
    } catch (...) {
        cudaStreamDestroy(producer_stream);
        cudaStreamDestroy(consumer_stream);
        throw;
    }
    cudaStreamDestroy(producer_stream);
    cudaStreamDestroy(consumer_stream);
    result.detail = "Streams provide no mutual memory ordering; the protocol does.";
    return result;
}

Result run_host_to_device(
    std::uint64_t iterations, FenceMode mode, long long timeout_cycles) {
    Result result{"mapped pinned memory / CPU producer -> GPU consumer"};
    PinnedChannel channel;
    for (std::uint64_t i = 0; i < iterations; ++i) {
        channel.reset();
        const int sequence = static_cast<int>(i + 1);
        consumer_kernel<<<1, 32>>>(channel.device(), sequence, mode, timeout_cycles);
        LAB_CUDA_CHECK(cudaGetLastError());
        host_publish(channel.host(), sequence, mode);
        LAB_CUDA_CHECK(cudaDeviceSynchronize());
        account_status(result, *channel.host());
    }
    result.detail = "CPU uses std::atomic_thread_fence; GPU uses the selected CUDA fence.";
    return result;
}

Result run_device_to_host(
    std::uint64_t iterations, FenceMode mode, long long /*timeout_cycles*/) {
    Result result{"mapped pinned memory / GPU producer -> CPU consumer"};
    PinnedChannel channel;
    for (std::uint64_t i = 0; i < iterations; ++i) {
        channel.reset();
        const int sequence = static_cast<int>(i + 1);
        producer_kernel<<<1, 32>>>(channel.device(), sequence, mode);
        LAB_CUDA_CHECK(cudaGetLastError());
        ++result.runs;
        if (!host_wait(&channel.host()->flag, sequence)) {
            ++result.timeouts;
        } else {
            host_consumer_fence(mode);
            if (host_validate_payload(channel.host(), sequence) != 0) {
                ++result.mismatches;
            }
        }
        LAB_CUDA_CHECK(cudaDeviceSynchronize());
    }
    result.detail = "The host polls before cudaDeviceSynchronize, so completion is not the ordering mechanism.";
    return result;
}

Result run_dekker(std::uint64_t iterations, FenceMode mode, long long timeout_cycles) {
    Result result{"mapped pinned memory / bidirectional StoreLoad (Dekker)"};
    PinnedChannel channel;
    for (std::uint64_t i = 0; i < iterations; ++i) {
        channel.reset();
        device_dekker_kernel<<<1, 32>>>(channel.device(), mode, timeout_cycles);
        LAB_CUDA_CHECK(cudaGetLastError());

        host_store(&channel.host()->start, 1);
        // CPU side: W(x); fence; R(y). GPU side: W(y); fence; R(x).
        host_store(&channel.host()->x, 1);
        host_producer_fence(mode);
        const int ry = host_load(&channel.host()->y);

        ++result.runs;
        if (!host_wait(&channel.host()->done, 1)) {
            ++result.timeouts;
        } else {
            host_consumer_fence(mode);
            const int rx = host_load(&channel.host()->rx);
            channel.host()->ry = ry;
            // With both seq_cst fences, rx == ry == 0 is the forbidden outcome.
            if (rx == 0 && ry == 0) {
                ++result.mismatches;
            }
        }
        LAB_CUDA_CHECK(cudaDeviceSynchronize());
    }
    result.detail = "Counts only the forbidden both-zero outcome; one zero is valid.";
    return result;
}

Result run_peer(std::uint64_t iterations, FenceMode mode, long long timeout_cycles) {
    Result result{"peer memory / producer GPU -> consumer GPU via P2P"};
    int device_count = 0;
    LAB_CUDA_CHECK(cudaGetDeviceCount(&device_count));
    int producer = -1;
    int consumer = -1;
    for (int a = 0; a < device_count && producer < 0; ++a) {
        for (int b = 0; b < device_count; ++b) {
            if (a == b) continue;
            int can_access = 0;
            LAB_CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, a, b));
            if (can_access) {
                producer = a;
                consumer = b;
                break;
            }
        }
    }
    if (producer < 0) {
        result.skipped = true;
        result.detail = "No GPU pair with producer-to-consumer peer access was found.";
        return result;
    }

    LAB_CUDA_CHECK(cudaSetDevice(producer));
    const cudaError_t enable_status = cudaDeviceEnablePeerAccess(consumer, 0);
    if (enable_status == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    } else {
        LAB_CUDA_CHECK(enable_status);
    }

    Channel* channel = nullptr;
    LAB_CUDA_CHECK(cudaSetDevice(consumer));
    LAB_CUDA_CHECK(cudaMalloc(&channel, sizeof(Channel)));
    try {
        for (std::uint64_t i = 0; i < iterations; ++i) {
            LAB_CUDA_CHECK(cudaMemset(channel, 0, sizeof(Channel)));
            const int sequence = static_cast<int>(i + 1);
            consumer_kernel<<<1, 32>>>(channel, sequence, mode, timeout_cycles);
            LAB_CUDA_CHECK(cudaGetLastError());

            LAB_CUDA_CHECK(cudaSetDevice(producer));
            producer_kernel<<<1, 32>>>(channel, sequence, mode);
            LAB_CUDA_CHECK(cudaGetLastError());
            LAB_CUDA_CHECK(cudaDeviceSynchronize());

            LAB_CUDA_CHECK(cudaSetDevice(consumer));
            LAB_CUDA_CHECK(cudaDeviceSynchronize());
            Channel host{};
            LAB_CUDA_CHECK(cudaMemcpy(
                &host, channel, sizeof(Channel), cudaMemcpyDeviceToHost));
            account_status(result, host);
            if (i + 1 < iterations) {
                LAB_CUDA_CHECK(cudaSetDevice(consumer));
            }
        }
    } catch (...) {
        cudaSetDevice(consumer);
        cudaFree(channel);
        throw;
    }
    cudaFree(channel);
    result.detail = "Producer writes the consumer GPU's allocation remotely; system scope is required.";
    return result;
}

Result run_modern(std::uint64_t iterations, long long timeout_cycles) {
    Result result{"modern reference / cuda::atomic_ref system release-acquire"};
    DeviceChannel channel;
    for (std::uint64_t i = 0; i < iterations; ++i) {
        channel.reset();
        modern_message_kernel<<<2, 32>>>(
            channel.get(), static_cast<int>(i + 1), timeout_cycles);
        LAB_CUDA_CHECK(cudaGetLastError());
        LAB_CUDA_CHECK(cudaDeviceSynchronize());
        Channel host{};
        channel.download(host);
        account_status(result, host);
    }
    result.detail = "This case intentionally uses no explicit __threadfence_system call.";
    return result;
}

}  // namespace lab
