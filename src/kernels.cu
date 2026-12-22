#include "kernels.cuh"
#include "ordering_patterns.cuh"

#include <cuda/atomic>

namespace lab {

__global__ void shared_message_kernel(
    Channel* channel, int sequence, FenceMode mode, long long timeout_cycles) {
    __shared__ Channel shared_channel;
    if (threadIdx.x == 0) {
        shared_channel.flag = 0;
        shared_channel.status = 0;
    }
    __syncthreads();

    // Producer and consumer are in different warps. __threadfence_system is
    // valid here but intentionally stronger than necessary; block scope suffices.
    if (threadIdx.x == 0) {
        publish_device(&shared_channel, sequence, mode);
    } else if (threadIdx.x == 32) {
        consume_device(&shared_channel, sequence, mode, timeout_cycles);
        channel->status = shared_channel.status;
        for (int i = 0; i < kPayloadWords; ++i) {
            channel->observed[i] = shared_channel.observed[i];
        }
    }
}

__global__ void interblock_message_kernel(
    Channel* channel, int sequence, FenceMode mode, long long timeout_cycles) {
    if (threadIdx.x != 0) {
        return;
    }
    if (blockIdx.x == 0) {
        publish_device(channel, sequence, mode);
    } else if (blockIdx.x == 1) {
        consume_device(channel, sequence, mode, timeout_cycles);
    }
}

__global__ void producer_kernel(Channel* channel, int sequence, FenceMode mode) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        publish_device(channel, sequence, mode);
    }
}

__global__ void consumer_kernel(
    Channel* channel, int sequence, FenceMode mode, long long timeout_cycles) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        consume_device(channel, sequence, mode, timeout_cycles);
    }
}

__global__ void device_dekker_kernel(
    Channel* channel, FenceMode mode, long long timeout_cycles) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    if (!wait_flag_device(&channel->start, 1, timeout_cycles)) {
        channel->done = -2;
        return;
    }

    // StoreLoad litmus, GPU side: W(y); fence; R(x).
    device_store(&channel->y, 1);
    producer_fence(mode);
    channel->rx = device_load(&channel->x);

    // LoadStore: do not let the preceding read move after completion publication.
    if (mode == FenceMode::kSafe || mode == FenceMode::kProducerOnly) {
        __threadfence_system();
    } else if (mode == FenceMode::kDeviceOnly) {
        __threadfence();
    } else if (mode == FenceMode::kBlockOnly) {
        __threadfence_block();
    }
    device_store(&channel->done, 1);
}

__global__ void modern_message_kernel(
    Channel* channel, int sequence, long long timeout_cycles) {
    if (threadIdx.x != 0) {
        return;
    }

    cuda::atomic_ref<int, cuda::thread_scope_system> flag(channel->flag);
    if (blockIdx.x == 0) {
        for (int i = 0; i < kPayloadWords; ++i) {
            channel->data[i] = expected_word(sequence, i);
        }
        // One release store subsumes the producer's separate StoreStore fence
        // and relaxed flag publication.
        flag.store(sequence, cuda::memory_order_release);
    } else if (blockIdx.x == 1) {
        const long long begin = clock64();
        while (flag.load(cuda::memory_order_acquire) != sequence) {
            if (static_cast<long long>(clock64() - begin) > timeout_cycles) {
                channel->status = -2;
                return;
            }
        }
        // The acquire load subsumes the consumer's separate LoadLoad fence.
        int mismatches = 0;
        for (int i = 0; i < kPayloadWords; ++i) {
            const int value = channel->data[i];
            channel->observed[i] = value;
            mismatches += value != expected_word(sequence, i) ? 1 : 0;
        }
        channel->status = mismatches;
    }
}

}  // namespace lab
