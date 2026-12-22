#pragma once

#include "lab_common.cuh"

namespace lab {

__global__ void shared_message_kernel(
    Channel* channel, int sequence, FenceMode mode, long long timeout_cycles);

__global__ void interblock_message_kernel(
    Channel* channel, int sequence, FenceMode mode, long long timeout_cycles);

__global__ void producer_kernel(Channel* channel, int sequence, FenceMode mode);
__global__ void consumer_kernel(
    Channel* channel, int sequence, FenceMode mode, long long timeout_cycles);

__global__ void device_dekker_kernel(
    Channel* channel, FenceMode mode, long long timeout_cycles);

// Modern reference implementation: release/acquire replaces the legacy
// volatile + explicit-fence protocol for the flag.
__global__ void modern_message_kernel(
    Channel* channel, int sequence, long long timeout_cycles);

}  // namespace lab
