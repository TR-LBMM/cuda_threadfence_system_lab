#pragma once

#include "lab_common.cuh"

namespace lab {

Result run_shared(std::uint64_t iterations, FenceMode mode, long long timeout_cycles);
Result run_grid(std::uint64_t iterations, FenceMode mode, long long timeout_cycles);
Result run_streams(std::uint64_t iterations, FenceMode mode, long long timeout_cycles);
Result run_host_to_device(std::uint64_t iterations, FenceMode mode, long long timeout_cycles);
Result run_device_to_host(std::uint64_t iterations, FenceMode mode, long long timeout_cycles);
Result run_dekker(std::uint64_t iterations, FenceMode mode, long long timeout_cycles);
Result run_peer(std::uint64_t iterations, FenceMode mode, long long timeout_cycles);
Result run_modern(std::uint64_t iterations, long long timeout_cycles);

}  // namespace lab
