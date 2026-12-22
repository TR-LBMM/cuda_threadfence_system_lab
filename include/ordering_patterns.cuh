#pragma once

#include "lab_common.cuh"

// Minimal, independently readable versions of all four pairwise orderings.
// Every function orders only the calling thread; another thread must execute
// the matching protocol. The volatile accesses are legacy CUDA litmus syntax.
namespace lab::ordering {

__device__ inline void store_store_release(int* payload, int* flag, int value) {
    device_store(payload, value);       // W(payload)
    __threadfence_system();             // W before W
    device_store(flag, 1);              // W(flag)
}

__device__ inline int load_load_acquire(const int* flag, const int* payload) {
    while (device_load(flag) == 0) {    // R(flag)
    }
    __threadfence_system();             // R before R
    return device_load(payload);        // R(payload)
}

__device__ inline int store_load_dekker(int* own_flag, const int* peer_flag) {
    device_store(own_flag, 1);          // W(own)
    __threadfence_system();             // W before R
    return device_load(peer_flag);      // R(peer)
}

__device__ inline int load_store_acknowledge(const int* payload, int* acknowledgement) {
    const int value = device_load(payload);  // R(payload)
    __threadfence_system();                  // R before W
    device_store(acknowledgement, 1);        // W(ack); peer may now reuse payload
    return value;
}

}  // namespace lab::ordering
