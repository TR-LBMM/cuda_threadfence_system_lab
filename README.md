# CUDA `__threadfence_system()`: Complete Scenario Semantics and Litmus Test Project

This project separates two orthogonal dimensions of fences:

1. **Who observes whom**: within a warp/CTA, across CTAs, across streams, CPU↔GPU, GPU↔GPU, and across processes.
2. **Which two kinds of operations must be ordered**: StoreStore, LoadLoad, StoreLoad, and LoadStore.

Every category includes readable CUDA source code. Executable tests cover the principal participant configurations; counterexamples such as an insufficient scope, a fence missing on one side, and fencing after publication can be run parametrically. The project also includes a two-process CUDA IPC test and a modern `cuda::atomic_ref` implementation.

> Litmus stress tests can only answer whether an anomaly was observed in a particular run. They cannot prove that hardware or a protocol will always behave correctly. Zero anomalies in safe mode is not a formal proof; zero anomalies in an unsafe mode does not make that mode suitable for production.

## 1. Build and Run

### Requirements

- Linux, an NVIDIA GPU, and the NVIDIA driver.
- CUDA 12.x or 13.x is recommended, together with `nvcc` and a host compiler that supports C++17.
- The default build architecture is `sm_80`; change it for your local GPU. CUDA 13 has dropped support for some older architectures, so use a CUDA toolkit that still supports your older GPU.
- The P2P test requires two visible GPUs with peer access enabled. It explicitly prints `SKIP` when these requirements are not met.
- The IPC test uses Linux Unix domain sockets and CUDA IPC.

### Make

```bash
cd cuda_threadfence_system_lab

# C++ memory-model self-check; no CUDA/GPU required
make host-check

# Build the CUDA programs
make -j
# Or specify the architecture explicitly, for example:
make -j ARCH='-gencode arch=compute_80,code=sm_80'

# Safe protocol
./build/fence_lab --case all --mode safe --iterations 1000

# Modern release/acquire reference implementation
./build/fence_lab --case modern --iterations 100000

# Inter-process CUDA IPC
bash scripts/run_ipc.sh

# Stress tests and negative controls
bash scripts/stress.sh 100000
```

### CMake

```bash
cmake -S . -B build-cmake -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-cmake -j
./build-cmake/fence_lab --case all --mode safe --iterations 1000
FENCE_IPC_BINARY="$PWD/build-cmake/fence_ipc" bash scripts/run_ipc.sh
```

The IPC script starts the server and client as independent processes. You can also manually run `fence_ipc server SOCKET_PATH` and `fence_ipc client SOCKET_PATH` in two terminals.

## 2. What `__threadfence_system()` Actually Does

It constrains the order of memory accesses made by the **calling thread itself** before and after the fence, and makes that ordering available to observers in the system scope: other threads on the same GPU, the host CPU, and other GPUs that can access the relevant memory. It does not “pause the entire GPU” or “make all caches coherent.”

It is useful to distinguish four kinds of ordering:

| Ordering | Minimal code shape | Project location |
|---|---|---|
| StoreStore | `W(data); fence; W(flag)` | `publish_device()`, `store_store_release()` |
| LoadLoad | `R(flag); fence; R(data)` | `consume_device()`, `load_load_acquire()` |
| StoreLoad | `W(x); fence; R(y)` | `device_dekker_kernel()`, `store_load_dekker()` |
| LoadStore | `R(data); fence; W(ack)` | Completion publication in `device_dekker_kernel()`, `load_store_acknowledge()` |

It does **not** do any of the following:

- Wait for another thread, CTA, kernel, CPU, or GPU to reach a particular point.
- Make a spin wait automatically succeed; it can still time out if the other party is not running.
- Combine two accesses into one atomic transaction.
- Make an unmapped peer address accessible; `cudaDeviceEnablePeerAccess` is still required.
- Replace CTA execution synchronization with `__syncthreads()` or warp synchronization with `__syncwarp()`.
- Guarantee that kernels in different streams actually run concurrently.
- Cannot be called directly from host code; the host side must use appropriate C++/CUDA system-scope atomics or fences.
- Automatically fix ordinary C++ data races, compiler caching, or an incorrect scope.

The classic safe protocol requires cooperation from both sides:

```cuda
// Producer
volatile_store(&data, value);
__threadfence_system();       // StoreStore
volatile_store(&flag, 1);

// Consumer
while (volatile_load(&flag) == 0) { /* bounded wait */ }
__threadfence_system();       // LoadLoad
value = volatile_load(&data);
```

A fence on only one side is insufficient to express a complete publication/acquisition protocol.

## 3. Participant and Scope Coverage Matrix

| Participants | Memory / project test | Typical minimum scope for legacy fences | Is `system` required? |
|---|---|---|---|
| Same thread | Program order | No inter-thread fence | No |
| Two lanes in the same warp | Shared/global; represented by the same-CTA test | Block; correct warp synchronization is also required with independent thread scheduling | No, but allowed |
| Different warps in the same CTA | `shared` | `__threadfence_block()` | No, but allowed |
| Different CTAs in the same grid | `grid` | `__threadfence()` | No, but allowed |
| Different streams on the same GPU | `streams` | `__threadfence()`, plus a communication protocol | No, but allowed |
| Different processes on the same GPU | `ipc_demo.cu` | Usually device scope; system scope is a broader common form | Usually no |
| Different memory synchronization domains on Hopper | Documentation boundary; no default runtime case | Cross-domain ordering uses system scope as required by the official documentation | **Yes** |
| CPU→GPU | `h2d`, mapped pinned memory | CPU fence + GPU system fence | **Yes** |
| GPU→CPU | `d2h`, mapped pinned memory | GPU system fence + CPU fence | **Yes** |
| Bidirectional CPU↔GPU | `dekker`, StoreLoad | System-scope ordering on both sides | **Yes** |
| GPU→peer GPU | `peer`, remote writes to consumer GPU memory | Producer/consumer system fences | **Yes** |
| CPU↔GPU over Unified Memory | Same ordering problem as h2d/d2h | System scope; also follow concurrent managed access rules | **Yes** |

Here, “minimum scope” assumes that the observer set is actually restricted to that scope and that there are no cross-domain cumulativity requirements. A wider scope can cover a narrower one, but it may increase waiting and traffic. You should not mechanically convert every fence to system scope.

### External Devices Not Claimed as Verified Support

NICs, RDMA, NVSHMEM, GPUDirect, graphics APIs, external semaphores, and similar mechanisms are also governed by the memory-synchronization rules of their respective drivers and APIs. A single `__threadfence_system()` must not be treated as a sufficient condition for all these interoperability protocols. You must use the publication, flush, event, semaphore, or other operations prescribed by the relevant subsystem. This project therefore does not present those scenarios as covered by its tests.

## 4. Executable Tests

`--case` supports:

- `shared`: two warps in one CTA using shared memory.
- `grid`: two CTAs using device global memory.
- `streams`: producer and consumer in two non-blocking streams.
- `h2d`: the CPU writes a mapped pinned payload/flag, and the GPU polls and reads them.
- `d2h`: the GPU publishes data, and the CPU polls and reads it before `cudaDeviceSynchronize()`.
- `dekker`: bidirectional CPU/GPU StoreLoad; only `rx == ry == 0` is counted as a forbidden outcome.
- `modern`: release/acquire using `cuda::atomic_ref<int, cuda::thread_scope_system>`.
- `peer`: the producer GPU writes directly to an allocation on the consumer GPU.
- `all`: runs all the above tests sequentially; P2P is skipped when its requirements are not met. IPC is run by a separate script.

Each test resets memory at the start of every iteration. Synchronization is used only to clean up the previous iteration, check launch errors, and retrieve results—not as part of the communication protocol itself. The `d2h` test deliberately reads before device completion so that implicit kernel-completion synchronization cannot mask the behavior being tested.

Device waits use a `clock64()` timeout, while host waits use a steady-clock timeout. A timeout means that communication did not complete in that iteration; it is not the same as observing reordering. A timeout in a safe test causes the program to return failure.

## 5. Negative Controls

```bash
./build/fence_lab --case grid --mode none
./build/fence_lab --case grid --mode producer-only
./build/fence_lab --case grid --mode consumer-only
./build/fence_lab --case grid --mode late-flag

# Incorrectly use device scope in CPU/GPU scenarios that require system scope
./build/fence_lab --case h2d  --mode device-only --iterations 100000
./build/fence_lab --case d2h  --mode device-only --iterations 100000
./build/fence_lab --case peer --mode device-only --iterations 100000

# Remove fences from bidirectional StoreLoad
./build/fence_lab --case dekker --mode none --iterations 100000
```

| Mode | Meaning |
|---|---|
| `safe` | Both producer and consumer use system fences |
| `none` | No fence |
| `producer-only` | Missing consumer fence |
| `consumer-only` | Missing producer fence |
| `device-only` | Both device participants use device fences; the host side retains its CPU fence |
| `block-only` | Both device participants use block fences; the host side retains its CPU fence |
| `late-flag` | The producer writes the flag before executing the fence, so publication is incorrectly ordered |

Every participant in `dekker` is both a producer and a consumer, so the one-directional `producer-only`, `consumer-only`, and `late-flag` modes have no consistent meaning for that test. The program rejects these combinations when the test is run directly and explicitly skips them under `--case all`. Use `none`, `device-only`, or `block-only` for Dekker negative controls.

A negative control commonly reports `mismatch_iterations=0`: the reordering window, caches, compiler, architecture, and timing all affect whether a violation is reproduced. This result cannot be used to infer that the protocol is correct.

## 6. Modern Production Style

The project retains `volatile + fence` because its teaching goal is to expose legacy CUDA fence protocols directly. New code should generally represent the flag as an atomic with an explicit scope and use release/acquire operations:

```cuda
cuda::atomic_ref<int, cuda::thread_scope_system> flag(channel->flag);

// Producer
channel->data[0] = value;
flag.store(1, cuda::memory_order_release);

// Consumer
while (flag.load(cuda::memory_order_acquire) == 0) { /* bounded wait */ }
value = channel->data[0];
```

A release store provides the ordering required before publication, while an acquire load provides the ordering required after acquisition. The `modern` kernel is a complete executable version. `volatile` primarily constrains how the implementation accesses an object; it is not equivalent to atomicity or release/acquire semantics. Nor should the host/device `volatile` experiments be interpreted as general ISO C++ examples of data-race-free code.

Fences remain useful when a group of operations must be explicitly ordered, when maintaining legacy code, or when implementing specific low-level protocols. However, observer scope, the two-sided protocol, and atomic publication must be designed together.

## 7. Source Index

```text
include/lab_common.cuh          Fence modes, publication/consumption primitives, timeouts, and result types
include/ordering_patterns.cuh   Minimal standalone code for all four orderings
include/kernels.cuh             CUDA kernel declarations
src/kernels.cu                 CTA/grid, bidirectional Dekker, and modern atomic kernels
src/scenarios.cu               Executable drivers for pinned memory, streams, P2P, and more
src/main.cu                    CLI, result evaluation, and environment information
src/ipc_demo.cu                CUDA IPC test between two independent processes
host/host_model.cpp            C++ memory-model self-check with no CUDA dependency
scripts/run_ipc.sh             Starts independent server/client processes
scripts/stress.sh              Safe stress tests and negative controls
```

## 8. Validation Boundaries

- `make host-check` validates the CPU self-check; it does not validate NVIDIA code generation or hardware behavior.
- CUDA runtime results depend on the GPU model, driver, CUDA version, P2P topology, and scheduling.
- Before delivery, both the Make and CMake paths were compiled, assembled, and linked for `sm_80` using CUDA 13.0.88. Both `fence_lab` and `fence_ipc` built successfully. The CPU self-check and CMake tests also passed.
- PTX inspection confirmed that the legacy path retains `membar.sys`, while the modern path generates `st.release.sys`/`ld.acquire.sys`; the critical ordering operations were not optimized away.
- The delivery environment has no NVIDIA GPU, so no CUDA runtime litmus results were obtained. Successful compilation and the CPU self-check are not substitutes for validation on the target GPU.
- On the target machine, run `safe` first and then the negative controls. Supplement these tests with `compute-sanitizer --tool racecheck` (suitable for shared-memory checks) and other applicable CUDA tools. `racecheck` cannot prove that a system-scope protocol is correct.

## References

- [CUDA C++ Programming Guide: Memory Fence Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-fence-functions)
- [CUDA C++ Programming Guide: Memory Consistency Domain](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-consistency-domain)
- [CUDA C++ Programming Guide: Memory Synchronization Domains](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-synchronization-domains)
- [libcu++: cuda::atomic_ref](https://nvidia.github.io/cccl/libcudacxx/extended_api/synchronization_primitives/atomic_ref.html)
- [CUDA Runtime API: Peer Device Memory Access](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__PEER.html)
