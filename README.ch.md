# CUDA `__threadfence_system()` 全情景语义与 Litmus 工程

这个工程把 fence 的两个正交维度拆开：

1. **谁观察谁**：warp／CTA、跨 CTA、跨 stream、CPU↔GPU、GPU↔GPU、跨进程。
2. **哪两类操作需要排序**：StoreStore、LoadLoad、StoreLoad、LoadStore。

每类都有可读的 CUDA 源码。主要参与者都有可执行测试；错误范围、缺一侧 fence、发布后再 fence 等反例可以参数化运行。另有 CUDA IPC 双进程测试和 `cuda::atomic_ref` 现代写法。

> Litmus 压力测试只能回答“这次是否观察到异常”，不能证明硬件或协议永远正确。安全模式零异常不是形式化证明；不安全模式零异常也不表示它可以用于生产。

## 1. 构建与运行

### 环境

- Linux；NVIDIA GPU 与驱动。
- 推荐 CUDA 12.x 或 13.x、`nvcc` 和支持 C++17 的主机编译器。
- 默认构建架构为 `sm_80`，请按本机 GPU 修改；CUDA 13 已取消对部分旧架构的支持，旧 GPU 请选用仍支持它的 CUDA 工具链。
- P2P 用例要求两个可见 GPU 且允许 peer access；不满足时明确输出 `SKIP`。
- IPC 用例使用 Linux Unix domain socket 与 CUDA IPC。

### Make

```bash
cd cuda_threadfence_system_lab

# 不需要 CUDA/GPU 的 C++ 内存模型自检
make host-check

# 构建 CUDA 程序
make -j
# 或显式指定架构，例如：
make -j ARCH='-gencode arch=compute_80,code=sm_80'

# 安全协议
./build/fence_lab --case all --mode safe --iterations 1000

# 现代 release/acquire 参考实现
./build/fence_lab --case modern --iterations 100000

# 跨进程 CUDA IPC
bash scripts/run_ipc.sh

# 压力测试及负面对照
bash scripts/stress.sh 100000
```

### CMake

```bash
cmake -S . -B build-cmake -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-cmake -j
./build-cmake/fence_lab --case all --mode safe --iterations 1000
FENCE_IPC_BINARY="$PWD/build-cmake/fence_ipc" bash scripts/run_ipc.sh
```

IPC 脚本会分别启动独立 server/client；也可在两个终端手动运行 `fence_ipc server SOCKET_PATH` 与 `fence_ipc client SOCKET_PATH`。

## 2. `__threadfence_system()` 到底做什么

它约束的是**调用线程自己**在 fence 前后的内存访问顺序，并把该顺序提供给系统域观察者：本 GPU 的其他线程、主机 CPU 以及可访问相应内存的其他 GPU。它不是“暂停整个 GPU”，也不是“把所有缓存变成一致”。

按四类操作理解：

| 排序 | 最小代码形态 | 工程位置 |
|---|---|---|
| StoreStore | `W(data); fence; W(flag)` | `publish_device()`、`store_store_release()` |
| LoadLoad | `R(flag); fence; R(data)` | `consume_device()`、`load_load_acquire()` |
| StoreLoad | `W(x); fence; R(y)` | `device_dekker_kernel()`、`store_load_dekker()` |
| LoadStore | `R(data); fence; W(ack)` | `device_dekker_kernel()` 完成发布、`load_store_acknowledge()` |

它**不做**以下事情：

- 不等待另一个线程、CTA、kernel、CPU 或 GPU 到达某点。
- 不让自旋等待自动成功；对方未运行时仍可能超时。
- 不把两次访问合并成一次原子事务。
- 不让未映射的 peer 地址变得可访问；仍需 `cudaDeviceEnablePeerAccess`。
- 不替代 `__syncthreads()` 的 CTA 执行汇合，也不替代 `__syncwarp()` 的 warp 汇合。
- 不保证不同 stream 的 kernel 真正并发。
- 不能直接在 host 代码调用；host 侧应使用合适的 C++/CUDA 系统域原子或 fence。
- 不自动解决普通 C++ 数据竞争、编译器缓存或错误 scope 问题。

最经典的安全协议必须两侧配合：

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

只在一侧放 fence，不足以表达完整的发布／获取协议。

## 3. 参与者与 scope 全覆盖矩阵

| 参与者 | 内存／工程用例 | 旧式 fence 的通常最小范围 | `system` 是否必需 |
|---|---|---|---|
| 同一线程 | 程序顺序 | 无跨线程 fence | 否 |
| 同 warp 两 lane | shared/global；由同 CTA 用例代表 | block；独立调度时还需正确 warp 同步 | 否，但可用 |
| 同 CTA 不同 warp | `shared` | `__threadfence_block()` | 否，但可用 |
| 同 grid 不同 CTA | `grid` | `__threadfence()` | 否，但可用 |
| 同 GPU 不同 stream | `streams` | `__threadfence()`，另需通信协议 | 否，但可用 |
| 同 GPU 不同进程 | `ipc_demo.cu` | 通常为 device scope；system 是更宽的公共写法 | 通常否 |
| Hopper 不同 memory synchronization domain | 文档边界，无默认运行项 | 跨 domain 排序按官方要求使用 system scope | **是** |
| CPU→GPU | `h2d`，mapped pinned memory | CPU fence + GPU system fence | **是** |
| GPU→CPU | `d2h`，mapped pinned memory | GPU system fence + CPU fence | **是** |
| CPU↔GPU 双向 | `dekker`，StoreLoad | 两侧系统域排序 | **是** |
| GPU→peer GPU | `peer`，远程写 consumer GPU 内存 | producer/consumer system fence | **是** |
| Unified Memory 上的 CPU↔GPU | 与 h2d/d2h 同一排序问题 | system；另遵守 concurrent managed access 规则 | **是** |

这里“最小范围”假定 observer 集合确实被限制在对应范围，并且没有跨域累积性要求。更宽的 scope 可以覆盖更小范围，但可能增加等待和流量，不能机械地把所有 fence 都写成 system。

### 不纳入“已验证支持”的外部设备

NIC、RDMA、NVSHMEM、GPUDirect、图形 API、外部 semaphore 等还受各自驱动和 API 的内存同步规则约束。不能把一条 `__threadfence_system()` 当成所有这些互操作协议的充分条件；必须使用相应子系统规定的发布、flush、event 或 semaphore 操作。因此工程不会把这些场景伪装成已由本测试覆盖。

## 4. 可执行用例

`--case` 支持：

- `shared`：一个 CTA 中两个 warp，shared memory。
- `grid`：两个 CTA，device global memory。
- `streams`：producer/consumer 分别位于两个非阻塞 stream。
- `h2d`：CPU 写 mapped pinned payload/flag，GPU 轮询并读取。
- `d2h`：GPU 发布，CPU 在 `cudaDeviceSynchronize()` 之前轮询并读取。
- `dekker`：CPU/GPU 双向 StoreLoad；只把 `rx == ry == 0` 计为禁止结果。
- `modern`：`cuda::atomic_ref<int, cuda::thread_scope_system>` 的 release/acquire 写法。
- `peer`：producer GPU 直接写 consumer GPU 的分配。
- `all`：依次运行以上用例；P2P 不满足条件时跳过。IPC 由独立脚本运行。

每个测试在每轮开始时重置内存；同步仅用于上一轮清理、启动错误检查和结果回收，而不是通信协议本身。`d2h` 特意在 device completion 之前读取，避免 kernel-completion 隐式同步掩盖现象。

设备等待使用 `clock64()` 超时，主机等待使用 steady clock 超时。超时表示本轮没有完成通信，不等同于观察到乱序；安全用例出现超时会使程序返回失败。

## 5. 负面对照

```bash
./build/fence_lab --case grid --mode none
./build/fence_lab --case grid --mode producer-only
./build/fence_lab --case grid --mode consumer-only
./build/fence_lab --case grid --mode late-flag

# 真正需要 system scope 的 CPU/GPU 场景错误使用 device scope
./build/fence_lab --case h2d  --mode device-only --iterations 100000
./build/fence_lab --case d2h  --mode device-only --iterations 100000
./build/fence_lab --case peer --mode device-only --iterations 100000

# 双向 StoreLoad 去掉 fence
./build/fence_lab --case dekker --mode none --iterations 100000
```

| mode | 含义 |
|---|---|
| `safe` | producer/consumer 都使用 system fence |
| `none` | 无 fence |
| `producer-only` | 缺 consumer fence |
| `consumer-only` | 缺 producer fence |
| `device-only` | 两侧使用 device fence；host 一侧保留 CPU fence |
| `block-only` | 两侧使用 block fence；host 一侧保留 CPU fence |
| `late-flag` | producer 先写 flag，再执行 fence，发布顺序错误 |

`dekker` 的每个参与者同时是 producer 和 consumer，因此单向的 `producer-only`、`consumer-only`、`late-flag` 对它没有一致含义；程序会拒绝单独运行这些组合，在 `--case all` 中则明确跳过。Dekker 负面对照请使用 `none`、`device-only` 或 `block-only`。

负面对照返回的 `mismatch_iterations=0` 很常见：乱序窗口、缓存、编译器、架构、时序都会影响是否复现。不能据此反推协议正确。

## 6. 现代生产写法

工程保留 `volatile + fence`，是因为教学目标是直接观察旧式 CUDA fence 协议。新代码通常应优先把 flag 写成具有明确 scope 的原子，并使用 release/acquire：

```cuda
cuda::atomic_ref<int, cuda::thread_scope_system> flag(channel->flag);

// Producer
channel->data[0] = value;
flag.store(1, cuda::memory_order_release);

// Consumer
while (flag.load(cuda::memory_order_acquire) == 0) { /* bounded wait */ }
value = channel->data[0];
```

release store 包含发布前所需排序，acquire load 包含获取后所需排序。`modern` 内核是完整可执行版本。`volatile` 主要约束实现对对象的访问方式，并不等价于原子性或 release/acquire；host/device 的 `volatile` 实验代码也不应被解读为通用 ISO C++ 无数据竞争范例。

fence 仍适用于需要显式排序一组操作、维护旧代码或实现特定底层协议的场景，但必须把 observer scope、两侧协议和原子发布一起设计。

## 7. 源码索引

```text
include/lab_common.cuh          fence 模式、发布/消费原语、超时与结果结构
include/ordering_patterns.cuh   四种排序的最小独立代码
include/kernels.cuh             CUDA 内核声明
src/kernels.cu                 CTA/grid/双向 Dekker/现代原子内核
src/scenarios.cu               pinned memory、stream、P2P 等可执行驱动
src/main.cu                    CLI、结果判定与环境信息
src/ipc_demo.cu                两个独立进程之间的 CUDA IPC 测试
host/host_model.cpp            无 CUDA 依赖的 C++ 内存模型自检
scripts/run_ipc.sh             启动独立 server/client
scripts/stress.sh              安全压力与负面对照
```

## 8. 验证边界

- `make host-check` 验证 CPU 自检，不验证 NVIDIA 代码生成或硬件行为。
- CUDA 运行结果与 GPU 型号、驱动、CUDA 版本、P2P 拓扑和调度有关。
- 交付前已使用 CUDA 13.0.88 对 Make 与 CMake 两套入口做 `sm_80` 编译、汇编及链接验证，`fence_lab` 和 `fence_ipc` 均构建成功；CPU 自检与 CMake 测试也已通过。
- PTX 检查确认旧式路径保留 `membar.sys`，现代路径生成 `st.release.sys`／`ld.acquire.sys`，关键排序未被优化掉。
- 当前交付环境没有 NVIDIA GPU，因此没有取得 CUDA 运行时 litmus 结果；编译通过和 CPU 自检都不能替代目标 GPU 验证。
- 建议在目标机器先运行 `safe`，再运行负面对照，并使用 `compute-sanitizer --tool racecheck`（适合 shared-memory 检查）及其他适用的 CUDA 工具做补充验证。`racecheck` 并不能证明 system-scope 协议正确。

## 参考资料

- [CUDA C++ Programming Guide：Memory Fence Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-fence-functions)
- [CUDA C++ Programming Guide：Memory Consistency Domain](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-consistency-domain)
- [CUDA C++ Programming Guide：Memory Synchronization Domains](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-synchronization-domains)
- [libcu++：cuda::atomic_ref](https://nvidia.github.io/cccl/libcudacxx/extended_api/synchronization_primitives/atomic_ref.html)
- [CUDA Runtime API：Peer Device Memory Access](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__PEER.html)
