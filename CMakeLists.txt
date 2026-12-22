cmake_minimum_required(VERSION 3.18)
project(cuda_threadfence_system_lab LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Override with, for example, -DCMAKE_CUDA_ARCHITECTURES=70 or 90.
    set(CMAKE_CUDA_ARCHITECTURES 80)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(fence_kernels STATIC src/kernels.cu)
target_include_directories(fence_kernels PUBLIC include)
set_target_properties(fence_kernels PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(fence_lab src/main.cu src/scenarios.cu)
target_link_libraries(fence_lab PRIVATE fence_kernels)
target_include_directories(fence_lab PRIVATE include)

if(UNIX)
    add_executable(fence_ipc src/ipc_demo.cu)
    target_link_libraries(fence_ipc PRIVATE fence_kernels)
    target_include_directories(fence_ipc PRIVATE include)
endif()

find_package(Threads REQUIRED)
add_executable(host_model host/host_model.cpp)
target_link_libraries(host_model PRIVATE Threads::Threads)

enable_testing()
add_test(NAME host_model COMMAND host_model 1000)
