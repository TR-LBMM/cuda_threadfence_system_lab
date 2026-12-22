NVCC ?= nvcc
CXX ?= g++
BUILD_DIR ?= build
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Werror
ARCH ?= -gencode arch=compute_80,code=sm_80
INCLUDES := -Iinclude
CUDA_SOURCES := src/main.cu src/scenarios.cu src/kernels.cu
IPC_SOURCES := src/ipc_demo.cu src/kernels.cu

.PHONY: all clean host-check run stress ipc

all: $(BUILD_DIR)/fence_lab $(BUILD_DIR)/fence_ipc

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/fence_lab: $(CUDA_SOURCES) include/lab_common.cuh include/kernels.cuh include/scenarios.cuh include/ordering_patterns.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(ARCH) $(INCLUDES) $(CUDA_SOURCES) -o $@

$(BUILD_DIR)/fence_ipc: $(IPC_SOURCES) include/lab_common.cuh include/kernels.cuh include/ordering_patterns.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(ARCH) $(INCLUDES) $(IPC_SOURCES) -o $@

$(BUILD_DIR)/host_model: host/host_model.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

host-check: $(BUILD_DIR)/host_model
	$(BUILD_DIR)/host_model 1000

run: $(BUILD_DIR)/fence_lab
	$(BUILD_DIR)/fence_lab --case all --iterations 1000 --mode safe

stress: $(BUILD_DIR)/fence_lab
	$(BUILD_DIR)/fence_lab --case all --iterations 100000 --mode safe

ipc: $(BUILD_DIR)/fence_ipc
	bash ./scripts/run_ipc.sh

clean:
	rm -rf $(BUILD_DIR)
