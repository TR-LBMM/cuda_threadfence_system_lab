// Linux CUDA-IPC companion test. Run through scripts/run_ipc.sh, which starts
// the server and client as independent processes before either initializes CUDA.
#include "kernels.cuh"
#include "lab_common.cuh"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

void send_all(int socket, const void* data, std::size_t size) {
    const char* cursor = static_cast<const char*>(data);
    while (size != 0) {
        const ssize_t sent = send(socket, cursor, size, 0);
        if (sent < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("send: ") + std::strerror(errno));
        }
        cursor += sent;
        size -= static_cast<std::size_t>(sent);
    }
}

void receive_all(int socket, void* data, std::size_t size) {
    char* cursor = static_cast<char*>(data);
    while (size != 0) {
        const ssize_t received = recv(socket, cursor, size, 0);
        if (received == 0) throw std::runtime_error("peer closed IPC socket");
        if (received < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("recv: ") + std::strerror(errno));
        }
        cursor += received;
        size -= static_cast<std::size_t>(received);
    }
}

int make_server_socket(const char* path) {
    const int socket_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (socket_fd < 0) throw std::runtime_error("socket creation failed");
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (std::strlen(path) >= sizeof(address.sun_path)) {
        close(socket_fd);
        throw std::runtime_error("IPC socket path is too long");
    }
    std::strncpy(address.sun_path, path, sizeof(address.sun_path) - 1);
    unlink(path);
    if (bind(socket_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
        listen(socket_fd, 1) != 0) {
        close(socket_fd);
        throw std::runtime_error(std::string("bind/listen: ") + std::strerror(errno));
    }
    return socket_fd;
}

int connect_client(const char* path) {
    for (int attempt = 0; attempt < 100; ++attempt) {
        const int socket_fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (socket_fd < 0) throw std::runtime_error("socket creation failed");
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        std::strncpy(address.sun_path, path, sizeof(address.sun_path) - 1);
        if (connect(socket_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0) {
            return socket_fd;
        }
        close(socket_fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    throw std::runtime_error("could not connect to IPC server");
}

int server(const char* path) {
    const int listener = make_server_socket(path);
    try {
        LAB_CUDA_CHECK(cudaSetDevice(0));
        lab::Channel* channel = nullptr;
        LAB_CUDA_CHECK(cudaMalloc(&channel, sizeof(lab::Channel)));
        LAB_CUDA_CHECK(cudaMemset(channel, 0, sizeof(lab::Channel)));
        cudaIpcMemHandle_t handle{};
        LAB_CUDA_CHECK(cudaIpcGetMemHandle(&handle, channel));

        std::cout << "[server] waiting for client" << std::endl;
        const int peer = accept(listener, nullptr, nullptr);
        if (peer < 0) throw std::runtime_error("accept failed");
        send_all(peer, &handle, sizeof(handle));

        lab::consumer_kernel<<<1, 32>>>(
            channel, 1, lab::FenceMode::kSafe, lab::kDefaultTimeoutCycles);
        LAB_CUDA_CHECK(cudaGetLastError());
        const char ready = 'R';
        send_all(peer, &ready, 1);
        LAB_CUDA_CHECK(cudaDeviceSynchronize());

        lab::Channel host{};
        LAB_CUDA_CHECK(cudaMemcpy(
            &host, channel, sizeof(lab::Channel), cudaMemcpyDeviceToHost));
        send_all(peer, &host.status, sizeof(host.status));
        std::cout << "[server] status=" << host.status << std::endl;
        close(peer);
        close(listener);
        unlink(path);
        cudaFree(channel);
        return host.status == 0 ? 0 : 2;
    } catch (...) {
        close(listener);
        unlink(path);
        throw;
    }
}

int client(const char* path) {
    const int peer = connect_client(path);
    cudaIpcMemHandle_t handle{};
    receive_all(peer, &handle, sizeof(handle));
    LAB_CUDA_CHECK(cudaSetDevice(0));
    lab::Channel* channel = nullptr;
    LAB_CUDA_CHECK(cudaIpcOpenMemHandle(
        reinterpret_cast<void**>(&channel), handle, cudaIpcMemLazyEnablePeerAccess));
    char ready = 0;
    receive_all(peer, &ready, 1);
    if (ready != 'R') throw std::runtime_error("bad IPC readiness message");

    // This process writes the allocation exported by the server process.
    lab::producer_kernel<<<1, 32>>>(channel, 1, lab::FenceMode::kSafe);
    LAB_CUDA_CHECK(cudaGetLastError());
    LAB_CUDA_CHECK(cudaDeviceSynchronize());
    int server_status = -1;
    receive_all(peer, &server_status, sizeof(server_status));
    std::cout << "[client] server_status=" << server_status << std::endl;
    LAB_CUDA_CHECK(cudaIpcCloseMemHandle(channel));
    close(peer);
    return server_status == 0 ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || (std::string(argv[1]) != "server" && std::string(argv[1]) != "client")) {
        std::cerr << "Usage: " << argv[0] << " server|client SOCKET_PATH\n";
        return 1;
    }
    try {
        return std::string(argv[1]) == "server" ? server(argv[2]) : client(argv[2]);
    } catch (const std::exception& error) {
        std::cerr << "IPC error: " << error.what() << "\n";
        return 1;
    }
}
