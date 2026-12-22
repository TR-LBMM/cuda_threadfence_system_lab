#include "kernels.cuh"
#include "scenarios.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage(const char* program) {
    std::cout
        << "Usage: " << program << " [options]\n"
        << "  --case NAME          all (default), shared, grid, streams, h2d, d2h,\n"
        << "                       dekker, peer, modern, list\n"
        << "  --iterations N       repetitions per case (default: 1000)\n"
        << "  --mode MODE          safe (default), none, producer-only, consumer-only,\n"
        << "                       device-only, block-only, late-flag\n"
        << "  --timeout-cycles N   device spin timeout (default: 2000000000)\n"
        << "  --help\n\n"
        << "Unsafe modes are negative controls. Observed violations are data, not a\n"
        << "guarantee that a particular GPU will fail. Run IPC separately with scripts/run_ipc.sh.\n";
}

lab::FenceMode parse_mode(const std::string& value) {
    using lab::FenceMode;
    if (value == "safe") return FenceMode::kSafe;
    if (value == "none") return FenceMode::kNone;
    if (value == "producer-only") return FenceMode::kProducerOnly;
    if (value == "consumer-only") return FenceMode::kConsumerOnly;
    if (value == "device-only") return FenceMode::kDeviceOnly;
    if (value == "block-only") return FenceMode::kBlockOnly;
    if (value == "late-flag") return FenceMode::kLateFlag;
    throw std::invalid_argument("unknown mode: " + value);
}

void print_result(const lab::Result& result) {
    std::cout << "\n[" << result.name << "]\n";
    if (result.skipped) {
        std::cout << "  SKIP: " << result.detail << "\n";
        return;
    }
    std::cout << "  runs=" << result.runs
              << "  mismatch_iterations=" << result.mismatches
              << "  timeouts=" << result.timeouts << "\n"
              << "  " << result.detail << "\n";
}

void print_environment() {
    int runtime_version = 0;
    int driver_version = 0;
    int device_count = 0;
    LAB_CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
    LAB_CUDA_CHECK(cudaDriverGetVersion(&driver_version));
    LAB_CUDA_CHECK(cudaGetDeviceCount(&device_count));
    std::cout << "CUDA runtime=" << runtime_version
              << "  driver=" << driver_version
              << "  visible_devices=" << device_count << "\n";
    for (int i = 0; i < device_count; ++i) {
        cudaDeviceProp property{};
        LAB_CUDA_CHECK(cudaGetDeviceProperties(&property, i));
        std::cout << "  [" << i << "] " << property.name
                  << "  sm_" << property.major << property.minor << "\n";
    }
    if (device_count == 0) {
        throw std::runtime_error("no visible CUDA device");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string selected_case = "all";
        std::uint64_t iterations = 1000;
        long long timeout_cycles = lab::kDefaultTimeoutCycles;
        lab::FenceMode mode = lab::FenceMode::kSafe;

        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value after " + argument);
                return argv[++i];
            };
            if (argument == "--case") selected_case = next();
            else if (argument == "--iterations") iterations = std::stoull(next());
            else if (argument == "--mode") mode = parse_mode(next());
            else if (argument == "--timeout-cycles") timeout_cycles = std::stoll(next());
            else if (argument == "--help") { usage(argv[0]); return 0; }
            else throw std::invalid_argument("unknown option: " + argument);
        }
        if (selected_case == "list") { usage(argv[0]); return 0; }
        if (iterations == 0 || iterations > 2000000000ULL || timeout_cycles <= 0) {
            throw std::invalid_argument("iterations or timeout is out of range");
        }
        if (selected_case == "dekker" &&
            (mode == lab::FenceMode::kProducerOnly ||
             mode == lab::FenceMode::kConsumerOnly ||
             mode == lab::FenceMode::kLateFlag)) {
            throw std::invalid_argument(
                "dekker is bidirectional; use safe, none, device-only, or block-only");
        }

        std::vector<std::string> cases;
        if (selected_case == "all") {
            cases = {"shared", "grid", "streams", "h2d", "d2h", "dekker", "modern", "peer"};
        } else {
            cases = {selected_case};
        }

        print_environment();
        std::cout << "mode=" << lab::mode_name(mode)
                  << "  iterations=" << iterations
                  << "  timeout_cycles=" << timeout_cycles << "\n";

        bool correct_mode_failed = false;
        for (const std::string& name : cases) {
            if (name == "dekker" &&
                (mode == lab::FenceMode::kProducerOnly ||
                 mode == lab::FenceMode::kConsumerOnly ||
                 mode == lab::FenceMode::kLateFlag)) {
                lab::Result skipped;
                skipped.name = "mapped pinned memory / bidirectional StoreLoad (Dekker)";
                skipped.skipped = true;
                skipped.detail = "One-directional producer/consumer modes do not describe a bidirectional Dekker test.";
                print_result(skipped);
                continue;
            }
            lab::Result result;
            if (name == "shared") result = lab::run_shared(iterations, mode, timeout_cycles);
            else if (name == "grid") result = lab::run_grid(iterations, mode, timeout_cycles);
            else if (name == "streams") result = lab::run_streams(iterations, mode, timeout_cycles);
            else if (name == "h2d") result = lab::run_host_to_device(iterations, mode, timeout_cycles);
            else if (name == "d2h") result = lab::run_device_to_host(iterations, mode, timeout_cycles);
            else if (name == "dekker") result = lab::run_dekker(iterations, mode, timeout_cycles);
            else if (name == "peer") result = lab::run_peer(iterations, mode, timeout_cycles);
            else if (name == "modern") result = lab::run_modern(iterations, timeout_cycles);
            else throw std::invalid_argument("unknown case: " + name);

            print_result(result);
            if (!result.skipped && result.timeouts != 0) correct_mode_failed = true;
            if (!result.skipped && result.mismatches != 0 &&
                (mode == lab::FenceMode::kSafe || name == "modern")) {
                correct_mode_failed = true;
            }
        }

        if (mode != lab::FenceMode::kSafe) {
            std::cout << "\nNegative-control run complete: zero observed violations does NOT validate the unsafe protocol.\n";
        }
        if (correct_mode_failed) {
            std::cerr << "\nFAIL: a safe case reported a mismatch or a case timed out.\n";
            return 2;
        }
        std::cout << "\nPASS (litmus sense): no safe-case violation or timeout was observed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
