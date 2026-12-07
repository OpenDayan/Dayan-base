#include "dayan_host_tests.h"
#include "npu_runtime.h"

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fnmatch.h>
#include <string>
#include <vector>

#define DEMO(name) int dayan_host_test_##name##_main(int, char **)
DEMO(print_demo);
DEMO(add_fp32_macro);
DEMO(add_fp32_vec);
DEMO(task_grid_probe);
DEMO(context_thread_probe);
DEMO(tensor_interrupt_probe);
DEMO(matmul_bf16_1c);
DEMO(flash_attention);
DEMO(launch_latency);
#undef DEMO

extern "C" {
int dayan_host_test_run_consecutive(const char *socket_path, unsigned launch_count,
                                    uint32_t timeout_ms);
int dayan_host_test_run_smoke(const dayan_host_test_options_t *options,
                             const char *socket_path);
void dayan_host_test_begin(const char *socket_path, uint32_t timeout_ms);
void dayan_host_test_end(void);
void dayan_host_test_capture_output(npu_runtime_output_fn, void *);
}

namespace {
using Entry = int (*)(int, char **);
struct Test {
    const char *name;
    Entry entry;
    std::vector<const char *> arguments;
};

const Test tests[] = {
#if DAYAN_HOST_TEST_SMOKE
    {"runtime_smoke", nullptr, {}},
#endif
    {"consecutive_launches_4", nullptr, {}},
    {"consecutive_launches_16", nullptr, {}},
    {"print_demo", dayan_host_test_print_demo_main, {}},
    {"task_grid_probe", dayan_host_test_task_grid_probe_main, {}},
    {"context_thread_probe", dayan_host_test_context_thread_probe_main, {}},
    {"tensor_interrupt_probe", dayan_host_test_tensor_interrupt_probe_main, {}},
    {"add_fp32_macro", dayan_host_test_add_fp32_macro_main, {}},
    {"add_fp32_vec", dayan_host_test_add_fp32_vec_main, {}},
    {"matmul_bf16_1c", dayan_host_test_matmul_bf16_1c_main, {"16", "16", "32"}},
    {"matmul_bf16_1c_tail", dayan_host_test_matmul_bf16_1c_main, {"17", "32", "65", "2"}},
    {"flash_attention_fp16_prefill", dayan_host_test_flash_attention_main,
        {"--cores", "1", "--q-len", "3", "--kv-len", "17", "--head-dim", "64",
         "--q-heads", "2", "--kv-heads", "1", "--causal", "--padded"}},
    {"flash_attention_bf16_prefill", dayan_host_test_flash_attention_main,
        {"--cores", "1", "--bf16", "--q-len", "3", "--kv-len", "17", "--head-dim", "64",
         "--q-heads", "2", "--kv-heads", "1", "--causal", "--padded"}},
    {"flash_attention_fp16_decode", dayan_host_test_flash_attention_main,
        {"--cores", "1", "--q-len", "1", "--kv-len", "17", "--head-dim", "64",
         "--q-heads", "2", "--kv-heads", "1"}},
    {"flash_attention_bf16_decode", dayan_host_test_flash_attention_main,
        {"--cores", "1", "--bf16", "--q-len", "1", "--kv-len", "17", "--head-dim", "64",
         "--q-heads", "2", "--kv-heads", "1"}},
    {"launch_latency", dayan_host_test_launch_latency_main, {"1", "1"}},
};

std::vector<std::string> patterns() {
    const char *filter = std::getenv("SIM_DAYAN_TESTS");
    if (!filter)
        return {"*"};
    std::vector<std::string> result;
    const std::string value(filter);
    size_t start = 0;
    do {
        const size_t end = value.find(',', start);
        result.push_back(value.substr(start, end - start));
        if (end == std::string::npos)
            break;
        start = end + 1;
    } while (true);
    return result;
}

void capture_print(void *context, uint32_t, uint32_t, uint32_t,
                   const void *data, size_t size, uint32_t) {
    static_cast<std::string *>(context)->append(static_cast<const char *>(data), size);
    std::fwrite(data, 1, size, stdout);
    std::fflush(stdout);
}

// Verify the entire output, including all 64 distinct tasks and seven RV64
// arguments. Successful kernel completion alone does not verify printf delivery.
bool valid_print(const std::string &output) {
    std::array<bool, 64> seen{};
    size_t start = 0;
    unsigned count = 0;
    while (start < output.size()) {
        const size_t end = output.find('\n', start);
        if (end == std::string::npos)
            return false;
        const std::string line = output.substr(start, end + 1 - start);
        unsigned x, y, z, dx, dy, dz, mode;
        unsigned long long a[7];
        int consumed = 0;
        if (std::sscanf(line.c_str(), "[device] grid_id=(%u,%u,%u) grid_dim=(%u,%u,%u) mode=%u "
                        "args=[%llu,%llu,%llu,%llu,%llu,%llu,%llu]\n%n",
                        &x, &y, &z, &dx, &dy, &dz, &mode,
                        &a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &consumed) != 14 ||
            consumed != static_cast<int>(line.size()) || x >= 4 || y >= 4 || z >= 4 ||
            dx != 4 || dy != 4 || dz != 4 || mode != 1)
            return false;
        const unsigned index = x + 4 * (y + 4 * z);
        if (seen[index])
            return false;
        seen[index] = true;
        for (unsigned i = 0; i < 7; ++i)
            if (a[i] != 11ULL * (i + 1))
                return false;
        ++count;
        start = end + 1;
    }
    return count == 64;
}
} // namespace

static int test_selected(const char *name) {
    for (const auto &test : tests)
        if (std::strcmp(name, test.name) == 0)
            for (const auto &pattern : patterns())
                if (fnmatch(pattern.c_str(), name, 0) == 0)
                    return 1;
    return 0;
}

int dayan_host_test_validate_tests() {
    for (const auto &pattern : patterns()) {
        bool matched = false;
        for (const auto &test : tests)
            matched |= fnmatch(pattern.c_str(), test.name, 0) == 0;
        if (!matched) {
            std::fprintf(stderr, "[dayan-autotest] unknown SIM_DAYAN_TESTS pattern: '%s'\n",
                         pattern.c_str());
            return -EINVAL;
        }
    }
    std::puts("[dayan-autotest] selected tests:");
#if !DAYAN_HOST_TEST_SMOKE
    std::puts("[dayan-autotest] runtime_smoke requires an embedded Server and 1.5 MiB URAM");
#endif
    for (const auto &test : tests)
        if (test_selected(test.name))
            std::printf("  %s\n", test.name);
    std::fflush(stdout);
    return 0;
}

int dayan_host_test_run_embedded_smoke(const dayan_host_test_options_t *options,
                                      const char *socket_path) {
    if (!test_selected("runtime_smoke"))
        return 0;
    if (options->core_mask != 1U) {
        std::fprintf(stderr, "[dayan-autotest] runtime_smoke requires SIM_DAYAN_CORE_MASK=1\n");
        return -EINVAL;
    }

    std::puts("[dayan-autotest] RUN runtime_smoke");
    std::fflush(stdout);
    const int status = dayan_host_test_run_smoke(options, socket_path);
    std::printf("[dayan-autotest] %s runtime_smoke\n", status ? "FAIL" : "PASS");
    return status;
}

int dayan_host_test_run_tests(const dayan_host_test_options_t *options, const char *socket_path) {
    unsigned passed = test_selected("runtime_smoke") ? 1 : 0;
    for (const auto &test : tests) {
        if (std::strcmp(test.name, "runtime_smoke") == 0 || !test_selected(test.name))
            continue;
        std::printf("[dayan-autotest] RUN %s\n", test.name);
        std::fflush(stdout);
        int status;
        if (!test.entry) {
            const unsigned launches = std::strcmp(test.name, "consecutive_launches_4") == 0 ? 4 : 16;
            status = dayan_host_test_run_consecutive(socket_path, launches, options->timeout_ms);
        } else {
            std::vector<char *> arguments{const_cast<char *>(test.name)};
            for (const char *arg : test.arguments)
                arguments.push_back(const_cast<char *>(arg));
            arguments.push_back(nullptr);
            std::string output;
            const bool printing = std::strcmp(test.name, "print_demo") == 0;
            dayan_host_test_begin(socket_path, options->timeout_ms);
            if (printing)
                dayan_host_test_capture_output(capture_print, &output);
            status = test.entry(static_cast<int>(arguments.size() - 1), arguments.data());
            dayan_host_test_end();
            if (status == 0 && printing && !valid_print(output)) {
                std::fprintf(stderr, "[dayan-autotest] incomplete or invalid Device printf output\n");
                status = -EIO;
            }
        }
        std::printf("[dayan-autotest] %s %s (status=%d)\n", status ? "FAIL" : "PASS", test.name, status);
        std::fflush(stdout);
        if (status)
            return status < 0 ? status : -EIO;
        ++passed;
    }
    std::printf("[dayan-autotest] all %u selected tests passed\n", passed);
    return 0;
}
