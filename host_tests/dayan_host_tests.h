#ifndef DAYAN_HOST_TESTS_H
#define DAYAN_HOST_TESTS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dayan_host_test_options {
    uint64_t device_id;
    uint32_t normal_memory_size_mib;
    uint32_t core_mask;
    uint32_t cores_per_cluster;
    uint32_t uram_size;
    uint32_t timeout_ms;
    const char *firmware_path;
    const char *api_elf_path;
} dayan_host_test_options_t;

int dayan_host_test_validate_tests(void);
int dayan_host_test_run_embedded_smoke(const dayan_host_test_options_t *options,
                                      const char *socket_path);
int dayan_host_test_run_tests(const dayan_host_test_options_t *options,
                              const char *socket_path);

#ifdef __cplusplus
}
#endif

#endif
