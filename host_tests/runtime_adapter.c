/* Compile base's original standalone test with entry/API names redirected to
 * these wrappers. Keep its source and command-line behavior in dayan-base intact. */
#include "dayan_host_tests.h"
#include "npu_runtime.h"
#include "dayan_kernel.h"
#if DAYAN_HOST_TEST_SMOKE
#include "server.h"
#include "backend/inprocess/npu_hal_inprocess.h"
#endif

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static _Thread_local const char *test_socket;
static _Thread_local uint32_t test_timeout;
#if DAYAN_HOST_TEST_SMOKE
static _Thread_local const dayan_host_test_options_t *smoke_options;
#endif
static _Thread_local npu_runtime_output_fn test_output;
static _Thread_local void *test_output_context;

int dayan_host_test_consecutive_main(int argc, char **argv);
#if DAYAN_HOST_TEST_SMOKE
int dayan_host_test_smoke_main(int argc, char **argv);
#endif

void dayan_host_test_begin(const char *socket_path, uint32_t timeout_ms)
{
    test_socket = socket_path;
    test_timeout = timeout_ms;
}

void dayan_host_test_end(void)
{
    test_socket = 0;
    test_timeout = 0;
    test_output = 0;
    test_output_context = 0;
}

void dayan_host_test_capture_output(npu_runtime_output_fn output, void *context)
{
    test_output = output;
    test_output_context = context;
}

int dayan_host_test_runtime_open(npu_runtime_t **runtime,
                               const npu_runtime_options_t *options)
{
    npu_runtime_options_t local;

    if (options)
        local = *options;
    else
        npu_runtime_options_init(&local);
    if (test_socket)
        local.server_socket = test_socket;
    if (test_output) {
        local.output = test_output;
        local.output_context = test_output_context;
    }
    if (test_timeout) {
        local.default_timeout_ms = test_timeout;
        local.connect_timeout_ms = test_timeout;
    }
    return npu_runtime_open(runtime, &local);
}

/* Keep expected negative kernel results in info for the smoke's failure tests. */
int dayan_host_test_event_wait(npu_event_t *event, uint32_t timeout_ms,
                             npu_event_info_t *info)
{
    return npu_event_wait(event, test_timeout ? test_timeout : timeout_ms, info);
}

int dayan_host_test_descriptor_launch(npu_kernel_descriptor_t *descriptor,
                                     const npu_kernel_arg_t *args, size_t argc,
                                     const npu_kernel_launch_attrs_t *attrs)
{
    if (!attrs)
        return -EINVAL;
    npu_kernel_launch_attrs_t local = *attrs;
    if (test_timeout)
        local.timeout_ms = test_timeout;
    return npu_kernel_descriptor_launch(descriptor, args, argc, &local);
}

#if DAYAN_HOST_TEST_SMOKE
int dayan_host_test_smoke_server_create(dayan_server_t **server,
                                  const dayan_server_options_t *options)
{
    npu_hal_inprocess_options_t backend;
    dayan_server_options_t local = *options;

    npu_hal_inprocess_options_init(&backend, smoke_options->device_id);
    local.hal.backend_options = &backend.base;
    local.hal.cores_per_cluster = smoke_options->cores_per_cluster;
    local.hal.normal_memory_size_mib = smoke_options->normal_memory_size_mib;
    local.hal.uram_size = smoke_options->uram_size;
    local.enabled_cluster_mask = 1;
    local.enabled_core_mask = 1;
    local.socket_path = test_socket;
    local.service.default_timeout_ms = test_timeout;
    return dayan_server_create(server, &local);
}
#endif

static const char *kernel_object_path(void)
{
    const char *path = getenv("SIM_DAYAN_BASE_TEST_OBJECT");
    if (!path)
        path = DAYAN_HOST_TEST_OBJECT;
    if (access(path, R_OK) == 0)
        return path;
    fprintf(stderr, "[dayan-autotest] cannot read kernel object %s: %s\n",
            path, strerror(errno));
    return NULL;
}

int dayan_host_test_run_smoke(const dayan_host_test_options_t *options,
                        const char *socket_path)
{
#if DAYAN_HOST_TEST_SMOKE
    const char *object_path = kernel_object_path();
    if (!object_path)
        return -EIO;
    char *arguments[] = { (char *)"dayan_emu_smoke",
        (char *)options->firmware_path, (char *)options->api_elf_path,
        (char *)object_path, (char *)"1", 0 };
    smoke_options = options;
    dayan_host_test_begin(socket_path, options->timeout_ms);
    int status = dayan_host_test_smoke_main(5, arguments);
    dayan_host_test_end();
    smoke_options = 0;
    return status ? -EIO : 0;
#else
    (void)options;
    (void)socket_path;
    return -ENOTSUP;
#endif
}

char *dayan_host_test_consecutive_getenv(const char *name)
{
    if (test_socket && strcmp(name, "DAYAN_SERVER_SOCKET") == 0)
        return (char *)test_socket;
    return getenv(name);
}

void dayan_host_test_consecutive_runtime_options_init(npu_runtime_options_t *options)
{
    npu_runtime_options_init(options);
    if (test_timeout)
        options->default_timeout_ms = test_timeout;
}

int dayan_host_test_consecutive_event_wait(npu_event_t *event, uint32_t timeout_ms,
                                   npu_event_info_t *info)
{
    int status = npu_event_wait(event, test_timeout ? test_timeout : timeout_ms,
                               info);

    /* The original test only propagates wait errors on the failure path. */
    if (status == 0 && info && info->status < 0)
        status = info->status < INT32_MIN ? -EIO : (int)info->status;
    return status;
}

int dayan_host_test_run_consecutive(const char *socket_path, unsigned launch_count,
                                    uint32_t timeout_ms)
{
    const char *object_path = kernel_object_path();
    if (!object_path)
        return -EIO;
    char count[16];
    char *arguments[] = { (char *)"consecutive_launches", (char *)object_path,
                          count, 0 };
    int status;

    (void)snprintf(count, sizeof(count), "%u", launch_count);
    dayan_host_test_begin(socket_path, timeout_ms);
    status = dayan_host_test_consecutive_main(3, arguments);
    dayan_host_test_end();
    return status == 0 ? 0 : -EIO;
}
