#include "dayan_host_tests.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        puts("Usage: DAYAN_SERVER_SOCKET=/path/to/socket SIM_DAYAN_TESTS='*' dayan-host-tests");
        return 0;
    }
    if (argc != 1) {
        fprintf(stderr, "Usage: %s [--help]\n", argv[0]);
        return 2;
    }

    const dayan_host_test_options_t options = {0};
    int status = dayan_host_test_validate_tests();
    if (status == 0)
        status = dayan_host_test_run_tests(&options, getenv("DAYAN_SERVER_SOCKET"));
    return status != 0;
}
