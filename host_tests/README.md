# Dayan Host Runtime regression suite

`suite.cc` defines the case names, arguments, selection and result checks.
The operator cases compile the sources in `demo/` with dycc. The
`dayan_emu_kernel.c` device object supplies `sequence_kernel` for the
multi-stream asynchronous launch cases and the device entries for
`runtime_smoke`.

## Run with cmodel

From the Dayan-Base root, use a Dayan-enabled Clang in `PATH` and build
the standalone client.

```sh
cmake -S host_tests -B build/host-tests
cmake --build build/host-tests -j
```

Start the cmodel with a single enabled core and wait for its Dayan Server
socket to be ready.

```sh
dayan-sim --run -c 1 --socket /tmp/dayan-emu.sock
```

In a second terminal, run the regression against that socket.

```sh
DAYAN_SERVER_SOCKET=/tmp/dayan-emu.sock ./build/host-tests/dayan-host-tests
```

`SIM_DAYAN_TESTS` accepts a comma-separated list of names or shell globs.
For example, set it to `consecutive_launches_*` to run the two asynchronous
launch cases. Omit it to run the full list supported by the client.

## Embed in an RTL simulator

Set `DAYAN_HOST_TEST_RUNTIME_TARGET` to the target that supplies the
embedded Dayan Runtime and Server. Add this directory with
`add_subdirectory` and link to `dayan_host_tests`. The simulator owns
the Server lifecycle and passes its socket to `dayan_host_test_run_tests`.
The 1.5 MiB URAM configuration can also set `DAYAN_HOST_TEST_SMOKE`
and call `dayan_host_test_run_embedded_smoke` before starting the Server
for the shared operator tests. This gives `runtime_smoke` control of its
own Server lifecycle.
