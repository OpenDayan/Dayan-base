cmake_minimum_required(VERSION 3.18)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    project(dayan_host_tests LANGUAGES C CXX)
endif()

get_filename_component(dayan_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
find_program(DAYAN_MAKE NAMES gmake make REQUIRED)
find_program(DAYAN_HOST_TEST_DEVICE_CXX NAMES clang++ REQUIRED)
get_filename_component(dayan_device_toolchain "${DAYAN_HOST_TEST_DEVICE_CXX}" DIRECTORY)
find_program(DAYAN_HOST_TEST_DEVICE_CC NAMES clang HINTS "${dayan_device_toolchain}" REQUIRED)

set(kernel_object "${CMAKE_CURRENT_BINARY_DIR}/dayan/dayan_emu_kernel.o")
add_library(dayan_host_tests STATIC suite.cc runtime_adapter.c consecutive_launches.c)
target_compile_features(dayan_host_tests PRIVATE c_std_11 cxx_std_17)
target_include_directories(dayan_host_tests PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}" "${dayan_root}/host/include")
target_compile_definitions(dayan_host_tests PRIVATE
    DAYAN_HOST_TEST_SMOKE=$<BOOL:${DAYAN_HOST_TEST_SMOKE}>
    DAYAN_HOST_TEST_OBJECT="${kernel_object}")
set_source_files_properties(consecutive_launches.c PROPERTIES COMPILE_DEFINITIONS
    "main=dayan_host_test_consecutive_main;getenv=dayan_host_test_consecutive_getenv;npu_event_wait=dayan_host_test_consecutive_event_wait;npu_runtime_options_init=dayan_host_test_consecutive_runtime_options_init")

file(GLOB DAYAN_API_HEADERS CONFIGURE_DEPENDS "${dayan_root}/device/include/api/*.h")
add_custom_command(OUTPUT "${kernel_object}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/dayan"
    COMMAND ${DAYAN_HOST_TEST_DEVICE_CC} --target=riscv64-unknown-elf
        -march=rv64imaf_zicsr_zifencei -mabi=lp64 -mcmodel=medany
        -mno-relax -msmall-data-limit=0 -ffreestanding -fno-builtin
        -fno-common -fno-pic -fno-stack-protector -ffunction-sections
        -fdata-sections -O2 -Wall -Wextra -Werror
        -Xclang -target-feature -Xclang +txlsu
        -I${dayan_root}/device/include/api
        -c "${CMAKE_CURRENT_SOURCE_DIR}/dayan_emu_kernel.c" -o "${kernel_object}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/dayan_emu_kernel.c" ${DAYAN_API_HEADERS}
    VERBATIM)
add_custom_target(dayan_host_test_kernel DEPENDS "${kernel_object}")
add_dependencies(dayan_host_tests dayan_host_test_kernel)

if(DAYAN_HOST_TEST_RUNTIME_TARGET)
    target_link_libraries(dayan_host_tests PUBLIC ${DAYAN_HOST_TEST_RUNTIME_TARGET})
else()
    set(runtime_archive "${dayan_root}/build/host/driver/libDayanRuntime.a")
    find_package(Threads REQUIRED)
    add_custom_target(dayan_host_test_runtime
        COMMAND ${DAYAN_MAKE} -C "${dayan_root}" host-driver
        BYPRODUCTS "${runtime_archive}"
        VERBATIM)
    add_dependencies(dayan_host_tests dayan_host_test_runtime)
    target_link_libraries(dayan_host_tests PUBLIC "${runtime_archive}" Threads::Threads)
    add_executable(dayan-host-tests main.c)
    target_link_libraries(dayan-host-tests PRIVATE dayan_host_tests)
endif()

if(DAYAN_HOST_TEST_SMOKE)
    if(NOT DAYAN_HOST_TEST_RUNTIME_TARGET)
        message(FATAL_ERROR "runtime_smoke requires an embedded Server target")
    endif()
    set(driver "${dayan_root}/host/driver")
    target_sources(dayan_host_tests PRIVATE dayan_emu_smoke.c)
    target_include_directories(dayan_host_tests PRIVATE
        "${driver}" "${driver}/hal" "${driver}/hal/include" "${driver}/server")
    target_compile_options(dayan_host_tests PRIVATE "-iquote${dayan_root}/device/include")
    set_source_files_properties(dayan_emu_smoke.c PROPERTIES
        COMPILE_OPTIONS -UNDEBUG
        COMPILE_DEFINITIONS "main=dayan_host_test_smoke_main;dayan_server_create=dayan_host_test_smoke_server_create;npu_runtime_open=dayan_host_test_runtime_open;npu_event_wait=dayan_host_test_event_wait")
endif()

# Compile the original demos as relocatable Host objects with embedded Device
# kernels. Only Host entry/API names change; no source is copied or patched.

set(DAYAN_DYCC ${dayan_root}/build/host/dycc/dycc-bin)
add_custom_target(dayan_dycc
    COMMAND ${DAYAN_MAKE} -C ${dayan_root}/host/dycc all
    BYPRODUCTS ${DAYAN_DYCC}
    VERBATIM)

set(DAYAN_SINGLE_CORE_DEMOS
    print_demo add_fp32_macro add_fp32_vec task_grid_probe
    context_thread_probe tensor_interrupt_probe matmul_bf16_1c
    flash_attention launch_latency)
file(GLOB DAYAN_DEMO_HEADERS CONFIGURE_DEPENDS ${dayan_root}/demo/*.h)
foreach(demo IN LISTS DAYAN_SINGLE_CORE_DEMOS)
    set(object ${CMAKE_CURRENT_BINARY_DIR}/dayan/${demo}.o)
    set(temps ${CMAKE_CURRENT_BINARY_DIR}/dayan/${demo}-temps)
    add_custom_command(OUTPUT ${object}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/dayan
        COMMAND ${DAYAN_DYCC} --dayan-root ${dayan_root}
            --device-cxx ${DAYAN_HOST_TEST_DEVICE_CXX} --host-cxx ${CMAKE_CXX_COMPILER}
            --save-temps=${temps} -O2 -Wall -Wextra -Werror
            -I${dayan_root}/demo
            -Xhost -Dmain=dayan_host_test_${demo}_main
            -Xhost -Dnpu_runtime_open=dayan_host_test_runtime_open
            -Xhost -Dnpu_event_wait=dayan_host_test_event_wait
            -Xhost -Dnpu_kernel_descriptor_launch=dayan_host_test_descriptor_launch
            -c ${dayan_root}/demo/${demo}.cpp -o ${object}
        COMMAND bash ${dayan_root}/demo/check_device_isa.sh
            ${temps}/${demo}.cpp.dycc.device.o
        DEPENDS dayan_dycc ${DAYAN_DYCC} ${dayan_root}/demo/${demo}.cpp
            ${DAYAN_DEMO_HEADERS} ${DAYAN_API_HEADERS}
            ${dayan_root}/host/include/dayan_kernel.h
            ${dayan_root}/host/include/npu_runtime.h
            ${dayan_root}/demo/check_device_isa.sh
        VERBATIM)
    set_source_files_properties(${object} PROPERTIES
        GENERATED TRUE EXTERNAL_OBJECT TRUE)
    target_sources(dayan_host_tests PRIVATE ${object})
endforeach()
