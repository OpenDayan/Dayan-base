cmake_minimum_required(VERSION 3.18)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    if(NOT DEFINED CMAKE_C_COMPILER AND DEFINED ENV{HOST_CC})
        set(CMAKE_C_COMPILER "$ENV{HOST_CC}")
    endif()
    if(NOT DEFINED CMAKE_CXX_COMPILER AND DEFINED ENV{HOST_CXX})
        set(CMAKE_CXX_COMPILER "$ENV{HOST_CXX}")
    endif()
    if(NOT DEFINED CMAKE_C_COMPILER)
        find_program(HOST_CC_PATH NAMES clang REQUIRED)
        set(CMAKE_C_COMPILER "${HOST_CC_PATH}")
    endif()
    if(NOT DEFINED CMAKE_CXX_COMPILER)
        get_filename_component(host_clang_real "${CMAKE_C_COMPILER}" REALPATH)
        get_filename_component(host_clang_bin "${host_clang_real}" DIRECTORY)
        set(CMAKE_CXX_COMPILER "${host_clang_bin}/clang++")
    endif()
    project(dayan_host_tests LANGUAGES C CXX)
endif()

get_filename_component(dayan_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
find_program(DAYAN_MAKE NAMES gmake make REQUIRED)
set(DEVICE_CC "$ENV{DEVICE_CC}" CACHE FILEPATH "Device Clang")
if(NOT DEVICE_CC)
    find_program(DEVICE_CC_PATH NAMES clang REQUIRED)
    set(DEVICE_CC "${DEVICE_CC_PATH}")
endif()
find_program(DEVICE_CC_RESOLVED NAMES "${DEVICE_CC}" REQUIRED)
get_filename_component(device_clang_real "${DEVICE_CC_RESOLVED}" REALPATH)
get_filename_component(dayan_device_toolchain "${device_clang_real}" DIRECTORY)
set(DEVICE_CXX "$ENV{DEVICE_CXX}" CACHE FILEPATH "Device Clang++")
if(NOT DEVICE_CXX)
    set(DEVICE_CXX "${dayan_device_toolchain}/clang++")
endif()
set(DEVICE_OBJDUMP "$ENV{DEVICE_OBJDUMP}" CACHE FILEPATH "Device LLVM objdump")
if(NOT DEVICE_OBJDUMP)
    set(DEVICE_OBJDUMP "${dayan_device_toolchain}/llvm-objdump")
endif()
if(NOT DYCC AND DEFINED ENV{DYCC})
    set(DYCC "$ENV{DYCC}")
endif()
find_program(DYCC NAMES dycc REQUIRED)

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
    COMMAND ${DEVICE_CC} --target=riscv64-unknown-elf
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
            "HOST_CC=${CMAKE_C_COMPILER}" "HOST_CXX=${CMAKE_CXX_COMPILER}"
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
        COMMAND ${CMAKE_COMMAND} -E env
            "DYCC_RUNTIME_LIBRARY=${dayan_root}/build/host/driver/libDayanRuntime.a"
            ${DYCC}
            --device-cxx ${DEVICE_CXX} --host-cxx ${CMAKE_CXX_COMPILER}
            --save-temps=${temps} -O2 -Wall -Wextra -Werror
            -I${dayan_root}/demo -I${dayan_root}/host/include
            -Xdevice -I${dayan_root}/device/include/api
            -Xhost -Dmain=dayan_host_test_${demo}_main
            -Xhost -Dnpu_runtime_open=dayan_host_test_runtime_open
            -Xhost -Dnpu_event_wait=dayan_host_test_event_wait
            -Xhost -Dnpu_kernel_descriptor_launch=dayan_host_test_descriptor_launch
            -c ${dayan_root}/demo/${demo}.cpp -o ${object}
        COMMAND ${CMAKE_COMMAND} -E env "OBJDUMP=${DEVICE_OBJDUMP}"
            bash ${dayan_root}/demo/check_device_isa.sh
            ${temps}/${demo}.cpp.dycc.device.o
        DEPENDS ${DYCC} ${dayan_root}/demo/${demo}.cpp
            ${DAYAN_DEMO_HEADERS} ${DAYAN_API_HEADERS}
            ${dayan_root}/host/include/dayan_kernel.h
            ${dayan_root}/host/include/npu_runtime.h
            ${dayan_root}/demo/check_device_isa.sh
        VERBATIM)
    set_source_files_properties(${object} PROPERTIES
        GENERATED TRUE EXTERNAL_OBJECT TRUE)
    target_sources(dayan_host_tests PRIVATE ${object})
endforeach()
