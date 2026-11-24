// SPDX-License-Identifier: MulanPSL-2.0
#pragma once

#include "config.h"
#include "tensor_context.h"
#include "../../instr_enc/tx_test.h"

namespace matcheck {

constexpr txtst::u64 physical_limit = txtst::URAM_BASE + CONFIG_URAM_SIZE;
constexpr unsigned physical_limit_granules =
    CONFIG_URAM_SIZE / DAYAN_CONTEXT_URAM_GRANULE;
constexpr unsigned test_window_granules =
    physical_limit_granules < 48 ? 48 : physical_limit_granules + 1;

template <unsigned ExpectedSource, typename Issue>
static void check_physical_range_fault(Issue issue)
{
    constexpr unsigned interrupt_control = 0x100;
    constexpr unsigned interrupt_first = 0x101;
    constexpr unsigned interrupt_count = 0x121;
    constexpr unsigned external_interrupt = 1U << 11;
    txtst::u64 saved_mie;

    // Poll the deliberately raised interrupt before the firmware reports it as a test error.
    asm volatile("csrrc %0, mie, %1" : "=r"(saved_mie) : "r"(external_interrupt) : "memory");
    const auto before = txenc::read_tcsr<txenc::UNIT_GLOBAL, interrupt_count>();
    issue();
    txtst::wait_mat();
    const auto after = txenc::read_tcsr<txenc::UNIT_GLOBAL, interrupt_count>();
    const auto first = txenc::read_tcsr<txenc::UNIT_GLOBAL, interrupt_first>();
    txenc::write_tcsr<txenc::UNIT_GLOBAL, interrupt_control>(1);
    txtst::u64 pending;
    do {
        asm volatile("csrr %0, mip" : "=r"(pending) :: "memory");
    } while (pending & external_interrupt);
    asm volatile("csrw mie, %0" :: "r"(saved_mie) : "memory");
    if (before != 0 || after != 1 || (first >> 32) != ExpectedSource)
        dayan_thread_exit(-5);
}

} // namespace matcheck
