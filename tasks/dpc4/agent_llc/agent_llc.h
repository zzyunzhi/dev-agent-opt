#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "champsim.h"
#include "modules.h"
#include "llc_bingo_sms.hpp"
#include "llc_residual_probe.hpp"
#include "specialists/llc_fairshare_monitor.hpp"

// Modular DPC-4 LLC Prefetcher & Multi-Core DRAM-Aware Controller (agent_llc).
// Compile-time enforced official DPC-4 256 KB (262,144 B) LLC hardware budget!
struct agent_llc : public champsim::modules::prefetcher {
public:
    using champsim::modules::prefetcher::prefetcher;

    static constexpr size_t DPC4_LLC_BUDGET_BYTES = 262144;  // Official DPC-4 LLC cap: 256 KB
    static constexpr size_t HW_STORAGE_BYTES =
        sizeof(agent_llc_ns::LlcBingoSms) + sizeof(agent_llc_ns::LlcFairShareMonitor);

    static_assert(HW_STORAGE_BYTES == 71576,
                  "agent_llc hardware state accounting mismatch (expected 71,576 B)!");
    static_assert(HW_STORAGE_BYTES <= DPC4_LLC_BUDGET_BYTES,
                  "agent_llc hardware state exceeds official DPC-4 256 KB LLC budget!");
    static_assert(HW_STORAGE_BYTES <= 76 * 1024,
                  "agent_llc specialist hardware state exceeds 76 KB cap!");

    void prefetcher_initialize();
    uint32_t prefetcher_cache_operate(champsim::address addr, champsim::address ip,
                                      uint8_t cache_hit, bool useful_prefetch,
                                      access_type type, uint32_t metadata_in);
    uint32_t prefetcher_cache_fill(champsim::address addr, long set, long way,
                                   uint8_t prefetch, champsim::address evicted_addr,
                                   uint32_t metadata_in);
    void prefetcher_cycle_operate();
    void prefetcher_final_stats();

private:
    agent_llc_ns::LlcBingoSms sms_;
    agent_llc_ns::LlcFairShareMonitor fairshare_;
    uint64_t cycle_ = 0;
    uint64_t warmup_hint_ = 500000;
    // Out-of-band diagnostic probe (null during train_gate_v2 & held_out_test_v2!)
    std::unique_ptr<agent_llc_ns::LlcResidualProbe> probe_;
};
