#include "agent_llc.h"

#include <cstdlib>

#include "cache.h"
#include "dpc_api.h"

void agent_llc::prefetcher_initialize() {
    cycle_ = 0;
    berti_.initialize();
    if (const char* w = std::getenv("AGENTOPT_WARMUP_HINT")) {
        warmup_hint_ = std::strtoull(w, nullptr, 10);
    }
    if (const char* out = std::getenv("AGENTOPT_LLC_RESIDUAL_OUT")) {
        if (out[0] != '\0') {
            probe_ = std::make_unique<agent_llc_ns::LlcResidualProbe>(out);
        }
    }
}

uint32_t agent_llc::prefetcher_cache_operate(champsim::address addr, champsim::address ip,
                                             uint8_t cache_hit, bool useful_prefetch,
                                             access_type type, uint32_t metadata_in) {
    const uint64_t raw_addr = addr.to<uint64_t>();
    const uint64_t raw_ip = ip.to<uint64_t>();
    const uint8_t bw = get_dram_bw();
    if (probe_) {
        const long long retired = get_retired_insts(0);
        const bool in_roi = (retired >= static_cast<long long>(warmup_hint_));
        probe_->on_access(raw_addr, raw_ip, cache_hit, useful_prefetch,
                          bw, type == access_type::PREFETCH, in_roi);
    }
    berti_.on_operate(intern_, raw_addr, raw_ip, cache_hit, useful_prefetch, type, bw, cycle_);
    return metadata_in;
}

uint32_t agent_llc::prefetcher_cache_fill(champsim::address addr, long /*set*/, long /*way*/,
                                          uint8_t prefetch, champsim::address /*evicted_addr*/,
                                          uint32_t metadata_in) {
    berti_.on_fill(addr.to<uint64_t>(), prefetch, cycle_);
    return metadata_in;
}

void agent_llc::prefetcher_cycle_operate() { ++cycle_; }

void agent_llc::prefetcher_final_stats() {
    if (probe_) {
        probe_->flush();
    }
}
