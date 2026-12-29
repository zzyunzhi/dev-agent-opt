#include "agent_llc.h"

#include <cstdlib>

#include "cache.h"
#include "dpc_api.h"

void agent_llc::prefetcher_initialize() {
    cycle_ = 0;
    sms_.initialize();
    fairshare_.initialize();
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
    const uint8_t bw = get_dram_bw();
    if (probe_) {
        bool in_roi = true;
        for (uint8_t c = 0; c < static_cast<uint8_t>(NUM_CPUS); ++c) {
            if (get_retired_insts(c) < static_cast<long long>(warmup_hint_)) {
                in_roi = false;
                break;
            }
        }
        probe_->on_access(addr.to<uint64_t>(), ip.to<uint64_t>(), cache_hit, useful_prefetch,
                          bw, type == access_type::PREFETCH, in_roi);
    }
    const uint8_t cpu_id = static_cast<uint8_t>(intern_->cpu);
    fairshare_.on_llc_operate(cpu_id, cache_hit != 0, type == access_type::PREFETCH, bw);
    const uint8_t tier = fairshare_.compute_quota_tier(cpu_id, bw);
    const bool is_4c = fairshare_.is_4c_active();
    const uint8_t eff_llc_bw =
        (is_4c && tier == 3u && bw >= 9u)
            ? 11u
            : ((is_4c && tier <= 1u && bw >= 11u && bw <= 12u) ? 10u : bw);
    sms_.on_operate(intern_, addr.to<uint64_t>(), ip.to<uint64_t>(), cache_hit, useful_prefetch,
                    type, eff_llc_bw);
    return fairshare_.encode_meta(cpu_id, bw, metadata_in);
}

uint32_t agent_llc::prefetcher_cache_fill(champsim::address /*addr*/, long /*set*/, long /*way*/,
                                          uint8_t /*prefetch*/, champsim::address /*evicted_addr*/,
                                          uint32_t metadata_in) {
    return fairshare_.encode_meta(static_cast<uint8_t>(intern_->cpu), get_dram_bw(), metadata_in);
}

void agent_llc::prefetcher_cycle_operate() { ++cycle_; }

void agent_llc::prefetcher_final_stats() {
    if (probe_) {
        probe_->flush();
    }
}
