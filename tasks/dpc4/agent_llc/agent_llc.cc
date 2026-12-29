#include "agent_llc.h"

#include <cstdlib>

#include "cache.h"
#include "dpc_api.h"

void agent_llc::prefetcher_initialize() {
    cycle_ = 0;
    sms_.initialize();
    guard_.initialize();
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
    const uint64_t raw_addr = addr.to<uint64_t>();
    const uint64_t raw_ip = ip.to<uint64_t>();

    // Decode thin 4-bit upper metadata relay [31:28] from L2C and mask it out cleanly.
    // Fallback to intern_->cpu & 3 for untagged demand misses (ChampSim sets CACHE::cpu = handle_pkt.cpu).
    const bool meta_valid = (metadata_in & agent_llc_ns::LlcCoreGuardCluster::kMetaValidBit) != 0u;
    const uint8_t core_id = meta_valid
                                ? static_cast<uint8_t>((metadata_in >> 29) & 0x03u)
                                : static_cast<uint8_t>((intern_ != nullptr ? intern_->cpu : 0u) & 0x03u);
    const bool meta_l2_congested = meta_valid && (((metadata_in >> 28) & 1u) != 0u);
    const uint32_t clean_meta = metadata_in & ~agent_llc_ns::LlcCoreGuardCluster::kMetaMask;

    if (meta_valid) {
        guard_.on_l2_meta(core_id, meta_l2_congested);
    }

    if (probe_) {
        bool in_roi = true;
        for (uint8_t c = 0; c < static_cast<uint8_t>(NUM_CPUS); ++c) {
            if (get_retired_insts(c) < static_cast<long long>(warmup_hint_)) {
                in_roi = false;
                break;
            }
        }
        probe_->on_access(raw_addr, raw_ip, cache_hit, useful_prefetch,
                          bw, type == access_type::PREFETCH, in_roi);
    }

    const bool is_demand = (type == access_type::LOAD || type == access_type::RFO);
    const bool is_pf = (type == access_type::PREFETCH);
    const bool is_coop_pf_hit = (is_pf && useful_prefetch);
    if (!is_demand && !is_pf) {
        return clean_meta;
    }

    const uint64_t cl_addr = raw_addr >> LOG2_BLOCK_SIZE;

    // Exact closed-loop PVT accounting across LOAD, RFO, and PREFETCH
    // (credits only verified timely hits; catches L2C/demand lost-race MSHR merges cleanly)
    const bool cluster_pvt_hit = guard_.pvt_on_access(cl_addr, cache_hit, useful_prefetch);

    if (!is_demand && !is_coop_pf_hit) {
        return clean_meta;
    }

    const uint64_t page = cl_addr >> 6;
    const uint8_t off = static_cast<uint8_t>(cl_addr & 63u);
    const uint8_t pc_idx = agent_llc_ns::LlcCoreGuardCluster::pc_index(core_id, raw_ip);

    uint8_t eff_bw = guard_.current_eff_bw(bw);
    bool l2_congested = meta_valid ? meta_l2_congested : guard_.is_l2_congested(core_id);
    agent_llc_ns::LlcCoreGuardCluster::PageDeltaResult pdr{};

    if (is_demand) {
        eff_bw = guard_.on_demand_observe(core_id, bw, meta_valid, meta_l2_congested);
        l2_congested = meta_valid ? meta_l2_congested : guard_.is_l2_congested(core_id);
        pdr = guard_.update_page_delta(page, off, core_id, pc_idx);
    } else if (is_coop_pf_hit) {
        guard_.on_coop_pf_page_touch(page, off);
    }

    const uint8_t bingo_issued =
        sms_.on_operate(intern_, raw_addr, raw_ip, cache_hit, useful_prefetch, type, eff_bw,
                        guard_, core_id, pc_idx, l2_congested);

    // Additive intra-4KB confirmed-delta spatial cluster predictor:
    // fires ONLY when Bingo issued 0 prefetches on a demand miss (or chained cluster-prefetched hit)
    if (is_demand && bingo_issued == 0u && (cache_hit == 0u || cluster_pvt_hit) && pdr.confirmed_step) {
        guard_.emit_cluster_prefetches(
            intern_, page, off, core_id, pc_idx, eff_bw, l2_congested, pdr,
            [&](uint64_t pf_cl) noexcept { return sms_.pvt_contains(pf_cl); });
    }

    return clean_meta;
}

uint32_t agent_llc::prefetcher_cache_fill(champsim::address /*addr*/, long /*set*/, long /*way*/,
                                          uint8_t /*prefetch*/, champsim::address evicted_addr,
                                          uint32_t metadata_in) {
    const uint64_t ev_raw = evicted_addr.to<uint64_t>();
    if (ev_raw != 0ULL) {
        guard_.pvt_on_llc_evict(ev_raw >> LOG2_BLOCK_SIZE);
    }
    return metadata_in & ~agent_llc_ns::LlcCoreGuardCluster::kMetaMask;
}

void agent_llc::prefetcher_cycle_operate() { ++cycle_; }

void agent_llc::prefetcher_final_stats() {
    if (probe_) {
        probe_->flush();
    }
}
