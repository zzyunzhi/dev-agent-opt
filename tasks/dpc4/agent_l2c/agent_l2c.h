#ifndef AGENT_L2C_H
#define AGENT_L2C_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "champsim.h"
#include "modules.h"
#include "residual_probe.hpp"
#include "specialists/s0_next_line.hpp"
#include "specialists/s1_ip_stride.hpp"
#include "specialists/s2_page_delta_sig.hpp"
#include "specialists/s3_page_bop_spatial.hpp"
#include "specialists/s5_page_footprint_velocity.hpp"
#include "specialists/s6_timeliness_lead_streamer.hpp"
#include "specialists/tuning_adaptive_lookahead.hpp"
#include "specialists/tuning_bw_timeliness.hpp"
#include "specialists/tuning_credit_setassoc_limitbw.hpp"
#include "types.hpp"

struct agent_l2c : public champsim::modules::prefetcher {
public:
    using champsim::modules::prefetcher::prefetcher;

    static constexpr size_t TUNING_STORAGE_BYTES =
        agent_l2c_ns::SetAssocCreditTracker::TIMING_STORAGE_BYTES +
        agent_l2c_ns::PcThrottleFilter::STORAGE_BYTES +
        agent_l2c_ns::BwCongestionMonitor::STORAGE_BYTES +
        agent_l2c_ns::LimitBwWasteGovernor::STORAGE_BYTES;  // 1536 + 4096 + 64 + 256 = 5,952 bytes

    static_assert(TUNING_STORAGE_BYTES == 5952,
                  "tuning storage accounting mismatch (expected 5,952 bytes)");
    static_assert(TUNING_STORAGE_BYTES <= 6144,
                  "tuning storage exceeds 6 KB cap!");

    // Compile-time enforced DPC-4 128 KB L2C hardware budget!
    // Total = 6,272 + 256 + 16 + 12,288 + 4,096 + 64 + 4,160 + 32,768 + 30,784 + 12,304 + 7,296 = 110,304 bytes (107.7 KB)
    static constexpr size_t HW_STORAGE_BYTES =
        agent_l2c_ns::SetAssocCreditTracker::STORAGE_BYTES +
        agent_l2c_ns::LimitBwWasteGovernor::STORAGE_BYTES +
        agent_l2c_ns::NextLineSpecialist::STORAGE_BYTES +
        agent_l2c_ns::IpStrideSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PcThrottleFilter::STORAGE_BYTES +
        agent_l2c_ns::BwCongestionMonitor::STORAGE_BYTES +
        agent_l2c_ns::AdaptiveLookaheadController::STORAGE_BYTES +
        agent_l2c_ns::PageDeltaSigSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PageBopSpatialSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PageFootprintVelocitySpecialist::STORAGE_BYTES +
        agent_l2c_ns::TimelinessLeadStreamer::STORAGE_BYTES;

    static_assert(HW_STORAGE_BYTES == 110304,
                  "agent_l2c hardware state accounting mismatch!");
    static_assert(HW_STORAGE_BYTES <= agent_l2c_ns::DPC4_L2C_BUDGET_BYTES,
                  "agent_l2c hardware state exceeds official DPC-4 128 KB L2C budget!");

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
    void load_env_knobs();

    uint64_t access_seq_ = 0;
    uint64_t warmup_hint_ = 5000000;
    agent_l2c_ns::PolicyKnobs knobs_{};
    agent_l2c_ns::SetAssocCreditTracker credit_{};
    agent_l2c_ns::LimitBwWasteGovernor limit_gov_{};
    agent_l2c_ns::PcThrottleFilter pc_filter_{};
    agent_l2c_ns::BwCongestionMonitor bw_mon_{};
    agent_l2c_ns::AdaptiveLookaheadController lookahead_ctrl_{};
    agent_l2c_ns::NextLineSpecialist s0_next_line_{};
    agent_l2c_ns::IpStrideSpecialist s1_ip_stride_{};
    agent_l2c_ns::PageDeltaSigSpecialist s2_page_delta_sig_{};
    agent_l2c_ns::PageBopSpatialSpecialist s3_page_bop_spatial_{};
    agent_l2c_ns::PageFootprintVelocitySpecialist s5_page_footprint_velocity_{};
    agent_l2c_ns::TimelinessLeadStreamer s6_lead_streamer_{};

    // Out-of-band diagnostic probe (null during train_gate & held_out_test!)
    std::unique_ptr<agent_l2c_ns::ResidualProbe> probe_;
};

#endif  // AGENT_L2C_H
