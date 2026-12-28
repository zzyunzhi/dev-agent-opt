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
#include "specialists/s4_rl_tile_offset.hpp"
#include "specialists/s5_page_footprint_velocity.hpp"
#include "specialists/s6_timeliness_lead_streamer.hpp"
#include "specialists/tuning_adaptive_lookahead.hpp"
#include "specialists/tuning_bw_timeliness.hpp"
#include "specialists/tuning_true_bw_l2_policy.hpp"
#include "types.hpp"

struct agent_l2c : public champsim::modules::prefetcher {
public:
    using champsim::modules::prefetcher::prefetcher;

    // Closed-loop hardware credit & timeliness tracker (4,096 bytes):
    // - 2,560 B base (256-entry ring + 8x8x2 precision counters)
    // - 1,024 B issue_cycles_ (RingTimestamps)
    // -   512 B late_counters_ (8x8x2 LateCounter table)
    struct CreditTracker {
        static constexpr size_t MAX_SPECS = 8;
        static constexpr size_t MAX_BUCKETS = 8;
        static constexpr size_t RING_SIZE = 256;

        struct RingEntry {
            uint32_t cl_tag = 0;  // 4B hashed cache-line tag
            uint16_t pc_sig = 0;  // 2B: bits[9:0]=pc_idx, bits[15:10]=pc_tag6 (0=untracked)
            uint8_t meta = 0;     // 1B: [2:0]=spec_id, [5:3]=bucket_id, [6]=bw_hi, [7]=fill_l2
            uint8_t state = 0;    // 1B: 0=empty, 1=issued, 2=demanded_inflight, 3=filled, 4=done

            uint8_t spec_id() const { return meta & 0x07u; }
            uint8_t bucket_id() const { return (meta >> 3) & 0x07u; }
            bool bw_hi() const { return ((meta >> 6) & 1u) != 0u; }
            bool fill_l2() const { return ((meta >> 7) & 1u) != 0u; }
        };
        static_assert(sizeof(RingEntry) == 8, "RingEntry must be exactly 8 bytes");

        struct BucketCounter {
            uint16_t hits = 1;    // Jeffreys-like prior 1/4 = 0.25
            uint16_t total = 4;
        };
        static_assert(sizeof(BucketCounter) == 4, "BucketCounter must be exactly 4 bytes");

        struct LateCounter {
            uint16_t late = 1;    // Prior 1/4 = 0.25
            uint16_t useful = 4;
        };
        static_assert(sizeof(LateCounter) == 4, "LateCounter must be exactly 4 bytes");

        static constexpr size_t BASE_STORAGE_BYTES =
            RING_SIZE * sizeof(RingEntry) +
            MAX_SPECS * MAX_BUCKETS * 2 * sizeof(BucketCounter);  // 2,560 bytes

        static constexpr size_t TIMING_STORAGE_BYTES =
            RING_SIZE * sizeof(uint32_t) +
            MAX_SPECS * MAX_BUCKETS * 2 * sizeof(LateCounter);    // 1,024 + 512 = 1,536 bytes

        static constexpr size_t STORAGE_BYTES = BASE_STORAGE_BYTES + TIMING_STORAGE_BYTES;  // 4,096 bytes

        void reset() {
            head_ = 0;
            for (auto& e : ring_) e = RingEntry{};
            for (auto& c : issue_cycles_) c = 0;
            for (auto& s : counters_)
                for (auto& b : s)
                    for (auto& c : b) c = BucketCounter{};
            for (auto& s : late_counters_)
                for (auto& b : s)
                    for (auto& lc : b) lc = LateCounter{};
        }

        bool is_inflight(uint64_t cl_addr) const {
            const uint32_t tag = hash_cl(cl_addr);
            for (const auto& slot : ring_) {
                if ((slot.state == 1u || slot.state == 2u || slot.state == 3u) &&
                    slot.cl_tag == tag) {
                    return true;
                }
            }
            return false;
        }

        void record_issue(uint64_t cl_addr, uint8_t spec_id, uint8_t bucket_id,
                          bool bw_hi, bool fill_l2, uint16_t pc_sig, uint64_t now_cycle,
                          agent_l2c_ns::PcThrottleFilter& pc_filter) {
            auto& slot = ring_[head_];
            if (slot.state == 1u || slot.state == 3u) {
                // Evicted from tracker without demand hit -> useless prefetch
                update_counter(slot.spec_id(), slot.bucket_id(), slot.bw_hi(), false);
                pc_filter.record_outcome(slot.pc_sig, false);
            }
            slot.cl_tag = hash_cl(cl_addr);
            slot.pc_sig = pc_sig;
            slot.meta = static_cast<uint8_t>((spec_id & 0x07u) |
                                             ((bucket_id & 0x07u) << 3) |
                                             (bw_hi ? 0x40u : 0u) |
                                             (fill_l2 ? 0x80u : 0u));
            slot.state = 1u;
            issue_cycles_[head_] = static_cast<uint32_t>(now_cycle);
            head_ = static_cast<uint8_t>((head_ + 1u) & (RING_SIZE - 1u));
        }

        void on_demand(uint64_t cl_addr, uint64_t now_cycle, bool cache_hit,
                       bool useful_prefetch, uint32_t avg_fill_lat,
                       agent_l2c_ns::PcThrottleFilter& pc_filter) {
            const uint32_t tag = hash_cl(cl_addr);
            for (size_t k = 0; k < RING_SIZE; ++k) {
                const size_t idx = (static_cast<size_t>(head_) + RING_SIZE - 1u - k) & (RING_SIZE - 1u);
                auto& slot = ring_[idx];
                if ((slot.state == 1u || slot.state == 3u) && slot.cl_tag == tag) {
                    if (slot.state == 1u && cache_hit && !useful_prefetch) {
                        // Line was already resident in L2 before prefetch filled (redundant)
                        slot.state = 4u;
                        break;
                    }
                    const uint32_t elapsed =
                        static_cast<uint32_t>(now_cycle) - issue_cycles_[idx];
                    const bool is_late =
                        (slot.fill_l2() && !cache_hit) || (elapsed < (avg_fill_lat >> 1));
                    const uint8_t s = slot.spec_id();
                    const uint8_t b = slot.bucket_id();
                    const bool bh = slot.bw_hi();
                    slot.state = (slot.state == 1u) ? 2u : 4u;
                    update_counter(s, b, bh, true);
                    update_late(s, b, bh, is_late);
                    pc_filter.record_outcome(slot.pc_sig, true);
                    break;
                }
            }
        }

        // Called on L2C cache fill: returns measured prefetch fill latency (0 if untracked).
        // Note: in ChampSim, a late prefetch merged with a demand may fill with prefetch == 0.
        uint32_t on_cache_fill(uint64_t cl_addr, bool is_prefetch, uint64_t now_cycle) {
            const uint32_t tag = hash_cl(cl_addr);
            for (size_t k = 0; k < RING_SIZE; ++k) {
                const size_t idx = (static_cast<size_t>(head_) + RING_SIZE - 1u - k) & (RING_SIZE - 1u);
                auto& slot = ring_[idx];
                if ((slot.state == 1u || slot.state == 2u) && slot.cl_tag == tag) {
                    const uint32_t lat =
                        static_cast<uint32_t>(now_cycle) - issue_cycles_[idx];
                    if (slot.state == 1u && is_prefetch) {
                        slot.state = 3u;  // filled into L2, waiting for demand
                    } else {
                        slot.state = 4u;  // merged late fill or demand fill
                    }
                    return lat;
                }
            }
            return 0;
        }

        // Called when an L2C line is evicted: catch unused prefetch fills immediately
        uint16_t on_evict_l2(uint64_t evicted_cl, agent_l2c_ns::PcThrottleFilter& pc_filter) {
            if (evicted_cl == 0) return 0u;
            const uint32_t tag = hash_cl(evicted_cl);
            for (size_t k = 0; k < RING_SIZE; ++k) {
                const size_t idx = (static_cast<size_t>(head_) + RING_SIZE - 1u - k) & (RING_SIZE - 1u);
                auto& slot = ring_[idx];
                if (slot.state == 3u && slot.cl_tag == tag) {
                    const uint16_t evicted_pc_sig = slot.pc_sig;
                    slot.state = 0u;
                    update_counter(slot.spec_id(), slot.bucket_id(), slot.bw_hi(), false);
                    pc_filter.record_outcome(evicted_pc_sig, false);
                    return evicted_pc_sig;
                }
            }
            return 0u;
        }

        double precision(uint8_t spec_id, uint8_t bucket_id, bool bw_hi) const {
            if (spec_id >= MAX_SPECS) return 0.25;
            const auto& c = counters_[spec_id][bucket_id & 7u][bw_hi ? 1 : 0];
            return static_cast<double>(c.hits) / static_cast<double>(c.total);
        }

        uint16_t sample_count(uint8_t spec_id, uint8_t bucket_id, bool bw_hi) const {
            if (spec_id >= MAX_SPECS) return 0;
            return counters_[spec_id][bucket_id & 7u][bw_hi ? 1 : 0].total;
        }

        double late_rate(uint8_t spec_id, uint8_t bucket_id, bool bw_hi) const {
            if (spec_id >= MAX_SPECS) return 0.25;
            const auto& lc = late_counters_[spec_id][bucket_id & 7u][bw_hi ? 1 : 0];
            return static_cast<double>(lc.late) / static_cast<double>(lc.useful);
        }

    private:
        static uint32_t hash_cl(uint64_t cl) {
            cl ^= cl >> 33;
            cl *= 0xff51afd7ed558ccdULL;
            cl ^= cl >> 33;
            return static_cast<uint32_t>(cl);
        }

        void update_counter(uint8_t s, uint8_t b, bool bw_hi, bool useful) {
            if (s >= MAX_SPECS) return;
            auto& c = counters_[s][b & 7u][bw_hi ? 1 : 0];
            if (c.total >= 512) {
                c.hits = static_cast<uint16_t>((c.hits + 1) >> 1);
                c.total = static_cast<uint16_t>(std::max<uint16_t>(2, (c.total + 1) >> 1));
            }
            ++c.total;
            if (useful) ++c.hits;
        }

        void update_late(uint8_t s, uint8_t b, bool bw_hi, bool is_late) {
            if (s >= MAX_SPECS) return;
            auto& lc = late_counters_[s][b & 7u][bw_hi ? 1 : 0];
            if (lc.useful >= 512) {
                lc.late = static_cast<uint16_t>((lc.late + 1) >> 1);
                lc.useful = static_cast<uint16_t>(std::max<uint16_t>(2, (lc.useful + 1) >> 1));
            }
            ++lc.useful;
            if (is_late) ++lc.late;
        }

        uint8_t head_ = 0;
        std::array<RingEntry, RING_SIZE> ring_{};
        std::array<uint32_t, RING_SIZE> issue_cycles_{};
        std::array<std::array<std::array<BucketCounter, 2>, MAX_BUCKETS>, MAX_SPECS> counters_{};
        std::array<std::array<std::array<LateCounter, 2>, MAX_BUCKETS>, MAX_SPECS> late_counters_{};
    };

    static constexpr size_t TUNING_STORAGE_BYTES =
        CreditTracker::TIMING_STORAGE_BYTES +
        agent_l2c_ns::PcThrottleFilter::STORAGE_BYTES +
        agent_l2c_ns::BwCongestionMonitor::STORAGE_BYTES +
        agent_l2c_ns::TrueBwL2Policy::STORAGE_BYTES;  // 1024 + 512 + 4096 + 64 + 128 = 5,824 bytes

    static_assert(TUNING_STORAGE_BYTES == 5824,
                  "tuning storage addition must be exactly 5,824 bytes");
    static_assert(TUNING_STORAGE_BYTES <= 6144,
                  "tuning storage addition exceeds 6 KB cap!");

    // Compile-time enforced DPC-4 128 KB L2C hardware budget!
    // Total = 4,096 + 16 + 12,288 + 4,096 + 64 + 128 + 4,160 + 32,768 + 25,920 + 26,432 + 12,304 + 7,296 = 129,568 bytes (126.53 KB)
    static constexpr size_t HW_STORAGE_BYTES =
        CreditTracker::STORAGE_BYTES +
        agent_l2c_ns::NextLineSpecialist::STORAGE_BYTES +
        agent_l2c_ns::IpStrideSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PcThrottleFilter::STORAGE_BYTES +
        agent_l2c_ns::BwCongestionMonitor::STORAGE_BYTES +
        agent_l2c_ns::TrueBwL2Policy::STORAGE_BYTES +
        agent_l2c_ns::AdaptiveLookaheadController::STORAGE_BYTES +
        agent_l2c_ns::PageDeltaSigSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PageBopSpatialSpecialist::STORAGE_BYTES +
        agent_l2c_ns::RLTileOffsetSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PageFootprintVelocitySpecialist::STORAGE_BYTES +
        agent_l2c_ns::TimelinessLeadStreamer::STORAGE_BYTES;

    static_assert(HW_STORAGE_BYTES == 129568,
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
    CreditTracker credit_{};
    agent_l2c_ns::PcThrottleFilter pc_filter_{};
    agent_l2c_ns::BwCongestionMonitor bw_mon_{};
    agent_l2c_ns::TrueBwL2Policy bw_policy_{};
    agent_l2c_ns::AdaptiveLookaheadController lookahead_ctrl_{};
    agent_l2c_ns::NextLineSpecialist s0_next_line_{};
    agent_l2c_ns::IpStrideSpecialist s1_ip_stride_{};
    agent_l2c_ns::PageDeltaSigSpecialist s2_page_delta_sig_{};
    agent_l2c_ns::PageBopSpatialSpecialist s3_page_bop_spatial_{};
    agent_l2c_ns::RLTileOffsetSpecialist s4_rl_tile_offset_{};
    agent_l2c_ns::PageFootprintVelocitySpecialist s5_page_footprint_velocity_{};
    agent_l2c_ns::TimelinessLeadStreamer s6_lead_streamer_{};

    // Out-of-band diagnostic probe (null during train_gate & held_out_test!)
    std::unique_ptr<agent_l2c_ns::ResidualProbe> probe_;
};

#endif  // AGENT_L2C_H
