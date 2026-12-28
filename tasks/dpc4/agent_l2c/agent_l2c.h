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
#include "specialists/tuning_adaptive_lookahead.hpp"
#include "specialists/tuning_bw_timeliness.hpp"
#include "specialists/tuning_q_arbiter_bw.hpp"
#include "types.hpp"

struct agent_l2c : public champsim::modules::prefetcher {
public:
    using champsim::modules::prefetcher::prefetcher;

    // Closed-loop O(1) 512-entry (128x4) set-associative hardware credit & timeliness tracker (7,296 bytes):
    // - 4,096 B ring_ (512 x 8 B)
    // - 2,048 B issue_cycles_ (512 x 4 B)
    // -   512 B counters_ (8x8x2 x 4 B)
    // -   512 B late_counters_ (8x8x2 x 4 B)
    // -   128 B set_cursor_ (128 x 1 B)
    // Net upgrade over R1/R2 256-entry ring (4,096 B): +3,200 bytes.
    struct CreditTracker {
        static constexpr size_t MAX_SPECS = 8;
        static constexpr size_t MAX_BUCKETS = 8;
        static constexpr size_t NUM_SETS = 128;
        static constexpr size_t WAYS = 4;
        static constexpr size_t RING_SIZE = NUM_SETS * WAYS;  // 512 entries

        struct RingEntry {
            uint32_t cl_tag = 0;  // 4B hashed cache-line tag
            uint16_t pc_sig = 0;  // 2B: pc_sig when !is_zero_pc, page_sig when is_zero_pc
            uint8_t meta = 0;     // 1B: [2:0]=spec_id, [5:3]=bucket_id, [6]=bw_hi, [7]=fill_l2
            uint8_t state = 0;    // 1B: [2:0]=life_state(0..4), [4:3]=bw_tier(0..3), [5]=is_zero_pc, [6]=consensus

            uint8_t spec_id() const { return meta & 0x07u; }
            uint8_t bucket_id() const { return (meta >> 3) & 0x07u; }
            bool bw_hi() const { return ((meta >> 6) & 1u) != 0u; }
            bool fill_l2() const { return ((meta >> 7) & 1u) != 0u; }

            uint8_t life_state() const { return state & 0x07u; }
            uint8_t bw_tier() const { return (state >> 3) & 0x03u; }
            bool is_zero_pc() const { return ((state >> 5) & 1u) != 0u; }
            bool is_consensus() const { return ((state >> 6) & 1u) != 0u; }

            void set_life_state(uint8_t s) {
                state = static_cast<uint8_t>((state & ~0x07u) | (s & 0x07u));
            }
            void pack_state(uint8_t life, uint8_t tier, bool zero_pc, bool consensus) {
                state = static_cast<uint8_t>((life & 0x07u) |
                                             ((tier & 0x03u) << 3) |
                                             (zero_pc ? 0x20u : 0u) |
                                             (consensus ? 0x40u : 0u));
            }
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

        static constexpr size_t R1_TIMING_STORAGE_BYTES =
            256 * sizeof(uint32_t) +
            MAX_SPECS * MAX_BUCKETS * 2 * sizeof(LateCounter);  // 1,024 + 512 = 1,536 bytes

        static constexpr size_t SET_ASSOC_UPGRADE_BYTES =
            256 * sizeof(RingEntry) +
            256 * sizeof(uint32_t) +
            NUM_SETS * sizeof(uint8_t);  // 2,048 + 1,024 + 128 = 3,200 bytes

        static constexpr size_t STORAGE_BYTES =
            RING_SIZE * sizeof(RingEntry) +
            RING_SIZE * sizeof(uint32_t) +
            MAX_SPECS * MAX_BUCKETS * 2 * sizeof(BucketCounter) +
            MAX_SPECS * MAX_BUCKETS * 2 * sizeof(LateCounter) +
            NUM_SETS * sizeof(uint8_t);  // 7,296 bytes

        static_assert(STORAGE_BYTES == 7296, "CreditTracker must be exactly 7,296 bytes");

        void reset() {
            for (auto& e : ring_) e = RingEntry{};
            for (auto& c : issue_cycles_) c = 0;
            for (auto& s : counters_)
                for (auto& b : s)
                    for (auto& c : b) c = BucketCounter{};
            for (auto& s : late_counters_)
                for (auto& b : s)
                    for (auto& lc : b) lc = LateCounter{};
            for (auto& cur : set_cursor_) cur = 0;
        }

        bool is_inflight(uint64_t cl_addr) const {
            const uint32_t tag = hash_cl(cl_addr);
            const size_t base = static_cast<size_t>(tag & (NUM_SETS - 1u)) * WAYS;
            for (size_t w = 0; w < WAYS; ++w) {
                const auto& slot = ring_[base + w];
                const uint8_t ls = slot.life_state();
                if ((ls == 1u || ls == 2u || ls == 3u) && slot.cl_tag == tag) {
                    return true;
                }
            }
            return false;
        }

        template <typename ArbiterT>
        void record_issue(uint64_t cl_addr, uint8_t spec_id, uint8_t bucket_id,
                          bool bw_hi, bool fill_l2, uint16_t sig, uint8_t bw_tier,
                          bool is_zero_pc, bool consensus, uint64_t now_cycle,
                          agent_l2c_ns::PcThrottleFilter& pc_filter,
                          ArbiterT& arbiter) {
            const uint32_t tag = hash_cl(cl_addr);
            const size_t set_idx = static_cast<size_t>(tag & (NUM_SETS - 1u));
            const size_t base = set_idx * WAYS;
            const uint8_t cur = set_cursor_[set_idx] & 3u;

            // Prefer free/done way (0 or 4), then demanded-inflight (2), else oldest active (1 or 3)
            size_t vic = WAYS;
            for (size_t k = 0; k < WAYS; ++k) {
                const size_t w = (cur + k) & 3u;
                const uint8_t ls = ring_[base + w].life_state();
                if (ls == 0u || ls == 4u) {
                    vic = w;
                    break;
                }
            }
            if (vic == WAYS) {
                uint32_t max_age = 0;
                for (size_t k = 0; k < WAYS; ++k) {
                    const size_t w = (cur + k) & 3u;
                    if (ring_[base + w].life_state() == 2u) {
                        const uint32_t age =
                            static_cast<uint32_t>(now_cycle) - issue_cycles_[base + w];
                        if (vic == WAYS || age >= max_age) {
                            max_age = age;
                            vic = w;
                        }
                    }
                }
            }
            if (vic == WAYS) {
                // All 4 ways are active (1 or 3): evict oldest entry (round-robin tie-break)
                uint32_t max_age = 0;
                for (size_t k = 0; k < WAYS; ++k) {
                    const size_t w = (cur + k) & 3u;
                    const uint32_t age =
                        static_cast<uint32_t>(now_cycle) - issue_cycles_[base + w];
                    if (vic == WAYS || age > max_age) {
                        max_age = age;
                        vic = w;
                    }
                }
            }

            const size_t idx = base + vic;
            auto& slot = ring_[idx];
            const uint8_t old_ls = slot.life_state();
            if (old_ls == 1u || old_ls == 3u) {
                // Evicted from tracker without demand hit -> useless prefetch
                update_counter(slot.spec_id(), slot.bucket_id(), slot.bw_hi(), false);
                if (!slot.is_zero_pc()) {
                    pc_filter.record_outcome(slot.pc_sig, false);
                }
                arbiter.on_outcome(slot.spec_id(), slot.bucket_id(), slot.bw_tier(),
                                   /*useful=*/false, /*is_late=*/false,
                                   slot.pc_sig, slot.is_zero_pc());
            }

            slot.cl_tag = tag;
            slot.pc_sig = sig;
            slot.meta = static_cast<uint8_t>((spec_id & 0x07u) |
                                             ((bucket_id & 0x07u) << 3) |
                                             (bw_hi ? 0x40u : 0u) |
                                             (fill_l2 ? 0x80u : 0u));
            slot.pack_state(1u, bw_tier, is_zero_pc, consensus);
            issue_cycles_[idx] = static_cast<uint32_t>(now_cycle);
            set_cursor_[set_idx] = static_cast<uint8_t>((vic + 1u) & 3u);
        }

        template <typename ArbiterT>
        void on_demand(uint64_t cl_addr, uint64_t now_cycle, bool cache_hit,
                       bool useful_prefetch, uint32_t avg_fill_lat,
                       agent_l2c_ns::PcThrottleFilter& pc_filter,
                       ArbiterT& arbiter) {
            const uint32_t tag = hash_cl(cl_addr);
            const size_t base = static_cast<size_t>(tag & (NUM_SETS - 1u)) * WAYS;
            for (size_t w = 0; w < WAYS; ++w) {
                const size_t idx = base + w;
                auto& slot = ring_[idx];
                const uint8_t ls = slot.life_state();
                if ((ls == 1u || ls == 3u) && slot.cl_tag == tag) {
                    if (ls == 1u && cache_hit && !useful_prefetch) {
                        // Line was already resident in L2 before prefetch filled (redundant)
                        slot.set_life_state(4u);
                        break;
                    }
                    const uint32_t elapsed =
                        static_cast<uint32_t>(now_cycle) - issue_cycles_[idx];
                    const bool is_late =
                        (slot.fill_l2() && !cache_hit) || (elapsed < (avg_fill_lat >> 1));
                    const uint8_t s = slot.spec_id();
                    const uint8_t b = slot.bucket_id();
                    const bool bh = slot.bw_hi();
                    const uint8_t tier = slot.bw_tier();
                    const bool zero_pc = slot.is_zero_pc();
                    const uint16_t sig = slot.pc_sig;
                    slot.set_life_state((ls == 1u) ? 2u : 4u);
                    update_counter(s, b, bh, true);
                    update_late(s, b, bh, is_late);
                    if (!zero_pc) {
                        pc_filter.record_outcome(sig, true);
                    }
                    arbiter.on_outcome(s, b, tier, /*useful=*/true, is_late, sig, zero_pc);
                    break;
                }
            }
        }

        // Called on L2C cache fill: returns measured prefetch fill latency (0 if untracked).
        // Note: in ChampSim, a late prefetch merged with a demand may fill with prefetch == 0.
        uint32_t on_cache_fill(uint64_t cl_addr, bool is_prefetch, uint64_t now_cycle) {
            const uint32_t tag = hash_cl(cl_addr);
            const size_t base = static_cast<size_t>(tag & (NUM_SETS - 1u)) * WAYS;
            for (size_t w = 0; w < WAYS; ++w) {
                const size_t idx = base + w;
                auto& slot = ring_[idx];
                const uint8_t ls = slot.life_state();
                if ((ls == 1u || ls == 2u) && slot.cl_tag == tag) {
                    const uint32_t lat =
                        static_cast<uint32_t>(now_cycle) - issue_cycles_[idx];
                    if (ls == 1u && is_prefetch) {
                        slot.set_life_state(3u);  // filled into L2, waiting for demand
                    } else {
                        slot.set_life_state(4u);  // merged late fill or demand fill
                    }
                    return lat;
                }
            }
            return 0;
        }

        // Called when an L2C line is evicted: catch unused prefetch fills immediately
        template <typename ArbiterT>
        void on_evict_l2(uint64_t evicted_cl, agent_l2c_ns::PcThrottleFilter& pc_filter,
                         ArbiterT& arbiter) {
            if (evicted_cl == 0) return;
            const uint32_t tag = hash_cl(evicted_cl);
            const size_t base = static_cast<size_t>(tag & (NUM_SETS - 1u)) * WAYS;
            for (size_t w = 0; w < WAYS; ++w) {
                const size_t idx = base + w;
                auto& slot = ring_[idx];
                if (slot.life_state() == 3u && slot.cl_tag == tag) {
                    const uint8_t s = slot.spec_id();
                    const uint8_t b = slot.bucket_id();
                    const bool bh = slot.bw_hi();
                    const uint8_t tier = slot.bw_tier();
                    const bool zero_pc = slot.is_zero_pc();
                    const uint16_t sig = slot.pc_sig;
                    slot.set_life_state(0u);
                    update_counter(s, b, bh, false);
                    if (!zero_pc) {
                        pc_filter.record_outcome(sig, false);
                    }
                    arbiter.on_outcome(s, b, tier, /*useful=*/false, /*is_late=*/false,
                                       sig, zero_pc);
                    break;
                }
            }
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

        std::array<RingEntry, RING_SIZE> ring_{};
        std::array<uint32_t, RING_SIZE> issue_cycles_{};
        std::array<std::array<std::array<BucketCounter, 2>, MAX_BUCKETS>, MAX_SPECS> counters_{};
        std::array<std::array<std::array<LateCounter, 2>, MAX_BUCKETS>, MAX_SPECS> late_counters_{};
        std::array<uint8_t, NUM_SETS> set_cursor_{};
    };
    static_assert(sizeof(CreditTracker) == CreditTracker::STORAGE_BYTES,
                  "CreditTracker sizeof must match STORAGE_BYTES exactly");

    static constexpr size_t TUNING_STORAGE_BYTES =
        CreditTracker::R1_TIMING_STORAGE_BYTES +
        agent_l2c_ns::PcThrottleFilter::STORAGE_BYTES +
        agent_l2c_ns::BwCongestionMonitor::STORAGE_BYTES;  // 1024 + 512 + 4096 + 64 = 5,696 bytes

    static_assert(TUNING_STORAGE_BYTES == 5696,
                  "tuning_bw_timeliness addition must be exactly 5,696 bytes");
    static_assert(TUNING_STORAGE_BYTES <= 6144,
                  "tuning_bw_timeliness addition exceeds 6 KB cap!");

    static constexpr size_t Q_ARBITER_NET_STORAGE_BYTES =
        CreditTracker::SET_ASSOC_UPGRADE_BYTES +
        agent_l2c_ns::UnifiedQArbiter::STORAGE_BYTES;  // 3,200 + 3,136 = 6,336 bytes

    static_assert(Q_ARBITER_NET_STORAGE_BYTES == 6336,
                  "tuning_q_arbiter_bw net addition must be exactly 6,336 bytes");
    static_assert(Q_ARBITER_NET_STORAGE_BYTES <= 7168,
                  "tuning_q_arbiter_bw net addition exceeds 7 KB cap!");

    // Compile-time enforced DPC-4 128 KB L2C hardware budget!
    // Total = 7,296 + 16 + 12,288 + 4,096 + 64 + 4,160 + 32,768 + 30,784 + 3,136 = 94,608 bytes (92.4 KB)
    static constexpr size_t HW_STORAGE_BYTES =
        CreditTracker::STORAGE_BYTES +
        agent_l2c_ns::NextLineSpecialist::STORAGE_BYTES +
        agent_l2c_ns::IpStrideSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PcThrottleFilter::STORAGE_BYTES +
        agent_l2c_ns::BwCongestionMonitor::STORAGE_BYTES +
        agent_l2c_ns::AdaptiveLookaheadController::STORAGE_BYTES +
        agent_l2c_ns::PageDeltaSigSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PageBopSpatialSpecialist::STORAGE_BYTES +
        agent_l2c_ns::UnifiedQArbiter::STORAGE_BYTES;

    static_assert(HW_STORAGE_BYTES == 94608,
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
    agent_l2c_ns::AdaptiveLookaheadController lookahead_ctrl_{};
    agent_l2c_ns::UnifiedQArbiter arbiter_{};
    agent_l2c_ns::NextLineSpecialist s0_next_line_{};
    agent_l2c_ns::IpStrideSpecialist s1_ip_stride_{};
    agent_l2c_ns::PageDeltaSigSpecialist s2_page_delta_sig_{};
    agent_l2c_ns::PageBopSpatialSpecialist s3_page_bop_spatial_{};

    // Out-of-band diagnostic probe (null during train_gate & held_out_test!)
    std::unique_ptr<agent_l2c_ns::ResidualProbe> probe_;
};

#endif  // AGENT_L2C_H
