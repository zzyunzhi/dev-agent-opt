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

    // Closed-loop hardware credit & timeliness tracker (5,120 bytes):
    // - 128 sets x 4 ways = 512 entries (4,096 B: 3,072 B tags/meta/lru + 1,024 B issue_q4 timestamps)
    // - 512 B precision counters (8x8x2 BucketCounter)
    // - 512 B timeliness counters (8x8x2 LateCounter)
    struct CreditTracker {
        static constexpr size_t MAX_SPECS = 8;
        static constexpr size_t MAX_BUCKETS = 8;
        static constexpr size_t NUM_SETS = 128;
        static constexpr size_t NUM_WAYS = 4;
        static constexpr size_t TABLE_ENTRIES = NUM_SETS * NUM_WAYS;  // 512

        struct CreditEntry {
            uint16_t cl_tag16 = 0;   // 2B: upper 16 bits of hash_cl64(cl_addr), non-zero
            uint16_t issue_q4 = 0;   // 2B: (now_cycle >> 2) & 0xFFFFu (262,144-cycle wrap, 4-cycle precision)
            uint16_t pc_sig = 0;     // 2B: bits[9:0]=pc_idx, bits[15:10]=pc_tag6 (0=untracked)
            uint8_t meta = 0;        // 1B: [2:0]=spec_id, [5:3]=bucket_id, [6]=bw_hi, [7]=fill_l2
            uint8_t state_lru = 0;   // 1B: [2:0]=state (0=empty,1=issued,2=demanded_inflight,3=filled,4=done), [4:3]=lru (0..3)

            uint8_t spec_id() const { return meta & 0x07u; }
            uint8_t bucket_id() const { return (meta >> 3) & 0x07u; }
            bool bw_hi() const { return ((meta >> 6) & 1u) != 0u; }
            bool fill_l2() const { return ((meta >> 7) & 1u) != 0u; }
            uint8_t state() const { return state_lru & 0x07u; }
            uint8_t lru() const { return (state_lru >> 3) & 0x03u; }
            void set_state(uint8_t st) {
                state_lru = static_cast<uint8_t>((state_lru & ~0x07u) | (st & 0x07u));
            }
            void set_lru(uint8_t r) {
                state_lru = static_cast<uint8_t>((state_lru & ~0x18u) | ((r & 0x03u) << 3));
            }
        };
        static_assert(sizeof(CreditEntry) == 8, "CreditEntry must be exactly 8 bytes");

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

        // 512 x 6 B (tag16 + pc_sig + meta + state_lru) + 8x8x2 x 4 B = 3,584 bytes
        static constexpr size_t BASE_STORAGE_BYTES =
            TABLE_ENTRIES * (sizeof(CreditEntry) - sizeof(uint16_t)) +
            MAX_SPECS * MAX_BUCKETS * 2 * sizeof(BucketCounter);

        // 512 x 2 B (issue_q4 timestamps) + 8x8x2 x 4 B (LateCounter) = 1,536 bytes
        static constexpr size_t TIMING_STORAGE_BYTES =
            TABLE_ENTRIES * sizeof(uint16_t) +
            MAX_SPECS * MAX_BUCKETS * 2 * sizeof(LateCounter);

        static constexpr size_t STORAGE_BYTES = BASE_STORAGE_BYTES + TIMING_STORAGE_BYTES;  // 5,120 bytes

        void reset() {
            for (size_t s = 0; s < NUM_SETS; ++s) {
                for (size_t w = 0; w < NUM_WAYS; ++w) {
                    table_[s][w] = CreditEntry{};
                    table_[s][w].set_lru(static_cast<uint8_t>(w));
                }
            }
            for (auto& s : counters_)
                for (auto& b : s)
                    for (auto& c : b) c = BucketCounter{};
            for (auto& s : late_counters_)
                for (auto& b : s)
                    for (auto& lc : b) lc = LateCounter{};
        }

        // Long-horizon periodic decay: every 1,024 accesses decay 1 of 128 (s,b,bw) buckets
        // (full sweep every 131,072 accesses = ~3M-5M insts).
        void periodic_decay(uint64_t access_seq) {
            if ((access_seq & 1023u) != 0u) return;
            const size_t idx = static_cast<size_t>((access_seq >> 10) & 127u);
            const size_t s = (idx >> 4) & 7u;
            const size_t b = (idx >> 1) & 7u;
            const size_t bw = idx & 1u;
            auto& c = counters_[s][b][bw];
            if (c.total >= 64u) {
                c.hits = static_cast<uint16_t>(std::max<uint16_t>(1u, static_cast<uint16_t>(c.hits >> 1)));
                c.total = static_cast<uint16_t>(std::max<uint16_t>(4u, static_cast<uint16_t>(c.total >> 1)));
                if (c.hits > c.total) c.hits = c.total;
            }
            auto& lc = late_counters_[s][b][bw];
            if (lc.useful >= 64u) {
                lc.late = static_cast<uint16_t>(std::max<uint16_t>(1u, static_cast<uint16_t>(lc.late >> 1)));
                lc.useful = static_cast<uint16_t>(std::max<uint16_t>(4u, static_cast<uint16_t>(lc.useful >> 1)));
                if (lc.late > lc.useful) lc.late = lc.useful;
            }
        }

        bool is_inflight(uint64_t cl_addr) const {
            const uint64_t h = hash_cl64(cl_addr);
            const uint16_t tag = make_tag16(h);
            const auto& set = table_[set_index(h)];
            for (size_t w = 0; w < NUM_WAYS; ++w) {
                const uint8_t st = set[w].state();
                if ((st == 1u || st == 2u || st == 3u) && set[w].cl_tag16 == tag) {
                    return true;
                }
            }
            return false;
        }

        void record_issue(uint64_t cl_addr, uint8_t spec_id, uint8_t bucket_id,
                          bool bw_hi, bool fill_l2, uint16_t pc_sig, uint64_t now_cycle,
                          uint32_t avg_fill_lat,
                          agent_l2c_ns::PcThrottleFilter& pc_filter,
                          agent_l2c_ns::TrueBwL2Policy& bw_policy) {
            const uint64_t h = hash_cl64(cl_addr);
            const uint16_t tag = make_tag16(h);
            auto& set = table_[set_index(h)];
            const uint32_t stale_thresh = std::clamp<uint32_t>(avg_fill_lat * 8u, 1024u, 8192u);

            // Victim priority:
            // (1) matching cl_tag16 or state == 0 (empty) or state == 4 (done)
            // (2) oldest stale way (elapsed >= stale_thresh)
            // (3) LRU way (lru == 3)
            size_t victim = NUM_WAYS;
            size_t free_way = NUM_WAYS;
            size_t oldest_stale_way = NUM_WAYS;
            uint32_t oldest_stale_elapsed = 0;
            size_t lru_way = 0;
            uint8_t max_lru = 0;

            for (size_t w = 0; w < NUM_WAYS; ++w) {
                const auto& e = set[w];
                const uint8_t st = e.state();
                if (st != 0u && e.cl_tag16 == tag) {
                    victim = w;
                    break;
                }
                if (st == 0u || st == 4u) {
                    if (free_way == NUM_WAYS || (st == 0u && set[free_way].state() != 0u)) {
                        free_way = w;
                    }
                } else {
                    const uint32_t elapsed = elapsed_cycles(now_cycle, e.issue_q4);
                    const uint32_t way_thresh =
                        (st == 3u) ? (stale_thresh << 1) : stale_thresh;
                    if (elapsed >= way_thresh &&
                        (oldest_stale_way == NUM_WAYS || elapsed > oldest_stale_elapsed)) {
                        oldest_stale_way = w;
                        oldest_stale_elapsed = elapsed;
                    }
                }
                const uint8_t r = e.lru();
                if (r >= max_lru) {
                    max_lru = r;
                    lru_way = w;
                }
            }

            if (victim == NUM_WAYS) {
                if (free_way != NUM_WAYS) {
                    victim = free_way;
                } else if (oldest_stale_way != NUM_WAYS) {
                    victim = oldest_stale_way;
                } else {
                    victim = lru_way;
                }
            }

            auto& slot = set[victim];
            const uint8_t old_state = slot.state();
            if (old_state == 1u || old_state == 3u) {
                // Wrap-safe outcome accounting: NEVER falsely charge young inflight prefetches
                // as useless during high-MLP / high-latency bursts; charge state==3 only if >= 2x stale_thresh.
                const uint32_t elapsed = elapsed_cycles(now_cycle, slot.issue_q4);
                const bool verified_stale =
                    (old_state == 1u) ? (elapsed >= stale_thresh)
                                      : (elapsed >= (stale_thresh << 1));
                if (verified_stale) {
                    const bool bh = slot.bw_hi();
                    update_counter(slot.spec_id(), slot.bucket_id(), bh, false);
                    pc_filter.record_outcome(slot.pc_sig, false);
                    bw_policy.record_core_outcome(false, bh);
                    if (slot.pc_sig == agent_l2c_ns::TrueBwL2Policy::kZeroPcSig) {
                        bw_policy.record_zero_pc_outcome(false);
                    }
                }
            }

            slot.cl_tag16 = tag;
            slot.issue_q4 = encode_q4(now_cycle);
            slot.pc_sig = pc_sig;
            slot.meta = static_cast<uint8_t>((spec_id & 0x07u) |
                                             ((bucket_id & 0x07u) << 3) |
                                             (bw_hi ? 0x40u : 0u) |
                                             (fill_l2 ? 0x80u : 0u));
            slot.set_state(1u);
            touch_mru(set, victim);
        }

        bool on_demand(uint64_t cl_addr, uint64_t now_cycle, bool cache_hit,
                       bool useful_prefetch, uint32_t avg_fill_lat,
                       agent_l2c_ns::PcThrottleFilter& pc_filter,
                       agent_l2c_ns::TrueBwL2Policy& bw_policy) {
            const uint64_t h = hash_cl64(cl_addr);
            const uint16_t tag = make_tag16(h);
            auto& set = table_[set_index(h)];
            for (size_t w = 0; w < NUM_WAYS; ++w) {
                auto& slot = set[w];
                const uint8_t st = slot.state();
                if ((st == 1u || st == 3u) && slot.cl_tag16 == tag) {
                    if (st == 1u && cache_hit && !useful_prefetch) {
                        // Line was already resident in L2 before prefetch filled (redundant)
                        slot.set_state(4u);
                        return false;
                    }
                    const uint32_t elapsed = elapsed_cycles(now_cycle, slot.issue_q4);
                    const bool is_late =
                        (slot.fill_l2() && !cache_hit) || (elapsed < (avg_fill_lat >> 1));
                    const uint8_t s = slot.spec_id();
                    const uint8_t b = slot.bucket_id();
                    const bool bh = slot.bw_hi();
                    const uint16_t tracked_sig = slot.pc_sig;
                    slot.set_state((st == 1u) ? 2u : 4u);
                    update_counter(s, b, bh, true);
                    update_late(s, b, bh, is_late);
                    pc_filter.record_outcome(tracked_sig, true);
                    bw_policy.record_core_outcome(true, bh);
                    if (s == 1u) {
                        bw_policy.record_stride_timeliness(true, is_late);
                    }
                    if (tracked_sig == agent_l2c_ns::TrueBwL2Policy::kZeroPcSig) {
                        bw_policy.record_zero_pc_outcome(true);
                        return true;
                    }
                    return false;
                }
            }
            return false;
        }

        // Called on L2C cache fill: returns measured prefetch fill latency (0 if untracked).
        // Note: in ChampSim, a late prefetch merged with a demand may fill with prefetch == 0.
        uint32_t on_cache_fill(uint64_t cl_addr, bool is_prefetch, uint64_t now_cycle) {
            const uint64_t h = hash_cl64(cl_addr);
            const uint16_t tag = make_tag16(h);
            auto& set = table_[set_index(h)];
            for (size_t w = 0; w < NUM_WAYS; ++w) {
                auto& slot = set[w];
                const uint8_t st = slot.state();
                if ((st == 1u || st == 2u) && slot.cl_tag16 == tag) {
                    const uint32_t lat = elapsed_cycles(now_cycle, slot.issue_q4);
                    if (st == 1u && is_prefetch) {
                        slot.set_state(3u);  // filled into L2, waiting for demand
                    } else {
                        slot.set_state(4u);  // merged late fill or demand fill
                    }
                    return lat;
                }
            }
            return 0;
        }

        // Called when an L2C line is evicted: catch unused prefetch fills immediately
        uint16_t on_evict_l2(uint64_t evicted_cl, agent_l2c_ns::PcThrottleFilter& pc_filter,
                             agent_l2c_ns::TrueBwL2Policy& bw_policy) {
            if (evicted_cl == 0) return 0u;
            const uint64_t h = hash_cl64(evicted_cl);
            const uint16_t tag = make_tag16(h);
            auto& set = table_[set_index(h)];
            for (size_t w = 0; w < NUM_WAYS; ++w) {
                auto& slot = set[w];
                if (slot.state() == 3u && slot.cl_tag16 == tag) {
                    const uint16_t evicted_pc_sig = slot.pc_sig;
                    const bool bh = slot.bw_hi();
                    slot.set_state(0u);
                    update_counter(slot.spec_id(), slot.bucket_id(), bh, false);
                    pc_filter.record_outcome(evicted_pc_sig, false);
                    bw_policy.record_core_outcome(false, bh);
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
        static uint64_t hash_cl64(uint64_t cl) {
            cl ^= cl >> 33;
            cl *= 0xff51afd7ed558ccdULL;
            cl ^= cl >> 33;
            cl *= 0xc4ceb9fe1a85ec53ULL;
            cl ^= cl >> 33;
            return cl;
        }

        static size_t set_index(uint64_t h) {
            return static_cast<size_t>(h & (NUM_SETS - 1u));
        }

        static uint16_t make_tag16(uint64_t h) {
            uint16_t tag = static_cast<uint16_t>(h >> 48);
            if (tag == 0u) tag = 1u;
            return tag;
        }

        static uint16_t encode_q4(uint64_t now_cycle) {
            return static_cast<uint16_t>((now_cycle >> 2) & 0xFFFFu);
        }

        static uint32_t elapsed_cycles(uint64_t now_cycle, uint16_t issue_q4) {
            const uint16_t delta_q4 = static_cast<uint16_t>(encode_q4(now_cycle) - issue_q4);
            return static_cast<uint32_t>(delta_q4) << 2;
        }

        static void touch_mru(std::array<CreditEntry, NUM_WAYS>& set, size_t hit_way) {
            const uint8_t old_lru = set[hit_way].lru();
            if (old_lru == 0u) return;
            for (size_t w = 0; w < NUM_WAYS; ++w) {
                const uint8_t r = set[w].lru();
                if (r < old_lru) {
                    set[w].set_lru(static_cast<uint8_t>(r + 1u));
                }
            }
            set[hit_way].set_lru(0u);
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

        std::array<std::array<CreditEntry, NUM_WAYS>, NUM_SETS> table_{};
        std::array<std::array<std::array<BucketCounter, 2>, MAX_BUCKETS>, MAX_SPECS> counters_{};
        std::array<std::array<std::array<LateCounter, 2>, MAX_BUCKETS>, MAX_SPECS> late_counters_{};
    };

    static_assert(CreditTracker::BASE_STORAGE_BYTES == 3584,
                  "CreditTracker base storage must be exactly 3,584 bytes");
    static_assert(CreditTracker::TIMING_STORAGE_BYTES == 1536,
                  "CreditTracker timing storage must be exactly 1,536 bytes");
    static_assert(CreditTracker::STORAGE_BYTES == 5120,
                  "CreditTracker storage must be exactly 5,120 bytes");
    static_assert(sizeof(CreditTracker) == CreditTracker::STORAGE_BYTES,
                  "CreditTracker sizeof must be exactly 5,120 bytes");

    static constexpr size_t TUNING_STORAGE_BYTES =
        CreditTracker::TIMING_STORAGE_BYTES +
        agent_l2c_ns::PcThrottleFilter::STORAGE_BYTES +
        agent_l2c_ns::BwCongestionMonitor::STORAGE_BYTES +
        agent_l2c_ns::TrueBwL2Policy::STORAGE_BYTES;  // 1536 + 4096 + 64 + 128 = 5,824 bytes

    static_assert(TUNING_STORAGE_BYTES == 5824,
                  "tuning storage addition must be exactly 5,824 bytes");
    static_assert(TUNING_STORAGE_BYTES <= 6144,
                  "tuning storage addition exceeds 6 KB cap!");

    // Compile-time enforced DPC-4 128 KB L2C hardware budget!
    // Total = 5,120 + 16 + 12,288 + 4,096 + 64 + 128 + 4,160 + 32,768 + 30,784 + 18,752 + 12,304 + 7,296 = 127,776 bytes (124.78 KB)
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

    static_assert(HW_STORAGE_BYTES == 127776,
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
