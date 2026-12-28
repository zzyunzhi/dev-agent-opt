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
#include "specialists/tuning_adaptive_lookahead.hpp"
#include "specialists/tuning_bw_timeliness.hpp"
#include "specialists/tuning_credit_pollution_guard.hpp"
#include "types.hpp"

struct agent_l2c : public champsim::modules::prefetcher {
public:
    using champsim::modules::prefetcher::prefetcher;

    // Closed-loop wrap-safe 4-way set-associative hardware credit & timeliness tracker (11,520 bytes):
    // - 8,960 B base (1024-entry 256x4 cache + 256B rr_way + 8x8x2 precision counters)
    // - 2,048 B issue_cyc_div4_ (16-bit 4-cycle resolution timestamps, 262,144-cycle wrap window)
    // -   512 B late_counters_ (8x8x2 LateCounter table)
    struct CreditTracker {
        static constexpr size_t MAX_SPECS = 8;
        static constexpr size_t MAX_BUCKETS = 8;
        static constexpr size_t NUM_SETS = 256;
        static constexpr size_t NUM_WAYS = 4;
        static constexpr size_t RING_SIZE = NUM_SETS * NUM_WAYS;  // 1,024 entries

        struct RingEntry {
            uint32_t cl_tag = 0;    // 4B hashed cache-line tag
            uint16_t pc_sig = 0;    // 2B: PC sig (ev.ip!=0) or zero-PC page sig (ev.ip==0)
            uint8_t meta = 0;       // 1B: [2:0]=spec_id, [5:3]=bucket_id, [6]=bw_hi, [7]=fill_l2
            uint8_t state_ctx = 0;  // 1B: [2:0]=state (0..4), [3]=is_zero_pc, [5:4]=pc_ctx_way (0..3), [7:6]=rsv

            uint8_t spec_id() const { return meta & 0x07u; }
            uint8_t bucket_id() const { return (meta >> 3) & 0x07u; }
            bool bw_hi() const { return ((meta >> 6) & 1u) != 0u; }
            bool fill_l2() const { return ((meta >> 7) & 1u) != 0u; }

            uint8_t state() const { return state_ctx & 0x07u; }
            bool is_zero_pc() const { return ((state_ctx >> 3) & 1u) != 0u; }
            uint8_t pc_ctx_way() const { return (state_ctx >> 4) & 0x03u; }
            void set_state(uint8_t st) {
                state_ctx = static_cast<uint8_t>((state_ctx & 0xF8u) | (st & 0x07u));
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

        static constexpr size_t BASE_STORAGE_BYTES =
            RING_SIZE * sizeof(RingEntry) +
            NUM_SETS * sizeof(uint8_t) +
            MAX_SPECS * MAX_BUCKETS * 2 * sizeof(BucketCounter);  // 8192 + 256 + 512 = 8,960 bytes

        static constexpr size_t TIMING_STORAGE_BYTES =
            RING_SIZE * sizeof(uint16_t) +
            MAX_SPECS * MAX_BUCKETS * 2 * sizeof(LateCounter);    // 2048 + 512 = 2,560 bytes

        static constexpr size_t STORAGE_BYTES = BASE_STORAGE_BYTES + TIMING_STORAGE_BYTES;  // 11,520 bytes
        static_assert(BASE_STORAGE_BYTES == 8960, "CreditTracker BASE_STORAGE_BYTES must be 8,960 bytes");
        static_assert(TIMING_STORAGE_BYTES == 2560, "CreditTracker TIMING_STORAGE_BYTES must be 2,560 bytes");
        static_assert(STORAGE_BYTES == 11520, "CreditTracker STORAGE_BYTES must be 11,520 bytes");

        void reset() {
            for (auto& e : ring_) e = RingEntry{};
            for (auto& c : issue_cyc_div4_) c = 0;
            for (auto& r : rr_way_) r = 0;
            for (auto& s : counters_)
                for (auto& b : s)
                    for (auto& c : b) c = BucketCounter{};
            for (auto& s : late_counters_)
                for (auto& b : s)
                    for (auto& lc : b) lc = LateCounter{};
        }

        bool is_inflight(uint64_t cl_addr) const {
            const uint32_t tag = hash_cl(cl_addr);
            const size_t base = static_cast<size_t>(tag & (NUM_SETS - 1u)) * NUM_WAYS;
            for (size_t w = 0; w < NUM_WAYS; ++w) {
                const auto& slot = ring_[base + w];
                const uint8_t st = slot.state();
                if ((st == 1u || st == 2u || st == 3u) && slot.cl_tag == tag) {
                    return true;
                }
            }
            return false;
        }

        void record_issue(uint64_t cl_addr, uint8_t spec_id, uint8_t bucket_id,
                          bool bw_hi, bool fill_l2, uint16_t ctx_sig,
                          bool is_zero_pc, uint8_t ctx_way, uint64_t now_cycle,
                          uint32_t avg_fill_lat,
                          agent_l2c_ns::PcThrottleFilter& pc_filter,
                          agent_l2c_ns::ContextPollutionGuard& poll_guard) {
            const uint32_t tag = hash_cl(cl_addr);
            const size_t set = static_cast<size_t>(tag & (NUM_SETS - 1u));
            const size_t base = set * NUM_WAYS;
            const uint16_t now_div4 = pack_cycle_div4(now_cycle);
            const uint8_t rr = rr_way_[set] & 3u;

            // Victim selection priority across the 4 ways:
            // 1) Free/done (state 0 or 4), then already-accounted (state 2)
            // 2) Expired stale-issued (state 1 past max valid age), then oldest filled-in-L2 unused (state 3)
            // 3) Oldest remaining still-issued (state 1)
            size_t vic_w = NUM_WAYS;
            for (size_t k = 0; k < NUM_WAYS; ++k) {
                const size_t w = (static_cast<size_t>(rr) + k) & 3u;
                const uint8_t st = ring_[base + w].state();
                if (st == 0u || st == 4u) {
                    vic_w = w;
                    break;
                }
            }
            if (vic_w == NUM_WAYS) {
                for (size_t k = 0; k < NUM_WAYS; ++k) {
                    const size_t w = (static_cast<size_t>(rr) + k) & 3u;
                    if (ring_[base + w].state() == 2u) {
                        vic_w = w;
                        break;
                    }
                }
            }
            if (vic_w == NUM_WAYS) {
                uint32_t best_elapsed = 0;
                bool found_exp = false;
                for (size_t k = 0; k < NUM_WAYS; ++k) {
                    const size_t w = (static_cast<size_t>(rr) + k) & 3u;
                    const auto& cand = ring_[base + w];
                    if (cand.state() == 1u) {
                        const uint32_t el = elapsed_from_div4(now_div4, issue_cyc_div4_[base + w]);
                        const uint32_t exp_age = max_valid_age(cand.fill_l2(), avg_fill_lat);
                        if (el >= exp_age && (!found_exp || el > best_elapsed)) {
                            found_exp = true;
                            best_elapsed = el;
                            vic_w = w;
                        }
                    }
                }
            }
            if (vic_w == NUM_WAYS) {
                uint32_t best_elapsed = 0;
                bool found_s3 = false;
                for (size_t k = 0; k < NUM_WAYS; ++k) {
                    const size_t w = (static_cast<size_t>(rr) + k) & 3u;
                    if (ring_[base + w].state() == 3u) {
                        const uint32_t el = elapsed_from_div4(now_div4, issue_cyc_div4_[base + w]);
                        if (!found_s3 || el > best_elapsed) {
                            found_s3 = true;
                            best_elapsed = el;
                            vic_w = w;
                        }
                    }
                }
            }
            if (vic_w == NUM_WAYS) {
                uint32_t best_elapsed = 0;
                vic_w = static_cast<size_t>(rr);
                for (size_t k = 0; k < NUM_WAYS; ++k) {
                    const size_t w = (static_cast<size_t>(rr) + k) & 3u;
                    const uint32_t el = elapsed_from_div4(now_div4, issue_cyc_div4_[base + w]);
                    if (k == 0 || el > best_elapsed) {
                        best_elapsed = el;
                        vic_w = w;
                    }
                }
            }

            rr_way_[set] = static_cast<uint8_t>((vic_w + 1u) & 3u);
            const size_t vic_idx = base + vic_w;
            auto& slot = ring_[vic_idx];
            const uint8_t vic_st = slot.state();

            // Wrap-safe outcome accounting on victim eviction
            if (vic_st == 3u) {
                // Genuinely unused L2 fill -> penalize across all trackers
                const uint8_t s = slot.spec_id();
                const uint8_t b = slot.bucket_id();
                const bool bh = slot.bw_hi();
                const bool zpc = slot.is_zero_pc();
                update_counter(s, b, bh, false);
                if (!zpc && s <= 1u) {
                    pc_filter.record_outcome(slot.pc_sig, false);
                }
                poll_guard.record_outcome(slot.pc_sig, zpc, slot.pc_ctx_way(), false);
            } else if (vic_st == 1u) {
                // Only penalize stale issued lines; silently evict young genuinely in-flight lines!
                const uint32_t elapsed = elapsed_from_div4(now_div4, issue_cyc_div4_[vic_idx]);
                const uint32_t stale_thresh = std::max<uint32_t>(avg_fill_lat * 3u, 384u);
                if (elapsed >= stale_thresh) {
                    const uint8_t s = slot.spec_id();
                    const uint8_t b = slot.bucket_id();
                    const bool bh = slot.bw_hi();
                    const bool zpc = slot.is_zero_pc();
                    update_counter(s, b, bh, false);
                    if (!zpc && s <= 1u) {
                        pc_filter.record_outcome(slot.pc_sig, false);
                    }
                    poll_guard.record_outcome(slot.pc_sig, zpc, slot.pc_ctx_way(), false);
                }
            }

            slot.cl_tag = tag;
            slot.pc_sig = ctx_sig;
            slot.meta = static_cast<uint8_t>((spec_id & 0x07u) |
                                             ((bucket_id & 0x07u) << 3) |
                                             (bw_hi ? 0x40u : 0u) |
                                             (fill_l2 ? 0x80u : 0u));
            slot.state_ctx = static_cast<uint8_t>(1u |
                                                  (is_zero_pc ? 0x08u : 0u) |
                                                  ((ctx_way & 0x03u) << 4));
            issue_cyc_div4_[vic_idx] = now_div4;
        }

        void on_demand(uint64_t cl_addr, uint64_t now_cycle, bool cache_hit,
                       bool useful_prefetch, uint32_t avg_fill_lat,
                       agent_l2c_ns::PcThrottleFilter& pc_filter,
                       agent_l2c_ns::ContextPollutionGuard& poll_guard) {
            const uint32_t tag = hash_cl(cl_addr);
            const size_t base = static_cast<size_t>(tag & (NUM_SETS - 1u)) * NUM_WAYS;
            const uint16_t now_div4 = pack_cycle_div4(now_cycle);
            for (size_t w = 0; w < NUM_WAYS; ++w) {
                const size_t idx = base + w;
                auto& slot = ring_[idx];
                const uint8_t st = slot.state();
                if ((st == 1u || st == 3u) && slot.cl_tag == tag) {
                    const uint32_t elapsed = elapsed_from_div4(now_div4, issue_cyc_div4_[idx]);
                    if (st == 1u && cache_hit && !useful_prefetch) {
                        // Line was already resident in L2 before prefetch filled (redundant issue).
                        // Only penalize spatial speculators (s2..s5) past short L1D/L2 race window.
                        slot.set_state(4u);
                        if (slot.spec_id() >= 2u && elapsed >= 32u) {
                            poll_guard.record_redundant(slot.pc_sig, slot.is_zero_pc(),
                                                        slot.pc_ctx_way());
                        }
                        break;
                    }
                    const uint8_t s = slot.spec_id();
                    const uint8_t b = slot.bucket_id();
                    const bool bh = slot.bw_hi();
                    const bool zpc = slot.is_zero_pc();
                    const uint8_t cway = slot.pc_ctx_way();
                    const uint16_t psig = slot.pc_sig;

                    // Prevent stale/expired state==1 entries (dropped L2 fills or long-evicted LLC
                    // prefetches in the 1024-entry tracker) from being falsely credited as useful hits!
                    if (st == 1u && elapsed > max_valid_age(slot.fill_l2(), avg_fill_lat)) {
                        slot.set_state(4u);
                        update_counter(s, b, bh, false);
                        if (!zpc && s <= 1u) {
                            pc_filter.record_outcome(psig, false);
                        }
                        poll_guard.record_outcome(psig, zpc, cway, false);
                        break;
                    }

                    bool is_late = false;
                    if (st == 3u && cache_hit) {
                        // Already filled into L2 before demand arrived -> timely!
                        is_late = false;
                    } else {
                        is_late = (slot.fill_l2() && !cache_hit) ||
                                  (!cache_hit && elapsed < (avg_fill_lat >> 1));
                    }
                    slot.set_state((st == 1u) ? 2u : 4u);
                    update_counter(s, b, bh, true);
                    update_late(s, b, bh, is_late);
                    if (!zpc && s <= 1u) {
                        pc_filter.record_outcome(psig, true);
                    }
                    poll_guard.record_outcome(psig, zpc, cway, true);
                    break;
                }
            }
        }

        // Called on L2C cache fill: returns measured prefetch fill latency (0 if untracked).
        // Note: in ChampSim, a late prefetch merged with a demand may fill with prefetch == 0.
        uint32_t on_cache_fill(uint64_t cl_addr, bool is_prefetch, uint64_t now_cycle) {
            const uint32_t tag = hash_cl(cl_addr);
            const size_t base = static_cast<size_t>(tag & (NUM_SETS - 1u)) * NUM_WAYS;
            const uint16_t now_div4 = pack_cycle_div4(now_cycle);
            for (size_t w = 0; w < NUM_WAYS; ++w) {
                const size_t idx = base + w;
                auto& slot = ring_[idx];
                const uint8_t st = slot.state();
                if ((st == 1u || st == 2u) && slot.cl_tag == tag) {
                    const uint32_t lat = slot.fill_l2()
                        ? elapsed_from_div4(now_div4, issue_cyc_div4_[idx])
                        : 0u;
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

        // Called when an L2C line is evicted: catch unused prefetch fills immediately in O(4)
        void on_evict_l2(uint64_t evicted_cl,
                         agent_l2c_ns::PcThrottleFilter& pc_filter,
                         agent_l2c_ns::ContextPollutionGuard& poll_guard) {
            if (evicted_cl == 0) return;
            const uint32_t tag = hash_cl(evicted_cl);
            const size_t base = static_cast<size_t>(tag & (NUM_SETS - 1u)) * NUM_WAYS;
            for (size_t w = 0; w < NUM_WAYS; ++w) {
                auto& slot = ring_[base + w];
                if (slot.state() == 3u && slot.cl_tag == tag) {
                    const uint8_t s = slot.spec_id();
                    const uint8_t b = slot.bucket_id();
                    const bool bh = slot.bw_hi();
                    const bool zpc = slot.is_zero_pc();
                    const uint8_t cway = slot.pc_ctx_way();
                    const uint16_t psig = slot.pc_sig;
                    slot.set_state(0u);
                    update_counter(s, b, bh, false);
                    if (!zpc && s <= 1u) {
                        pc_filter.record_outcome(psig, false);
                    }
                    poll_guard.record_outcome(psig, zpc, cway, false);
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

        static uint16_t pack_cycle_div4(uint64_t now_cycle) {
            return static_cast<uint16_t>((now_cycle >> 2) & 0xFFFFu);
        }

        static uint32_t elapsed_from_div4(uint16_t now_div4, uint16_t issue_div4) {
            return (static_cast<uint32_t>(
                        static_cast<uint16_t>(now_div4 - issue_div4)) & 0xFFFFu) << 2;
        }

        static uint32_t max_valid_age(bool fill_l2, uint32_t avg_fill_lat) {
            return fill_l2
                ? std::max<uint32_t>(avg_fill_lat * 4u, 1024u)
                : std::max<uint32_t>(avg_fill_lat * 16u, 6144u);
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

        std::array<RingEntry, RING_SIZE> ring_{};                                            // 8,192 B
        std::array<uint16_t, RING_SIZE> issue_cyc_div4_{};                                   // 2,048 B
        std::array<std::array<std::array<BucketCounter, 2>, MAX_BUCKETS>, MAX_SPECS> counters_{};       // 512 B
        std::array<std::array<std::array<LateCounter, 2>, MAX_BUCKETS>, MAX_SPECS> late_counters_{};    // 512 B
        std::array<uint8_t, NUM_SETS> rr_way_{};                                             //   256 B
    };
    static_assert(sizeof(CreditTracker) == CreditTracker::STORAGE_BYTES,
                  "CreditTracker sizeof must match STORAGE_BYTES exactly");

    static constexpr size_t TUNING_STORAGE_BYTES =
        CreditTracker::TIMING_STORAGE_BYTES +
        agent_l2c_ns::ContextPollutionGuard::STORAGE_BYTES +
        agent_l2c_ns::PcThrottleFilter::STORAGE_BYTES +
        agent_l2c_ns::BwCongestionMonitor::STORAGE_BYTES;  // 2560 + 2624 + 4096 + 64 = 9,344 bytes

    static_assert(TUNING_STORAGE_BYTES == 9344,
                  "tuning state accounting must be exactly 9,344 bytes");

    static constexpr size_t R4_ADDITION_STORAGE_BYTES =
        (CreditTracker::STORAGE_BYTES - 4096u) +
        agent_l2c_ns::ContextPollutionGuard::STORAGE_BYTES;  // 7,424 + 2,624 = 10,048 bytes
    static_assert(R4_ADDITION_STORAGE_BYTES == 10048,
                  "r4_credit_pollution_guard addition must be exactly 10,048 bytes");
    static_assert(R4_ADDITION_STORAGE_BYTES <= 10240,
                  "r4_credit_pollution_guard addition exceeds 10 KB cap!");

    // Compile-time enforced DPC-4 128 KB L2C hardware budget!
    // Total = 11,520 + 16 + 12,288 + 4,096 + 64 + 2,624 + 4,160 + 32,768 + 30,784 + 12,304 = 110,624 bytes (108.0 KB)
    static constexpr size_t HW_STORAGE_BYTES =
        CreditTracker::STORAGE_BYTES +
        agent_l2c_ns::NextLineSpecialist::STORAGE_BYTES +
        agent_l2c_ns::IpStrideSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PcThrottleFilter::STORAGE_BYTES +
        agent_l2c_ns::BwCongestionMonitor::STORAGE_BYTES +
        agent_l2c_ns::ContextPollutionGuard::STORAGE_BYTES +
        agent_l2c_ns::AdaptiveLookaheadController::STORAGE_BYTES +
        agent_l2c_ns::PageDeltaSigSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PageBopSpatialSpecialist::STORAGE_BYTES +
        agent_l2c_ns::PageFootprintVelocitySpecialist::STORAGE_BYTES;

    static_assert(HW_STORAGE_BYTES == 110624,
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
    agent_l2c_ns::ContextPollutionGuard poll_guard_{};
    agent_l2c_ns::AdaptiveLookaheadController lookahead_ctrl_{};
    agent_l2c_ns::NextLineSpecialist s0_next_line_{};
    agent_l2c_ns::IpStrideSpecialist s1_ip_stride_{};
    agent_l2c_ns::PageDeltaSigSpecialist s2_page_delta_sig_{};
    agent_l2c_ns::PageBopSpatialSpecialist s3_page_bop_spatial_{};
    agent_l2c_ns::PageFootprintVelocitySpecialist s5_page_footprint_velocity_{};

    // Out-of-band diagnostic probe (null during train_gate & held_out_test!)
    std::unique_ptr<agent_l2c_ns::ResidualProbe> probe_;
};

#endif  // AGENT_L2C_H
