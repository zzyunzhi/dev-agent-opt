#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "tuning_true_bw_l2_policy.hpp"

namespace agent_l2c_ns {

// Per-PC useful/useless credit table (4,096 bytes) for throttling noisy pointer-chasing PCs
// without disabling streaming PCs.
class PcThrottleFilter {
public:
    static constexpr size_t NUM_ENTRIES = 1024;

    struct PcThrottleEntry {
        uint16_t pc_tag = 0;
        uint8_t useful = 0;
        uint8_t useless = 0;
    };
    static_assert(sizeof(PcThrottleEntry) == 4, "PcThrottleEntry must be exactly 4 bytes");

    static constexpr size_t STORAGE_BYTES = NUM_ENTRIES * sizeof(PcThrottleEntry);  // 4,096 bytes
    static_assert(STORAGE_BYTES == 4096, "PcThrottleFilter must be exactly 4096 bytes");

    void reset() {
        for (auto& e : pc_filter_) e = PcThrottleEntry{};
    }

    static uint32_t hash_pc(uint64_t ip) {
        ip ^= ip >> 33;
        ip *= 0xff51afd7ed558ccdULL;
        ip ^= ip >> 33;
        return static_cast<uint32_t>(ip);
    }

    static uint16_t make_tag(uint32_t h) {
        uint16_t tag = static_cast<uint16_t>((h >> 10) & 0xFFFFu);
        // Guarantee non-zero low 6 bits so tag6 == 0 unambiguously denotes "untracked/no-PC"
        if ((tag & 0x3Fu) == 0u) tag |= 1u;
        return tag;
    }

    // Pack 10-bit table index + 6-bit tag check into 16 bits for CreditTracker::CreditEntry
    // Guarantees non-zero and != TrueBwL2Policy::kZeroPcSig (0xFFFE) for any ip != 0.
    static uint16_t encode_pc_sig(uint64_t ip) {
        if (ip == 0) return 0;
        const uint32_t h = hash_pc(ip);
        const uint16_t idx = static_cast<uint16_t>(h & (NUM_ENTRIES - 1));
        const uint16_t tag = make_tag(h);
        uint16_t sig = static_cast<uint16_t>(idx | ((tag & 0x3Fu) << 10));
        if (sig == 0u) sig = 1u;
        else if (sig == TrueBwL2Policy::kZeroPcSig) sig = 0xFFFDu;
        return sig;
    }

    void on_issue(uint64_t ip) {
        if (ip == 0) return;
        const uint32_t h = hash_pc(ip);
        const size_t idx = h & (NUM_ENTRIES - 1);
        const uint16_t tag = make_tag(h);
        auto& e = pc_filter_[idx];
        if (e.pc_tag == 0) {
            e = PcThrottleEntry{tag, 0, 0};
        } else if (e.pc_tag != tag) {
            // Protect active hot PCs from single-access transient collisions; decay stale entries
            if (static_cast<uint32_t>(e.useful) + static_cast<uint32_t>(e.useless) <= 4u) {
                e = PcThrottleEntry{tag, 0, 0};
            } else {
                if (e.useful > 0) --e.useful;
                if (e.useless > 0) --e.useless;
            }
        }
    }

    void record_outcome(uint16_t pc_sig, bool is_useful) {
        if (pc_sig == 0u || pc_sig == TrueBwL2Policy::kZeroPcSig) return;
        const uint8_t tag6 = static_cast<uint8_t>(pc_sig >> 10);
        if (tag6 == 0) return;
        const size_t idx = pc_sig & (NUM_ENTRIES - 1);
        auto& e = pc_filter_[idx];
        if (e.pc_tag == 0 || static_cast<uint8_t>(e.pc_tag & 0x3Fu) != tag6) return;
        if (e.useful >= 200u || e.useless >= 200u) {
            e.useful = static_cast<uint8_t>(e.useful >> 1);
            e.useless = static_cast<uint8_t>(e.useless >> 1);
        }
        if (is_useful) ++e.useful;
        else ++e.useless;
    }

    // Periodic half-life aging: every 128 accesses decay 1 of 1,024 entries
    // (full table decays by 1 half-life every 131,072 accesses = ~3M-5M insts).
    void periodic_decay(uint64_t access_seq) {
        if ((access_seq & 127u) != 0u) return;
        const size_t idx = static_cast<size_t>((access_seq >> 7) & (NUM_ENTRIES - 1u));
        auto& e = pc_filter_[idx];
        if (e.pc_tag != 0u) {
            e.useful = static_cast<uint8_t>(e.useful >> 1);
            e.useless = static_cast<uint8_t>(e.useless >> 1);
            if (e.useful == 0u && e.useless == 0u) {
                e.pc_tag = 0u;
            }
        }
    }

    bool is_throttled(uint64_t ip) const {
        if (ip == 0) return false;
        const uint32_t h = hash_pc(ip);
        const auto& e = pc_filter_[h & (NUM_ENTRIES - 1)];
        if (e.pc_tag != make_tag(h)) return false;
        return e.useless > 12u &&
               static_cast<uint32_t>(e.useless) > 3u * static_cast<uint32_t>(e.useful);
    }

    bool is_noisy(uint64_t ip) const {
        if (ip == 0) return false;
        const uint32_t h = hash_pc(ip);
        const auto& e = pc_filter_[h & (NUM_ENTRIES - 1)];
        if (e.pc_tag != make_tag(h)) return false;
        return e.useless > 8u && e.useless > e.useful;
    }

private:
    std::array<PcThrottleEntry, NUM_ENTRIES> pc_filter_{};
};

// Sliding 4096-cycle bandwidth & fill-latency congestion monitor (64 bytes).
class BwCongestionMonitor {
public:
    static constexpr uint32_t WINDOW_CYCLES = 4096;
    static constexpr size_t STORAGE_BYTES = 64;

    void reset() {
        current_cycle_ = 0;
        window_start_cycle_ = 0;
        window_misses_ = 0;
        window_fills_ = 0;
        window_prefetches_ = 0;
        window_bw_sum_ = 0;
        window_samples_ = 0;
        prev_window_misses_ = 0;
        prev_window_fills_ = 0;
        avg_fill_lat_ = 120;
        prev_avg_bw_q8_ = 0;
        mshr_occ_q8_ = 0;
        last_dram_bw_ = 0;
        bw_pressure_ = 0;
        probe_ctr_ = 0;
    }

    void on_cycle() {
        ++current_cycle_;
        if (current_cycle_ - window_start_cycle_ >= WINDOW_CYCLES) {
            roll_window();
        }
    }

    void on_access(uint8_t dram_bw, double mshr_occ, bool is_miss) {
        last_dram_bw_ = dram_bw;
        if (is_miss) ++window_misses_;
        window_bw_sum_ += dram_bw;
        ++window_samples_;
        const uint16_t occ_q8 = static_cast<uint16_t>(
            std::clamp(mshr_occ * 256.0, 0.0, 255.0));
        mshr_occ_q8_ = static_cast<uint16_t>((3u * mshr_occ_q8_ + occ_q8) >> 2);
        recompute_pressure();
    }

    void on_prefetch_issue() { ++window_prefetches_; }

    void on_fill(uint32_t measured_lat) {
        ++window_fills_;
        if (measured_lat >= 8u && measured_lat <= 2048u) {
            // 7/8 EMA smoothing for fill latency
            avg_fill_lat_ = (7u * avg_fill_lat_ + measured_lat) >> 3;
            avg_fill_lat_ = std::clamp<uint32_t>(avg_fill_lat_, 32u, 640u);
        }
    }

    uint64_t current_cycle() const { return current_cycle_; }
    uint32_t avg_fill_lat() const { return avg_fill_lat_; }
    uint8_t bw_pressure() const { return bw_pressure_; }
    uint8_t next_probe_ctr() { return probe_ctr_++; }

private:
    void roll_window() {
        prev_window_misses_ = window_misses_;
        prev_window_fills_ = window_fills_;
        if (window_samples_ > 0) {
            const uint32_t q8 = (window_bw_sum_ << 8) / window_samples_;
            prev_avg_bw_q8_ = static_cast<uint16_t>(std::min<uint32_t>(q8, 4095u));
        } else {
            prev_avg_bw_q8_ = static_cast<uint16_t>(prev_avg_bw_q8_ >> 1);
        }
        window_start_cycle_ = current_cycle_;
        window_misses_ = 0;
        window_fills_ = 0;
        window_prefetches_ = 0;
        window_bw_sum_ = 0;
        window_samples_ = 0;
        recompute_pressure();
    }

    void recompute_pressure() {
        // Anchor bw_pressure >= 2 strictly to true DRAM BW so low-BW high-MSHR MLP
        // workloads never falsely trigger bandwidth congestion.
        const uint32_t cur_bw_q8 = static_cast<uint32_t>(last_dram_bw_) << 8;
        const uint32_t eff_bw_q8 = std::max(cur_bw_q8, static_cast<uint32_t>(prev_avg_bw_q8_));
        const uint32_t occ = mshr_occ_q8_;  // 0..255 (218 = 0.85, 225 = 0.88)

        if (eff_bw_q8 >= (12u << 8)) {
            bw_pressure_ = 3;  // saturated
        } else if (eff_bw_q8 >= (10u << 8) || (eff_bw_q8 >= (9u << 8) && occ >= 218u)) {
            bw_pressure_ = 2;  // high
        } else if (eff_bw_q8 >= (6u << 8) || occ >= 225u) {
            bw_pressure_ = 1;  // moderate
        } else {
            bw_pressure_ = 0;  // low
        }
    }

    uint64_t current_cycle_ = 0;       // 8B
    uint64_t window_start_cycle_ = 0;  // 8B
    uint32_t window_misses_ = 0;       // 4B
    uint32_t window_fills_ = 0;        // 4B
    uint32_t window_prefetches_ = 0;   // 4B
    uint32_t window_bw_sum_ = 0;       // 4B
    uint32_t window_samples_ = 0;      // 4B
    uint32_t prev_window_misses_ = 0;  // 4B
    uint32_t prev_window_fills_ = 0;   // 4B
    uint32_t avg_fill_lat_ = 120;      // 4B
    uint16_t prev_avg_bw_q8_ = 0;      // 2B
    uint16_t mshr_occ_q8_ = 0;         // 2B
    uint8_t last_dram_bw_ = 0;         // 1B
    uint8_t bw_pressure_ = 0;          // 1B
    uint8_t probe_ctr_ = 0;            // 1B
    [[maybe_unused]] uint8_t pad_[9]{};  // 9B -> total 64B exact
};
static_assert(sizeof(BwCongestionMonitor) == BwCongestionMonitor::STORAGE_BYTES,
              "BwCongestionMonitor must be exactly 64 bytes");

// Closed-loop timeliness scaling, pollution-gating, and BW-aware fill-routing controller.
struct BwTimelinessController {
    static constexpr const char* NAME = "tuning_bw_timeliness";

    using IssueAction = TrueBwL2Policy::IssueAction;

    // Adaptive lookahead distance (1..4 when bw_pressure <= 1, strictly capped at <= 2 when bw_pressure >= 2)
    static uint8_t compute_lookahead_dist(double acc, double late, uint8_t bw_pressure) {
        uint8_t dist = 1;
        if (late > 0.35 && acc >= 0.45) {
            if (late > 0.65 && acc >= 0.60) {
                dist = 4;
            } else if (late > 0.50 && acc >= 0.52) {
                dist = 3;
            } else {
                dist = 2;
            }
        }
        if (bw_pressure >= 3) {
            dist = 1;
        } else if (bw_pressure == 2) {
            if (dist > 2) dist = 2;
        } else if (bw_pressure == 1 && acc < 0.55) {
            if (dist > 3) dist = 3;
        }
        return dist;
    }

    // Delegates to TrueBwL2Policy::decide_action for true-DRAM-BW L2-first fill routing
    // and saturated-BW hard waste suppression.
    static IssueAction decide_issue_action(double acc, uint16_t samples, uint8_t spec_id,
                                           uint8_t bucket_id, uint8_t eff_bw,
                                           uint8_t bw_pressure, bool is_prefetch_trigger,
                                           bool pref_fill_l2, double mshr_occ,
                                           double mshr_fill_l2_cap,
                                           TrueBwL2Policy& bw_policy, uint64_t ip = 0u,
                                           bool victim_relief = false,
                                           bool forbid_llc_fill = false) {
        return bw_policy.decide_action(acc, samples, spec_id, bucket_id, eff_bw, bw_pressure,
                                       is_prefetch_trigger, pref_fill_l2, mshr_occ,
                                       mshr_fill_l2_cap, ip, victim_relief, forbid_llc_fill);
    }
};

}  // namespace agent_l2c_ns
