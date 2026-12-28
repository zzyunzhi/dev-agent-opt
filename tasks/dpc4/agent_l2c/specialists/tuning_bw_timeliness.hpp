#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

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

    // Pack 10-bit table index + 6-bit tag check into 16 bits for CreditTracker::RingEntry
    static uint16_t encode_pc_sig(uint64_t ip) {
        if (ip == 0) return 0;
        const uint32_t h = hash_pc(ip);
        const uint16_t idx = static_cast<uint16_t>(h & (NUM_ENTRIES - 1));
        const uint16_t tag = make_tag(h);
        return static_cast<uint16_t>(idx | ((tag & 0x3Fu) << 10));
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
        // Combine instantaneous DRAM BW (0..15) with previous 4096-cycle window average
        const uint32_t cur_bw_q8 = static_cast<uint32_t>(last_dram_bw_) << 8;
        const uint32_t eff_bw_q8 = std::max(cur_bw_q8, static_cast<uint32_t>(prev_avg_bw_q8_));
        const uint32_t lat = avg_fill_lat_;
        const uint32_t occ = mshr_occ_q8_;  // 0..255 (128 = 0.50, 192 = 0.75)

        // Distinguish true bandwidth congestion (high BW + queueing latency / MSHR saturation)
        // from unloaded latency-bound FullBW streams (low BW, normal ~150-220c DRAM latency).
        if (eff_bw_q8 >= (11u << 8) ||
            (eff_bw_q8 >= (7u << 8) && lat >= 280u) ||
            (eff_bw_q8 >= (7u << 8) && occ >= 192u)) {
            bw_pressure_ = 3;  // saturated
        } else if (eff_bw_q8 >= (8u << 8) ||
                   (eff_bw_q8 >= (6u << 8) && lat >= 240u) ||
                   (eff_bw_q8 >= (5u << 8) && occ >= 166u)) {
            bw_pressure_ = 2;  // high
        } else if (eff_bw_q8 >= (4u << 8) ||
                   (eff_bw_q8 >= (3u << 8) && (lat >= 200u || occ >= 102u))) {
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

    enum class IssueAction : uint8_t {
        Drop = 0,
        FillLLC = 1,
        FillL2 = 2,
    };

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

    // Pollution suppression + confidence-based L2 vs. LLC fill routing
    static IssueAction decide_issue_action(double acc, uint8_t spec_id, uint8_t bucket_id,
                                           uint8_t bw_pressure, bool pc_noisy,
                                           bool is_prefetch_trigger,
                                           bool pref_fill_l2, double mshr_occ,
                                           double mshr_fill_l2_cap,
                                           BwCongestionMonitor& bw_mon) {
        // Guard against speculative next_line double-prefetching on top of L1D prefetches under high BW
        if (is_prefetch_trigger && spec_id == 0u && bw_pressure >= 2u && acc < 0.60) {
            return IssueAction::Drop;
        }

        // 1. Low accuracy (< 0.25): suppress 7/8 with 1-in-8 probe (routed to FILL_LLC),
        //    or 1-in-16 under high BW, or drop completely when saturated.
        if (acc < 0.25) {
            if (bw_pressure >= 3u) return IssueAction::Drop;
            const uint8_t mask = (bw_pressure >= 2u) ? 15u : 7u;
            if ((bw_mon.next_probe_ctr() & mask) != 0u) return IssueAction::Drop;
            return IssueAction::FillLLC;
        }

        // 2. Borderline confidence (0.25 <= acc < 0.50): FILL_LLC under low/mod BW,
        //    rate-limited under high BW to save DRAM bus, or drop when saturated.
        if (acc < 0.50) {
            if (bw_pressure >= 3u) return IssueAction::Drop;
            if (bw_pressure == 2u) {
                if (pc_noisy) return IssueAction::Drop;
                if (acc < 0.40 && (bw_mon.next_probe_ctr() & 3u) != 0u) {
                    return IssueAction::Drop;
                }
            }
            return IssueAction::FillLLC;
        }

        // 3. High confidence (acc >= 0.50): FILL_L2 unless noisy PC, high MSHR, or
        //    medium-confidence stride (s1_ip_stride bucket 1) under high BW pressure
        if (bw_pressure >= 3u && pc_noisy && acc < 0.65) {
            return IssueAction::Drop;
        }
        const bool is_med_stride_hi_bw = (spec_id == 1u && bucket_id <= 1u && bw_pressure >= 2u);
        if (!pref_fill_l2 || pc_noisy || is_med_stride_hi_bw || mshr_occ >= mshr_fill_l2_cap) {
            return IssueAction::FillLLC;
        }
        if (bw_pressure >= 3u && acc < 0.65) {
            return IssueAction::FillLLC;
        }
        return IssueAction::FillL2;
    }
};

}  // namespace agent_l2c_ns
