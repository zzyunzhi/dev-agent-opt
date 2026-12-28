#ifndef AGENT_L2C_TUNING_TRUE_BW_L2_POLICY_HPP
#define AGENT_L2C_TUNING_TRUE_BW_L2_POLICY_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace agent_l2c_ns {

// True-DRAM-BW L2-First Fill Policy, Saturated-BW Hard Waste Cut, and
// Per-PC Low-BW L2-Benefit Tracker (128 bytes exact, zero heap, O(1)).
struct TrueBwL2Policy {
    static constexpr const char* NAME = "tuning_true_bw_l2_policy";
    static constexpr size_t STORAGE_BYTES = 128;

    enum class IssueAction : uint8_t {
        Drop = 0,
        FillLLC = 1,
        FillL2 = 2,
    };

    uint16_t dram_bw_ema_q4 = 0;                 // 2 B: 16x EWMA of get_dram_bw()
    uint16_t mshr_ema_q8 = 0;                    // 2 B: 256x EWMA of mshr_occ
    uint32_t probe_ctr = 0;                      // 4 B: recovery probe counter
    uint32_t l2_fill_lowbw_cnt = 0;              // 4 B: telemetry of low-BW L2 fills
    uint32_t hi_bw_drop_cnt = 0;                 // 4 B: telemetry of high-BW hard drops
    std::array<uint8_t, 64> pc_l2_benefit_{};    // 64 B: direct-mapped 8-bit saturating PC L2-benefit counters
    std::array<uint8_t, 48> reserved_{};         // 48 B: explicit padding to exact 128 B

    void reset() {
        dram_bw_ema_q4 = 0;
        mshr_ema_q8 = 0;
        probe_ctr = 0;
        l2_fill_lowbw_cnt = 0;
        hi_bw_drop_cnt = 0;
        pc_l2_benefit_.fill(0);
        reserved_.fill(0);
    }

    // Matches PcThrottleFilter::hash_pc so (mix64(ip) & 63u) == (pc_sig & 63u).
    static uint64_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return x;
    }

    void on_access(uint8_t bw, double mshr_occ) {
        const uint16_t bw_q4 = static_cast<uint16_t>(static_cast<uint16_t>(bw) << 4);
        dram_bw_ema_q4 = static_cast<uint16_t>((3u * static_cast<uint32_t>(dram_bw_ema_q4) + bw_q4) >> 2);
        const uint16_t occ_q8 = static_cast<uint16_t>(std::clamp(mshr_occ * 256.0, 0.0, 255.0));
        mshr_ema_q8 = static_cast<uint16_t>((3u * static_cast<uint32_t>(mshr_ema_q8) + occ_q8) >> 2);
    }

    void on_demand(uint64_t ip, bool cache_hit, bool useful_prefetch) {
        if (ip != 0u && useful_prefetch && cache_hit) {
            auto& c = pc_l2_benefit_[mix64(ip) & 63u];
            c = static_cast<uint8_t>(std::min<uint32_t>(31u, static_cast<uint32_t>(c) + 2u));
        }
    }

    void on_unused_evict_pc_sig(uint16_t pc_sig) {
        if (pc_sig == 0u) return;
        auto& c = pc_l2_benefit_[pc_sig & 63u];
        if (c > 0u) --c;
    }

    bool pc_benefits_l2(uint64_t ip) const {
        if (ip == 0u) return false;
        return pc_l2_benefit_[mix64(ip) & 63u] >= 4u;
    }

    uint32_t next_probe_ctr() { return probe_ctr++; }
    void record_hi_bw_drop() { ++hi_bw_drop_cnt; }

    // True-DRAM-BW 4-tier congestion classification.
    // CRITICAL INVARIANT: High mshr_occ during low DRAM BW (eff_bw < 9) indicates
    // latency-bound MLP (NOT BW congestion) and NEVER raises bw_pressure >= 2.
    uint8_t compute_bw_pressure(uint8_t dram_bw, double mshr_occ) const {
        const uint8_t eff_bw =
            std::max<uint8_t>(dram_bw, static_cast<uint8_t>(dram_bw_ema_q4 >> 4));
        if (eff_bw >= 12u) {
            return 3u;  // Saturated DRAM BW / LimitBW
        }
        if (eff_bw >= 10u || (eff_bw == 9u && mshr_occ >= 0.85)) {
            return 2u;  // High DRAM BW onset
        }
        if (eff_bw >= 6u || (eff_bw < 6u && mshr_occ >= 0.88)) {
            return 1u;  // Moderate
        }
        return 0u;      // Low DRAM BW
    }

    // Unified L2-first fill placement & saturated-BW hard waste cut.
    IssueAction decide_action(double prec, uint16_t samples, uint8_t spec_id, uint8_t /*bucket_id*/,
                              uint8_t dram_bw, uint8_t bw_pressure, bool is_pf_trigger,
                              bool spec_wants_l2, double mshr_occ,
                              double mshr_fill_l2_cap = 0.88, uint64_t ip = 0u) {
        // Guard speculative next_line double-prefetching on L1D prefetches under high BW
        if (is_pf_trigger && spec_id == 0u && bw_pressure >= 2u && prec < 0.60) {
            ++hi_bw_drop_cnt;
            return IssueAction::Drop;
        }

        // 1. Low / Moderate DRAM BW (dram_bw < 10 && bw_pressure <= 1)
        if (dram_bw < 10u && bw_pressure <= 1u) {
            if (samples < 12u) {
                if (spec_wants_l2 && mshr_occ < 0.92) {
                    ++l2_fill_lowbw_cnt;
                    return IssueAction::FillL2;
                }
                return IssueAction::FillLLC;
            }
            if (prec >= 0.35) {
                const double extreme_mshr = std::max(0.90, mshr_fill_l2_cap);
                if (mshr_occ >= extreme_mshr && prec < 0.55 && !pc_benefits_l2(ip)) {
                    return IssueAction::FillLLC;
                }
                ++l2_fill_lowbw_cnt;
                return IssueAction::FillL2;
            }
            if (prec >= 0.20) {
                return IssueAction::FillLLC;
            }
            if (samples >= 24u) {
                if ((probe_ctr++ & 15u) == 0u) {
                    return IssueAction::FillLLC;
                }
                return IssueAction::Drop;
            }
            return IssueAction::FillLLC;
        }

        // 2. High DRAM BW onset (bw_pressure == 2, 10 <= dram_bw < 12)
        if (bw_pressure == 2u) {
            if (samples >= 16u && prec < 0.35) {
                if (prec >= 0.25 && (probe_ctr++ & 31u) == 0u) {
                    return IssueAction::FillLLC;
                }
                ++hi_bw_drop_cnt;
                return IssueAction::Drop;
            }
            if (prec >= 0.55 && (mshr_occ < 0.90 || prec >= 0.75)) {
                return IssueAction::FillL2;
            }
            return IssueAction::FillLLC;
        }

        // 3. Saturated DRAM BW (bw_pressure >= 3, dram_bw >= 12 — LimitBW)
        // Hard Waste Cut: NEVER waste scarce DRAM bursts on LLC fills for <40% accuracy streams!
        if (samples >= 16u && prec < 0.40) {
            if (prec >= 0.25 && (probe_ctr++ & 63u) == 0u) {
                return IssueAction::FillLLC;
            }
            ++hi_bw_drop_cnt;
            return IssueAction::Drop;
        }
        // High-Accuracy L2 Protection
        if (prec >= 0.68 || (samples < 12u && spec_wants_l2 && mshr_occ < 0.85)) {
            return IssueAction::FillL2;
        }
        return IssueAction::FillLLC;
    }

    // Direct FillL2 vs FillLLC helper for s1_ip_stride and s0_next_line (same dram_bw-anchored rule).
    bool decide_fill_l2(double prec, uint16_t samples, uint8_t dram_bw, uint8_t bw_pressure,
                        bool spec_wants_l2, double mshr_occ, double mshr_fill_l2_cap,
                        uint64_t ip = 0u) {
        if (dram_bw < 10u && bw_pressure <= 1u) {
            if (samples < 12u) {
                const bool l2 = spec_wants_l2 && (mshr_occ < 0.92);
                if (l2) ++l2_fill_lowbw_cnt;
                return l2;
            }
            if (prec >= 0.35) {
                const bool extreme_sat =
                    (mshr_occ >= mshr_fill_l2_cap && prec < 0.55 && !pc_benefits_l2(ip));
                if (!extreme_sat) {
                    ++l2_fill_lowbw_cnt;
                    return true;
                }
            }
            return false;
        }
        if (bw_pressure == 2u) {
            return prec >= 0.55 && (mshr_occ < 0.90 || prec >= 0.75);
        }
        return (prec >= 0.68) || (samples < 12u && spec_wants_l2 && mshr_occ < 0.85);
    }
};

static_assert(sizeof(TrueBwL2Policy) == 128, "TrueBwL2Policy must be exactly 128 bytes");
static_assert(sizeof(TrueBwL2Policy) == TrueBwL2Policy::STORAGE_BYTES,
              "TrueBwL2Policy sizeof must match STORAGE_BYTES");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_TUNING_TRUE_BW_L2_POLICY_HPP
