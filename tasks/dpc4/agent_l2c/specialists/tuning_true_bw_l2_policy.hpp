#ifndef AGENT_L2C_TUNING_TRUE_BW_L2_POLICY_HPP
#define AGENT_L2C_TUNING_TRUE_BW_L2_POLICY_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace agent_l2c_ns {

// True-DRAM-BW L2-First Fill Policy, Saturated-BW Hard Waste Cut,
// Per-PC Low-BW L2-Benefit Tracker, and 4C MC Shared-DRAM/LLC Noisy-Neighbor Guard
// (128 bytes exact, zero heap, O(1)).
struct TrueBwL2Policy {
    static constexpr const char* NAME = "tuning_true_bw_l2_policy";
    static constexpr size_t STORAGE_BYTES = 128;

    enum class IssueAction : uint8_t {
        Drop = 0,
        FillLLC = 1,
        FillL2 = 2,
    };

    uint16_t dram_bw_ema_q4 = 0;                 // 2 B (off 0):  16x EWMA of get_dram_bw()
    uint16_t mshr_ema_q8 = 0;                    // 2 B (off 2):  256x EWMA of mshr_occ
    uint32_t probe_ctr = 0;                      // 4 B (off 4):  recovery probe counter
    uint32_t l2_fill_lowbw_cnt = 0;              // 4 B (off 8):  telemetry of low-BW L2 fills
    uint32_t hi_bw_drop_cnt = 0;                 // 4 B (off 12): telemetry of high-BW hard drops
    std::array<uint8_t, 64> pc_l2_benefit_{};    // 64 B (off 16): direct-mapped 8-bit PC L2-benefit counters
    uint32_t mc_neighbor_drops_ = 0;             // 4 B (off 80): telemetry of MC noisy-neighbor drops
    uint32_t llc_pollute_drops_ = 0;             // 4 B (off 84): telemetry of speculative LLC-fill drops
    uint16_t core_useful_win_ = 48;              // 2 B (off 88): per-core useful window (Jeffreys prior 48/80=0.60)
    uint16_t core_total_win_ = 80;               // 2 B (off 90): per-core total outcome window
    uint16_t core_hibw_useful_ = 24;             // 2 B (off 92): per-core hi-BW useful window (prior 24/40=0.60)
    uint16_t core_hibw_total_ = 40;              // 2 B (off 94): per-core hi-BW total window
    uint32_t last_llc_meta_ = 0;                 // 4 B (off 96..99): last valid 0xA5 LLC quota metadata
    uint16_t llc_meta_age_ = 0;                  // 2 B (off 100..101): accesses since last LLC quota update
    uint8_t llc_quota_tier_ = 1;                 // 1 B (off 102): LLC fair-share quota tier (0..3)
    uint8_t llc_flags_ = 0;                      // 1 B (off 103): bit0=valid, bit1=is_4c
    std::array<uint8_t, 24> reserved_{};         // 24 B (off 104..127): explicit padding to exact 128 B

    void reset() {
        dram_bw_ema_q4 = 0;
        mshr_ema_q8 = 0;
        probe_ctr = 0;
        l2_fill_lowbw_cnt = 0;
        hi_bw_drop_cnt = 0;
        pc_l2_benefit_.fill(0);
        mc_neighbor_drops_ = 0;
        llc_pollute_drops_ = 0;
        core_useful_win_ = 48;
        core_total_win_ = 80;
        core_hibw_useful_ = 24;
        core_hibw_total_ = 40;
        last_llc_meta_ = 0;
        llc_meta_age_ = 0;
        llc_quota_tier_ = 1;
        llc_flags_ = 0;
        reserved_.fill(0);
    }

    void observe_llc_metadata(uint32_t meta) {
        if ((meta >> 24) == 0xA5u) {
            last_llc_meta_ = meta;
            llc_quota_tier_ = static_cast<uint8_t>((meta >> 22) & 3u);
            llc_flags_ = static_cast<uint8_t>(1u | (((meta >> 21) & 1u) << 1));
            llc_meta_age_ = 0u;
        }
    }

    uint32_t relay_metadata_to_l1d(uint32_t meta_in) const {
        if ((meta_in >> 24) == 0xA5u) return meta_in;
        if ((llc_flags_ & 1u) != 0u) return last_llc_meta_;
        return meta_in;
    }

    uint8_t effective_core_bw(uint8_t dram_bw) const {
        if ((llc_flags_ & 3u) == 3u) {
            const bool core_noisy = (core_total_win_ >= 112u && core_accuracy() < 0.45);
            if (llc_quota_tier_ == 0u && !core_noisy) {
                return std::min<uint8_t>(dram_bw, 9u);
            }
            if (llc_quota_tier_ == 1u && !core_noisy) {
                return std::min<uint8_t>(dram_bw, 10u);
            }
            if (llc_quota_tier_ == 3u) {
                return std::min<uint8_t>(15u, static_cast<uint8_t>(dram_bw + 2u));
            }
        }
        return dram_bw;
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
        if ((llc_flags_ & 1u) != 0u) {
            if (++llc_meta_age_ >= 4096u) {
                llc_flags_ &= static_cast<uint8_t>(~1u);
                llc_meta_age_ = 0u;
            }
        }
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
    void record_mc_neighbor_drop() { ++mc_neighbor_drops_; }
    void record_llc_pollute_drop() { ++llc_pollute_drops_; }

    void record_core_outcome(bool useful, bool bw_hi) {
        if (core_total_win_ >= 512u) {
            core_useful_win_ = static_cast<uint16_t>((core_useful_win_ + 1u) >> 1);
            core_total_win_ = static_cast<uint16_t>(
                std::max<uint16_t>(2u, static_cast<uint16_t>((core_total_win_ + 1u) >> 1)));
        }
        ++core_total_win_;
        if (useful) ++core_useful_win_;
        if (bw_hi) {
            if (core_hibw_total_ >= 256u) {
                core_hibw_useful_ = static_cast<uint16_t>((core_hibw_useful_ + 1u) >> 1);
                core_hibw_total_ = static_cast<uint16_t>(
                    std::max<uint16_t>(2u, static_cast<uint16_t>((core_hibw_total_ + 1u) >> 1)));
            }
            ++core_hibw_total_;
            if (useful) ++core_hibw_useful_;
        }
    }

    double core_accuracy() const {
        return static_cast<double>(core_useful_win_) / static_cast<double>(core_total_win_);
    }

    double core_hibw_accuracy() const {
        return static_cast<double>(core_hibw_useful_) / static_cast<double>(core_hibw_total_);
    }

    bool is_noisy_neighbor(uint8_t dram_bw, uint8_t bw_pressure) const {
        return (dram_bw >= 11u || bw_pressure >= 3u) &&
               core_total_win_ >= 112u &&
               core_accuracy() < 0.45;
    }

    bool is_high_acc_core() const {
        return core_total_win_ >= 112u && core_accuracy() >= 0.72;
    }

    // Long-horizon phase-change decay (0 B extra): every 131,072 accesses (~3M-5M insts),
    // gently halve and blend core outcome windows toward the 0.60 Jeffreys prior so a core
    // silenced during a noisy Phase 1 thaws cleanly if Phase 2 becomes accurate.
    void periodic_decay(uint64_t access_seq) {
        if ((access_seq & 131071u) != 0u) return;
        if (core_total_win_ > 80u) {
            core_useful_win_ = static_cast<uint16_t>((core_useful_win_ >> 1) + 12u);
            core_total_win_ = static_cast<uint16_t>((core_total_win_ >> 1) + 20u);
            if (core_useful_win_ > core_total_win_) core_useful_win_ = core_total_win_;
        }
        if (core_hibw_total_ > 40u) {
            core_hibw_useful_ = static_cast<uint16_t>((core_hibw_useful_ >> 1) + 6u);
            core_hibw_total_ = static_cast<uint16_t>((core_hibw_total_ >> 1) + 10u);
            if (core_hibw_useful_ > core_hibw_total_) core_hibw_useful_ = core_hibw_total_;
        }
    }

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

    // Unified L2-first fill placement & saturated-BW / 4C MC noisy-neighbor guard.
    IssueAction decide_action(double prec, uint16_t samples, uint8_t spec_id, uint8_t /*bucket_id*/,
                              uint8_t dram_bw, uint8_t bw_pressure, bool is_pf_trigger,
                              bool spec_wants_l2, double mshr_occ,
                              double mshr_fill_l2_cap = 0.88, uint64_t ip = 0u) {
        // Guard speculative next_line double-prefetching on L1D prefetches under high BW
        if (is_pf_trigger && spec_id == 0u && bw_pressure >= 2u && prec < 0.60) {
            ++hi_bw_drop_cnt;
            return IssueAction::Drop;
        }

        // 1. Low / Moderate DRAM BW (dram_bw < 10 && bw_pressure <= 1) — STRICTLY identical to Round 5!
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

        // 2. Gentle High DRAM BW onset (bw_pressure == 2 && dram_bw < 11)
        if (bw_pressure == 2u && dram_bw < 11u) {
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

        // 3. Shared-DRAM / LimitBW & 4C MC Contention (dram_bw >= 11 || bw_pressure >= 3)
        // (a) Strict <45% Hard Waste Cut
        if (samples >= 16u && prec < 0.45) {
            if (prec >= 0.30 && dram_bw <= 13u && mshr_occ < 0.80 && (probe_ctr++ & 127u) == 0u) {
                return IssueAction::FillL2;
            }
            ++hi_bw_drop_cnt;
            return IssueAction::Drop;
        }

        // (b) Per-Core Noisy-Neighbor Shutoff (individual buckets with verified prec >= 0.75 continue firing)
        const bool noisy_core = is_noisy_neighbor(dram_bw, bw_pressure);
        if (noisy_core) {
            const double nn_thresh = (dram_bw >= 12u) ? 0.68 : 0.58;
            if (samples < 16u || prec < nn_thresh) {
                if (prec >= 0.45 && dram_bw <= 12u && (probe_ctr++ & 63u) == 0u) {
                    return IssueAction::FillL2;
                }
                ++mc_neighbor_drops_;
                return IssueAction::Drop;
            }
        }

        // (c) Disable Speculative LLC-Only Fills (FillLLC) at dram_bw >= 11u
        const double l2_thresh =
            (dram_bw >= 13u) ? 0.65 : (is_high_acc_core() ? 0.55 : 0.60);
        if ((prec >= l2_thresh && (mshr_occ < 0.90 || prec >= 0.75)) ||
            (samples < 12u && spec_wants_l2 && !noisy_core && mshr_occ < 0.85 && dram_bw <= 12u)) {
            return IssueAction::FillL2;
        }
        ++llc_pollute_drops_;
        return IssueAction::Drop;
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
        if (bw_pressure == 2u && dram_bw < 11u) {
            return prec >= 0.55 && (mshr_occ < 0.90 || prec >= 0.75);
        }
        const double l2_thresh =
            (dram_bw >= 13u) ? 0.65 : (is_high_acc_core() ? 0.55 : 0.60);
        return (prec >= l2_thresh && (mshr_occ < 0.90 || prec >= 0.75)) ||
               (samples < 12u && spec_wants_l2 && !is_noisy_neighbor(dram_bw, bw_pressure) &&
                mshr_occ < 0.85 && dram_bw <= 12u);
    }
};

static_assert(sizeof(TrueBwL2Policy) == 128, "TrueBwL2Policy must be exactly 128 bytes");
static_assert(sizeof(TrueBwL2Policy) == TrueBwL2Policy::STORAGE_BYTES,
              "TrueBwL2Policy sizeof must match STORAGE_BYTES");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_TUNING_TRUE_BW_L2_POLICY_HPP
