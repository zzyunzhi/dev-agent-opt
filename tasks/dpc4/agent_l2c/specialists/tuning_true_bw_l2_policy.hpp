#ifndef AGENT_L2C_TUNING_TRUE_BW_L2_POLICY_HPP
#define AGENT_L2C_TUNING_TRUE_BW_L2_POLICY_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace agent_l2c_ns {

// True-DRAM-BW L2-First Fill Policy, Saturated-BW Hard Waste Cut,
// Per-PC Low-BW L2-Benefit Tracker, 4C MC Per-Core MSHR/BW Fairness,
// Closed-Loop Zero-PC Accuracy Gate, and BW-Conditioned ip_stride Timeliness
// (128 bytes exact, zero heap, O(1)).
struct TrueBwL2Policy {
    static constexpr const char* NAME = "tuning_true_bw_l2_policy";
    static constexpr size_t STORAGE_BYTES = 128;
    static constexpr uint16_t kZeroPcSig = 0xFFFEu;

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
    uint16_t zero_pc_useful_win_ = 24;           // 2 B (off 96):  closed-loop useful count for ip==0 prefetches (prior 24/40=0.60)
    uint16_t zero_pc_total_win_ = 40;            // 2 B (off 98):  closed-loop total outcomes for ip==0 prefetches
    uint16_t core_pf_issued_win_ = 0;            // 2 B (off 100): rolling L2C prefetches issued by this core
    uint16_t core_demand_win_ = 64;              // 2 B (off 102): rolling L2C demand accesses by this core
    uint16_t stride_late_win_ = 0;               // 2 B (off 104): rolling late hits from ip_stride specialist
    uint16_t stride_useful_win_ = 16;            // 2 B (off 106): rolling useful hits from ip_stride specialist
    uint16_t zero_pc_drop_cnt_ = 0;              // 2 B (off 108): telemetry
    uint16_t victim_relief_cnt_ = 0;             // 2 B (off 110): telemetry
    uint8_t zero_pc_throttle_lvl_ = 0;           // 1 B (off 112): hysteresis tier (0=open, 1=cautious, 2=strict)
    uint8_t stride_boost_ = 0;                   // 1 B (off 113): current ip_stride intra-page lookahead boost (0..2)
    std::array<uint8_t, 14> reserved_{};         // 14 B (off 114..127): exact 128 B preserved!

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
        zero_pc_useful_win_ = 24;
        zero_pc_total_win_ = 40;
        core_pf_issued_win_ = 0;
        core_demand_win_ = 64;
        stride_late_win_ = 0;
        stride_useful_win_ = 16;
        zero_pc_drop_cnt_ = 0;
        victim_relief_cnt_ = 0;
        zero_pc_throttle_lvl_ = 0;
        stride_boost_ = 0;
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

    void on_demand_access() {
        if (core_demand_win_ >= 512u) {
            core_demand_win_ = static_cast<uint16_t>(
                std::max<uint16_t>(2u, static_cast<uint16_t>((core_demand_win_ + 1u) >> 1)));
            core_pf_issued_win_ = static_cast<uint16_t>(core_pf_issued_win_ >> 1);
        }
        ++core_demand_win_;
    }

    void on_pf_issued() {
        if (core_pf_issued_win_ < 4095u) ++core_pf_issued_win_;
    }

    void record_victim_relief_save() {
        if (victim_relief_cnt_ < 65535u) ++victim_relief_cnt_;
    }

    void on_demand(uint64_t ip, bool cache_hit, bool useful_prefetch) {
        if (ip != 0u && useful_prefetch && cache_hit) {
            auto& c = pc_l2_benefit_[mix64(ip) & 63u];
            c = static_cast<uint8_t>(std::min<uint32_t>(31u, static_cast<uint32_t>(c) + 2u));
        }
    }

    void on_unused_evict_pc_sig(uint16_t pc_sig) {
        if (pc_sig == 0u) return;
        if (pc_sig == kZeroPcSig) {
            record_zero_pc_outcome(false);
            return;
        }
        auto& c = pc_l2_benefit_[pc_sig & 63u];
        if (c > 0u) --c;
    }

    void record_zero_pc_outcome(bool useful) {
        if (zero_pc_total_win_ >= 256u) {
            zero_pc_useful_win_ = static_cast<uint16_t>((zero_pc_useful_win_ + 1u) >> 1);
            zero_pc_total_win_ = static_cast<uint16_t>(
                std::max<uint16_t>(2u, static_cast<uint16_t>((zero_pc_total_win_ + 1u) >> 1)));
        }
        ++zero_pc_total_win_;
        if (useful) ++zero_pc_useful_win_;
        if (zero_pc_total_win_ >= 48u) {
            const uint32_t acc_pct =
                (static_cast<uint32_t>(zero_pc_useful_win_) * 100u) / zero_pc_total_win_;
            if (acc_pct < 25u) {
                zero_pc_throttle_lvl_ = 2u;  // strict
            } else if (acc_pct < 42u) {
                zero_pc_throttle_lvl_ = 1u;  // cautious
            } else if (acc_pct >= 50u) {
                zero_pc_throttle_lvl_ = 0u;  // open
            }
        }
    }

    // Gate zero-PC (ip == 0) prefetches at issue time.
    // Returns false to suppress emission on this demand.
    bool allow_zero_pc_issue(uint8_t eff_bw, uint8_t& max_deg, bool& forbid_llc_fill) {
        max_deg = 255u;
        forbid_llc_fill = false;
        const bool strict_gate =
            (zero_pc_throttle_lvl_ == 2u) ||
            (zero_pc_throttle_lvl_ == 1u && eff_bw >= 8u &&
             static_cast<uint32_t>(zero_pc_useful_win_) * 100u <
                 static_cast<uint32_t>(zero_pc_total_win_) * 35u);
        if (strict_gate) {
            if (eff_bw <= 9u && (next_probe_ctr() & 15u) == 0u) {
                max_deg = 1u;
                forbid_llc_fill = true;
                return true;
            }
            if (zero_pc_drop_cnt_ < 65535u) ++zero_pc_drop_cnt_;
            return false;
        }
        if (zero_pc_throttle_lvl_ == 1u && eff_bw >= 6u) {
            max_deg = 1u;
            forbid_llc_fill = true;
            if (eff_bw >= 10u && (next_probe_ctr() & 7u) != 0u) {
                if (zero_pc_drop_cnt_ < 65535u) ++zero_pc_drop_cnt_;
                return false;
            }
            return true;
        }
        return true;
    }

    void record_stride_timeliness(bool is_useful, bool is_late) {
        if (!is_useful && !is_late) return;
        if (stride_useful_win_ >= 256u) {
            stride_late_win_ = static_cast<uint16_t>(stride_late_win_ >> 1);
            stride_useful_win_ = static_cast<uint16_t>(
                std::max<uint16_t>(2u, static_cast<uint16_t>(stride_useful_win_ >> 1)));
        }
        if (is_useful) ++stride_useful_win_;
        if (is_late) ++stride_late_win_;
        if (stride_late_win_ > stride_useful_win_) stride_late_win_ = stride_useful_win_;

        if (stride_useful_win_ >= 32u &&
            static_cast<uint32_t>(core_useful_win_) * 100u >=
                static_cast<uint32_t>(core_total_win_) * 55u) {
            if (static_cast<uint32_t>(stride_late_win_) * 2u >= stride_useful_win_) {
                stride_boost_ = 2u;
            } else if (static_cast<uint32_t>(stride_late_win_) * 3u >= stride_useful_win_) {
                stride_boost_ = 1u;
            } else if (static_cast<uint32_t>(stride_late_win_) * 5u < stride_useful_win_) {
                stride_boost_ = 0u;
            }
        } else {
            stride_boost_ = 0u;
        }
    }

    uint8_t stride_boost() const { return stride_boost_; }

    bool stride_is_late() const {
        return stride_useful_win_ >= 32u &&
               static_cast<uint32_t>(stride_late_win_) * 3u >= stride_useful_win_;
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

    bool is_quiet_core() const {
        return (mshr_ema_q8 < 48u) && (core_pf_issued_win_ <= core_demand_win_);
    }

    bool is_noisy_neighbor(uint8_t eff_bw, uint8_t bw_pressure) const {
        if (!(eff_bw >= 11u || bw_pressure >= 3u) || core_total_win_ < 112u) {
            return false;
        }
        const double thresh = is_quiet_core() ? 0.32 : 0.45;
        return core_accuracy() < thresh;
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
        if (zero_pc_total_win_ > 64u) {
            zero_pc_useful_win_ = static_cast<uint16_t>((zero_pc_useful_win_ >> 1) + 4u);
            zero_pc_total_win_ = static_cast<uint16_t>((zero_pc_total_win_ >> 1) + 10u);
            if (zero_pc_useful_win_ > zero_pc_total_win_) zero_pc_useful_win_ = zero_pc_total_win_;
            const uint32_t acc_pct =
                (static_cast<uint32_t>(zero_pc_useful_win_) * 100u) / zero_pc_total_win_;
            if (acc_pct >= 50u) {
                zero_pc_throttle_lvl_ = 0u;
            } else if (acc_pct >= 35u && zero_pc_throttle_lvl_ == 2u) {
                zero_pc_throttle_lvl_ = 1u;
            }
        }
        if (stride_useful_win_ > 32u) {
            stride_late_win_ = static_cast<uint16_t>(stride_late_win_ >> 1);
            stride_useful_win_ = static_cast<uint16_t>(
                std::max<uint16_t>(16u, static_cast<uint16_t>(stride_useful_win_ >> 1)));
            if (stride_late_win_ > stride_useful_win_) stride_late_win_ = stride_useful_win_;
        }
    }

    uint8_t raw_bw_est(uint8_t dram_bw) const {
        return std::max<uint8_t>(dram_bw, static_cast<uint8_t>(dram_bw_ema_q4 >> 4));
    }

    // Gentle Per-Core MSHR/BW Fairness:
    // - 1C FullBW preservation: raw_bw <= 7 returned completely unchanged.
    // - Noisy/wasteful core early backoff (raw_bw >= 8): +2 BW buckets earlier
    //   (quiet low-MSHR cores only back off early if accuracy < 28%).
    // - Innocent 4C victim relief (raw_bw in 10..13): -1 or -2 BW buckets when local MSHR < 25%,
    //   core accuracy >= 60%, hi-BW accuracy >= 55%, and prefetch intensity is moderate.
    uint8_t compute_effective_bw(uint8_t dram_bw, bool& out_victim_relief) const {
        out_victim_relief = false;
        const uint8_t raw_bw = raw_bw_est(dram_bw);
        if (raw_bw <= 7u) return raw_bw;

        // Noisy / Wasteful Core Early Backoff (raw_bw >= 8u)
        const bool quiet = is_quiet_core();
        const bool core_low_acc =
            (core_total_win_ >= 64u &&
             static_cast<uint32_t>(core_useful_win_) * 100u <
                 static_cast<uint32_t>(core_total_win_) * (quiet ? 28u : 35u));
        const bool hibw_low_acc =
            (!quiet && core_hibw_total_ >= 32u &&
             static_cast<uint32_t>(core_hibw_useful_) * 100u <
                 static_cast<uint32_t>(core_hibw_total_) * 42u);
        const bool mshr_wasteful =
            (mshr_ema_q8 >= 144u && core_total_win_ >= 48u &&
             static_cast<uint32_t>(core_useful_win_) * 100u <
                 static_cast<uint32_t>(core_total_win_) * 55u);
        if (core_low_acc || hibw_low_acc || mshr_wasteful) {
            return std::min<uint8_t>(15u, static_cast<uint8_t>(raw_bw + 2u));
        }

        // Innocent 4C Victim Relief (raw_bw >= 10u && raw_bw <= 13u)
        if (raw_bw >= 10u && raw_bw <= 13u) {
            const bool low_mshr = (mshr_ema_q8 < 64u);
            const bool hi_core_acc =
                (core_total_win_ >= 48u &&
                 static_cast<uint32_t>(core_useful_win_) * 100u >=
                     static_cast<uint32_t>(core_total_win_) * 60u);
            const bool hi_hibw_acc =
                (core_hibw_total_ < 16u ||
                 static_cast<uint32_t>(core_hibw_useful_) * 100u >=
                     static_cast<uint32_t>(core_hibw_total_) * 55u);
            const bool mod_pf_intensity =
                (static_cast<uint32_t>(core_pf_issued_win_) * 2u <=
                 static_cast<uint32_t>(core_demand_win_) * 3u) ||
                (static_cast<uint32_t>(core_useful_win_) * 100u >=
                 static_cast<uint32_t>(core_total_win_) * 78u);
            if (low_mshr && hi_core_acc && hi_hibw_acc && mod_pf_intensity) {
                const uint8_t relief =
                    (raw_bw <= 12u && mshr_ema_q8 < 48u &&
                     static_cast<uint32_t>(core_useful_win_) * 100u >=
                         static_cast<uint32_t>(core_total_win_) * 70u)
                        ? 2u
                        : 1u;
                out_victim_relief = true;
                return static_cast<uint8_t>(raw_bw - relief);
            }
        }
        return raw_bw;
    }

    // True-DRAM-BW 4-tier congestion classification from eff_bw (already incorporating EWMA & fairness).
    // CRITICAL INVARIANT: High mshr_occ during low DRAM BW (eff_bw < 9) indicates
    // latency-bound MLP (NOT BW congestion) and NEVER raises bw_pressure >= 2.
    uint8_t compute_bw_pressure(uint8_t eff_bw, double mshr_occ) const {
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
                              uint8_t eff_bw, uint8_t bw_pressure, bool is_pf_trigger,
                              bool spec_wants_l2, double mshr_occ,
                              double mshr_fill_l2_cap = 0.88, uint64_t ip = 0u,
                              bool victim_relief = false, bool forbid_llc_fill = false) {
        auto enforce_safety_caps = [&](IssueAction act) -> IssueAction {
            if (victim_relief) {
                if (act == IssueAction::FillLLC) {
                    ++llc_pollute_drops_;
                    return IssueAction::Drop;
                }
                if (act == IssueAction::FillL2 && samples >= 16u && prec < 0.45) {
                    ++hi_bw_drop_cnt;
                    return IssueAction::Drop;
                }
                return act;
            }
            if (forbid_llc_fill && act == IssueAction::FillLLC) {
                ++llc_pollute_drops_;
                return IssueAction::Drop;
            }
            return act;
        };

        // Guard speculative next_line double-prefetching on L1D prefetches under high BW
        if (is_pf_trigger && spec_id == 0u && bw_pressure >= 2u && prec < 0.60) {
            ++hi_bw_drop_cnt;
            return IssueAction::Drop;
        }

        // 1. Low / Moderate DRAM BW (eff_bw < 10 && bw_pressure <= 1) — STRICTLY identical to Round 5!
        if (eff_bw < 10u && bw_pressure <= 1u) {
            if (samples < 12u) {
                if (spec_wants_l2 && mshr_occ < 0.92) {
                    ++l2_fill_lowbw_cnt;
                    return enforce_safety_caps(IssueAction::FillL2);
                }
                return enforce_safety_caps(IssueAction::FillLLC);
            }
            if (prec >= 0.35) {
                const double extreme_mshr = std::max(0.90, mshr_fill_l2_cap);
                if (mshr_occ >= extreme_mshr && prec < 0.55 && !pc_benefits_l2(ip)) {
                    return enforce_safety_caps(IssueAction::FillLLC);
                }
                ++l2_fill_lowbw_cnt;
                return enforce_safety_caps(IssueAction::FillL2);
            }
            if (prec >= 0.20) {
                return enforce_safety_caps(IssueAction::FillLLC);
            }
            if (samples >= 24u) {
                if (!victim_relief && !forbid_llc_fill && (probe_ctr++ & 15u) == 0u) {
                    return IssueAction::FillLLC;
                }
                return IssueAction::Drop;
            }
            return enforce_safety_caps(IssueAction::FillLLC);
        }

        // 2. Gentle High DRAM BW onset (bw_pressure == 2 && eff_bw < 11)
        if (bw_pressure == 2u && eff_bw < 11u) {
            if (samples >= 16u && prec < 0.35) {
                if (!victim_relief && !forbid_llc_fill && prec >= 0.25 && (probe_ctr++ & 31u) == 0u) {
                    return IssueAction::FillLLC;
                }
                ++hi_bw_drop_cnt;
                return IssueAction::Drop;
            }
            if (prec >= 0.55 && (mshr_occ < 0.90 || prec >= 0.75)) {
                return enforce_safety_caps(IssueAction::FillL2);
            }
            return enforce_safety_caps(IssueAction::FillLLC);
        }

        // 3. Shared-DRAM / LimitBW & 4C MC Contention (eff_bw >= 11 || bw_pressure >= 3)
        // (a) Strict <45% Hard Waste Cut
        if (samples >= 16u && prec < 0.45) {
            if (!victim_relief && prec >= 0.30 && eff_bw <= 13u && mshr_occ < 0.80 &&
                (probe_ctr++ & 127u) == 0u) {
                return IssueAction::FillL2;
            }
            ++hi_bw_drop_cnt;
            return IssueAction::Drop;
        }

        // (b) Per-Core Noisy-Neighbor Shutoff (individual buckets with verified prec >= 0.75 continue firing)
        const bool noisy_core = is_noisy_neighbor(eff_bw, bw_pressure);
        if (noisy_core) {
            const double nn_thresh = (eff_bw >= 12u) ? 0.68 : 0.58;
            if (samples < 16u || prec < nn_thresh) {
                if (prec >= 0.45 && eff_bw <= 12u && (probe_ctr++ & 63u) == 0u) {
                    return IssueAction::FillL2;
                }
                ++mc_neighbor_drops_;
                return IssueAction::Drop;
            }
        }

        // (c) Disable Speculative LLC-Only Fills (FillLLC) at eff_bw >= 11u
        const double l2_thresh =
            (eff_bw >= 13u) ? 0.65 : (is_high_acc_core() ? 0.55 : 0.60);
        if ((prec >= l2_thresh && (mshr_occ < 0.90 || prec >= 0.75)) ||
            (samples < 12u && spec_wants_l2 && !noisy_core && mshr_occ < 0.85 && eff_bw <= 12u)) {
            return enforce_safety_caps(IssueAction::FillL2);
        }
        ++llc_pollute_drops_;
        return IssueAction::Drop;
    }

    // Direct FillL2 vs FillLLC helper for s1_ip_stride and s0_next_line (same eff_bw-anchored rule).
    bool decide_fill_l2(double prec, uint16_t samples, uint8_t eff_bw, uint8_t bw_pressure,
                        bool spec_wants_l2, double mshr_occ, double mshr_fill_l2_cap,
                        uint64_t ip = 0u, bool victim_relief = false) {
        if (victim_relief && samples >= 16u && prec < 0.45) {
            return false;
        }
        if (eff_bw < 10u && bw_pressure <= 1u) {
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
        if (bw_pressure == 2u && eff_bw < 11u) {
            return prec >= 0.55 && (mshr_occ < 0.90 || prec >= 0.75);
        }
        const double l2_thresh =
            (eff_bw >= 13u) ? 0.65 : (is_high_acc_core() ? 0.55 : 0.60);
        return (prec >= l2_thresh && (mshr_occ < 0.90 || prec >= 0.75)) ||
               (samples < 12u && spec_wants_l2 && !is_noisy_neighbor(eff_bw, bw_pressure) &&
                mshr_occ < 0.85 && eff_bw <= 12u);
    }
};

static_assert(sizeof(TrueBwL2Policy) == 128, "TrueBwL2Policy must be exactly 128 bytes");
static_assert(sizeof(TrueBwL2Policy) == TrueBwL2Policy::STORAGE_BYTES &&
                  TrueBwL2Policy::STORAGE_BYTES == 128,
              "TrueBwL2Policy sizeof must match STORAGE_BYTES (128)");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_TUNING_TRUE_BW_L2_POLICY_HPP
