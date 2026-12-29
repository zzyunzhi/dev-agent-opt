#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "champsim.h"

namespace agent_llc_ns {

// Cross-Level 4C Fair-Share DRAM-BW Monitor & Quota Encoder (exact 128 B in LLC).
// Tracks per-core off-chip DRAM misses (cache_hit == 0) and LLC accesses over fast
// sliding halving windows, classifies each core's fair-share quota tier (0..3), and
// encodes it into ChampSim's architectural 32-bit pf_metadata response channel
// (magic 0xA5) for relay through L2C to L1D.
// 100% fixed-size std::array state, O(1) hot path, zero heap/static mutable state.
class LlcFairShareMonitor {
public:
    static constexpr size_t STORAGE_BYTES = 128;

    LlcFairShareMonitor() noexcept { initialize(); }

    void initialize() noexcept {
        core_dram_reqs_.fill(0u);
        core_pf_reqs_.fill(0u);
        core_accesses_.fill(0u);
        total_dram_reqs_ = 0u;
        total_accesses_ = 0u;
        bw_ema_q4_ = 0u;
        active_cores_ = 1u;
        pad_.fill(0u);
    }

    bool is_4c_active() const noexcept {
        return (NUM_CPUS > 1 && active_cores_ >= 2u);
    }

    void on_llc_operate(uint8_t cpu_raw, bool cache_hit, bool is_prefetch, uint8_t bw) noexcept {
        const uint8_t c = cpu_raw & 3u;
        const uint32_t sample_q4 = static_cast<uint32_t>(std::min<uint8_t>(bw, 15u)) << 4;
        bw_ema_q4_ = static_cast<uint16_t>((3u * static_cast<uint32_t>(bw_ema_q4_) + sample_q4) >> 2);

        ++core_accesses_[c];
        ++total_accesses_;
        if (total_accesses_ >= 2048u) {
            uint16_t sum_acc = 0u;
            for (size_t i = 0; i < 4u; ++i) {
                core_accesses_[i] = static_cast<uint16_t>(core_accesses_[i] >> 1);
                sum_acc = static_cast<uint16_t>(sum_acc + core_accesses_[i]);
            }
            total_accesses_ = sum_acc;
        }

        if (!cache_hit) {
            ++core_dram_reqs_[c];
            ++total_dram_reqs_;
            if (is_prefetch) {
                ++core_pf_reqs_[c];
            }
            if (total_dram_reqs_ >= 512u) {
                uint16_t sum_dram = 0u;
                for (size_t i = 0; i < 4u; ++i) {
                    core_dram_reqs_[i] = static_cast<uint16_t>(core_dram_reqs_[i] >> 1);
                    core_pf_reqs_[i] = static_cast<uint16_t>(core_pf_reqs_[i] >> 1);
                    sum_dram = static_cast<uint16_t>(sum_dram + core_dram_reqs_[i]);
                }
                total_dram_reqs_ = sum_dram;
            }
        }

        const size_t n_cpus = std::min<size_t>(static_cast<size_t>(NUM_CPUS), 4u);
        uint8_t active = 0u;
        for (size_t i = 0; i < n_cpus; ++i) {
            if (core_dram_reqs_[i] >= 12u || core_accesses_[i] >= 48u) {
                ++active;
            }
        }
        active_cores_ = std::max<uint8_t>(1u, active);
    }

    uint8_t compute_quota_tier(uint8_t cpu_raw, uint8_t bw) const noexcept {
        const uint8_t c = cpu_raw & 3u;
        const uint8_t eff_bw = std::max<uint8_t>(bw, static_cast<uint8_t>(bw_ema_q4_ >> 4));
        if (NUM_CPUS <= 1 || active_cores_ <= 1u) {
            return (eff_bw <= 7u) ? 0u : (eff_bw <= 10u) ? 1u : (eff_bw <= 12u) ? 2u : 3u;
        }
        if (eff_bw <= 7u || total_dram_reqs_ < 64u) {
            return 0u;
        }
        const uint32_t lhs =
            static_cast<uint32_t>(core_dram_reqs_[c]) * static_cast<uint32_t>(active_cores_);
        const uint32_t rhs = static_cast<uint32_t>(total_dram_reqs_);
        if ((eff_bw >= 9u && lhs * 4u >= rhs * 5u) || (eff_bw >= 13u && lhs >= rhs)) {
            return 3u;  // DRAM_HOG
        }
        if (eff_bw >= 10u && lhs * 4u < rhs * 3u) {
            return (lhs * 5u < rhs * 2u) ? 0u : 1u;  // PROTECTED_VICTIM
        }
        if (eff_bw >= 11u) {
            return 2u;  // FAIR_CONGESTED
        }
        return 1u;
    }

    uint32_t encode_meta(uint8_t cpu_raw, uint8_t bw, uint32_t metadata_in) const noexcept {
        const uint8_t tier = compute_quota_tier(cpu_raw, bw);
        const uint8_t is_4c = is_4c_active() ? 1u : 0u;
        const uint8_t eff_bw =
            static_cast<uint8_t>(std::max<uint8_t>(bw, static_cast<uint8_t>(bw_ema_q4_ >> 4)) & 0xFu);
        return (0xA5u << 24) | (static_cast<uint32_t>(tier & 3u) << 22) |
               (static_cast<uint32_t>(is_4c) << 21) | (static_cast<uint32_t>(eff_bw) << 17) |
               (metadata_in & 0x1FFFFu);
    }

private:
    std::array<uint16_t, 4> core_dram_reqs_{};  // 8 B (off 0..7)
    std::array<uint16_t, 4> core_pf_reqs_{};    // 8 B (off 8..15)
    std::array<uint16_t, 4> core_accesses_{};   // 8 B (off 16..23)
    uint16_t total_dram_reqs_ = 0u;             // 2 B (off 24..25)
    uint16_t total_accesses_ = 0u;              // 2 B (off 26..27)
    uint16_t bw_ema_q4_ = 0u;                   // 2 B (off 28..29)
    uint8_t active_cores_ = 1u;                 // 1 B (off 30)
    std::array<uint8_t, 97> pad_{};             // 97 B (off 31..127) -> exact 128 B
};

static_assert(sizeof(LlcFairShareMonitor) == LlcFairShareMonitor::STORAGE_BYTES,
              "LlcFairShareMonitor sizeof must match STORAGE_BYTES (128 B)");
static_assert(sizeof(LlcFairShareMonitor) == 128,
              "LlcFairShareMonitor must be exactly 128 bytes");

}  // namespace agent_llc_ns
