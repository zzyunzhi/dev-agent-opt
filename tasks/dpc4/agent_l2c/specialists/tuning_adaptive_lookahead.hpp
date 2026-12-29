#ifndef AGENT_L2C_TUNING_ADAPTIVE_LOOKAHEAD_HPP
#define AGENT_L2C_TUNING_ADAPTIVE_LOOKAHEAD_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace agent_l2c_ns {

// Timeliness-Driven Adaptive Lookahead (+4..+8) & BW/LLC-Fill Gating Upgrade.
// Works directly with CreditTracker::precision / late_rate, s0_next_line, s1_ip_stride,
// BwCongestionMonitor, PcThrottleFilter, and agent_l2c.cc dispatch/gating logic.
class AdaptiveLookaheadController {
public:
    static constexpr const char* NAME = "tuning_adaptive_lookahead";
    static constexpr size_t STREAM_TABLE_SIZE = 512;
    static constexpr size_t PAGE_SEQ_SIZE = 256;

    struct StreamTimelinessEntry {
        uint16_t tag = 0;
        uint8_t lookahead_dist = 1;  // Dynamic lookahead distance [1..8]
        uint8_t acc_late_ewma = 0;   // [3:0]=accuracy score (0..15), [7:4]=lateness score (0..15)
    };
    static_assert(sizeof(StreamTimelinessEntry) == 4, "StreamTimelinessEntry must be 4 bytes");

    struct PageSeqFilterEntry {
        uint32_t page_tag = 0;
        uint8_t last_off = 0;
        int8_t last_dir = 0;   // -1, 0, +1
        uint8_t seq_conf = 0;  // 0..15 sequentiality confirmation inside 4KB page
        uint8_t flags = 0;     // bit0 = valid
    };
    static_assert(sizeof(PageSeqFilterEntry) == 8, "PageSeqFilterEntry must be 8 bytes");

    struct BwGatingState {
        uint32_t fill_lat_ewma = 120;
        uint32_t base_lat_ewma = 120;
        uint32_t mshr_stall_ewma = 0;
        uint32_t zero_pc_nl_suppressed = 0;
        std::array<uint8_t, 48> pad{};
    };
    static_assert(sizeof(BwGatingState) == 64, "BwGatingState must be 64 bytes");

    static constexpr size_t STORAGE_BYTES =
        STREAM_TABLE_SIZE * sizeof(StreamTimelinessEntry) +  // 2,048 bytes
        PAGE_SEQ_SIZE * sizeof(PageSeqFilterEntry) +         // 2,048 bytes
        sizeof(BwGatingState);                               //    64 bytes
    static_assert(STORAGE_BYTES == 4160, "AdaptiveLookaheadController must be 4,160 bytes");
    static_assert(STORAGE_BYTES <= 5120, "AdaptiveLookaheadController exceeds 5 KB cap");

    struct DispatchDecision {
        uint8_t max_lookahead = 1;  // 0 = suppress, 1..8 = max lookahead multiplier
        uint8_t max_issue = 1;      // Max new lines issued on this demand
        bool fill_l2 = true;        // true = L2 fill, false = route to LLC only
    };

    void reset() {
        for (auto& e : streams_) e = StreamTimelinessEntry{};
        for (auto& p : page_seq_) p = PageSeqFilterEntry{};
        bw_state_ = BwGatingState{};
    }

    // Called from prefetcher_cache_fill when CreditTracker measures fill latency
    void observe_fill_latency(uint32_t lat) {
        if (lat < 8u || lat > 2048u) return;
        bw_state_.fill_lat_ewma = (bw_state_.fill_lat_ewma * 15u + lat) >> 4;
        if (lat < bw_state_.base_lat_ewma) {
            bw_state_.base_lat_ewma = (bw_state_.base_lat_ewma * 31u + lat) >> 5;
        } else {
            bw_state_.base_lat_ewma = (bw_state_.base_lat_ewma * 255u + lat) >> 8;
        }
    }

    // Track smoothed L2 MSHR occupancy (0..255 fixed-point)
    void observe_mshr(double mshr_occ) {
        const uint32_t occ_q8 = static_cast<uint32_t>(std::clamp(mshr_occ * 256.0, 0.0, 255.0));
        bw_state_.mshr_stall_ewma = (bw_state_.mshr_stall_ewma * 15u + occ_q8) >> 4;
    }

    uint32_t mshr_stall_ewma() const { return bw_state_.mshr_stall_ewma; }

    // Update intra-4KB-page sequentiality filter for s0_next_line pollution gating
    uint8_t update_page_seq(uint64_t cl_addr) {
        const uint64_t page = cl_addr >> 6;
        const uint8_t off = static_cast<uint8_t>(cl_addr & 63u);
        const uint32_t idx = static_cast<uint32_t>(hash64(page) & (PAGE_SEQ_SIZE - 1u));
        const uint32_t tag = static_cast<uint32_t>(page ^ (page >> 21));
        auto& p = page_seq_[idx];
        if ((p.flags & 1u) == 0u || p.page_tag != tag) {
            p.page_tag = tag;
            p.last_off = off;
            p.last_dir = 0;
            p.seq_conf = 1;
            p.flags = 1u;
            return 1;
        }
        const int diff = static_cast<int>(off) - static_cast<int>(p.last_off);
        if (diff == 1 || diff == 2) {
            if (p.seq_conf < 15u) ++p.seq_conf;
            p.last_dir = 1;
        } else if (diff == -1 || diff == -2) {
            if (p.seq_conf < 15u) ++p.seq_conf;
            p.last_dir = -1;
        } else if (diff != 0) {
            if (p.seq_conf > 0) p.seq_conf = static_cast<uint8_t>(p.seq_conf >> 1);
        }
        p.last_off = off;
        return p.seq_conf;
    }

    // Compute O(1) adaptive lookahead distance & LLC-fill routing for a specialist stream
    DispatchDecision decide(uint8_t spec_id, uint64_t ip, uint64_t cl_addr,
                            bool bw_hi, uint8_t dram_bw, double prec, double late_rate,
                            uint16_t samples, uint8_t page_seq_conf) {
        const uint64_t key =
            (ip != 0) ? (ip ^ (static_cast<uint64_t>(spec_id) << 48)) : (cl_addr >> 6);
        const uint64_t h = hash64(key);
        auto& st = streams_[h & (STREAM_TABLE_SIZE - 1u)];
        const uint16_t tag = static_cast<uint16_t>((h >> 16) & 0xFFFFu);
        if (st.tag != tag) {
            st.tag = tag;
            // Warm-start new page entries on verified high-precision late streams (avoids 3-access cold lag)
            st.lookahead_dist =
                (samples >= 16u && prec >= 0.85 && late_rate >= 0.45 && !bw_hi) ? 4u : 1u;
            st.acc_late_ewma = 0x48u;
        }

        // Update compact per-stream accuracy/lateness nibble EWMA
        const uint8_t acc_n = static_cast<uint8_t>(std::clamp(prec * 15.0 + 0.5, 0.0, 15.0));
        const uint8_t late_n = static_cast<uint8_t>(std::clamp(late_rate * 15.0 + 0.5, 0.0, 15.0));
        const uint8_t old_acc = st.acc_late_ewma & 0x0Fu;
        const uint8_t old_late = (st.acc_late_ewma >> 4) & 0x0Fu;
        const uint8_t new_acc = static_cast<uint8_t>((old_acc * 3u + acc_n + 2u) >> 2);
        const uint8_t new_late = static_cast<uint8_t>((old_late * 3u + late_n + 2u) >> 2);
        st.acc_late_ewma = static_cast<uint8_t>((new_acc & 0x0Fu) | ((new_late & 0x0Fu) << 4));

        // 1. Suppress low-accuracy / high-waste pollution streams, anchored to true DRAM BW
        if (bw_hi) {
            if (samples >= 16u) {
                // Hard BW-pressure pollution cut: below 40% useful+late wastes >60% of scarce DRAM bus
                if (prec < 0.40) {
                    if (spec_id == 0 && ip == 0) ++bw_state_.zero_pc_nl_suppressed;
                    st.lookahead_dist = 1u;
                    return DispatchDecision{0, 0, false};
                }
                // Under high BW, avoid 4C contention late-rate death spiral:
                // only suppress when prec < 0.45 && late_rate > 0.65; keep deg=1 for prec in [0.45, 0.55)
                if (prec < 0.45 && late_rate > 0.65) {
                    if (spec_id == 0 && ip == 0) ++bw_state_.zero_pc_nl_suppressed;
                    st.lookahead_dist = 1u;
                    return DispatchDecision{0, 0, false};
                }
                // Strict seq_conf gating on s0_next_line when bw_pressure >= 2
                if (spec_id == 0 && page_seq_conf < 3u && prec < 0.58) {
                    if (ip == 0) ++bw_state_.zero_pc_nl_suppressed;
                    st.lookahead_dist = 1u;
                    return DispatchDecision{0, 0, false};
                }
                if (prec < 0.55 && late_rate > 0.60) {
                    st.lookahead_dist = 1u;
                    return DispatchDecision{1, 1, prec >= 0.50};
                }
                if (prec < 0.50) {
                    st.lookahead_dist = 1u;
                    return DispatchDecision{1, 1, false};
                }
            }
        } else {
            // Low/Moderate DRAM BW: NEVER kill s0_next_line merely because seq_conf < 3u when
            // (samples < 16 || prec >= 0.35); keep strict seq_conf gating ONLY when samples >= 24 && prec < 0.35.
            if (samples >= 24u && prec < 0.20) {
                if (spec_id == 0 && ip == 0) ++bw_state_.zero_pc_nl_suppressed;
                st.lookahead_dist = 1u;
                return DispatchDecision{0, 0, false};
            }
            if (spec_id == 0 && page_seq_conf < 3u && samples >= 24u && prec < 0.35) {
                if (ip == 0) ++bw_state_.zero_pc_nl_suppressed;
                st.lookahead_dist = 1u;
                return DispatchDecision{0, 0, false};
            }
            if (spec_id != 0 && samples >= 24u && prec < 0.30) {
                st.lookahead_dist = 1u;
                return DispatchDecision{0, 0, false};
            }
            if (samples >= 16u && prec < 0.35) {
                st.lookahead_dist = 1u;
                return DispatchDecision{1, 1, false};
            }
            if (samples >= 16u && prec < 0.50) {
                st.lookahead_dist = 1u;
                const bool fill_l2 = (bw_state_.mshr_stall_ewma < 230u);
                return DispatchDecision{1, 1, fill_l2};
            }
        }

        // 2. Escalate lookahead distance (+4..+12) when useful+late accuracy is high!
        uint8_t target_dist = bw_hi ? 1u : 2u;
        uint8_t max_issue = bw_hi ? 2u : 3u;
        const bool lat_elevated =
            (bw_state_.fill_lat_ewma * 4u) > (bw_state_.base_lat_ewma * 5u) ||
            (bw_state_.fill_lat_ewma >= 180u);
        // Do NOT dampen lookahead/issue based on mshr_occ below 0.85 when dram_bw < 10u
        const uint32_t mshr_damp_thresh = (dram_bw < 10u) ? 218u : 192u;  // 218/256 ~= 0.85

        if (samples >= 16u && prec >= 0.72) {
            const bool allow_hi_bw_deep6 =
                (prec >= 0.90) || (prec >= 0.82 && page_seq_conf >= 5u);
            if (late_rate >= 0.60 || (late_rate >= 0.40 && lat_elevated)) {
                target_dist = bw_hi ? (allow_hi_bw_deep6 ? 6u : 4u) : 8u;
                max_issue = bw_hi
                    ? 2u
                    : ((prec >= 0.85 && bw_state_.mshr_stall_ewma < mshr_damp_thresh) ? 4u : 3u);
            } else if (late_rate >= 0.30) {
                target_dist = bw_hi ? 4u : 6u;
                max_issue = bw_hi ? 2u : 3u;
            } else {
                target_dist = bw_hi ? 2u : 4u;
            }

            const uint8_t hold_cap =
                bw_hi ? (allow_hi_bw_deep6 ? 6u : 4u) : (prec >= 0.80 ? 8u : 6u);
            if (st.lookahead_dist < target_dist) {
                st.lookahead_dist =
                    static_cast<uint8_t>(std::min<int>(target_dist, st.lookahead_dist + 2));
            } else if (st.lookahead_dist > hold_cap) {
                st.lookahead_dist = hold_cap;
            } else if (st.lookahead_dist > target_dist && prec < 0.82 && late_rate < 0.10) {
                --st.lookahead_dist;
            }
        } else if (samples >= 16u && prec >= 0.50) {
            target_dist = (late_rate >= 0.45 && !bw_hi) ? 4u : (bw_hi ? 1u : 2u);
            if (st.lookahead_dist < target_dist) {
                st.lookahead_dist =
                    static_cast<uint8_t>(std::min<int>(target_dist, st.lookahead_dist + 2));
            } else {
                st.lookahead_dist = target_dist;
            }
        } else {
            // Cold start (<16 samples)
            st.lookahead_dist = target_dist;
        }

        uint8_t out_la = st.lookahead_dist;
        uint8_t out_issue = max_issue;
        if (out_la <= 1u) {
            out_issue = 1u;
        } else if (bw_state_.mshr_stall_ewma >= mshr_damp_thresh && out_issue > 2u) {
            out_issue = 2u;
        }

        // L2-first fill under low BW (>=35% precision), stricter under high BW (>=55%)
        bool fill_l2 = (samples < 12u) || (bw_hi ? (prec >= 0.55) : (prec >= 0.35));

        // Low-BW timeliness lookahead boost (addresses late prefetches in mb_04, mb_05, mb_07)
        if (!bw_hi && dram_bw < 10u && samples >= 16u && prec >= 0.55 && late_rate >= 0.45) {
            const uint8_t boost = (late_rate >= 0.70 && prec >= 0.70) ? 4u : 2u;
            out_la = static_cast<uint8_t>(std::min<uint32_t>(12u, static_cast<uint32_t>(out_la) + boost));
            out_issue = static_cast<uint8_t>(std::min<uint32_t>(4u, static_cast<uint32_t>(out_issue) + 1u));
            fill_l2 = true;
        }

        return DispatchDecision{out_la, out_issue, fill_l2};
    }

private:
    static uint64_t hash64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return x;
    }

    std::array<StreamTimelinessEntry, STREAM_TABLE_SIZE> streams_{};
    std::array<PageSeqFilterEntry, PAGE_SEQ_SIZE> page_seq_{};
    BwGatingState bw_state_{};
};

static_assert(sizeof(AdaptiveLookaheadController) == AdaptiveLookaheadController::STORAGE_BYTES,
              "AdaptiveLookaheadController sizeof must match STORAGE_BYTES exactly");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_TUNING_ADAPTIVE_LOOKAHEAD_HPP
